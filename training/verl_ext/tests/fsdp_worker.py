"""Patches T12, T13, T5, T15, T16 and T18 with T4's step on 2 ranks (CPU, gloo). Run by
test_actor_wiring.py::test_fsdp2_two_ranks:

    python -m torch.distributed.run --standalone --nproc_per_node=2 -m training.verl_ext.tests.fsdp_worker TINY OUT

Each rank loads the tiny Gemma 4 as T1 leaves a model (bf16 base, fp32 LoRA) plus an int64 `weight_shape` parameter
(the int4 unpacking leaves 276 of them). Rank 1 then overwrites its copy: in verl only rank 0's weights may survive.
The patched _build_fsdp_module wraps it. Then one mini-batch trains with our step: rank 0 holds a real row and verl's
padding row, rank 1 two real rows, so the padding row's backward must keep step with a real one. The reference is
the same step on an unsharded copy over the three real rows, with the metrics merged over ranks as verl's worker
merges them (T18). The last 2 layers reuse earlier layers' K/V (T3).
Writes OUT/rank<N>.json.
"""
from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist


def with_weight_shape(model):
    """An int64 parameter, as the int4 unpacking leaves on every quantized Linear."""
    from training import gemma_lora

    q = gemma_lora.base_of(model).model.language_model.layers[0].self_attn.q_proj.base_layer
    q.register_parameter("weight_shape", torch.nn.Parameter(torch.tensor(q.weight.shape), requires_grad=False))
    return model


def load(tiny: Path):
    from training.verl_ext.tests import tiny_gemma

    model = with_weight_shape(tiny_gemma.load(tiny, torch.bfloat16))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()


def main(tiny: Path, out: Path) -> None:
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    import training.verl_ext  # noqa: F401  (our patches, as in a verl worker)
    import verl.utils.device as device
    import verl.utils.fsdp_utils as fsdp_utils
    import verl.workers.engine.fsdp.transformer_impl as impl

    for mod in (device, fsdp_utils, impl):          # verl has no CPU platform
        mod.get_device_id = mod.get_device_name = lambda: "cpu"

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
    from torch.distributed.tensor import DTensor

    from training import gemma_lora
    from training.verl_ext.tests.actor_rows import batch, engine, padding_row, rollout
    from training.verl_ext.tests.test_compose import compose
    from verl.trainer.ppo.score_centering import score_centering_ppo_loss
    from verl.utils.config import omega_conf_to_dataclass

    actor = omega_conf_to_dataclass(compose().actor_rollout_ref.actor)
    loss_fn = partial(score_centering_ppo_loss, config=actor)
    got = {}

    ref = load(tiny)
    gemma_lora.fsdp_ready(ref)
    gen = torch.Generator().manual_seed(0)
    rows = [rollout(ref, gen, P=7, R=10, adv=1.1, tool=(4, 5)), rollout(ref, gen, P=5, R=8, adv=-0.7),
            rollout(ref, gen, P=9, R=6, adv=0.5)]

    model = load(tiny)
    if rank != 0:
        with torch.no_grad():
            for t in [*model.parameters(), *model.buffers()]:
                t.fill_(7)
    eng = engine(model, engine_config=actor.engine)
    eng.device_mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
    eng._autocast_dtype, eng.scaler = torch.bfloat16, "unset"
    eng.module = eng._build_fsdp_module(model)                                    # T12, T13, T5
    got["autocast"], got["scaler"] = str(eng._autocast_dtype), eng.scaler

    text, text_ref = (gemma_lora.base_of(m).model.language_model for m in (model, ref))
    ple, emb = text.embed_tokens_per_layer.weight, text.embed_tokens.weight
    for key, w, w_ref in (("ple", ple, text_ref.embed_tokens_per_layer.weight),
                          ("embed", emb, text_ref.embed_tokens.weight)):
        got[key] = {"plain": not isinstance(w, DTensor), "device": str(w.device), "requires_grad": w.requires_grad,
                    "equal": not isinstance(w, DTensor) and torch.equal(w, w_ref)}
    got["embed"]["tied"] = gemma_lora.lm_head_weight(model) is emb       # T16: the LM head is the same tensor
    params = [p for p in model.parameters() if p is not ple and p is not emb]
    got["dtypes"] = {"lora": sorted({str(p.dtype) for p in params if p.requires_grad}),
                     "base": sorted({str(p.dtype) for p in [*params, ple, emb] if not p.requires_grad})}
    got["sharded"] = all(isinstance(p, DTensor) for p in params)
    units = [m for m in model.modules() if isinstance(m, FSDPModule)]           # the root first
    got["fsdp_modules"] = len(units)
    got["reshard_after_forward"] = [m._get_fsdp_state()._fsdp_param_group.post_forward_mesh_info is not None
                                    for m in units]
    got["int64_params"] = [n for n, p in model.named_parameters() if not p.is_floating_point()]
    mine, theirs = dict(model.named_buffers()), dict(ref.named_buffers())
    got["n_buffers"], got["n_buffers_ref"] = len(mine), len(theirs)
    got["buffers_differ"] = sorted(n for n in mine.keys() | theirs.keys() if n not in mine or n not in theirs
                                   or mine[n].dtype != theirs[n].dtype or not torch.equal(mine[n], theirs[n]))

    model.zero_grad(set_to_none=True)
    mine_rows = [[rows[0], padding_row()], [rows[1], rows[2]]][rank]
    res = eng.forward_backward_batch(batch(mine_rows, global_batch_size=4), loss_fn)
    grads = {n: p.grad.full_tensor() for n, p in model.named_parameters() if p.requires_grad}
    loss = torch.tensor(sum(res["loss"]), dtype=torch.float64)
    dist.all_reduce(loss)                           # verl's worker: the dp average of each rank's micro-batch sum
    got["loss"] = float(loss) / world

    solo = [dist.new_group([r]) for r in range(world)][rank]
    ref_eng = engine(ref, engine_config=actor.engine)
    ref_eng.get_data_parallel_group, ref_eng.get_data_parallel_size = (lambda: solo), (lambda: 1)
    ref.zero_grad(set_to_none=True)
    res_ref = ref_eng.forward_backward_batch(batch(rows, global_batch_size=4), loss_fn)
    want = {n: p.grad for n, p in ref.named_parameters() if p.requires_grad}
    got["loss_ref"] = float(sum(res_ref["loss"]))
    got["grad_names_equal"] = sorted(grads) == sorted(want)
    got["grad_max"] = max(float(g.abs().max()) for g in want.values())
    got["grad_diff"] = max(float((grads[n] - want[n]).abs().max()) for n in want)

    # T18: the metrics as verl's worker gathers and merges them (engine_workers.py:241, :362); rank 0's padding row
    # reports none, so the ranks hold 1 and 2 values
    from training.verl_ext.tests.actor_rows import unpatched
    from verl.utils.metric.utils import Metric
    from verl.workers import engine_workers

    def merged(gather):
        out = gather(data=res["metrics"], group=dist.group.WORLD)
        return {k: float(Metric.aggregate_dp(v)) for k, v in out.items() if isinstance(v[0], Metric)}

    got["metrics"] = merged(engine_workers.allgather_dict_into_dict)
    got["metrics_ref"] = {k: float(v.aggregate()) for k, v in res_ref["metrics"].items() if isinstance(v, Metric)}
    try:
        merged(unpatched(engine_workers.allgather_dict_into_dict))
        got["unpatched_merge_error"] = ""
    except ValueError as e:
        got["unpatched_merge_error"] = str(e)

    fresh = load(tiny)              # verl's own wrap, without T13's fsdp_ready
    try:
        fsdp_utils.apply_fsdp2(fresh, {"mesh": eng.device_mesh, "mp_policy": MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32)}, actor.engine)
        got["unpatched_error"] = ""
    except Exception as e:           # noqa: BLE001  (the message is the result)
        got["unpatched_error"] = f"{type(e).__name__}: {e}"

    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{rank}.json").write_text(json.dumps(got, indent=1))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
