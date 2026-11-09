"""Patch T1 on 2 ranks with the process group already up, as verl starts it (CPU, gloo). Run by
test_actor_load.py::test_t1_two_ranks:

    python -m torch.distributed.run --standalone --nproc_per_node=2 -m training.verl_ext.tests.t1_worker OUT
    python -m training.verl_ext.tests.t1_worker OUT --reference      # our trainer's load, no process group

compressed-tensors has a distributed loader: rank 0 loads, the other ranks load on the meta device and map rank 0's
tensors from shared memory (DistributedCPUCache). It runs only inside its own context, load_offloaded_model
(compressed_tensors/offload/load.py), which neither transformers nor verl enters, so each rank loads its own copy.
Each rank builds verl's actor module as test_actor_loads_like_load_policy does and writes OUT/rank<N>.json: the
offload-cache classes compressed-tensors picked (a spy on OffloadCache.cls_from_device), and per parameter and buffer
its dtype, shape, a digest of its bytes and whether it lives in shared memory. Then rank 1 adds 1 to one base weight
in place and both ranks hash their copy again: rank 0's digest changes only if the ranks share one copy.
--reference writes OUT/reference.json the same way for train_step.load_policy without a process group (as
training/rl/dist.py loads before starting torch.distributed), in its own process so its memory is gone after.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

PROBE = "layers.0.mlp.down_proj.base_layer.weight"          # the base weight rank 1 changes


def digest(t: torch.Tensor) -> str:
    """blake2b of the tensor's bytes, read in place (the 5.6 GB per-layer table is not copied)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def tensors(model) -> dict[str, torch.Tensor]:
    return {**{f"param:{n}": p for n, p in model.named_parameters()},
            **{f"buffer:{n}": b for n, b in model.named_buffers()}}


def reference(out: Path) -> None:
    from training.rl import config as C
    from training.rl import train_step
    from training.verl_ext.tests.conftest import ROOT
    from training.verl_ext.tests.test_compose import compose
    from verl.utils.config import omega_conf_to_dataclass

    os.chdir(ROOT)
    mc = omega_conf_to_dataclass(compose().actor_rollout_ref.model)
    rl = C.load(ROOT / "runs/rl/ref/e4b_v9_s0014_g4/config.yaml", ["model.offload_ple=false"])
    model = train_step.load_policy(rl, Path(mc.lora_adapter_path), device="cpu")
    got = {"tensors": {n: [str(t.dtype), list(t.shape), digest(t), t.is_shared()] for n, t in tensors(model).items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "reference.json").write_text(json.dumps(got))


def main(out: Path) -> None:
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    import training.verl_ext  # noqa: F401  (our patches, as in a verl worker)
    import verl.workers.engine.fsdp.utils as engine_utils
    from compressed_tensors.offload.cache.base import OffloadCache

    # verl has no CPU platform: it finds the GPU through nvidia-smi even with CUDA hidden, and its engine's mesh would
    # then call cuda.set_device. The mesh plays no part in the load, so it is a CPU one here.
    engine_utils.get_device_name = lambda: "cpu"

    from training.verl_ext.tests.conftest import ROOT
    from training.verl_ext.tests.test_compose import compose
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    picked = set()
    pick = OffloadCache.cls_from_device.__func__

    def spy(cls, device):
        got = pick(cls, device)
        picked.add(got.__name__)
        return got

    OffloadCache.cls_from_device = classmethod(spy)
    os.chdir(ROOT)
    cfg = compose()
    mc = omega_conf_to_dataclass(cfg.actor_rollout_ref.model)
    ac = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    eng = FSDPEngineWithLMHead(mc, ac.engine, ac.optim, ac.checkpoint)
    model = eng._build_lora_module(eng._build_module())

    ts = tensors(model)
    got = {"world": dist.get_world_size(), "cache_classes": sorted(picked),
           "tensors": {n: [str(t.dtype), list(t.shape), digest(t), t.is_shared()] for n, t in ts.items()}}
    probe = next(t for n, t in ts.items() if n.endswith(PROBE))
    dist.barrier()
    if rank == 1:
        with torch.no_grad():
            probe.add_(1)
    dist.barrier()
    got["probe"] = {"name": PROBE, "before": got["tensors"][next(n for n in ts if n.endswith(PROBE))][2],
                    "after_rank1_wrote": digest(probe)}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{rank}.json").write_text(json.dumps(got))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    (reference if sys.argv[2:] == ["--reference"] else main)(Path(sys.argv[1]))
