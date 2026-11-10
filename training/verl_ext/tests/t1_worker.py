"""Patch T1 on 2 ranks with the process group already up, as verl starts it (CPU, gloo). Run by
test_actor_load.py::test_t1_two_ranks:

    python -m torch.distributed.run --standalone --nproc_per_node=2 -m training.verl_ext.tests.t1_worker OUT
    python -m training.verl_ext.tests.t1_worker OUT --reference      # our trainer's load, no process group

compressed-tensors has a distributed loader: rank 0 loads, the other ranks load on the meta device and map rank 0's
tensors from shared memory (DistributedCPUCache). It runs only inside its own context, load_offloaded_model
(compressed_tensors/offload/load.py), which neither transformers nor verl enters, so each rank loads its own copy.
Each rank builds verl's actor module as test_actor_loads_like_load_policy does and writes OUT/rank<N>.json: the
offload-cache classes compressed-tensors picked (a spy on OffloadCache.cls_from_device; as a control, the spy asked
once after the load names the class a live process group gets), and per parameter and buffer its dtype, shape, a
digest of its bytes, whether it lives in shared memory and the permissions of the checkpoint mapping it lives in, if
any (is_shared() cannot see a tensor read straight from the safetensors file: those stay in a private mapping of
it). Then rank 1 adds 1 in place to an unpacked int4 weight and to row 0 of the per-layer table (kept in the
checkpoint's bf16, so possibly file-backed), and both ranks hash their copies again: rank 0's digest changes only if
the ranks share one copy.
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

PROBES = {"unpacked": "layers.0.mlp.down_proj.base_layer.weight",     # the tensors rank 1 changes
          "plain": "embed_tokens_per_layer.weight"}


def digest(t: torch.Tensor) -> str:
    """blake2b of the tensor's bytes, read in place (the 5.6 GB per-layer table is not copied)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def file_maps() -> list[tuple[int, int, str]]:
    """This process's mappings of a .safetensors file: (start, end, permissions), from /proc/self/maps."""
    out = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[-1].endswith(".safetensors"):
            a, b = (int(x, 16) for x in parts[0].split("-"))
            out.append((a, b, parts[1]))
    return out


def record(ts: dict[str, torch.Tensor]) -> dict[str, list]:
    """Per tensor: dtype, shape, digest, is_shared(), the permissions of the file mapping holding it ("" if none)."""
    maps = file_maps()

    def mapping(t):
        ptr = t.untyped_storage().data_ptr()
        return next((perm for a, b, perm in maps if a <= ptr < b), "")

    return {n: [str(t.dtype), list(t.shape), digest(t), t.is_shared(), mapping(t)] for n, t in ts.items()}


def tensors(model) -> dict[str, torch.Tensor]:
    return {**{f"param:{n}": p for n, p in model.named_parameters()},
            **{f"buffer:{n}": b for n, b in model.named_buffers()}}


def trained_adapter() -> str:
    """A trained LoRA (lora_B nonzero), so a lora_B the loader drops shows: the frozen slice's start adapter. The run's
    own init adapter (agents/rl_start_e4b_pe05) has lora_B = 0."""
    from training.verl_ext.tests.test_actor_parity import start_adapter
    return f"actor_rollout_ref.model.lora_adapter_path={start_adapter()}"


def reference(out: Path) -> None:
    from training.rl import config as C
    from training.rl import train_step
    from training.verl_ext.tests.conftest import ROOT
    from training.verl_ext.tests.test_compose import compose
    from verl.utils.config import omega_conf_to_dataclass

    os.chdir(ROOT)
    mc = omega_conf_to_dataclass(compose([trained_adapter()]).actor_rollout_ref.model)
    rl = C.load(ROOT / "runs/rl/ref/e4b_v9_s0014_g4/config.yaml", ["model.offload_ple=false"])
    model = train_step.load_policy(rl, Path(mc.lora_adapter_path), device="cpu")
    got = {"tensors": record(tensors(model))}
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
    cfg = compose([trained_adapter()])
    mc = omega_conf_to_dataclass(cfg.actor_rollout_ref.model)
    ac = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    eng = FSDPEngineWithLMHead(mc, ac.engine, ac.optim, ac.checkpoint)
    model = eng._build_lora_module(eng._build_module())

    ts = tensors(model)
    got = {"world": dist.get_world_size(), "cache_classes": sorted(picked), "tensors": record(ts)}
    picked.clear()
    OffloadCache.cls_from_device("cpu")                         # control: what the spy sees when asked here
    got["control_classes"] = sorted(picked)
    probes = {k: next(t for n, t in ts.items() if n.endswith(name)) for k, name in PROBES.items()}
    probes["plain"] = probes["plain"][0]                         # one row of the 5.6 GB table
    before = {k: digest(t) for k, t in probes.items()}
    dist.barrier()
    if rank == 1:
        with torch.no_grad():
            for t in probes.values():
                t.add_(1)
    dist.barrier()
    got["probes"] = {k: {"name": PROBES[k], "before": before[k], "after_rank1_wrote": digest(t)}
                     for k, t in probes.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{rank}.json").write_text(json.dumps(got))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    (reference if sys.argv[2:] == ["--reference"] else main)(Path(sys.argv[1]))
