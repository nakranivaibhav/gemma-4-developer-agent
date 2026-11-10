"""Phase 1, step 1a (docs/async_rl.md section 9): verl's actor loads the same model our trainer trains.

    VERL_BIG_TESTS=1 envs/verl/bin/python -m pytest -s training/verl_ext/tests/test_actor_load.py   # both tests

Both sides load on CPU: ours is training/rl/train_step.py load_policy (int4 unpacked to bf16, init LoRA, dropout 0);
theirs is verl's FSDP engine, _build_module + _build_lora_module, with our patches applied. They must agree exactly:
the same parameter and buffer names, dtypes and values (torch.equal: same checkpoint, same unpack), the same
trainable set, the same attention, and every Dropout at p 0 (vLLM has none). Found by hand in the notebook
2026-11-09: without T1 verl keeps the base compressed (q_proj holds weight_packed, no weight) and PEFT fails attaching
the LoRA; without T11 the adapter's lora_dropout 0.05 stays live. Found 2026-11-09 on a tiny Gemma 4: verl's own
builder ends with module.to(bf16), which rounds the fp32 rotary tables (T14); parameters alone did not show it.
"""
import os
from pathlib import Path

import pytest
import torch

from training.verl_ext.tests.conftest import ROOT

REF_CONFIG = ROOT / "runs/rl/ref/e4b_v9_s0014_g4/config.yaml"


def diff(ref: dict, got: dict) -> dict:
    common = sorted(set(ref) & set(got))
    return {
        "missing": sorted(set(ref) - set(got))[:5], "extra": sorted(set(got) - set(ref))[:5],
        "dtype_diff": [n for n in common if got[n].dtype != ref[n].dtype][:5],
        "value_diff": [n for n in common if got[n].shape != ref[n].shape or not torch.equal(got[n], ref[n])][:5],
        "n": len(got),
    }


def compare(ours, theirs) -> dict:
    from training import gemma_lora
    return {
        "params": diff(dict(ours.named_parameters()), dict(theirs.named_parameters())),
        "buffers": diff(dict(ours.named_buffers()), dict(theirs.named_buffers())),
        "trainable_diff": sorted({n for n, p in ours.named_parameters() if p.requires_grad}
                                 ^ {n for n, p in theirs.named_parameters() if p.requires_grad})[:5],
        "attention": {gemma_lora.base_of(m).config._attn_implementation for m in (ours, theirs)},
        "dropout_p": sorted({m.p for m in theirs.modules() if isinstance(m, torch.nn.Dropout)}),
    }


@pytest.mark.big
def test_actor_loads_like_load_policy(one_rank_group, monkeypatch):
    import verl
    import verl.workers.engine.fsdp.utils as engine_utils

    import training.verl_ext  # noqa: F401  (applies our patches, as VERL_USE_EXTERNAL_MODULES does in a worker)
    from training.rl import config as C
    from training.rl import train_step
    from training.verl_ext.tests.t1_worker import trained_adapter
    from training.verl_ext.tests.test_compose import compose
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    assert {"T1", "T11"} <= set(verl.verl_ext_patches)
    # verl finds the GPU through nvidia-smi even with CUDA hidden, and its mesh would call cuda.set_device; the mesh
    # plays no part in the load (as in t1_worker.py), so the test runs the same with or without a visible GPU
    monkeypatch.setattr(engine_utils, "get_device_name", lambda: "cpu")
    os.chdir(ROOT)
    cfg = compose([trained_adapter()])
    mc = omega_conf_to_dataclass(cfg.actor_rollout_ref.model)
    ac = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    assert ac.engine.model_dtype == "bf16"           # verl trains in fp32 when unset

    rl = C.load(REF_CONFIG, ["model.offload_ple=false"])          # offload needs a GPU; it moves weights, not values
    ours = train_step.load_policy(rl, Path(mc.lora_adapter_path), device="cpu")
    eng = FSDPEngineWithLMHead(mc, ac.engine, ac.optim, ac.checkpoint)
    theirs = eng._build_lora_module(eng._build_module())

    got = compare(ours, theirs)
    same = {"missing": [], "extra": [], "dtype_diff": [], "value_diff": []}
    assert got == {"params": {**same, "n": 2308}, "buffers": {**same, "n": got["buffers"]["n"]}, "trainable_diff": [],
                   "attention": {"flex_swa_f32full"}, "dropout_p": [0.0]}, got
    assert got["buffers"]["n"] > 0
    assert mc.hf_config.quantization_config.get("run_compressed") is None   # T1 leaves the shared config as it was


@pytest.mark.big
def test_t1_two_ranks(tmp_path):
    """T1 with the process group already up on 2 ranks (CPU, gloo), as verl starts it before loading. Every rank's
    parameters and buffers must equal our trainer's load without a process group, byte for byte. The path is pinned
    too: compressed-tensors 0.15 shares nothing between ranks for this load (its distributed loader runs only inside
    its own load context, which transformers does not enter; t1_worker.py), so no offload cache, no tensor in shared
    memory, and rank 1 writing into its copy leaves rank 0's unchanged. If a later version starts sharing, this fails:
    then check that in-place steps before FSDP2 copies the weights (T13, T5) cannot reach another rank.
    Measured 2026-11-09: 87 s; RAM used 19 GB above idle at the peak (free's used column, the page cache aside)."""
    import json
    import subprocess
    import sys

    from training.verl_ext.tests.t1_worker import PROBES

    out = tmp_path / "t1"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)}
    worker = ["-m", "training.verl_ext.tests.t1_worker", str(out)]
    for cmd in ([sys.executable, *worker, "--reference"],
                [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", *worker]):
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
        assert r.returncode == 0, r.stderr[-4000:]
    want = {n: v[:3] for n, v in json.loads((out / "reference.json").read_text())["tensors"].items()}
    ranks = [json.loads((out / f"rank{k}.json").read_text()) for k in range(2)]
    for got in ranks:
        mine = {n: v[:3] for n, v in got["tensors"].items()}
        bad = sorted(n for n in want.keys() | mine.keys() if want.get(n) != mine.get(n))
        assert got["world"] == 2 and not bad, (got["world"], len(bad), bad[:10])
        assert got["cache_classes"] == [] and got["control_classes"] == ["DistributedCPUCache"], got["cache_classes"]
        assert not any(v[3] for v in got["tensors"].values())                   # nothing in shared memory
        mapped = {v[4] for v in got["tensors"].values()} - {""}
        assert all(perm.endswith("p") for perm in mapped), mapped               # file-backed ones: private mappings
    for k in PROBES:
        p0, p1 = ranks[0]["probes"][k], ranks[1]["probes"][k]
        assert p1["after_rank1_wrote"] != p1["before"]          # the write happened (rank 1's own copy changed)
        assert p0["after_rank1_wrote"] == p0["before"]          # and did not reach rank 0's
    n_mapped = [sum(v[4] != "" for v in got["tensors"].values()) for got in ranks]
    print(f"\nT1_TWO_RANKS {len(want)} tensors equal on both ranks and to the reference; no offload cache (the spy "
          f"sees DistributedCPUCache when asked); nothing in shared memory; {n_mapped} tensors per rank in a private "
          f"mapping of the checkpoint; rank 0's copies of {sorted(PROBES.values())} unchanged after rank 1 added 1 to "
          f"its own")
