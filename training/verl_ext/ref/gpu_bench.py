"""Fast-step item 1a (docs/fast_step.md): one GPU's speed on the two GPU jobs of an RL step, to compare GPU types.

    envs/verl/bin/python -m training.verl_ext.ref.gpu_bench update --adapter DIR --out FILE [--tokens 300000]
    envs/verl/bin/python -m training.verl_ext.ref.gpu_bench serve  --adapter DIR --out FILE [--in-flight 32 100 200]

Both read the frozen slice (runs/rl/ref/e4b_v9_s0014_g4: run 9's step 14, real rows and real requests) and serve or
train DIR's adapter (adapter_config.json + adapter_model.safetensors); its sha256 goes into FILE.

update: verl's FSDP actor on one GPU as its worker builds it (tests/actor_rows.fsdp_actor: the recipe's settings, one
row per micro-batch, gradient checkpointing, bf16) on the slice's first trained rows, in file order, until --tokens
are passed (median row 11,249 tokens). Per row a forward without gradients rebuilds its kept sets, as
test_actor_parity.py does ("score"); then two timed passes of forward + backward over all rows with one optimizer
step each, after a warm-up step that creates AdamW's states. tokens/s = the rows' tokens (prompt and response, as
verl's perf/total_num_tokens counts them) / seconds.

serve: the rollout server (serve.harness_server through ref/vllm_v5, --max-logprobs 65, max_num_seqs 200) answers the
slice's 341 captured requests, each held to exactly 512 output tokens with the 65 top log-probs and V5's cut, at each
--in-flight level (ref/serve_cost.run, the same call as serve_cost.json's rows). tokens/s = output tokens / wall.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
REF = ROOT / "runs/rl/ref/e4b_v9_s0014_g4"


def stamp(adapter: Path) -> dict:
    """What a measurement ran on: time, code, adapter, GPU."""
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader",
                          "--id=" + os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                         capture_output=True, text=True, check=False).stdout.strip()
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                         check=False).stdout.strip()
    weights = adapter / "adapter_model.safetensors"
    return {"utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), "git": rev, "gpu": gpu,
            "bench_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "adapter": str(adapter), "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}


def update(adapter: Path, tokens: int) -> dict:
    import torch

    from training.verl_ext.tests.actor_rows import batch, fsdp_actor
    from training.verl_ext.tests.conftest import _one_rank

    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)         # as verl's workers start (conftest.one_gpu_group)
    torch.cuda.set_device(0)
    with _one_rank("cpu:gloo,cuda:nccl"):
        eng, loss_fn, _, _ = fsdp_actor([f"actor_rollout_ref.model.lora_adapter_path={adapter}"])
        from training import gemma_lora
        from training.rl import config as C
        from training.rl import train_step
        from training.verl_ext.tests.test_actor_parity import run9_heads, verl_row

        cfg, model = C.load(REF / "config.yaml"), eng.module
        segments, n = [], 0
        for seg in train_step.read_batch(REF / "step/batch.json.gz").segments:
            if train_step.trained(seg) and n < tokens:
                segments.append(seg)
                n += len(seg["ids"])

        def row(seg) -> dict:
            """The segment as one verl row, its kept sets rebuilt from a forward without gradients."""
            masks = gemma_lora.attention_masks(model, len(seg["ids"]))
            with torch.no_grad(), eng.train_mode(), gemma_lora.sdpa_ctx(), gemma_lora.final_hidden(model) as grab:
                model(input_ids=torch.tensor([seg["ids"]], device="cuda"), logits_to_keep=1, use_cache=False,
                      **({"attention_mask": masks} if masks else {}))
            t, _, head_ids, head_lp = run9_heads(grab.pop("h")[0], gemma_lora.lm_head_weight(model), seg, cfg)
            return verl_row(seg, t, head_ids, head_lp)

        t0 = time.time()
        rows = [row(seg) for seg in segments]
        torch.cuda.synchronize()
        score_s = time.time() - t0
        with eng.train_mode():                              # creates AdamW's states
            eng.forward_backward_batch(batch([min(rows, key=lambda r: len(r["input_ids"]))]), loss_fn)
            eng.optimizer_step()
        passes = []
        for _ in range(2):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            with eng.train_mode():
                eng.forward_backward_batch(batch(rows), loss_fn)
                eng.optimizer_step()
            torch.cuda.synchronize()
            s = time.time() - t0
            passes.append({"seconds": round(s, 1), "tokens_per_s": round(n / s),
                           "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
            print("UPDATE", json.dumps(passes[-1]), flush=True)
        lengths = sorted(len(r["input_ids"]) for r in rows)
        return {"rows": len(rows), "tokens": n, "trained_targets": int(sum(int(r["loss_mask"].sum()) for r in rows)),
                "row_tokens_min_median_max": [lengths[0], lengths[len(lengths) // 2], lengths[-1]],
                "score_seconds": round(score_s, 1), "score_tokens_per_s": round(n / score_s), "passes": passes}


def serve(adapter: Path, levels: list[int], gpu_util: str) -> dict:
    from training.verl_ext.ref import serve_cost
    from training.verl_ext.serve import harness_server

    reqs, log = serve_cost.requests(), ROOT / "runs/logs/gpu_bench_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {"GPU_UTIL": gpu_util, "VLLM_PY": str(serve_cost.V5)}
    with harness_server(adapter, log, model_extra="--max-logprobs 65", env=env) as server:
        assert "verl_ext V5:" in log.read_text(), "the server runs without V5"
        pids = serve_cost.server_pids(log)
        asyncio.run(serve_cost.run(server.url, reqs[:16], 16, 65, False, "warmup", pids))
        runs = []
        for c in levels:
            runs.append(asyncio.run(serve_cost.run(server.url, reqs, c, 65, True, f"bench-{c}", pids)))
            print("SERVE", json.dumps(runs[-1]), flush=True)
        return {"gpu_memory_utilization": gpu_util, "tokens_per_request": serve_cost.TOKENS, "server_cmd": server.cmd,
                "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=("update", "serve"))
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=300_000, help="update: train rows until this many tokens")
    ap.add_argument("--in-flight", type=int, nargs="+", default=[32, 100, 200], help="serve: requests at once")
    ap.add_argument("--gpu-util", default="0.88", help="serve: vLLM's gpu_memory_utilization (the run's 0.88)")
    a = ap.parse_args()
    adapter = a.adapter.resolve()
    record = {"job": a.job, **stamp(adapter)}
    record.update(update(adapter, a.tokens) if a.job == "update" else serve(adapter, a.in_flight, a.gpu_util))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
