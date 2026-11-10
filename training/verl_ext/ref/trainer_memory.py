"""Phase 1 reference (docs/async_rl.md section 9): our trainer's peak GPU memory on the frozen slice's longest row,
the number test_actor_parity.py::test_memory_at_max_train_tokens holds verl's actor to.

    envs/verl/bin/python training/verl_ext/ref/trainer_memory.py         # one free GPU, ~2 min

A script, not -m: training.verl_ext stays unimported, as replay.py runs the trainer. envs/verl, so both sides run
the same torch. The model, optimizer and per-segment code are training/rl/train_step.py's, unchanged, on one GPU
without FSDP (as run 9 trained), with expandable segments as train_step.py sets them. The worst case of a mid-run
step: AdamW's states exist (from step 2 on the trainer loads them before training), and so do the LoRA gradients
(a shorter segment earlier in the step), when the longest row runs its score, loss and backward. That row is
max_row: the slice's longest trained segment continued with the second longest, cut at max_train_tokens. The
mismatch pass is left out: verl's actor does not run it. Writes runs/rl/ref/<name>/replays/trainer_memory.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REF = ROOT / "runs/rl/ref/e4b_v9_s0014_g4"


def warmup_row(segments: list[dict]) -> dict:
    """The shortest trained segment: run before the measured row, so the gradients exist."""
    return min(segments, key=lambda s: len(s["ids"]))


def max_row(segments: list[dict], max_train_tokens: int) -> dict:
    """The longest trained segment continued with the second longest, cut at max_train_tokens. A segment without
    `back` gets zeros: each of its targets is scored from its own position."""
    a, b = sorted(segments, key=lambda s: len(s["ids"]), reverse=True)[:2]

    def field(s, key):
        return s[key] if key in s else [0] * len(s["ids"])

    row = {key: (field(a, key) + field(b, key))[:max_train_tokens] for key in ("ids", "mask", "back", "old_logp")}
    row.update(adv=a["adv"], adv_spans=[])
    return row


def measure(ref: Path) -> dict:
    import torch

    from training import gemma_lora
    from training.rl import config as C
    from training.rl import losses, train_step
    from training.rl.logprob import Scorer

    cfg = C.load(ref / "config.yaml")
    batch = train_step.read_batch(ref / "step/batch.json.gz")
    segments = [s for s in batch.segments if train_step.trained(s)]
    # the step's output adapter: same shapes as adapter_in (run 9's step-13 adapter, deleted on 2026-11-09), so the
    # same memory; the trainer_memory.json written before that day used adapter_in
    adapter = ROOT / Path(next(iter(json.loads((ref / "manifest.json").read_text())["adapter_out_full_step"]))).parent
    model = train_step.load_policy(cfg, adapter)
    params = [p for p in model.parameters() if p.requires_grad]
    o = cfg.optim
    opt = torch.optim.AdamW(params, lr=o.lr, betas=tuple(o.betas), eps=o.eps, weight_decay=o.weight_decay)
    score = Scorer.from_config(model, cfg)
    lcfg = losses.make_config(cfg.algo, batch.n_tries, batch.n_tokens)

    def segment(s) -> int:
        """train_batch's code for one trained segment at epoch 0 (train_step.py:137-155)."""
        resp = torch.tensor(s["mask"][1:], device="cuda")
        lp, _ = score(s["ids"], s["mask"], cfg.temperature, **train_step.score_kw(s))
        loss, _ = losses.segment_loss(cfg.algo.policy_loss, lp, lp.detach(), train_step.target_adv(s), resp, lcfg)
        loss.backward()
        return int(resp.sum())

    row = max_row(segments, cfg.model.max_train_tokens)
    with gemma_lora.sdpa_ctx():
        segment(warmup_row(segments))                  # step 1, which creates AdamW's states
        opt.step()
        opt.zero_grad(set_to_none=True)
        segment(warmup_row(segments))                  # step 2: the gradients exist from here
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before, t0 = torch.cuda.memory_allocated(), time.time()
        targets = segment(row)
        torch.cuda.synchronize()
    return {"tokens": len(row["ids"]), "targets": targets, "before_gb": round(before / 1e9, 2),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "measured": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, default=REF)
    a = ap.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")    # as train_step.py, before CUDA
    got = measure(a.ref)
    (a.ref / "replays/trainer_memory.json").write_text(json.dumps(got, indent=1))
    print("TRAINER_MEMORY " + json.dumps(got), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
