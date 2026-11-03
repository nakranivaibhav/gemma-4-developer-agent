"""Cut a few task groups out of a step's batch, for a short trainer trial (train_step on the result).

usage: uv run python -m training.rl.subset_batch --batch runs/rl/<run>/step_N/batch.json.gz --tasks t1,t2 --out DIR

Keeps the chosen groups' tries and segments as they are (advantages unchanged) and keeps the policy sha, so
train_step's on-policy guard still holds with the same adapter-in. B is rescaled so the trained share of B matches
the full step: n_tries = round(trained tries kept * full B / full trained tries). The per-try weight then differs
from the full step, but the size of the summed update is about the same, which is what ratio drift and clipping
depend on. n_tokens is recounted (only the token-mean modes use it).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from .batch import Batch
from .train_step import read_batch


def subset(b: Batch, tasks: set[str]) -> Batch:
    tries = [t for t in b.tries if t["task"] in tasks and not t["exclude"]]
    if {t["task"] for t in tries} != tasks:
        raise SystemExit(f"tasks not in batch: {sorted(tasks - {t['task'] for t in tries})}")
    ids = {t["rollout_id"] for t in tries}
    segs = [s for s in b.segments if s["rollout_id"] in ids]
    kept_trained = sum(1 for t in tries if t["adv"] != 0)
    n_tries = max(1, round(kept_trained * b.n_tries / max(b.stats.get("trained_tries", 1), 1)))
    stats = {"subset_of": {"n_tries": b.n_tries, "segments": len(b.segments)}, "tasks": sorted(tasks),
             "kept_tries": len(tries), "trained_tries": kept_trained, "segments": len(segs),
             "segment_tokens": sum(len(s["ids"]) for s in segs), "target_tokens": sum(sum(s["mask"]) for s in segs)}
    return Batch(b.policy_sha, n_tries, sum(sum(s["mask"]) for s in segs), segs, tries, stats,
                 logprobs_mode=b.logprobs_mode)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=Path, required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sb = subset(read_batch(a.batch), set(a.tasks.split(",")))
    a.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out / "batch.json.gz", "wt") as fh:
        json.dump(sb.to_dict(), fh)
    print(json.dumps({"n_tries": sb.n_tries, **sb.stats}))


if __name__ == "__main__":
    main()
