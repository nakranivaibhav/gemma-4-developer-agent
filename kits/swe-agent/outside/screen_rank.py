"""Rank the outside tasks pass 1 did not solve, likeliest first, for the RL screen (screen_rl.sh).

usage: envs/judge/bin/python -I kits/swe-agent/outside/screen_rank.py [--out data/outside/screen_rl_deck.ids]

Universe: data/outside/pass1.jsonl rows with a docker_image. Out: every task solved in the Kaggle clock by any outside
run (results/outside_task_runs.jsonl), the RL pool (training/rl/pools/outside_e2b_pass1.txt), the outside test set
(data/outside/test_v1/*.ids) and holdout-like repos (same rule as training/rl/sampler.py). Order, best first:
  1. a try fixed some but not all fail-to-pass tests (best f2p fraction, then fewer failed tests)
  2. the repo has a task in the RL pool (the policy already solves that codebase)
  3. a try submitted a patch (tests failed) before one that ran out of time / made no patch
  4. never tried (no row yet) last among equals; ties keep a fixed shuffle (seed 0)
Writes the ids file and prints the bucket counts.
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HOLDOUT_LIKE = re.compile(r"fastapi|rich|requests|httpx", re.I)       # training/rl/sampler.py HOLDOUT_LIKE


def repo_of(task: str) -> str:
    return task.rsplit("-", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/outside/screen_rl_deck.ids")
    a = ap.parse_args()
    rows = {}
    with open(ROOT / "data/outside/pass1.jsonl") as fh:
        for r in map(json.loads, fh):
            if r.get("docker_image"):
                rows[r["instance_id"]] = r
    pool = {t for t in (ROOT / "training/rl/pools/outside_e2b_pass1.txt").read_text().split() if t}
    test = set()
    for f in (ROOT / "data/outside/test_v1").glob("*.ids"):
        test |= {t for t in f.read_text().split() if t}
    tries = collections.defaultdict(list)
    with open(ROOT / "results/outside_task_runs.jsonl") as fh:
        for r in map(json.loads, fh):
            tries[r["id"]].append(r)
    solved = {t for t, rs in tries.items() if any(x.get("resolved_kaggle") is True for x in rs)}
    pool_repos = {repo_of(t) for t in pool}

    drop = collections.Counter()
    cand = []
    for t in rows:
        if t in pool:
            drop["in RL pool"] += 1
        elif t in solved:
            drop["solved before"] += 1
        elif t in test:
            drop["test set"] += 1
        elif HOLDOUT_LIKE.search(t.split("__", 1)[-1].rsplit("-", 1)[0]):
            drop["holdout-like repo"] += 1
        else:
            cand.append(t)

    def key(t):
        rs = tries.get(t, [])
        f2p, failed, patch = 0.0, 10 ** 9, False
        for r in rs:
            o = r.get("outside") or {}
            tot = o.get("f2p_total") or 0
            if tot:
                frac = (o.get("f2p_pass") or 0) / tot
                if frac > f2p or (frac == f2p and (r.get("tests_failed") or 0) < failed):
                    f2p, failed = frac, r.get("tests_failed") or 0
            patch |= (r.get("patch_chars") or 0) > 0
        bucket = 0 if f2p > 0 else (1 if repo_of(t) in pool_repos else 2) if patch else (3 if rs else 4)
        if bucket == 1 or bucket == 2:
            bucket = 1 if repo_of(t) in pool_repos else 2
        return bucket, -f2p, failed, (0 if repo_of(t) in pool_repos else 1)

    random.Random(0).shuffle(cand)
    cand.sort(key=key)                                     # stable: the shuffle breaks ties
    names = {0: "partial fix (some f2p tests pass)", 1: "patch, repo in RL pool", 2: "patch, other repo",
             3: "no patch / timeout", 4: "never tried"}
    counts = collections.Counter(key(t)[0] for t in cand)
    out = ROOT / a.out
    out.write_text("\n".join(cand) + "\n")
    print(f"DECK {len(cand)} tasks -> {a.out}; dropped {dict(drop)}")
    for b in sorted(counts):
        print(f"  bucket {b} {names[b]}: {counts[b]}")


if __name__ == "__main__":
    main()
