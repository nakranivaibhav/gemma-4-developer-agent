"""A task pool for the next run: a base pool's tasks at the chosen difficulties, minus the tasks a run already found
all-pass or all-fail (no learning signal for the group filter).

    uv run python -m training.verl_ext.make_pool --base training/rl/pools/outside_train_v3_v1_l12.txt \\
        --difficulty 1 --tries 'runs/rl/e4b_long1_box/run/tries/step_*/*/ledger.jsonl' \\
        --out training/verl_ext/pools/outside_train_v3_d1.txt

Why (e4b_long1, first 149 tasks with 8 scored tries, 2026-11-11): difficulty 1 came back mixed 64% of the time,
difficulty 2 only 32% (67% all-fail), so a d1 pool needs fewer tries to fill a step's mixed groups.
Each try is scored by training/rl/reward.classify (the run's rule; infra endings excluded). A task counts as
uniform only with at least --min-tries scored tries, all solved or all not. Order is kept from the base pool; the
deck shuffles it.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
from pathlib import Path

from training.rl.reward import classify
from training.rl.sampler import read_ids

ROOT = Path(__file__).resolve().parents[2]


def difficulties(csv_path: Path) -> dict[str, str]:
    with open(csv_path) as fh:
        return {r["id"]: r["difficulty"] for r in csv.DictReader(fh)}


def uniform_tasks(pattern: str, min_tries: int, outcome: str = "strict") -> tuple[set[str], int]:
    """Tasks whose scored tries are all solved or all not, and how many tasks had enough tries to judge."""
    solved = collections.defaultdict(list)
    for f in glob.glob(str(ROOT / pattern)):
        for line in open(f):
            row = json.loads(line)
            out = classify(row, outcome)
            if not out.excluded:
                solved[row["id"]].append(out.reward == 1.0)
    judged = {t: v for t, v in solved.items() if len(v) >= min_tries}
    return {t for t, v in judged.items() if len(set(v)) == 1}, len(judged)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--difficulty", nargs="+", default=["1"])
    ap.add_argument("--tasks-csv", default="tasks/train_v3.csv")
    ap.add_argument("--tries", action="append", default=[], help="glob of try ledgers, repeatable")
    ap.add_argument("--min-tries", type=int, default=8)
    ap.add_argument("--outcome", default="strict", choices=["strict", "at_cut"],
                    help="the run's ext.reward.outcome: at_cut counts a cut try whose patch passes as solved")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = read_ids(ROOT / a.base)
    diff = difficulties(ROOT / a.tasks_csv)
    keep = [t for t in base if diff.get(t) in a.difficulty]
    drop, judged = set(), 0
    for pattern in a.tries:
        d, n = uniform_tasks(pattern, a.min_tries, a.outcome)
        drop |= d
        judged += n
    pool = [t for t in keep if t not in drop]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(pool) + "\n")
    print(f"base {len(base)} -> difficulty {'/'.join(a.difficulty)} {len(keep)} -> minus {len(drop & set(keep))} "
          f"uniform (of {judged} judged tasks) -> {len(pool)} in {a.out}")


if __name__ == "__main__":
    main()
