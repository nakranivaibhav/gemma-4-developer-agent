"""Are the solves on one-test tasks real fixes? (docs/async_rl.md phase 7, 2026-11-13)

A task checked by one FAIL_TO_PASS test is solved more often than a task checked by many. If that came from weak
tests, the passing patches on one-test tasks would more often miss the files the real fix (the task's gold patch)
changes. Per bucket of FAIL_TO_PASS count, over the run's solved tries (training/rl/reward.classify, strict):
  - gold: share of solved patches that edit at least one non-test file of the gold patch;
  - all gold: share that edit every one of them;
  - other only: share that edit only files the gold patch does not touch;
  - median added + removed lines, model patch and gold patch.

usage: uv run python analysis/weak_test_recheck.py 'runs/rl/e4b_long1_box/run/tries/step_*/*/ledger.jsonl' \
         --tasks data/outside/train_v3/train_v3.jsonl
"""
import argparse
import collections
import glob
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.rl.reward import classify  # noqa: E402

BUCKETS = [(1, 1, "1"), (2, 3, "2-3"), (4, 10, "4-10"), (11, 10**9, ">10")]
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")


def files(patch: str) -> dict[str, int]:
    """Changed lines (added + removed) per file of a unified diff."""
    out, cur = collections.Counter(), None
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            cur = line.split(" b/", 1)[-1]
            out[cur] += 0
        elif cur and line[:1] in "+-" and not line.startswith(("+++", "---")):
            out[cur] += 1
    return out


def bucket(n: int) -> str:
    return next(name for lo, hi, name in BUCKETS if lo <= n <= hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ledgers")
    ap.add_argument("--tasks", required=True)
    a = ap.parse_args()
    task = {}
    for line in open(ROOT / a.tasks):
        r = json.loads(line)
        gold = {f: n for f, n in files(r["patch"]).items() if not TEST_PATH.search(f)}
        task[r["instance_id"]] = (len(r["FAIL_TO_PASS"]), gold)
    rows = collections.defaultdict(list)
    tries = collections.Counter()
    for f in sorted(glob.glob(str(ROOT / a.ledgers))):
        for line in open(f):
            r = json.loads(line)
            o = classify(r)
            if o.excluded or r["id"] not in task:
                continue
            n_tests, gold = task[r["id"]]
            b = bucket(n_tests)
            tries[b] += 1
            if o.reward != 1.0 or not gold:
                continue
            mine = files((Path(f).parent / "patches" / f"{r['id']}.diff").read_text(errors="replace"))
            mine = {p: n for p, n in mine.items() if not TEST_PATH.search(p)}
            hit = set(mine) & set(gold)
            rows[b].append((bool(hit), hit == set(gold), not hit, sum(mine.values()), sum(gold.values()), len(gold)))
    print("| FAIL_TO_PASS tests | scored tries | solved | gold file edited | all gold files | other files only | "
          "median lines, model | median lines, gold | median gold files |")
    print("|---|---|---|---|---|---|---|---|---|")
    for _, _, b in BUCKETS:
        v = rows[b]
        if not v:
            continue
        pct = lambda i: f"{100 * sum(x[i] for x in v) / len(v):.0f}%"   # noqa: E731
        med = lambda i: f"{statistics.median(x[i] for x in v):.0f}"      # noqa: E731
        print(f"| {b} | {tries[b]} | {len(v)} ({100 * len(v) / tries[b]:.0f}%) | {pct(0)} | {pct(1)} | {pct(2)} | "
              f"{med(3)} | {med(4)} | {med(5)} |")


if __name__ == "__main__":
    main()
