"""One run on test_v5, read from its ledger: solved inside the Kaggle clock per lane and per difficulty level.

Counts only (Kaggle test tasks never appear by name). A try counts as solved when `resolved_kaggle` is true, the
same field box_eval.py sums. The interval is a bootstrap over tasks (both tries of a task stay together), 5th to 95th
percentile. "Outside at Kaggle's mix" weights the outside lane's per-level rates by the level mix of the 119 Kaggle
sample tasks under the same labeller (analysis/test_v5/build.py KAGGLE_MIX: 35 / 39 / 23 / 17 / 5).

usage: python3 -I analysis/test_v5/score.py <ledger.jsonl> <run name> [--csv results/test_v5_scores.csv]
"""
import argparse
import collections as C
import csv
import json
import os
import random
import statistics as S

KAGGLE_MIX = {"1": 35, "2": 39, "3": 23, "4": 17, "5": 5}
LANE = {"K": "kaggle", "O": "outside"}


def rate(rows):
    return sum(r["ok"] for r in rows) / len(rows) if rows else float("nan")


def interval(rows, n=4000):
    by = C.defaultdict(list)
    for r in rows:
        by[r["id"]].append(r["ok"])
    ids = sorted(by)
    rnd = random.Random(0)
    out = []
    for _ in range(n):
        pick = [by[rnd.choice(ids)] for _ in ids]
        out.append(sum(map(sum, pick)) / sum(map(len, pick)))
    out.sort()
    return out[int(0.05 * n)], out[int(0.95 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ledger")
    ap.add_argument("name")
    ap.add_argument("--csv")
    a = ap.parse_args()
    task = {r["id"]: r for r in csv.DictReader(open("tasks/test_v5.csv"))}
    rows = []
    for line in open(a.ledger):
        r = json.loads(line)
        t = task.get(r["id"]) or task.get(r["id"].removesuffix("_pr")) or task.get(r["id"] + "_pr")
        assert t, "a ledger row is not a test_v5 task"
        st = r.get("trace_stats") or {}
        rows.append({"id": t["id"], "lane": LANE[t["block"]], "level": t["difficulty"], "ok": bool(r.get("resolved_kaggle")),
                     "cut": bool(r.get("kaggle_cut")), "calls": r.get("tool_calls") or 0, "s": r.get("kaggle_s") or 0,
                     "edited": bool(st.get("files_edited")), "patch": (r.get("patch_chars") or 0) > 0})
    out = []
    print("%s: %d tries on %d tasks" % (a.name, len(rows), len({r["id"] for r in rows})))
    for lane in ("kaggle", "outside", "all"):
        rs = [r for r in rows if lane in (r["lane"], "all")]
        lo, hi = interval(rs)
        per = C.Counter(sum(r["ok"] for r in rs if r["id"] == i) for i in {r["id"] for r in rs})
        print("\n%-7s %3d tasks %3d tries | solved %3d = %.1f%% (90%% interval %.1f to %.1f) | cut %d | median calls %d, "
              "median Kaggle-s %.0f | no file edited %d, empty patch %d | tasks solved in both tries %d, one %d, none %d" % (
                  lane, len({r["id"] for r in rs}), len(rs), sum(r["ok"] for r in rs), 100 * rate(rs), 100 * lo, 100 * hi,
                  sum(r["cut"] for r in rs), S.median(r["calls"] for r in rs), S.median(r["s"] for r in rs),
                  sum(not r["edited"] for r in rs), sum(not r["patch"] for r in rs), per[2], per[1], per[0]))
        out.append([a.name, lane, "all", len({r["id"] for r in rs}), len(rs), sum(r["ok"] for r in rs), round(rate(rs), 4)])
        if lane == "all":
            continue
        for lv in "12345":
            q = [r for r in rs if r["level"] == lv]
            if q:
                print("   level %s: %3d tasks, solved %3d of %3d tries = %.1f%%" % (lv, len({r["id"] for r in q}), sum(r["ok"] for r in q), len(q), 100 * rate(q)))
                out.append([a.name, lane, lv, len({r["id"] for r in q}), len(q), sum(r["ok"] for r in q), round(rate(q), 4)])
    o = [r for r in rows if r["lane"] == "outside"]
    have = {lv: rate([r for r in o if r["level"] == lv]) for lv in KAGGLE_MIX if any(r["level"] == lv for r in o)}
    w = sum(KAGGLE_MIX[lv] for lv in have)
    print("\noutside at Kaggle's level mix: %.1f%% (levels %s)" % (100 * sum(KAGGLE_MIX[lv] * have[lv] for lv in have) / w, ", ".join(sorted(have))))
    if a.csv:
        new = not os.path.exists(a.csv)
        with open(a.csv, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["run", "lane", "level", "tasks", "tries", "solved_in_clock", "rate"])
            wr.writerows(out)


if __name__ == "__main__":
    main()
