"""Takeover arms compared on the same tasks, split by task difficulty (1-5, runs/analysis/train_cut/pool.csv).

usage: python3 -I analysis/takeover_by_difficulty.py --ids runs/dagger/sft_v6/probe150.ids <arm>=<run dir> ...
Per arm and difficulty: tries, solved (resolved_kaggle), mean tool calls, mean Kaggle-s, teacher turns and book cost.
Only tasks that every arm has finished are counted (paired); the first arm is the reference for the paired lines
(tasks only the other arm solved / only the reference solved).
"""
import argparse
import collections
import csv
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("arms", nargs="+", help="arm=run dir")
ap.add_argument("--ids", required=True)
ap.add_argument("--pool", default="runs/analysis/train_cut/pool.csv")
a = ap.parse_args()

diff = {r["id"]: int(r["difficulty"]) for r in csv.DictReader(open(a.pool))}
ids = [x.strip() for x in open(a.ids) if x.strip()]
arms = {}
for spec in a.arms:
    name, run = spec.split("=", 1)
    led = {}
    for line in open(f"{run}/ledger.jsonl"):
        r = json.loads(line)
        led.setdefault(r["id"], r)                       # first try of a task
    cost, turns = collections.Counter(), collections.Counter()
    p = f"{run}/teacher/teacher_calls.jsonl"
    for line in open(p) if os.path.exists(p) else []:
        c = json.loads(line)
        if c.get("author") == "teacher" and c.get("kind") == "step":
            tid = c["rollout_id"].rsplit("/", 1)[-1]      # rollout_id = <run id>/<task id>
            cost[tid] += float(c.get("cost_usd") or 0)
            turns[tid] += 1
    arms[name] = (led, cost, turns)

both = [i for i in ids if all(i in led for led, _, _ in arms.values())]
print(f"{len(both)} of {len(ids)} tasks finished in every arm")
levels = sorted({diff[i] for i in both}) + ["all"]
for name, (led, cost, turns) in arms.items():
    print(f"\n{name}")
    print("  diff  tries solved   rate  calls  kaggle_s  teacher_turns  cost_usd  usd/solve")
    for lv in levels:
        t = [i for i in both if lv == "all" or diff[i] == lv]
        if not t:
            continue
        s = sum(bool(led[i].get("resolved_kaggle")) for i in t)
        c = sum(cost[i] for i in t)
        print(f"  {lv!s:>4}  {len(t):5d} {s:6d}  {s / len(t):5.0%}  {sum(led[i].get('tool_calls') or 0 for i in t) / len(t):5.1f}"
              f"  {sum(float(led[i].get('kaggle_s') or 0) for i in t) / len(t):8.0f}  {sum(turns[i] for i in t) / len(t):13.1f}"
              f"  {c:8.2f}  {c / s if s else float('nan'):9.3f}")

ref, *others = arms
for o in others:
    print(f"\npaired, {o} vs {ref} (tasks solved by only one arm)")
    for lv in levels:
        t = [i for i in both if lv == "all" or diff[i] == lv]
        up = sum(bool(arms[o][0][i].get("resolved_kaggle")) and not arms[ref][0][i].get("resolved_kaggle") for i in t)
        dn = sum(bool(arms[ref][0][i].get("resolved_kaggle")) and not arms[o][0][i].get("resolved_kaggle") for i in t)
        print(f"  diff {lv!s:>3}: only {o} {up}, only {ref} {dn}")
