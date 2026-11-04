"""V2 intake: which picked tasks are ready for the next steps, recomputed from the run artifacts (2026-11-03).

usage: envs/judge/bin/python -I training/judge/v2_ready.py [--ids data/outside/v2half.ids]
--ids: work on these ids only (user 2026-11-03: the size-stratified random 50%, data/outside/v2half.ids); the gold
check still runs on all picked tasks, and gold.tsv covers them all.
Reads the gold checks (runs/outside/gold_v2pick/{b*,stream}/gold.jsonl), the PR-text judge (runs/judge/v2_pr_gem38)
and, for tasks with no PR on GitHub, the issue-text judge (runs/judge/v2_issue_gem38). Writes to J/v2/:
  gold.tsv              id, gold status (sound / check / pending)
  noprtext.ids          picked ids with no PR text (J/v2/packets_pr/_skipped.tsv): judged on the issue text
  ready.ids             gold sound and judged (a verdict), no environment problem (R6 yes is dropped)
  fix_pr.ids, fix_issue.ids   ready and R7 = no: the fixer's input, per text form
  triage_rows_new.jsonl ready tasks with no triage label yet (runs/judge/triage_v2/<id>.json), the rows for
                        training/judge/triage_packets.py: the PR text (issue text when no PR), no hints, no note
Prints one READY line of counts.
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
V = Path("/home/vaibhav/data/gemma4/judge/v2")
RUNS = ROOT / "runs/judge"
ap = argparse.ArgumentParser()
ap.add_argument("--ids", default="")
a = ap.parse_args()
pick = open(ROOT / "data/outside/v2pick.ids").read().split()
work = set(open(a.ids).read().split()) if a.ids else set(pick)

g = defaultdict(lambda: {"gold": {}, "empty": {}})
for f in glob.glob(str(ROOT / "runs/outside/gold_v2pick/*/gold.jsonl")):
    per = defaultdict(lambda: {"gold": {}, "empty": {}})
    for l in open(f):
        r = json.loads(l)
        per[r["id"]][r["kind"]][r["run"]] = r["resolved"]
    for i, d in per.items():  # a task counts from a file that holds all its checks
        if len(d["gold"]) >= 2 and len(d["empty"]) >= 1:
            g[i] = d
gold = {}
for i in pick:
    d = g.get(i)
    gold[i] = "pending" if not d or not d["gold"] else (
        "sound" if all(d["gold"].values()) and not any(d["empty"].values()) else "check")

skipped = {l.split("\t")[0] for l in open(V / "packets_pr/_skipped.tsv")} if (V / "packets_pr/_skipped.tsv").exists() else set()
nopr = [i for i in pick if i in skipped and i in work]


def verdict(run, i):
    f = RUNS / run / f"{i}.json"
    return (json.loads(f.read_text()).get("verdict") or None) if f.exists() else None


ready, fix = [], {"pr": [], "issue": []}
for i in pick:
    if gold[i] != "sound" or i not in work:
        continue
    form = "issue" if i in nopr else "pr"
    v = verdict("v2_issue_gem38" if form == "issue" else "v2_pr_gem38", i)
    if not v or ((v.get("R6") or {}).get("answer") == "yes"):
        continue
    ready.append(i)
    if (v.get("R7") or {}).get("answer") != "yes":
        fix[form].append(i)

(V / "gold.tsv").write_text("".join(f"{i}\t{gold[i]}\n" for i in pick))
(V / "noprtext.ids").write_text("".join(i + "\n" for i in nopr))
(V / "ready.ids").write_text("".join(i + "\n" for i in ready))
for k, ids in fix.items():
    (V / f"fix_{k}.ids").write_text("".join(i + "\n" for i in ids))

todo = [i for i in ready if not (RUNS / "triage_v2" / f"{i}.json").exists()]
rows = []
if todo:
    want = set(todo)
    t = pq.read_table(ROOT / "data/outside/candidates/norm/v2py.parquet",
                      columns=["instance_id", "repo", "created_at", "problem_statement", "patch", "test_patch"]).to_pylist()
    for r in t:
        if r["instance_id"] in want:
            if r["instance_id"] not in nopr:
                r["problem_statement"] = json.loads((V / "texts" / f"{r['instance_id']}.json").read_text())["problem_statement"]
            r["hints_text"] = ""
            r["created_at"] = str(r["created_at"])
            rows.append(r)
(V / "triage_rows_new.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
c = defaultdict(int)
for s in gold.values():
    c[s] += 1
print(f"READY gold sound {c['sound']} check {c['check']} pending {c['pending']}; ready {len(ready)} "
      f"(fix pr {len(fix['pr'])}, fix issue {len(fix['issue'])}); no PR text {len(nopr)}; new for triage {len(rows)}", flush=True)
