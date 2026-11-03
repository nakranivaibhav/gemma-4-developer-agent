"""Measured features of the test_v2 tasks for the type-distribution comparison (2026-11-02).
usage: .venv/bin/python -I analysis/test_set_features.py "$PWD" <out.json>
Per task: source (kaggle_holdout | outside_heldout), text (original | clean | repaired), fix tokens/files, issue tokens
(text as the agent sees it), and the E2B+adapter test_v1 runs (test_v1_base_* / test_v1_cut_*: 4 per task, the only
model that ran every test task)."""
import collections, csv, json, os, re, sys
from tokenizers import Tokenizer
os.chdir(sys.argv[1])
tok = Tokenizer.from_file("data/external/models/gemma-4-e2b-it-qat-w4a16-ct/tokenizer.json")
n = lambda s: len(tok.encode(s, add_special_tokens=False).ids) if s else 0
test = {r["id"]: r for r in csv.DictReader(open("tasks/test_v2.csv"))}
rows = {}
for f in ("data/outside/test_v2/test_v2_outside.jsonl", "data/outside/test_v2/test_v2_kaggle.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["instance_id"] in test: rows[r["instance_id"]] = r
runs = collections.defaultdict(lambda: [0, 0, 0])
for f in ("results/outside_task_runs.jsonl", "results/task_runs.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["id"] in test and str(r.get("run_id", "")).startswith(("test_v1_base_", "test_v1_cut_")):
            x = runs[r["id"]]; x[0] += 1; x[1] += r.get("resolved") in (True, "True"); x[2] += r.get("resolved_kaggle") in (True, "True")
out = {}
for i, t in test.items():
    r = rows[i]; p = r["patch"]
    add = [l[1:] for l in p.splitlines() if l.startswith("+") and not l.startswith("+++")]
    out[i] = dict(id=i, source=t["source"], text=t["text"], repo=r["repo"].split("/")[-1],
                  add=n("\n".join(add)), files=len(re.findall(r"^\+\+\+ b/", p, re.M)), itok=n(r["problem_statement"]),
                  e2a_runs=runs[i][0], e2a_solved=runs[i][1], e2a_clock=runs[i][2])
json.dump(out, open(sys.argv[2], "w"))
print(len(out), collections.Counter(v["source"] for v in out.values()), "runs per task", collections.Counter(v["e2a_runs"] for v in out.values()))
