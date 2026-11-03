"""Per-task measured features (runs on our repaired issue text excluded from history, kept as repaired_text) for the 129 Kaggle public tasks: fix size, tests, issue size, solve history, cost vs the
330 s Kaggle clock. usage: .venv/bin/python -I task_features.py <repo_root> <out.json>"""
import collections, csv, json, os, re, statistics as st, sys
from tokenizers import Tokenizer
os.chdir(sys.argv[1]); sys.path.insert(0, "kits/swe-agent/run")
from kaggle_time import decode_rate, load_profiles
P = load_profiles()
tok = Tokenizer.from_file("data/external/models/gemma-4-e2b-it-qat-w4a16-ct/tokenizer.json")
n = lambda s: len(tok.encode(s, add_special_tokens=False).ids) if s else 0
man = {r["id"]: r for r in csv.DictReader(open("tasks/manifest.csv"))}

def patch_stats(p):
    files = re.findall(r"^\+\+\+ b/(\S+)", p, re.M)
    add = [l[1:] for l in p.splitlines() if l.startswith("+") and not l.startswith("+++")]
    rem = [l[1:] for l in p.splitlines() if l.startswith("-") and not l.startswith("---")]
    return dict(files=len(files), py_files=sum(f.endswith(".py") for f in files),
                nonpy_files=[f for f in files if not f.endswith(".py")],
                new_files=len(re.findall(r"^--- /dev/null", p, re.M)) + len(re.findall(r"^@@ -0,0 ", p, re.M)) and len(re.findall(r"^@@ -0,0 ", p, re.M)),
                hunks=len(re.findall(r"^@@ ", p, re.M)), lines_added=len(add), lines_removed=len(rem),
                tok_added=n("\n".join(add)), tok_removed=n("\n".join(rem)),
                new_defs=len([l for l in add if re.match(r"\s*(async\s+)?def \w+|\s*class \w+", l)]))

tasks = {}
for l in open("data/tasks.jsonl"):
    r = json.loads(l); i = r["instance_id"]
    ps = patch_stats(r["patch"]); ts = patch_stats(r["test_patch"])
    tasks[i] = dict(id=i, repo=r["repo"].split("/")[1], split=man[i]["split"], tags=man[i]["tags"],
        excluded_reason=man[i]["excluded_reason"], created=r["created_at"][:10], title=r["problem_statement"].strip().split("\n")[0][:120],
        issue_tokens=n(r["problem_statement"]), issue_has_code="```" in r["problem_statement"],
        issue_has_traceback="Traceback" in r["problem_statement"],
        fix=ps, tests_added=len(re.findall(r"^\+\s*(async\s+)?def test_\w+", r["test_patch"], re.M)),
        test_files=ts["files"], test_lines_added=ts["lines_added"])

def profile(model, adapter):
    if "31b" in model: return P["l4x4_31b_adapter"], 1.0
    if "12b" in model: return P["l4x4_12b_nolora"], 0.88 if adapter else 1.0
    if "e4b" in model: return P["l4x4_e4b_nolora"], 0.88 if adapter else 1.0
    if "e2b" in model: return (P["l4x4_e2b_adapter"], 1.0) if adapter else (P["l4x4_e2b_nolora"], 1.0)
    return None, 1.0

def fam(model, adapter):
    for k in ("31b", "12b", "e4b", "e2b"):
        if k in model: return k.upper() + ("+A" if adapter and k != "31b" else "")
    return "Qwen27B" if "qwen" in model else "other"

REPAIRED = collections.defaultdict(lambda: dict(runs=0, solved=0))
H = collections.defaultdict(lambda: collections.defaultdict(lambda: dict(runs=0, solved=0, solved_in_clock=0, costs=[])))
for l in open("results/task_runs.jsonl"):
    r = json.loads(l); i = r.get("id")
    if i not in tasks: continue
    s = r.get("settings") or {}; ts = r.get("trace_stats") or {}
    if r["run_id"].startswith("fixtext_") and "_fixed" in r["run_id"]:
        # runs on OUR repaired issue text (requirements addenda, data/tasks_fixed_pilot*.jsonl): Kaggle never shows this
        # text, so they stay out of the history and are reported on their own
        rep = REPAIRED[i]; rep["runs"] += 1; rep["solved"] += r.get("resolved") in (True, "True")
        continue
    model, adapter = s.get("model", ""), bool(s.get("adapter"))
    f = fam(model, adapter); h = H[i][f]
    if "completion_tokens" not in ts and "kaggle_s" not in r: continue
    h["runs"] += 1
    ok = r.get("resolved") in (True, "True")
    if r.get("kaggle_s") is not None:
        ks = float(r["kaggle_s"])
    else:
        p, sp = profile(model, adapter)
        ks = None if not p else ts["completion_tokens"] / (decode_rate(p, ts.get("max_prompt_tokens", 8000) / 2) * sp) \
            + 1.9 * ts.get("tool_calls", 0) + ts.get("max_prompt_tokens", 0) / p["prefill_tok_s"]
    if ok:
        h["solved"] += 1
        if ks is not None:
            h["costs"].append(round(ks, 1))
            if ks <= 330 and not r.get("kaggle_cut") in (True, "True"): h["solved_in_clock"] += 1
for i, t in tasks.items():
    hist = {}
    for f, h in H[i].items():
        c = sorted(h.pop("costs")); h["min_solve_s"] = c[0] if c else None; h["median_solve_s"] = st.median(c) if c else None
        hist[f] = h
    t["history"] = hist
    t["any_solved"] = sum(h["solved"] for f, h in hist.items())
    t["any_solved_in_clock"] = sum(h["solved_in_clock"] for f, h in hist.items() if f != "Qwen27B")
    t["runs_total"] = sum(h["runs"] for h in hist.values())
    t["repaired_text"] = REPAIRED.get(i)
json.dump(tasks, open(sys.argv[2], "w"), indent=1)
print(len(tasks), "tasks written")
