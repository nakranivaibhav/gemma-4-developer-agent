"""One feature row per train_v3 row (id): labels, text/patch sizes, E2B evidence, E4B evidence of the older runs,
Kaggle-similarity. Output features.json in runs/analysis/task_sampler. Read-only on the repo."""
import csv, json, re, collections, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only
sys.path.insert(0, str(ROOT))
from training.rl.reward import classify  # noqa: E402

meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/train_v3.csv"))}
sim = json.load(open(HERE / "sim.json"))
feat = {}
for line in open(ROOT / "data/outside/train_v3/train_v3.jsonl"):
    r = json.loads(line)
    tid = r["instance_id"]
    m = meta.get(tid)
    if not m:
        continue
    patch = r.get("patch") or ""
    files = re.findall(r"^diff --git a/(\S+)", patch, flags=re.M)
    add = sum(1 for l in patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
    rem = sum(1 for l in patch.splitlines() if l.startswith("-") and not l.startswith("---"))
    ps = r.get("problem_statement") or ""
    f2p, p2p = r.get("FAIL_TO_PASS") or [], r.get("PASS_TO_PASS") or []
    if isinstance(f2p, str):
        f2p = json.loads(f2p)
    if isinstance(p2p, str):
        p2p = json.loads(p2p)
    base = m["base_id"]
    s = sim.get(base, {})
    feat[tid] = {
        "id": tid, "base_id": base, "repo": m["repo"], "text_form": m["text_form"], "source": m["source"],
        "category": m["category"], "difficulty": int(m["difficulty"]), "size_bin": m["size_bin"],
        "tok_code": float(m["tok_code"] or 0), "location_given": m["location_given"], "fix_spec": m["fix_spec"],
        "domain_knowledge": m["domain_knowledge"], "needs_new_api": m["needs_new_api"], "note": m["note"],
        "had_hints": m["had_hints"], "names_stated": m["names_stated"], "confidence": m["confidence"],
        "n_f2p": len(f2p), "n_p2p": len(p2p), "gold_files": len(files), "gold_add": add, "gold_rem": rem,
        "ps_chars": len(ps), "ps_names_file": int(any(f in ps or f.split("/")[-1] in ps for f in files)),
        "ps_has_code": int("```" in ps or "Traceback" in ps), "created": (r.get("created_at") or "")[:4],
        "sim_pr_any": s.get("pr_any"), "sim_pr_same": s.get("pr_same"), "sim_issue_any": s.get("issue_any"),
        "sim_pr_any_T": s.get("pr_any_T"), "sim_pr_any_A": s.get("pr_any_A"), "sim_top1_repo": s.get("pr_top1_repo"),
    }
print("feature rows", len(feat))
# E2B evidence from results/outside_task_runs.jsonl (exact row id)
ev = collections.defaultdict(lambda: collections.Counter())
for line in open(ROOT / "results/outside_task_runs.jsonl"):
    r = json.loads(line)
    rid = r.get("run_id") or ""
    if rid.startswith("teach") or rid.startswith("test_v"):
        continue
    fam = "pass1" if rid.startswith("pass") else "p1v2" if rid.startswith("p1v2") else "screen" if rid.startswith("screen") else "formab" if rid.startswith("formab") else "other"
    solved = bool(r.get("resolved_kaggle")) if r.get("resolved_kaggle") is not None else bool(r.get("resolved"))
    if "error" in r and "resolved" not in r:
        continue
    ev[r["id"]][fam + "_n"] += 1
    ev[r["id"]][fam + "_k"] += int(solved)
for tid, f in feat.items():
    e = ev.get(tid, {})
    f["e2b_n"] = sum(v for k, v in e.items() if k.endswith("_n"))
    f["e2b_k"] = sum(v for k, v in e.items() if k.endswith("_k"))
    f["e2b_pass1_n"], f["e2b_pass1_k"] = e.get("pass1_n", 0), e.get("pass1_k", 0)
print("rows with E2B evidence", sum(1 for f in feat.values() if f["e2b_n"]), "tries", sum(f["e2b_n"] for f in feat.values()))
# E4B evidence of the older runs
old = json.load(open(HERE / "old_groups.json"))
for f in feat.values():
    f["old"] = {}
for run, rows in old.items():
    for step, tid, k, n in rows:
        if tid in feat and n >= 1:
            feat[tid]["old"].setdefault(run, []).append([step, k, n])
print("rows with E4B old-run evidence", sum(1 for f in feat.values() if f["old"]))
json.dump(feat, open(HERE / "features.json", "w"))
