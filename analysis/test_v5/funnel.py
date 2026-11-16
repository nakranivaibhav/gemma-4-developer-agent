"""Candidate funnel for the new outside test lane. Counts only. usage: python funnel.py <main checkout>"""
import collections as C
import csv
import json
import sys

M = sys.argv[1]
CUT = "2025-02"          # Gemma 4 training data cutoff is January 2025 (Google's model card)


def base(i):
    return i[:-3] if i.endswith("_pr") else i


tasks = {}
for l in open(M + "/data/outside/train_v3/train_v3.jsonl"):
    t = json.loads(l)
    b = base(t["instance_id"])
    d = tasks.setdefault(b, {"repo": t["repo"], "created": (t.get("created_at") or "")[:10], "forms": set(), "source": str(t.get("source"))[:12]})
    d["forms"].add("pr" if t["instance_id"].endswith("_pr") else "issue")
judged_set = {base(json.loads(l)["instance_id"]) for l in open(M + "/data/outside/relevant_judged/relevant_judged.jsonl")}
judge = {}
for r in csv.DictReader(open(M + "/results/second_block_judge.csv")):
    judge.setdefault(base(r["id"]), []).append(r)
tri = {}
for f in ("labels.tsv", "v2_labels.tsv"):
    for r in csv.DictReader(open(M + "/results/train_triage/" + f), delimiter="\t"):
        tri[base(r["id"])] = r
meta = {json.loads(l)["repo"]: json.loads(l) for l in open(M + "/runs/analysis/test_v5/repo_meta.jsonl")}
touched = {base(k) for k in json.load(open(M + "/runs/analysis/test_v5/touched.json"))}

print("train_v3 tasks", len(tasks), "| judged rows for", len(judge), "| triage", len(tri), "| touched ids (any run)", len(touched))
rows = []
for b, d in tasks.items():
    if d["created"] < CUT:
        continue
    m = meta.get(d["repo"], {})
    j = judge.get(b, [])
    d.update(id=b, fair=("no" if any(x["fair"] == "no" for x in j) else "yes" if any(x["fair"] == "yes" for x in j) else "not judged"),
             difficulty=next((x["difficulty"] for x in j if x["difficulty"]), ""), same_kind=any(x["same_kind_as"] for x in j),
             touched=b in touched, in_set=b in judged_set, repo_created=(m.get("created_at") or "")[:10], stars=m.get("stargazers_count"),
             size_kb=m.get("size"), category=tri.get(b, {}).get("category", ""), size_bin=tri.get(b, {}).get("size_bin", ""),
             conf=tri.get(b, {}).get("confidence", ""), keep=tri.get(b, {}).get("keep", ""))
    rows.append(d)


def show(label, rs):
    repos = C.Counter(r["repo"] for r in rs)
    print("%-62s tasks %4d | repos %3d | at most 3 a repo %4d | at most 2 a repo %4d" % (
        label, len(rs), len(repos), sum(min(v, 3) for v in repos.values()), sum(min(v, 2) for v in repos.values())))


show("dated %s or later" % CUT, rows)
print("  fair:", dict(C.Counter(r["fair"] for r in rows)), "| has PR row:", sum("pr" in r["forms"] for r in rows),
      "| triage keep:", dict(C.Counter(r["keep"] for r in rows)), "| confidence:", dict(C.Counter(r["conf"] for r in rows)))
fair = [r for r in rows if r["fair"] == "yes"]
show("+ judged fair", fair)
clean = [r for r in fair if not r["touched"]]
show("+ in no run ledger", clean)
show("  (fair, any touch state) repo created %s or later" % CUT, [r for r in fair if r["repo_created"] >= CUT])
new_repo = [r for r in clean if r["repo_created"] >= CUT]
show("+ repo created %s or later (model never saw the repo)" % CUT, new_repo)
for cap in (100, 500, 2000):
    show("  clean, repo under %d stars" % cap, [r for r in clean if (r["stars"] or 0) < cap])
show("  clean, repo created 2024-07 or later", [r for r in clean if r["repo_created"] >= "2024-07"])
show("  clean, repo created 2024-01 or later", [r for r in clean if r["repo_created"] >= "2024-01"])
print("\ntouched fair tasks: which runs touched them most")
tj = json.load(open(M + "/runs/analysis/test_v5/touched.json"))
c = C.Counter()
for r in fair:
    if r["touched"]:
        for k in (r["id"], r["id"] + "_pr"):
            c.update(tj.get(k, []))
print("  ", c.most_common(14))
for label, rs in (("clean fair", clean), ("clean fair, new repo", new_repo)):
    print("\n" + label)
    for key in ("difficulty", "category", "size_bin", "in_set", "same_kind"):
        print("  %-10s %s" % (key, dict(sorted(C.Counter(str(r[key]) for r in rs).items()))))
    print("  task month", dict(sorted(C.Counter(r["created"][:7] for r in rs).items())))
    st = sorted((r["stars"] or 0) for r in rs)
    print("  repo stars: median %d, p25 %d, p75 %d, p90 %d" % (st[len(st) // 2], st[len(st) // 4], st[3 * len(st) // 4], st[9 * len(st) // 10]) if st else "")
json.dump(rows, open(M + "/runs/analysis/test_v5/candidates.json", "w"), default=list)
