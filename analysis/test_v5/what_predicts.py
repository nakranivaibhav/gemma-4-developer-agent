"""Base E4B (zero adapter) on test_v4, 8 runs: solve rate by task date against the January 2025 training cutoff,
by repo stars and by repo age. Counts only. usage: python what_predicts.py <main checkout>"""
import collections as C
import csv
import json
import sys

M = sys.argv[1]
CUT = "2025-02"
rows = {r["id"]: r for r in csv.DictReader(open(M + "/tasks/test_v4.csv"))}
lab = {json.loads(l)["id"]: json.loads(l) for l in open(M + "/results/task_map/labels.jsonl")}
olab = {json.loads(l)["id"]: json.loads(l) for l in open(M + "/results/task_map/test_outside_labels.jsonl")}
meta = {json.loads(l)["repo"]: json.loads(l) for l in open(M + "/runs/analysis/test_v5/repo_meta.jsonl")}
runs = ["e4bpe_r0a", "e4bpe_r1a", "e4bpe_r1a_o", "e4bpe_r2a", "e4bpe_r8a", "e4bpe_r9a", "e4bpe_r10a", "e4bpe_r11a"]
per = C.defaultdict(lambda: [0, 0])
for n in runs:
    for l in open(M + "/runs/pe_vm/runs/rl/%s/ledger.jsonl" % n):
        r = json.loads(l)
        per[r["id"]][0] += bool(r.get("resolved_kaggle"))
        per[r["id"]][1] += 1


def show(label, groups):
    print(label)
    for k in sorted(groups):
        ids = groups[k]
        s, n = sum(per[i][0] for i in ids), sum(per[i][1] for i in ids)
        print("  %-34s tasks %3d | solved %4d of %4d tries (%4.1f%%) | never solved %2.0f%%" % (
            k, len(ids), s, n, 100 * s / max(n, 1), 100 * sum(per[i][0] == 0 for i in ids) / max(len(ids), 1)))


def b(i):
    return i[:-3] if i.endswith("_pr") else i


ids = [i for i in per if b(i) in rows or i in rows]
row = {i: rows.get(i) or rows[b(i)] for i in ids}
kag = [i for i in ids if row[i]["block"] in ("T", "A")]
out = [i for i in ids if row[i]["block"] in ("B", "E")]
print("tasks with tries: Kaggle", len(kag), "outside", len(out), "| ids not in test_v4.csv", len(per) - len(ids))
g = C.defaultdict(list)
for i in kag:
    g["before the cutoff" if row[i]["created"] < CUT else "2025-02 to 2025-12" if row[i]["created"] < "2026" else "2026"].append(i)
show("Kaggle lane by task date", g)
g = C.defaultdict(list)
for i in kag:
    d = lab.get(b(i), {}).get("difficulty", 0)
    g["difficulty %s, %s" % ("1-2" if d <= 2 else "3-5", "before cutoff" if row[i]["created"] < CUT else "after cutoff")].append(i)
show("Kaggle lane by difficulty and date", g)
g = C.defaultdict(list)
for i in kag:
    g[row[i]["repo"]].append(i)
show("Kaggle lane by repo", g)
g = C.defaultdict(list)
for i in out:
    g["before the cutoff" if row[i]["created"] < CUT else "2025-02 to 2025-12" if row[i]["created"] < "2026" else "2026"].append(i)
show("outside lane by task date", g)
g, g2, g3 = C.defaultdict(list), C.defaultdict(list), C.defaultdict(list)
nometa = 0
for i in out:
    m = meta.get(row[i]["repo"])
    if not m:
        nometa += 1
        continue
    s = m["stargazers_count"]
    g["stars under 500" if s < 500 else "stars 500 to 5k" if s < 5000 else "stars 5k or more"].append(i)
    c = m["created_at"][:4]
    g2["repo created 2023 or later" if c >= "2023" else "repo created 2019-2022" if c >= "2019" else "repo created before 2019"].append(i)
    d = olab.get(b(i), {}).get("difficulty", 0)
    g3["difficulty %s, %s" % ("1-2" if d <= 2 else "3-5", "under 2k stars" if s < 2000 else "2k stars or more")].append(i)
print("outside tasks without repo facts:", nometa, "| outside labels:", len(olab))
show("outside lane by repo stars", g)
show("outside lane by repo age", g2)
show("outside lane by difficulty and stars", g3)
g = C.defaultdict(list)
for i in out:
    g["difficulty %s" % olab.get(b(i), {}).get("difficulty", "?")].append(i)
show("outside lane by difficulty", g)
g = C.defaultdict(list)
for i in kag:
    g["difficulty %s" % lab.get(b(i), {}).get("difficulty", "?")].append(i)
show("Kaggle lane by difficulty", g)
