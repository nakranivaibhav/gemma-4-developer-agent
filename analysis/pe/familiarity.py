"""Does base E4B solve more on tasks it may have seen in pretraining? Solve rate of the base-E4B test runs by the date
of the task and by how well known the repository is. Counts only. usage: python familiarity.py <main checkout>"""
import collections as C
import glob
import json
import sys

M = sys.argv[1]
CLASSIC = {"astropy", "django", "matplotlib", "seaborn", "flask", "requests", "xarray", "pylint", "pytest", "scikit-learn", "sphinx", "sympy"}
meta = {}
for l in open(M + "/data/outside/test_v4/test_v4_outside.jsonl"):
    t = json.loads(l)
    meta[t["instance_id"]] = t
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
        s = sum(per[i][0] for i in ids)
        n = sum(per[i][1] for i in ids)
        never = sum(per[i][0] == 0 for i in ids)
        print("  %-28s tasks %3d | solved %4d of %4d tries (%4.1f%%) | tasks never solved %3d (%2.0f%%)" % (k, len(ids), s, n, 100 * s / max(n, 1), never, 100 * never / len(ids)))


out = [i for i in per if i in meta]
kag = [i for i in per if i not in meta]
g = C.defaultdict(list)
for i in out:
    g[(meta[i].get("created_at") or "????")[:4]].append(i)
show("outside lane by year of the task", g)
g = C.defaultdict(list)
for i in out:
    y = (meta[i].get("created_at") or "0000")[:4]
    g["2025 or later" if y >= "2025" else "2023-2024" if y >= "2023" else "2022 or earlier"].append(i)
show("outside lane by period", g)
g = C.defaultdict(list)
for i in out:
    g[str(meta[i].get("source"))[:28]].append(i)
show("outside lane by source", g)
g = C.defaultdict(list)
for i in kag:
    repo = i.split("__")[1].rsplit("-", 1)[0] if "__" in i else i
    g["classic SWE-bench repo" if repo in CLASSIC else "other repo"].append(i)
show("Kaggle lane by repository fame", g)
g = C.defaultdict(list)
for i in out:
    repo = (meta[i].get("repo") or "/").split("/")[-1]
    g["classic SWE-bench repo" if repo in CLASSIC else "other repo"].append(i)
show("outside lane by repository fame", g)
print("Kaggle-lane repositories:", len({i.split("__")[0] for i in kag}), "| outside-lane repositories:", len({meta[i].get("repo") for i in out}))
