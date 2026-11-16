"""Which post-cutoff fair tasks have rows in an SFT training file, and the hard supply under two rules.
Counts only. usage: python sft_seen.py <main checkout>"""
import collections as C
import glob
import json
import re
import sys

M = sys.argv[1]
W = M + "/runs/analysis/test_v5/"
T = re.compile(r'"(?:task|task_id|instance_id|id)": ?"([^"]+)"')


def base(i):
    return i[:-3] if i.endswith("_pr") else i


seen = set()
files = [f for f in glob.glob(M + "/runs/sft/*/*.jsonl") + glob.glob(M + "/runs/sft/*.jsonl")
         if f.rsplit("/", 1)[1] in ("whole_in.jsonl", "packed.jsonl", "val.jsonl", "examples.jsonl", "train.jsonl", "pairs.jsonl")]
for f in files:
    with open(f, errors="replace") as fh:
        for line in fh:
            m = T.search(line[:3000])
            if m:
                seen.add(base(m.group(1)))
print("SFT training files read:", len(files), "| distinct task ids in them:", len(seen))
json.dump(sorted(seen), open(W + "sft_trained.json", "w"))
cand = json.load(open(W + "candidates.json"))
tj = json.load(open(W + "touched.json"))
fair = [r for r in cand if r["fair"] == "yes"]
for band, f in (("difficulty 1-2", ("1", "2")), ("difficulty 3-5", ("3", "4", "5"))):
    k = C.Counter()
    repos = C.defaultdict(C.Counter)
    for r in fair:
        if r["difficulty"] not in f:
            continue
        runs = set(tj.get(r["id"], [])) | set(tj.get(r["id"] + "_pr", []))
        rl = any(x.startswith("rl/") or x == "opd" for x in runs)
        kind = "never in a run" if not runs else "in an RL or OPD run" if rl else "collection only, has SFT rows" if r["id"] in seen else "collection only, no SFT rows"
        k[kind] += 1
        repos[kind][r["repo"]] += 1
    print(band, dict(k))
    for kind in k:
        print("    %-32s at most 2 a repo: %d" % (kind, sum(min(v, 2) for v in repos[kind].values())))
