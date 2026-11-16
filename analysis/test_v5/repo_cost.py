"""What the repo-disjoint rule costs train, by the largest repo allowed into the test set. Two pools: tasks in no
run at all, and tasks in no RL or OPD run. Counts only. usage: python repo_cost.py <main checkout>"""
import collections as C
import json
import sys

M = sys.argv[1]
W = M + "/runs/analysis/test_v5/"


def base(i):
    return i[:-3] if i.endswith("_pr") else i


in_repo = C.Counter()
seen = set()
for l in open(M + "/data/outside/train_v3/train_v3.jsonl"):
    t = json.loads(l)
    b = base(t["instance_id"])
    if b not in seen:
        seen.add(b)
        in_repo[t["repo"]] += 1
judged = C.Counter(json.loads(l)["repo"] for l in open(M + "/data/outside/relevant_judged/relevant_judged.jsonl"))
cand = [r for r in json.load(open(W + "candidates.json")) if r["fair"] == "yes"]
tj = json.load(open(W + "touched.json"))


def rl(r):
    runs = set(tj.get(r["id"], [])) | set(tj.get(r["id"] + "_pr", []))
    return any(x.startswith("rl/") or x == "opd" for x in runs)


for label, pool in (("in no run at all", [r for r in cand if not r["touched"]]), ("in no RL or OPD run", [r for r in cand if not rl(r)])):
    print(label, "| tasks", len(pool))
    for k in (3, 5, 10, 20, 10 ** 6):
        p = [r for r in pool if in_repo[r["repo"]] <= k]
        repos = C.Counter(r["repo"] for r in p)
        hard = C.Counter(r["repo"] for r in p if r["difficulty"] in ("3", "4", "5"))
        print("  repos with at most %-7s train tasks: %3d tasks, %3d repos | at most 2 a repo: %3d, of them hard %3d | if every such repo left train: %4d tasks, %3d of the judged set" % (
            k if k < 10 ** 6 else "any", len(p), len(repos), sum(min(v, 2) for v in repos.values()), sum(min(v, 2) for v in hard.values()),
            sum(in_repo[x] for x in repos), sum(judged[x] for x in repos)))
