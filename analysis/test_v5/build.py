"""Draft of test_v5: a new outside lane picked from tasks no run has used, plus the Kaggle tasks that stay test.

Outside lane, hard rules: the task is dated after Gemma 4's training cutoff (January 2025), the judge called it
fair, no run ledger on disk holds it, at most CAP tasks a repo. Steering: Kaggle's difficulty mix as far as the
supply goes, PR text before issue text, less-known repos first. Nothing is picked by how any model scored on it.

Kaggle lane: block A (the 42 rich tasks, never shown to the judge that picked train tasks) plus the block-T tasks
with the fewest train tasks marked "same kind"; the other block-T tasks go to train.

Needs runs/analysis/test_v5/{repo_meta.jsonl,touched.json} (repo_meta.py, touched.py). Writes the draft id lists
to runs/analysis/test_v5/draft/ and prints counts only.
usage: python analysis/test_v5/build.py <main checkout> [--outside 130] [--kaggle 70] [--cap 2]
"""
import argparse
import collections as C
import csv
import hashlib
import json
import os

CUT = "2025-02"
KAGGLE_MIX = {1: 16, 2: 31, 3: 31, 4: 25, 5: 16}        # difficulty labels of the 119 Kaggle tasks


def base(i):
    return i[:-3] if i.endswith("_pr") else i


def h(i):
    return hashlib.sha1(i.encode()).hexdigest()


def size_bin(t):
    return "<=50" if t <= 50 else "51-200" if t <= 200 else "201-1k" if t <= 1000 else ">1k"


def mix(label, rs, key):
    c = C.Counter(str(key(r)) for r in rs)
    print("  %-22s %s" % (label, "  ".join("%s %d (%.0f%%)" % (k, v, 100 * v / len(rs)) for k, v in sorted(c.items()))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("--outside", type=int, default=130)
    ap.add_argument("--kaggle", type=int, default=70)
    ap.add_argument("--cap", type=int, default=2)
    a = ap.parse_args()
    M = a.main
    W = M + "/runs/analysis/test_v5/"

    tasks = {}
    for l in open(M + "/data/outside/train_v3/train_v3.jsonl"):
        t = json.loads(l)
        d = tasks.setdefault(base(t["instance_id"]), {"repo": t["repo"], "created": (t.get("created_at") or "")[:10], "rows": {}})
        d["rows"]["pr" if t["instance_id"].endswith("_pr") else "issue"] = (t["instance_id"], t.get("note") or "none")
    judge = C.defaultdict(list)
    for r in csv.DictReader(open(M + "/results/second_block_judge.csv")):
        judge[base(r["id"])].append(r)
    tri = {}
    for f in ("labels.tsv", "v2_labels.tsv"):
        for r in csv.DictReader(open(M + "/results/train_triage/" + f), delimiter="\t"):
            tri[base(r["id"])] = r
    meta = {json.loads(l)["repo"]: json.loads(l) for l in open(W + "repo_meta.jsonl")}
    touched = {base(k) for k in json.load(open(W + "touched.json"))}

    pool = []
    for b, d in tasks.items():
        j = judge.get(b, [])
        if d["created"] < CUT or b in touched or not j or any(x["fair"] != "yes" for x in j):
            continue
        d.update(id=b, difficulty=int(next((x["difficulty"] for x in j if x["difficulty"]), 0) or 0),
                 stars=meta.get(d["repo"], {}).get("stargazers_count", 10 ** 9), repo_created=meta.get(d["repo"], {}).get("created_at", "")[:10],
                 category=tri.get(b, {}).get("category", "?"), tok=int(tri.get(b, {}).get("tok_code") or 0))
        pool.append(d)
    print("clean pool: %d tasks in %d repos (dated %s or later, fair, in no run ledger)" % (len(pool), len({r["repo"] for r in pool}), CUT))

    # order inside a difficulty band: PR text first, then repos with few train tasks (the test set takes the whole
    # repo out of train), then less-known repos, then a fixed hash
    in_repo = C.Counter(d["repo"] for d in tasks.values())
    pool.sort(key=lambda r: ("pr" not in r["rows"], in_repo[r["repo"]] > 10, r["stars"], h(r["id"])))
    per_repo, picked = C.Counter(), []

    def take(band, n):
        got = 0
        for r in pool:
            if got >= n:
                break
            if r["difficulty"] in band and r not in picked and per_repo[r["repo"]] < a.cap:
                picked.append(r)
                per_repo[r["repo"]] += 1
                got += 1
        return got

    tot = sum(KAGGLE_MIX.values())
    hard = take((3, 4, 5), round(a.outside * sum(KAGGLE_MIX[k] for k in (3, 4, 5)) / tot))
    rest = a.outside - hard
    one = take((1,), round(rest * KAGGLE_MIX[1] / (KAGGLE_MIX[1] + KAGGLE_MIX[2])))
    take((2,), rest - one)
    take((1, 2), a.outside - len(picked))

    print("\noutside lane draft: %d tasks in %d repos (target %d, at most %d a repo)" % (len(picked), len(per_repo), a.outside, a.cap))
    mix("difficulty", picked, lambda r: r["difficulty"])
    print("  %-22s %s" % ("Kaggle difficulty", "  ".join("%d %d (%.0f%%)" % (k, v, 100 * v / tot) for k, v in KAGGLE_MIX.items())))
    mix("category", picked, lambda r: r["category"])
    mix("fix size, tokens", picked, lambda r: size_bin(r["tok"]))
    mix("text shown", picked, lambda r: ("pr" if "pr" in r["rows"] else "issue") + ("" if r["rows"].get("pr", r["rows"].get("issue"))[1] == "none" else "+note"))
    mix("task year", picked, lambda r: r["created"][:4])
    mix("repo stars", picked, lambda r: "a under 500" if r["stars"] < 500 else "b 500-2k" if r["stars"] < 2000 else "c 2k-10k" if r["stars"] < 10000 else "d 10k+")
    mix("repo created", picked, lambda r: "a before 2019" if r["repo_created"] < "2019" else "b 2019-2022" if r["repo_created"] < "2023" else "c 2023-2025-01" if r["repo_created"] < CUT else "d after the cutoff")

    # train rows that must leave train so that no repo sits on both sides
    repos = set(per_repo)
    ids = {r["id"] for r in picked}
    drop_rows = drop_tasks = drop_judged = 0
    for b, d in tasks.items():
        if d["repo"] in repos:
            drop_tasks += 1
            drop_rows += len(d["rows"])
    for l in open(M + "/data/outside/relevant_judged/relevant_judged.jsonl"):
        drop_judged += json.loads(l)["repo"] in repos
    print("\ntrain_v3 loses %d tasks (%d rows) of those %d repos, %d of them the picked ones; relevant_judged loses %d of 2,557" % (
        drop_tasks, drop_rows, len(repos), len(ids), drop_judged))

    # Kaggle lane
    lab = {json.loads(l)["id"]: json.loads(l) for l in open(M + "/results/task_map/labels.jsonl")}
    rows = [r for r in csv.DictReader(open(M + "/tasks/test_v4.csv")) if r["block"] in ("T", "A")]
    same = C.Counter()
    for js in judge.values():
        for x in js:
            if x["kept"]:
                same.update(k for k in x["same_kind_as"].replace(";", " ").replace(",", " ").split() if k)
    block_a = [r for r in rows if r["block"] == "A"]
    block_t = sorted((r for r in rows if r["block"] == "T"), key=lambda r: (same[r["id"]], h(r["id"])))
    # block T fills the kept lane up to Kaggle's own difficulty mix; inside a difficulty, fewest similar train tasks first
    keep_t = []
    have = C.Counter(lab[r["id"]]["difficulty"] for r in block_a)
    for d in (5, 4, 3, 2, 1):
        want = max(round(a.kaggle * KAGGLE_MIX[d] / tot) - have[d], 0)
        keep_t += [r for r in block_t if lab[r["id"]]["difficulty"] == d][:want]
    keep_t = keep_t[:max(a.kaggle - len(block_a), 0)]
    send = [r for r in block_t if r not in keep_t]
    print("\nKaggle lane: keep %d (block A %d + block T %d), send %d to train" % (len(block_a) + len(keep_t), len(block_a), len(keep_t), len(send)))
    for label, rs in (("kept", block_a + keep_t), ("sent to train", send), ("all 119", rows)):
        print(" ", label)
        mix("  difficulty", rs, lambda r: lab[r["id"]]["difficulty"])
        mix("  repo", rs, lambda r: r["repo"].split("/")[1])
    print("  train tasks marked same kind as a kept block-T task: max %d, total %d | as a sent one: total %d" % (
        max([same[r["id"]] for r in keep_t] or [0]), sum(same[r["id"]] for r in keep_t), sum(same[r["id"]] for r in send)))

    os.makedirs(W + "draft", exist_ok=True)
    with open(W + "draft/outside.tsv", "w") as f:
        f.write("id\trow_id\trepo\tcreated\tdifficulty\tcategory\ttok_code\tstars\trepo_created\ttext\n")
        for r in picked:
            form = "pr" if "pr" in r["rows"] else "issue"
            f.write("\t".join(map(str, (r["id"], r["rows"][form][0], r["repo"], r["created"], r["difficulty"], r["category"], r["tok"], r["stars"],
                                        r["repo_created"], form + ("" if r["rows"][form][1] == "none" else "+note")))) + "\n")
    open(W + "draft/kaggle_keep.ids", "w").write("\n".join(r["id"] for r in block_a + keep_t) + "\n")
    open(W + "draft/kaggle_to_train.ids", "w").write("\n".join(r["id"] for r in send) + "\n")
    open(W + "draft/train_drop_repos.txt", "w").write("\n".join(sorted(repos)) + "\n")
    print("\nwrote", W + "draft/")


if __name__ == "__main__":
    main()
