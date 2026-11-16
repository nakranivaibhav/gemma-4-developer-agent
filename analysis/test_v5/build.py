"""Draft of test_v5: a new outside lane, the Kaggle tasks that stay test, and what is left of train.

Outside lane, hard rules: the task is dated after Gemma 4's training cutoff (January 2025), the judge called it
fair, at most CAP tasks a repo, and the task was not used:
  --used any   in no run ledger at all (both difficulty bands)
  --used rl    difficulty 3-5 may have been tried in data-collection runs, never in an RL or OPD run;
               difficulty 1-2 stays "in no run ledger"
Steering: Kaggle's difficulty mix as far as the supply goes and, inside each difficulty, Kaggle's share of small
fixes and of vague texts that give no place; then PR text before issue text, repos with few train tasks first (the
whole repo leaves train), then less-known repos. Nothing is picked by how any model scored on it.

Kaggle lane: block A (the 42 rich tasks, never shown to the judge that picked train tasks) plus block-T tasks up
to Kaggle's own difficulty mix, fewest "same kind" train tasks first; the other block-T tasks go to train.

Needs runs/analysis/test_v5/{repo_meta.jsonl,touched.json,sft_trained.json} (repo_meta.py, touched.py,
sft_seen.py). Writes the draft lists to runs/analysis/test_v5/draft_<used>/ and prints counts only.
usage: python analysis/test_v5/build.py <main checkout> [--used any|rl] [--outside 130] [--kaggle 70] [--cap 2] [--max-repo N]
"""
import argparse
import collections as C
import csv
import hashlib
import json
import os

CUT = "2025-02"
# Kaggle's 119 sample tasks by difficulty, from the labeller that also labelled the outside tasks
# (runs/judge/triage_v2_cal; analysis/train_cut/kaggle_target.py). Per difficulty: tasks, of them fixes of 200 tokens
# or less, of them texts with no place for the change and a vague spec.
KAGGLE_MIX = {1: 35, 2: 39, 3: 23, 4: 17, 5: 5}
KAGGLE_SMALL = {1: 34, 2: 30, 3: 14, 4: 3, 5: 0}
KAGGLE_VAGUE = {1: 0, 2: 10, 3: 14, 4: 10, 5: 2}
# The same tasks by the older labels (results/task_map/labels.jsonl), which rate them about one level harder. The
# Kaggle lane was split with these, among Kaggle tasks only, and stays as frozen.
KAGGLE_MIX_OLD = {1: 16, 2: 31, 3: 31, 4: 25, 5: 16}
HARD = (3, 4, 5)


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
    ap.add_argument("--used", choices=("any", "rl"), default="any")
    ap.add_argument("--outside", type=int, default=130)
    ap.add_argument("--kaggle", type=int, default=70)
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--max-repo", type=int, default=10 ** 6, help="skip repos with more train tasks than this")
    a = ap.parse_args()
    M = a.main
    W = M + "/runs/analysis/test_v5/"

    tasks = {}
    for l in open(M + "/data/outside/train_v3/train_v3.jsonl"):
        t = json.loads(l)
        d = tasks.setdefault(base(t["instance_id"]), {"repo": t["repo"], "created": (t.get("created_at") or "")[:10], "rows": {}})
        form = t.get("text_form") or ("pr" if t["instance_id"].endswith("_pr") else "issue")   # a V2 task has one row, a PR text
        d["rows"][form] = (t["instance_id"], t.get("note") or "none")
    in_repo = C.Counter(d["repo"] for d in tasks.values())
    judge = C.defaultdict(list)
    for r in csv.DictReader(open(M + "/results/second_block_judge.csv")):
        judge[base(r["id"])].append(r)
    tri = {}
    for f in ("labels.tsv", "v2_labels.tsv"):
        for r in csv.DictReader(open(M + "/results/train_triage/" + f), delimiter="\t"):
            tri[base(r["id"])] = r
    row_label = {r["id"]: r for r in csv.DictReader(open(M + "/tasks/train_v3.csv"))}
    meta = {json.loads(l)["repo"]: json.loads(l) for l in open(W + "repo_meta.jsonl")}
    runs_of = C.defaultdict(set)
    for k, v in json.load(open(W + "touched.json")).items():
        runs_of[base(k)] |= set(v)
    sft = set(json.load(open(W + "sft_trained.json")))

    for b, d in tasks.items():
        j = judge.get(b, [])
        d.update(id=b, fair=bool(j) and all(x["fair"] == "yes" for x in j),
                 difficulty=int(next((x["difficulty"] for x in j if x["difficulty"]), 0) or 0),
                 in_run=bool(runs_of[b]), in_rl=any(x.startswith("rl/") or x == "opd" for x in runs_of[b]), in_sft=b in sft,
                 stars=meta.get(d["repo"], {}).get("stargazers_count", 10 ** 9), repo_created=meta.get(d["repo"], {}).get("created_at", "")[:10],
                 category=tri.get(b, {}).get("category", "?"), tok=int(tri.get(b, {}).get("tok_code") or 0))
        # labels of the text the task is shown with; a written PR text has no labels of its own and takes its issue row's
        shown = row_label.get((d["rows"].get("pr") or d["rows"].get("issue"))[0]) or row_label.get(b, {})
        d.update(small=d["tok"] <= 200, vague=shown.get("location_given") in ("none", "behaviour_only") and shown.get("fix_spec") == "vague")

    def allowed(r):
        if r["created"] < CUT or not r["fair"] or in_repo[r["repo"]] > a.max_repo:
            return False
        return not r["in_rl"] if a.used == "rl" and r["difficulty"] in HARD else not r["in_run"]

    # order: never-used first, PR text first, small repos first, less-known repos, a fixed hash
    pool = sorted((r for r in tasks.values() if allowed(r)), key=lambda r: (r["in_run"], "pr" not in r["rows"], in_repo[r["repo"]], r["stars"], h(r["id"])))
    print("rule for used tasks: %s | pool %d tasks in %d repos, difficulty 3-5: %d" % (
        a.used, len(pool), len({r["repo"] for r in pool}), sum(r["difficulty"] in HARD for r in pool)))
    for d in (1, 2, 3, 4, 5):
        g = [r for r in pool if r["difficulty"] == d]
        print("  pool difficulty %d: %3d tasks in %3d repos | fix of 200 tokens or less %3d | no place + vague spec %3d" % (
            d, len(g), len({r["repo"] for r in g}), sum(r["small"] for r in g), sum(r["vague"] for r in g)))
    per_repo, picked = C.Counter(), []

    def take(band, n, shape=None):
        """Up to n tasks of the band, in pool order. With shape = (small fixes wanted, vague texts wanted), the next
        task is the first one that fills the most of what is still missing on those two counts."""
        got, small, vague = [], 0, 0
        while len(got) < n:
            free = [r for r in pool if r["difficulty"] in band and r not in picked and per_repo[r["repo"]] < a.cap]
            if not free:
                break
            if shape:
                rest = n - len(got)
                need_small, need_vague = shape[0] - small, shape[1] - vague
                # a small fix helps while small fixes are missing; a larger one helps once the rest must all be larger
                fit = lambda r: (r["small"] if need_small > 0 else not r["small"] if rest > need_small else 0) + \
                                (r["vague"] if need_vague > 0 else not r["vague"] if rest > need_vague else 0)
                r = max(free, key=fit)          # max keeps the first of equals, so pool order breaks ties
            else:
                r = free[0]
            picked.append(r)
            got.append(r)
            per_repo[r["repo"]] += 1
            small, vague = small + r["small"], vague + r["vague"]
        return len(got)

    tot = sum(KAGGLE_MIX.values())
    def shape(d, n):
        return round(n * KAGGLE_SMALL[d] / KAGGLE_MIX[d]), round(n * KAGGLE_VAGUE[d] / KAGGLE_MIX[d])

    hard_n = round(a.outside * sum(KAGGLE_MIX[k] for k in HARD) / tot)
    for d in (5, 4):                                      # each very hard level up to Kaggle's share
        n = round(a.outside * KAGGLE_MIX[d] / tot)
        take((d,), n, shape(d, n))
    take((3,), hard_n - len(picked), shape(3, hard_n - len(picked)))      # difficulty 3 fills what 4-5 could not supply
    rest = a.outside - len(picked)
    n1 = round(rest * KAGGLE_MIX[1] / (KAGGLE_MIX[1] + KAGGLE_MIX[2]))
    one = take((1,), n1, shape(1, n1))
    take((2,), rest - one, shape(2, rest - one))
    take((1, 2, 3), a.outside - len(picked))

    print("\noutside lane: %d tasks in %d repos (target %d, at most %d a repo)" % (len(picked), len(per_repo), a.outside, a.cap))
    mix("difficulty", picked, lambda r: r["difficulty"])
    print("  %-22s %s" % ("Kaggle difficulty", "  ".join("%d %d (%.0f%%)" % (k, v, 100 * v / tot) for k, v in KAGGLE_MIX.items())))
    mix("category", picked, lambda r: r["category"])
    mix("fix size, tokens", picked, lambda r: size_bin(r["tok"]))
    for d in (1, 2, 3, 4, 5):
        g = [r for r in picked if r["difficulty"] == d]
        if g:
            print("    difficulty %d: %3d tasks | fix of 200 tokens or less %3.0f%% (Kaggle %3.0f%%) | no place + vague spec %3.0f%% (Kaggle %3.0f%%)" % (
                d, len(g), 100 * sum(r["small"] for r in g) / len(g), 100 * KAGGLE_SMALL[d] / KAGGLE_MIX[d],
                100 * sum(r["vague"] for r in g) / len(g), 100 * KAGGLE_VAGUE[d] / KAGGLE_MIX[d]))
    mix("text shown", picked, lambda r: ("pr" if "pr" in r["rows"] else "issue") + ("" if r["rows"].get("pr", r["rows"].get("issue"))[1] == "none" else "+note"))
    mix("task year", picked, lambda r: r["created"][:4])
    mix("repo stars", picked, lambda r: "a under 500" if r["stars"] < 500 else "b 500-2k" if r["stars"] < 2000 else "c 2k-10k" if r["stars"] < 10000 else "d 10k+")
    mix("train tasks in its repo", picked, lambda r: "a 1-3" if in_repo[r["repo"]] <= 3 else "b 4-10" if in_repo[r["repo"]] <= 10 else "c 11-30" if in_repo[r["repo"]] <= 30 else "d 31+")
    mix("use before", picked, lambda r: "a in no run" if not r["in_run"] else "c collection, has SFT rows" if r["in_sft"] else "b collection, no SFT rows")

    # what is left of train: every task of a picked repo leaves, the sent Kaggle tasks come in
    repos = set(per_repo)
    judged = [json.loads(l) for l in open(M + "/data/outside/relevant_judged/relevant_judged.jsonl")]
    judged_ids = {base(t["instance_id"]) for t in judged}
    left = [d for d in tasks.values() if d["repo"] not in repos]
    left_j = [d for d in left if d["id"] in judged_ids]
    gone_j = [d for d in tasks.values() if d["repo"] in repos and d["id"] in judged_ids]
    print("\ntrain after the new test set (no repo on both sides)")
    print("  train_v3: %d tasks in %d repos -> %d tasks in %d repos (%d tasks leave, %.0f%%)" % (
        len(tasks), len(in_repo), len(left), len({d["repo"] for d in left}), len(tasks) - len(left), 100 * (len(tasks) - len(left)) / len(tasks)))
    print("  the judged set (relevant_judged): %d -> %d tasks (%d leave, %.0f%%)" % (len(judged_ids), len(left_j), len(gone_j), 100 * len(gone_j) / len(judged_ids)))
    mix("  judged, before", [tasks[i] for i in judged_ids if i in tasks], lambda r: r["difficulty"])
    mix("  judged, after", left_j, lambda r: r["difficulty"])
    print("  left in train_v3 and dated after the cutoff: %d of %d | judged fair among all left: %d" % (
        sum(d["created"] >= CUT for d in left), sum(d["created"] >= CUT for d in tasks.values()), sum(d["fair"] for d in left)))
    trained = set()
    for run in ("e4b_pilot_minimax_m3", "e4b_ab2_minimax_m3", "e4b_r1_minimax_m3"):
        for l in open(M + "/runs/sft/%s/whole_in.jsonl" % run):
            trained.add(base(json.loads(l)["task"]))
    gone_t = [i for i in trained if i in tasks and tasks[i]["repo"] in repos]
    print("  E4B SFT tasks with training rows (minimax pools): %d -> %d (%d leave, %d of them picked test tasks)" % (
        len(trained), len(trained) - len(gone_t), len(gone_t), len(set(gone_t) & {r["id"] for r in picked})))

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
    keep_t, have = [], C.Counter(lab[r["id"]]["difficulty"] for r in block_a)
    for d in (5, 4, 3, 2, 1):
        want = max(round(a.kaggle * KAGGLE_MIX_OLD[d] / sum(KAGGLE_MIX_OLD.values())) - have[d], 0)
        keep_t += [r for r in block_t if lab[r["id"]]["difficulty"] == d][:want]
    keep_t = keep_t[:max(a.kaggle - len(block_a), 0)]
    send = [r for r in block_t if r not in keep_t]
    print("\nKaggle lane: keep %d (block A %d + block T %d), send %d to train" % (len(block_a) + len(keep_t), len(block_a), len(keep_t), len(send)))
    mix("kept, difficulty", block_a + keep_t, lambda r: lab[r["id"]]["difficulty"])
    mix("kept, repo", block_a + keep_t, lambda r: r["repo"].split("/")[1])
    mix("sent, difficulty", send, lambda r: lab[r["id"]]["difficulty"])
    print("\ntotals: test %d (outside %d + Kaggle %d) | train pool %d outside tasks + %d Kaggle tasks | judged train set %d + %d Kaggle = %d" % (
        len(picked) + len(block_a) + len(keep_t), len(picked), len(block_a) + len(keep_t), len(left), len(send), len(left_j), len(send), len(left_j) + len(send)))

    out = W + "draft_%s/" % a.used
    os.makedirs(out, exist_ok=True)
    with open(out + "outside.tsv", "w") as f:
        f.write("id\trow_id\trepo\tcreated\tdifficulty\tcategory\ttok_code\tstars\trepo_created\ttext\tin_run\tin_sft\n")
        for r in picked:
            form = "pr" if "pr" in r["rows"] else "issue"
            f.write("\t".join(map(str, (r["id"], r["rows"][form][0], r["repo"], r["created"], r["difficulty"], r["category"], r["tok"], r["stars"],
                                        r["repo_created"], form + ("" if r["rows"][form][1] == "none" else "+note"), int(r["in_run"]), int(r["in_sft"])))) + "\n")
    open(out + "kaggle_keep.ids", "w").write("\n".join(r["id"] for r in block_a + keep_t) + "\n")
    open(out + "kaggle_to_train.ids", "w").write("\n".join(r["id"] for r in send) + "\n")
    open(out + "train_drop_repos.txt", "w").write("\n".join(sorted(repos)) + "\n")
    open(out + "train_drop.ids", "w").write("\n".join(sorted(x[0] for d in tasks.values() if d["repo"] in repos for x in d["rows"].values())) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
