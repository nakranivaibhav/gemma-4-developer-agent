"""How many more vague texts the cut and the test lane need to look like Kaggle, and where they can come from.

A text counts as vague here when the labeller says it gives no place for the change (location_given none or
behaviour_only) and the spec is vague (fix_spec vague). Kaggle's share per difficulty is in kaggle_target.json.

Three sources, cheapest first:
  swap     a ready task that is already vague and is not in the cut (no model call)
  rewrite  a cut task whose text names a place or spells the fix out: the text is rewritten to say less
  new      a fair task that has no PR text yet: one is written, vague from the start

Counts only. Writes the rewrite candidates to <main>/runs/analysis/train_cut/vague_candidates.csv.
usage: python3 -I analysis/train_cut/vague_scan.py <main checkout> [--name train_small_v4] [--cap 4]
"""
import argparse
import collections as C
import csv
import json


def vague(r):
    return r["location_given"] in ("none", "behaviour_only") and r["fix_spec"] == "vague"


def why_not_vague(r):
    place = r["location_given"] in ("symbol", "file")
    spec = r["fix_spec"] != "vague"
    return "names a place + spells the fix out" if place and spec else "names a place only" if place else "spells the fix out only"


def need(rows, target):
    """Per difficulty: tasks, vague now, vague wanted at Kaggle's share, the gap."""
    out = {}
    for d in "12345":
        g = [r for r in rows if r["difficulty"] == d]
        k = target[d]
        want = round(len(g) * k["no_place_and_vague"] / k["tasks"])
        have = sum(vague(r) for r in g)
        out[d] = (len(g), have, want, max(want - have, 0))
    return out


def show_need(name, n, target):
    print("\n%s: vague texts per difficulty, now against Kaggle's share" % name)
    for d in "12345":
        tasks, have, want, gap = n[d]
        k = target[d]
        print("  difficulty %s: %4d tasks | vague now %3d (%2.0f%%) | Kaggle %2.0f%% -> %3d wanted | short by %3d" % (
            d, tasks, have, 100 * have / max(tasks, 1), 100 * k["no_place_and_vague"] / k["tasks"], want, gap))
    print("  short by %d in all" % sum(v[3] for v in n.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("--name", default="train_small_v4")
    ap.add_argument("--cap", type=int, default=4)
    a = ap.parse_args()
    W = a.main + "/runs/analysis/train_cut/"
    target = json.load(open(W + "kaggle_target.json"))["by_difficulty"]
    pool = list(csv.DictReader(open(W + "pool.csv")))
    cut = [r for r in csv.DictReader(open(W + a.name + ".csv")) if r["pick"]]
    ids = {r["id"] for r in cut}
    per_repo = C.Counter(r["repo"] for r in cut)

    n_cut = need(cut, target)
    show_need("%s (%d tasks)" % (a.name, len(cut)), n_cut, target)

    # --- swap: ready tasks that are already vague and are not in the cut, and what kept each one out
    print("\nswap: ready tasks that are already vague and not in the cut, by what kept them out")
    out = [r for r in pool if r["id"] not in ids and vague(r)]

    def reason(r):
        if r["same_kind_test"] == "1":
            return "same kind as a kept Kaggle test task"
        if int(r["files"]) == 0:
            return "fix touches no source file"
        if r["in_v3"] != "1":
            return "not in train_v4"
        if per_repo[r["repo"]] >= a.cap:
            return "its repo has %d tasks in the cut" % a.cap
        return "free to take (the pick chose another task)"
    for d in "2345":
        c = C.Counter(reason(r) for r in out if r["difficulty"] == d)
        print("  difficulty %s: %3d | %s" % (d, sum(c.values()), " | ".join("%s %d" % kv for kv in c.most_common())))

    # --- rewrite: cut tasks at difficulty 3-5 that are not vague
    cand = [r for r in cut if r["difficulty"] in "345" and not vague(r)]
    print("\nrewrite: %d cut tasks at difficulty 3-5 are not vague" % len(cand))
    for d in "345":
        g = [r for r in cand if r["difficulty"] == d]
        print("  difficulty %s: %3d | %s | text %s" % (d, len(g), " | ".join("%s %d" % kv for kv in C.Counter(why_not_vague(r) for r in g).most_common()),
                                                    dict(C.Counter(r["text"] for r in g))))
    with open(W + "vague_candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "repo", "difficulty", "text", "location_given", "fix_spec", "names_stated", "words", "tok_code", "why"])
        for r in sorted(cand, key=lambda r: (-int(r["difficulty"]), r["id"])):
            w.writerow([r[k] for k in ("id", "repo", "difficulty", "text", "location_given", "fix_spec", "names_stated", "words", "tok_code")] + [why_not_vague(r)])

    # --- the test lane, same count
    lane = [r for r in csv.DictReader(open("tasks/test_v5.csv")) if r["block"] == "O"]
    label = {r["id"]: r for r in csv.DictReader(open(a.main + "/tasks/train_v3.csv"))}
    rows = {}
    for l in open(a.main + "/data/outside/test_v5/test_v5_outside.jsonl"):
        t = json.loads(l)
        rows[t["instance_id"].removesuffix("_pr")] = t["instance_id"]
    lane_rows = []
    for r in lane:                                       # a written PR text takes its issue row's labels, as in pool.py
        b = r["id"].removesuffix("_pr")
        lane_rows.append(dict(label.get(rows[b]) or label[b], difficulty=r["difficulty"], text=r["text"]))
    n_lane = need(lane_rows, target)
    show_need("test_v5 outside lane (%d tasks)" % len(lane_rows), n_lane, target)
    g = [r for r in lane_rows if r["difficulty"] in "2345" and not vague(r)]
    print("  not vague at difficulty 2-5: %d | %s | text %s" % (len(g), " | ".join("%s %d" % kv for kv in C.Counter(why_not_vague(r) for r in g).most_common()),
                                                              dict(C.Counter(r["text"] for r in g))))


if __name__ == "__main__":
    main()
