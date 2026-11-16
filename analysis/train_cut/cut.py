"""A train set of about 1,100 tasks, cut from the judged train set (relevant_judged_v3), whose mix is as close as
that set allows to Kaggle's 119 sample tasks. It is a subset of the judged set, so a run on the cut against a run on
the whole set compares the selection and nothing else.

Reads the two tables of this folder: pool.csv (pool.py, every ready train task) and kaggle_target.json
(kaggle_target.py, the sample tasks on the same measures and the same labeller, counts only).

How a task is picked. One task at a time: the pick is the task that brings the cut's counts closest to Kaggle's
counts over all matched measures at once (sum of weight x |cut count - Kaggle share x N|). No quota is set by
hand, so where the pool has too few tasks of a kind (difficulty 5; difficulty 4 with a vague text) the next pick
is the task that is closest on the other measures.
  weight 3: difficulty
  weight 2, joint with difficulty: fix of 200 tokens or less; no place for the change + vague spec
  weight 1, each on its own: size bin, location given, fix spec, category, needs a new API, domain knowledge,
      source files and hunks of the fix, words of the text (Kaggle's own text, without the note 35 of our copies carry)
  not matched, only shown: names stated (15 Kaggle tasks do not state a name their tests need; every train task
      was judged fair, so matching it would mean picking the tasks the labeller doubts), code block
Ties go to: a task made after Gemma 4's training data ends, the repo with the fewest picks so far, the author's
own text before a folded or written one, then the id. A repo gives at most --cap tasks of difficulty 1-3; its
difficulty 4-5 tasks are not limited, because the judged set has only about 200 of them.
Left out before picking: tasks outside relevant_judged_v3, tasks of the same kind as a Kaggle task kept as test,
and fixes with no source file.
teacher_solved, same_kind and what earlier runs used play no part in the pick.

usage: python3 -I analysis/train_cut/cut.py <main checkout> [--n 1100] [--cap 4] [--name cut_v1]
writes <main>/data/outside/<name>/<name>.ids and <name>.jsonl (the task rows, from pool.jsonl),
<main>/runs/analysis/train_cut/<name>.csv (the table's rows + pick + why) and prints the match.
"""
import argparse
import collections as C
import csv
import json
import os

SMALL = ("<=50", "51-200")
CUTOFF = "2025-02"          # Gemma 4's training data ends January 2025


def bin_of(v, edges):
    return next(("<=%d" % e for e in edges if int(v) <= e), ">%d" % edges[-1])


def vague(p):
    return p["location_given"] in ("none", "behaviour_only") and p["fix_spec"] == "vague"


# measure -> (weight in the pick, key of a pool row). Weight 0: shown in the table only.
MEASURES = {
    "difficulty": (3, lambda p: p["difficulty"]),
    "difficulty x small fix": (2, lambda p: "%s %s" % (p["difficulty"], "small" if p["size_bin"] in SMALL else "larger")),
    "difficulty x no place + vague": (2, lambda p: "%s %s" % (p["difficulty"], "vague" if vague(p) else "other")),
    "size_bin": (1, lambda p: p["size_bin"]),
    "location_given": (1, lambda p: p["location_given"]),
    "fix_spec": (1, lambda p: p["fix_spec"]),
    "category": (1, lambda p: p["category"]),
    "needs_new_api": (1, lambda p: p["needs_new_api"]),
    "domain_knowledge": (1, lambda p: p["domain_knowledge"]),
    "files": (1, lambda p: bin_of(p["files"], (1, 2, 4))),
    "hunks": (1, lambda p: bin_of(p["hunks"], (1, 2, 4, 8))),
    "words": (1, lambda p: bin_of(p["words"], (15, 30, 60, 120, 250))),
    "names_stated": (0, lambda p: p["names_stated"]),
    "code_block": (0, lambda p: p["code_block"]),
}


def kaggle_counts(K):
    """Kaggle's counts per measure, from kaggle_target.json. The two joint measures come from its by_difficulty block."""
    out = {m: dict(K[m]) for m in MEASURES if m in K}
    for m, field, yes, no in (("difficulty x small fix", "small_fix", "small", "larger"), ("difficulty x no place + vague", "no_place_and_vague", "vague", "other")):
        out[m] = {}
        for d, b in K["by_difficulty"].items():
            out[m]["%s %s" % (d, yes)], out[m]["%s %s" % (d, no)] = b[field], b["tasks"] - b[field]
    return out


def distance(rows, kag, m):
    """Total variation between the rows' shares and Kaggle's shares on one measure (0 = same mix, 1 = no overlap)."""
    c = C.Counter(MEASURES[m][1](p) for p in rows)
    return sum(abs(c[k] / len(rows) - kag[m].get(k, 0) / 119) for k in set(c) | set(kag[m])) / 2


def pick(pool, kag, n, cap):
    hard = lambda p: p["difficulty"] in "45"            # not held back by the repo limit
    keys = {p["id"]: [(m, f(p), w) for m, (w, f) in MEASURES.items() if w] for p in pool}
    want = {(m, k): v / 119 * n for m in kag for k, v in kag[m].items()}
    have, per_repo, left, cut = C.Counter(), C.Counter(), list(pool), []
    while len(cut) < n and left:
        gain = {}                       # how much one more task with this key lowers the distance

        def g(m, k):
            if (m, k) not in gain:
                t, c = want.get((m, k), 0), have[(m, k)]
                gain[(m, k)] = abs(c - t) - abs(c + 1 - t)
            return gain[(m, k)]

        best = max(left, key=lambda p: (round(sum(w * g(m, k) for m, k, w in keys[p["id"]]), 6), p["created"] >= CUTOFF,
                                        -per_repo[p["repo"]], p["text"] == "pr", p["id"]))
        fills = ["%s=%s" % (m, k) for m, k, w in keys[best["id"]] if g(m, k) > 0]
        cut.append(dict(best, pick=len(cut) + 1, why="below Kaggle's share when picked: " + ("; ".join(fills) or "nothing (fill)")))
        for m, k, w in keys[best["id"]]:
            have[(m, k)] += 1
        per_repo[best["repo"]] += not hard(best)
        left = [p for p in left if p is not best and (hard(p) or per_repo[p["repo"]] < cap)]
    return cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("--n", type=int, default=1100)
    ap.add_argument("--cap", type=int, default=4)
    ap.add_argument("--name", default="cut_v1")
    a = ap.parse_args()
    if os.path.exists("%s/data/outside/%s/FROZEN.json" % (a.main, a.name)):
        raise SystemExit("%s is frozen (freeze.py); pick another --name for a new cut" % a.name)
    out = a.main + "/runs/analysis/train_cut/"
    pool = list(csv.DictReader(open(out + "pool.csv")))
    kag = kaggle_counts(json.load(open(out + "kaggle_target.json")))
    ready = [p for p in pool if p["same_kind_test"] == "0" and int(p["files"]) > 0 and p["in_v3"] == "1"]
    cut = pick(ready, kag, a.n, a.cap)

    with open(out + a.name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(pool[0]) + ["pick", "why"])
        w.writeheader()
        w.writerows(sorted(cut, key=lambda p: p["id"]))
    data = "%s/data/outside/%s/" % (a.main, a.name)
    os.makedirs(data, exist_ok=True)
    open(data + a.name + ".ids", "w").write("".join(sorted(p["id"] + "\n" for p in cut)))
    ids = {p["id"] for p in cut}
    with open(data + a.name + ".jsonl", "w") as f:
        f.writelines(l for l in open(out + "pool.jsonl") if json.loads(l)["instance_id"] in ids)

    v3 = [p for p in pool if p["in_v3"] == "1"]
    print("%s: %d tasks of %d ready (%d in the pool) | at most %d a repo at difficulty 1-3" % (a.name, len(cut), len(ready), len(pool), a.cap))
    for name, rows in (("cut", cut), ("v3", v3), ("pool", pool)):
        repos = C.Counter(p["repo"] for p in rows)
        print("  %-4s %5d tasks | %4d repos, biggest %3d | after Jan 2025 %4.1f%% | teacher solve on this text %4.1f%%, rows in an SFT file %4.1f%% | text %s" % (
            name, len(rows), len(repos), max(repos.values()), 100 * sum(p["created"] >= CUTOFF for p in rows) / len(rows),
            100 * sum(p["teacher_solved"] == "1" for p in rows) / len(rows), 100 * sum(p["in_sft_file"] == "1" for p in rows) / len(rows), dict(C.Counter(p["text"] for p in rows).most_common())))
    print("\ndistance to Kaggle per measure (total variation, 0 = same mix)\n%-32s %6s %6s %6s  %s" % ("measure", "cut", "v3", "pool", "in the pick"))
    for m, (w, f) in MEASURES.items():
        print("%-32s %6.3f %6.3f %6.3f  %s" % (m, distance(cut, kag, m), distance(v3, kag, m), distance(pool, kag, m), "weight %d" % w if w else "shown only"))
    print("\nshares, %: Kaggle / cut / v3")
    for m in ("difficulty", "size_bin", "location_given", "fix_spec", "category", "needs_new_api", "domain_knowledge", "names_stated", "files", "hunks", "words"):
        f = MEASURES[m][1]
        cc, cv = C.Counter(f(p) for p in cut), C.Counter(f(p) for p in v3)
        ks = sorted(set(kag[m]) | set(cc) | set(cv), key=lambda k: -kag[m].get(k, 0))
        print("  %-17s" % m + " | ".join("%s %.0f/%.0f/%.0f" % (k, 100 * kag[m].get(k, 0) / 119, 100 * cc[k] / len(cut), 100 * cv[k] / len(v3)) for k in ks))
    print("\nby difficulty: tasks, then share with a small fix and with no place + vague spec, %: Kaggle / cut / v3 (teacher solves in the cut)")
    for d in "12345":
        def share(rows, kind):
            g = [p for p in rows if p["difficulty"] == d]
            return 100 * sum((p["size_bin"] in SMALL) if kind == "small" else vague(p) for p in g) / max(len(g), 1)
        n_k, g = kag["difficulty"][d], [p for p in cut if p["difficulty"] == d]
        print("  %s: tasks %3.0f%% / %3d (%2.0f%%) / %4d | small %3.0f / %3.0f / %3.0f | no place + vague %3.0f / %3.0f / %3.0f | teacher solves %d" % (
            d, 100 * n_k / 119, len(g), 100 * len(g) / len(cut), sum(p["difficulty"] == d for p in v3),
            100 * kag["difficulty x small fix"][d + " small"] / n_k, share(cut, "small"), share(v3, "small"),
            100 * kag["difficulty x no place + vague"][d + " vague"] / n_k, share(cut, "vague"), share(v3, "vague"), sum(p["teacher_solved"] == "1" for p in g)))


if __name__ == "__main__":
    main()
