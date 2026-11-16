"""Freeze the two train sets as they are on disk: relevant_judged_v3 (the big set) and cut_v1 (the small set).

Checks first, and stops on any failure:
  - ids and rows agree, no id twice;
  - no row is a test_v5 task or comes from a repo of test_v5's outside lane;
  - the cut is a subset of the big set;
  - test_v5's own freeze file still matches its files (the train sets were built against that test set).
Then writes FROZEN.json with a sha256 per file into each set's folder, and a tracked copy of both id lists into
tasks/test_v5_lists/. pool.py and cut.py do not run once the freeze file is there.

usage: python3 -I analysis/train_cut/freeze.py <main checkout> <UTC time from the shell>
"""
import collections as C
import csv
import hashlib
import json
import shutil
import sys

SETS = {"relevant_judged_v3": ("relevant_judged_v3.jsonl", "relevant_judged_v3.ids", "added.tsv"),
        "cut_v1": ("cut_v1.jsonl", "cut_v1.ids")}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def base(i):
    return i.removesuffix("_pr")


def main():
    M, when = sys.argv[1], sys.argv[2]
    D = M + "/data/outside/"
    test = json.load(open(D + "test_v5/FROZEN.json"))
    moved = [k for k, v in test["files"].items() if sha(D + k) != v]
    assert not moved, "test_v5 files differ from its freeze file: %s" % moved
    test_repos = {l.strip() for l in open(D + "test_v5/train_drop_repos.txt") if l.strip()}
    test_ids = {base(json.loads(l)["instance_id"]) for l in open(D + "test_v5/test_v5_outside.jsonl")}
    test_ids |= {l.strip() for l in open(D + "test_v5/test_v5_kaggle.ids")}
    table = {r["id"]: r for r in csv.DictReader(open(M + "/runs/analysis/train_cut/pool.csv"))}     # for the difficulty counts

    ids_of = {}
    for name, files in SETS.items():
        rows = [json.loads(l) for l in open(D + name + "/" + name + ".jsonl")]
        ids = [l.strip() for l in open(D + name + "/" + name + ".ids")]
        assert len(ids) == len(set(ids)), "%s: an id is listed twice" % name
        assert sorted(ids) == sorted(r["instance_id"] for r in rows), "%s: ids and rows differ" % name
        assert not [r for r in rows if r["repo"] in test_repos], "%s: a row comes from a test repo" % name
        assert not [r for r in rows if base(r["instance_id"]) in test_ids], "%s: a row is a test task" % name
        ids_of[name] = set(ids)
    assert ids_of["cut_v1"] <= ids_of["relevant_judged_v3"], "the cut is not inside the big set"

    for name, files in SETS.items():
        rows = [json.loads(l) for l in open(D + name + "/" + name + ".jsonl")]
        diff = C.Counter(table[r["instance_id"]]["difficulty"] if r["instance_id"] in table else "not in the table" for r in rows)
        info = {"name": name, "frozen": when, "tasks": len(rows), "repos": len({r["repo"] for r in rows}),
                "difficulty": dict(sorted(diff.items())),
                "built_by": "analysis/train_cut/pool.py --cap 30" if name == "relevant_judged_v3" else "analysis/train_cut/cut.py --n 1100 --cap 4",
                "test_set": {"name": "test_v5", "frozen": test["frozen"]},
                "rules": "every task judged fair; no test_v5 task and no task of a repo of its outside lane; the 50 Kaggle sample tasks "
                         "listed for train are not in (kept as a reserve); every text is the fair text (author's, note folded in, or written)",
                "files": {f: sha(D + name + "/" + f) for f in files}}
        json.dump(info, open(D + name + "/FROZEN.json", "w"), indent=1)
        print("%s frozen %s: %d tasks, %d repos, difficulty %s, ids sha256 %s" % (
            name, when, info["tasks"], info["repos"], info["difficulty"], info["files"][name + ".ids"][:16]))
    shutil.copy(D + "relevant_judged_v3/relevant_judged_v3.ids", "tasks/test_v5_lists/train_relevant_judged_v3.ids")
    shutil.copy(D + "cut_v1/cut_v1.ids", "tasks/test_v5_lists/train_cut_v1.ids")
    shutil.copy(D + "relevant_judged_v3/added.tsv", "tasks/test_v5_lists/train_added_v3.tsv")


if __name__ == "__main__":
    main()
