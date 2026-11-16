"""Kaggle's 119 sample tasks on the same measures as the train table (pool.py). Counts only, no task text or id.

Labels: runs/judge/triage_v2_cal, the same labeller and prompt that labelled the train tasks (training/judge/
triage_prompt.md). The older labels in results/task_map/labels.jsonl came from another labelling pass that rates the
same tasks about one level harder (it gives 41 tasks difficulty 4-5; this labeller gives 22), so they do not
compare with train labels; their difficulty counts are kept in the output as "older_labels_difficulty".

usage: python3 -I analysis/train_cut/kaggle_target.py <main checkout>
writes <main>/runs/analysis/train_cut/kaggle_target.json and prints it as tables.
"""
import collections as C
import csv
import glob
import json
import statistics as S
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # for python3 -I
from pool import fix_shape

M = sys.argv[1]
SMALL = ("<=50", "51-200")


def bins(vals, edges):
    c = C.Counter()
    for v in vals:
        c[next((("<=%d" % e) for e in edges if v <= e), ">%d" % edges[-1])] += 1
    return dict(c)


def main():
    old = {json.loads(l)["id"]: json.loads(l) for l in open(M + "/results/task_map/labels.jsonl")}
    lab = {}
    for f in glob.glob(M + "/runs/judge/triage_v2_cal/*.json"):
        o = json.load(open(f))
        if o.get("label"):
            lab[o["id"]] = dict(o["label"], difficulty=int(o["label"]["difficulty"]))
    rows = {r["id"]: r for r in csv.DictReader(open(M + "/tasks/test_v4.csv")) if r["block"] in ("T", "A")}
    tasks = [json.loads(l) for l in open(M + "/data/outside/test_v4/test_v4_kaggle.jsonl")]
    tasks = [t for t in tasks if t["instance_id"] in rows]      # the file also holds the 10 tasks that are not scored
    assert len(tasks) == len(rows) == 119
    recs = []
    for t in tasks:
        i = t["instance_id"]
        files, hunks = fix_shape(t["patch"])
        text = t["problem_statement"].split("\nRequirements:")[0]     # Kaggle's own text: 35 of our copies end with a note of ours
        recs.append(dict(lab[i], size_bin=rows[i]["size_bin"], files=files, hunks=hunks, words=len(text.split()), code_block=int("```" in text),
                         vague=int(lab[i]["location_given"] in ("none", "behaviour_only") and lab[i]["fix_spec"] == "vague"),
                         small=int(rows[i]["size_bin"] in SMALL)))
    out = {"tasks": len(recs), "labels": "runs/judge/triage_v2_cal (same labeller as train)",
           "older_labels_difficulty": dict(sorted(C.Counter(str(old[t["instance_id"]]["difficulty"]) for t in tasks).items()))}
    for f in ("difficulty", "size_bin", "category", "location_given", "fix_spec", "names_stated", "needs_new_api", "domain_knowledge", "fix_scope", "issue_kind", "code_block"):
        out[f] = dict(C.Counter(str(r[f]) for r in recs).most_common())
    out["files"] = bins([r["files"] for r in recs], (1, 2, 4))
    out["hunks"] = bins([r["hunks"] for r in recs], (1, 2, 4, 8))
    out["words"] = bins([r["words"] for r in recs], (15, 30, 60, 120, 250))
    out["words_median"] = S.median(r["words"] for r in recs)
    out["by_difficulty"] = {}
    for d in (1, 2, 3, 4, 5):
        g = [r for r in recs if r["difficulty"] == d]
        out["by_difficulty"][str(d)] = dict(
            tasks=len(g), small_fix=sum(r["small"] for r in g), no_place_and_vague=sum(r["vague"] for r in g),
            no_place=sum(r["location_given"] in ("none", "behaviour_only") for r in g), vague_spec=sum(r["fix_spec"] == "vague" for r in g),
            names_stated=sum(r["names_stated"] == "yes" for r in g), needs_new_api=sum(r["needs_new_api"] == "yes" for r in g), multi_hunk=sum(r["hunks"] > 1 for r in g),
            multi_file=sum(r["files"] > 1 for r in g), words_median=S.median(r["words"] for r in g), hunks_median=S.median(r["hunks"] for r in g))
    json.dump(out, open(M + "/runs/analysis/train_cut/kaggle_target.json", "w"), indent=1)
    for k, v in out.items():
        print(k, v if k != "by_difficulty" else "")
    for d, v in out["by_difficulty"].items():
        print("  difficulty", d, v)


if __name__ == "__main__":
    main()
