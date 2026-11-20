"""Compare a judge's answers with a reference judge's answers on the same scoring requests.

usage: python3 training/rl/rubric/compare_scores.py <requests.jsonl> <reference_scored.jsonl> <judge_scored.jsonl>
  requests.jsonl = score_requests.py output; the scored files are check_score.py --out files.

Printed:
  answers   share of the place and to-do line answers that match, per kind of line, with the two kinds of mismatch
  score     mean absolute difference of the rubric score on failed tries
  order     inside each group of tries with no passing try: of the pairs the reference ranks apart, the share the
            judge ranks the same way, ties, and the other way. This is what the training signal depends on.
"""
import collections
import itertools
import json
import re
import sys


def main() -> None:
    reqs = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
    ref = {r["id"]: r for r in map(json.loads, open(sys.argv[2]))}
    jud = {r["id"]: r for r in map(json.loads, open(sys.argv[3]))}
    both = [i for i in reqs if i in ref and i in jud]
    print(f"requests {len(reqs)}, answered by both {len(both)}")
    cells = collections.defaultdict(collections.Counter)        # kind of line -> (reference, judge) -> count
    for i in both:
        cells["place"][ref[i]["place"], jud[i]["place"]] += 1
        kinds = dict(reqs[i]["lines"])
        for lid, yes in ref[i]["lines"].items():
            if lid in jud[i]["lines"]:
                cells["add" if kinds[lid] == "add" else "keep"][yes, jud[i]["lines"][lid]] += 1
    print("answers      n     same    reference yes / judge no    reference no / judge yes")
    for k in ("place", "add", "keep"):
        c = cells[k]
        n = sum(c.values()) or 1
        print(f"  {k:<8} {n:>5}   {(c[True, True] + c[False, False]) / n:.3f}   {c[True, False]:>10}   {c[False, True]:>24}")
    failed = [i for i in both if "score" in ref[i] and "score" in jud[i] and not reqs[i]["solved"]]
    if failed:
        gap = sum(abs(ref[i]["score"] - jud[i]["score"]) for i in failed) / len(failed)
        print(f"score: mean absolute difference {gap:.3f} over {len(failed)} failed tries")
    groups, has_pass = collections.defaultdict(list), set()
    for i in both:
        for t in reqs[i].get("tries") or []:
            g = re.sub(r"_p\d+$", "", t)
            if reqs[i]["solved"]:
                has_pass.add(g)
            elif "score" in ref[i] and "score" in jud[i]:
                groups[g].append((ref[i]["score"], jud[i]["score"]))
    same = tie = flip = n_groups = ref_flat = jud_flat = 0
    for g, v in groups.items():
        if g in has_pass or len(v) < 2:
            continue
        n_groups += 1
        ref_flat += len({a for a, _ in v}) == 1
        jud_flat += len({b for _, b in v}) == 1
        for (a1, b1), (a2, b2) in itertools.combinations(v, 2):
            if a1 == a2:
                continue
            d = (a1 - a2) * (b1 - b2)
            same, tie, flip = same + (d > 0), tie + (d == 0), flip + (d < 0)
    n = (same + tie + flip) or 1
    print(f"order: {n_groups} groups with no passing try; all tries scored the same in {ref_flat} (reference) and "
          f"{jud_flat} (judge); pairs the reference ranks apart {n}: same way {same / n:.3f}, tied {tie / n:.3f}, "
          f"other way {flip / n:.3f}")


if __name__ == "__main__":
    main()
