"""Paired score of two test_v5 evals from their ledgers (runs/rl/<name>/ledger.jsonl).

usage: python3 -I analysis/sft_pair_score.py <ledger A (reference)> <ledger B> [<ledger B2> ...]
A try is keyed by (pass and lane = last 8 chars of run_id, task id); lane kaggle = run ids "..._e0NNN_pK", outside =
"..._f0NNN_pK". Solved = resolved_at_cut. Prints per run: solved / tries per lane, tries ended by the tool-call stop,
mean tool calls, tries with an applied edit / a submit_patch; then B - A on the paired tries with a bootstrap over
tries (B=4000, seed 0): 95% interval and P(B > A).
"""
import collections
import json
import random
import sys


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[(r["run_id"][-8:], r["id"])] = r
    return rows


def lane(key):
    return "kaggle" if key[0].startswith("e") else "outside"


def summary(rows):
    c = collections.Counter()
    for k, r in rows.items():
        ts = r.get("trace_stats") or {}
        c["tries"] += 1
        c[lane(k) + "_tries"] += 1
        c["solved"] += bool(r.get("resolved_at_cut"))
        c[lane(k) + "_solved"] += bool(r.get("resolved_at_cut"))
        c["cut"] += bool(r.get("kaggle_cut"))
        c["call_stop"] += bool(r.get("kaggle_call_stop"))
        c["calls"] += ts.get("tool_calls") or 0
        c["edited"] += bool(ts.get("files_edited"))
        c["submitted"] += bool(ts.get("submit_patch_calls"))
        c["repeats"] += ts.get("repeated_calls") or 0
    n = c["tries"]
    return (f"{c['solved']}/{n} (Kaggle {c['kaggle_solved']}/{c['kaggle_tries']}, outside {c['outside_solved']}/"
            f"{c['outside_tries']}), cut {c['cut']}, call stop {c['call_stop']}, {c['calls'] / n:.1f} calls/try, "
            f"{c['repeats'] / n:.1f} repeats/try, edit in {c['edited']}, submit in {c['submitted']}")


def main():
    A = load(sys.argv[1])
    print(f"A {sys.argv[1]}: {summary(A)}")
    for path in sys.argv[2:]:
        B = load(path)
        keys = sorted(set(A) & set(B))
        a = [bool(A[k].get("resolved_at_cut")) for k in keys]
        b = [bool(B[k].get("resolved_at_cut")) for k in keys]
        rng = random.Random(0)
        n = len(keys)
        diffs = []
        for _ in range(4000):
            idx = [rng.randrange(n) for _ in range(n)]
            diffs.append(sum(b[i] - a[i] for i in idx))
        diffs.sort()
        print(f"B {path}: {summary(B)}")
        print(f"  paired {n}: A {sum(a)}, B {sum(b)}, only A {sum(x and not y for x, y in zip(a, b))}, "
              f"only B {sum(y and not x for x, y in zip(a, b))}, diff {sum(b) - sum(a):+d} "
              f"[{diffs[100]:+d}, {diffs[3899]:+d}], P(B>A) {sum(d > 0 for d in diffs) / 4000:.2f}")
        for ln in ("kaggle", "outside"):
            ks = [i for i, k in enumerate(keys) if lane(k) == ln]
            print(f"  {ln}: A {sum(a[i] for i in ks)}, B {sum(b[i] for i in ks)} of {len(ks)}")


if __name__ == "__main__":
    main()
