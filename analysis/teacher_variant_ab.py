"""Paired A/B of two takeover collections on the same tasks: solves and the behaviours the SFT'd student copies.

usage: python -I analysis/teacher_variant_ab.py <control_ledger> <candidate_ledger> [--ids deck.ids]
Per try (from the trace): ran a test/repro at all, ran one after the last edit, stopped right after the last edit
with no check, failed edit_file calls, tries with >=3 failed edits. Only tasks present in both ledgers (and in --ids)
count; solves are compared pairwise (exact two-sided McNemar on the discordant pairs).
"""
import argparse
import json
import math
import os
import re
import statistics

TEST = re.compile(r"\b(pytest|py\.test|unittest|nosetests|tox|manage\.py test|make test|runtests)\b|\bpython3?\s+(-c\b|\S+\.py)")
CHECKLESS = ("read_file", "submit_patch", "get_status")


def try_stats(trace_path):
    """Behaviour counts of one try, or None when its trace is missing."""
    if not trace_path or not os.path.exists(trace_path):
        return None
    seq = []  # (kind, failed)
    for step in json.load(open(trace_path))["steps"]:
        for tc in step.get("tool_calls") or []:
            name, args = tc.get("function_name"), tc.get("arguments") or {}
            try:
                failed = json.loads((step.get("observation") or {}).get("content") or "{}").get("status") == "error"
            except (ValueError, AttributeError):
                failed = False
            kind = name
            if name == "run_command":
                kind = "check" if TEST.search(str(args.get("command", "")) if isinstance(args, dict) else "") else "cmd"
            elif name in ("edit_file", "write_file"):
                kind = "edit"
            seq.append((kind, failed and name == "edit_file"))
    edits = [i for i, (k, _) in enumerate(seq) if k == "edit"]
    checks = [i for i, (k, _) in enumerate(seq) if k == "check"]
    after = bool(edits) and any(c > edits[-1] for c in checks)
    return {"calls": len(seq), "checked": bool(checks), "checked_after_edit": after,
            "stopped_after_edit": bool(edits) and not after,
            "failed_edits": sum(f for _, f in seq), "edit_loop": sum(f for _, f in seq) >= 3}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("control")
    ap.add_argument("candidate")
    ap.add_argument("--ids")
    a = ap.parse_args()
    load = lambda p: {json.loads(l)["id"]: json.loads(l) for l in open(p)}
    A, B = load(a.control), load(a.candidate)
    ids = sorted(set(A) & set(B))
    if a.ids:
        keep = {l.strip() for l in open(a.ids) if l.strip()}
        ids = [i for i in ids if i in keep]
    solved = lambda r: bool(r.get("resolved_kaggle"))
    won = sum(solved(B[i]) and not solved(A[i]) for i in ids)
    lost = sum(solved(A[i]) and not solved(B[i]) for i in ids)
    print(f"paired tasks {len(ids)}: control solved {sum(solved(A[i]) for i in ids)}, candidate solved "
          f"{sum(solved(B[i]) for i in ids)} (+{won} -{lost}, McNemar p={mcnemar(won, lost):.3f})")
    for label, L in (("control", A), ("candidate", B)):
        S = [s for s in (try_stats(L[i].get("trace")) for i in ids) if s]
        n = len(S) or 1
        pct = lambda k: round(100 * sum(s[k] for s in S) / n)
        print(f"{label:9s} traces {len(S)}: checked {pct('checked')}%, checked after last edit {pct('checked_after_edit')}%, "
              f"stopped after edit {pct('stopped_after_edit')}%, failed edits/try {sum(s['failed_edits'] for s in S) / n:.2f}, "
              f"edit-loop tries {sum(s['edit_loop'] for s in S)}, calls median {statistics.median(s['calls'] for s in S) if S else 0}")


if __name__ == "__main__":
    main()
