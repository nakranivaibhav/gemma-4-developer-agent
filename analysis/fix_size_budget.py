"""Does the reference fix's size limit what E2B solves, and through the clock or through skill? (2026-11-02)

usage: .venv/bin/python -I analysis/fix_size_budget.py

Per fix-size bin (tokens the reference fix adds, the triage packets' tok_added) over the usable train pool's E2B base
pass-1 runs (results/outside_task_runs.jsonl, run_id pass1_*, one try per task, no harness error): solve rate inside
the Kaggle clock (resolved_kaggle), solve rate with no clock (resolved), share of runs the 330 s clock would cut, median
output tokens and tool calls. A run counts when it has a verdict (resolved_kaggle not None; harness_error also carries
ordinary "N required tests not passed" messages, so it is not a filter). For the solved runs: tokens the model's own patch adds (same tokenizer and definition:
added lines of non-test files joined by newline) against the reference fix's.
"""
import collections
import csv
import json
import re
import statistics as st
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK = Tokenizer.from_file(str(ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct/tokenizer.json"))
BINS = [(50, "<=50"), (100, "51-100"), (200, "101-200"), (500, "201-500"), (1000, "501-1k"), (2000, "1k-2k"),
        (4000, "2k-4k"), (11000, "4k-11k"), (10 ** 12, ">11k")]
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_test\.py$|(^|/)conftest\.py$")


def bin_of(t):
    return next(n for top, n in BINS if t <= top)


def patch_tokens(path):
    """`patch` in the ledger is the path of the run's diff file."""
    f = ROOT / path if path else None
    text = f.read_text(errors="replace") if f and f.is_file() else ""
    added, skip = [], False
    for line in text.splitlines():
        if line.startswith("diff --git "):
            skip = bool(TESTY.search(line.split(" b/", 1)[-1]))
        elif line.startswith("+") and not line.startswith("+++") and not skip:
            added.append(line[1:])
    return len(TOK.encode("\n".join(added)).ids) if added else 0


def main():
    size = {r["id"]: int(r["tok_added"]) for r in csv.DictReader(open(ROOT / "results/train_triage/labels.tsv"), delimiter="\t")}
    runs = collections.defaultdict(list)
    for l in open(ROOT / "results/outside_task_runs.jsonl"):
        r = json.loads(l)
        if r["run_id"].startswith("pass1") and r["id"] in size and r.get("resolved_kaggle") is not None:
            runs[r["id"]].append(r)
    by = collections.defaultdict(list)
    for i, rs in runs.items():
        by[bin_of(size[i])].append((i, rs[-1]))
    print(f"E2B base pass 1, {len(runs)} usable train tasks with a verdict\n")
    print(f"{'ref fix tokens':>14s} {'tasks':>6s} {'solved in clock':>16s} {'solved, no clock':>17s} {'cut by clock':>13s} "
          f"{'med out tok':>12s} {'med calls':>10s} {'model patch / ref (solved, median)':>36s}")
    for _, b in BINS:
        g = by.get(b, [])
        if not g:
            continue
        rk = sum(bool(r.get("resolved_kaggle")) for _, r in g)
        ru = sum(bool(r.get("resolved")) for _, r in g)
        cut = sum(bool(r.get("kaggle_cut")) for _, r in g)
        out = st.median(r.get("kaggle_out_tokens") or 0 for _, r in g)
        calls = st.median(r.get("tool_calls") or 0 for _, r in g)
        sol = [(patch_tokens(r.get("patch")), size[i]) for i, r in g if r.get("resolved_kaggle")]
        ratio = f"{st.median(m / s for m, s in sol if s):.2f} (model {st.median(m for m, _ in sol):.0f} tok)" if sol else "-"
        print(f"{b:>14s} {len(g):6d} {rk:7d} ({rk / len(g):5.1%}) {ru:8d} ({ru / len(g):5.1%}) {cut / len(g):12.1%} "
              f"{out:12.0f} {calls:10.0f} {ratio:>36s}")
    big = sorted(((size[i], i, patch_tokens(r.get("patch"))) for b in ("1k-2k", "2k-4k", "4k-11k", ">11k")
                  for i, r in by.get(b, []) if r.get("resolved_kaggle")), reverse=True)
    print("\nsolved in clock with a reference fix over 1k tokens (ref tokens, id, model patch tokens):")
    for t, i, m in big:
        print(f"  {t:6d}  {i:45s} {m:5d}")


if __name__ == "__main__":
    main()
