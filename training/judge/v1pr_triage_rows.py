"""Triage rows for the PR-text versions of train_v1_1 tasks (the <id>_pr rows of train_v2), 2026-11-04.

usage: uv run python -I training/judge/v1pr_triage_rows.py [--out J/pr/v1pr_triage_rows_new.jsonl]
The user asked (2026-11-04) to re-triage the _pr rows: difficulty, fix_spec, location_given and names_stated depend on
the text the agent reads, and train_v1_1's labels were made on the issue text. Text = PR text [+ its approved note],
decided exactly as training/judge/train_v2_freeze.py decides it (decide_pr). One row per usable _pr row whose
runs/judge/triage_v1_pr/<id>_pr.json does not exist yet; ids carry the _pr suffix. No hints. Prints counts.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/judge"))
import train_v2_freeze as F  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(F.J / "pr/v1pr_triage_rows_new.jsonl"))
    a = ap.parse_args()
    skipped = {l.split("\t")[0] for l in open(F.J / "packets_pr/_skipped.tsv")} if (F.J / "packets_pr/_skipped.tsv").exists() else set()
    orig = {}
    for fr in ("pr_fix_gem38", "pr_fix_gem38_h2"):
        f = F.J / "pr" / f"{fr}.trim_emptied_decision.json"
        orig[fr] = set(json.loads(f.read_text())["use_original_text"]) if f.exists() else set()
    c, rows = Counter(), []
    for l in open(F.BASE):
        r = json.loads(l)
        i = r["instance_id"]
        if i in skipped or not (F.J / "pr/texts" / f"{i}.json").exists():
            c["no_pr_text"] += 1
            continue
        half = "pr_judge_gem38" if F.load("pr_judge_gem38", i) else "pr_judge_gem38_h2"
        fix = "pr_fix_gem38" if half == "pr_judge_gem38" else "pr_fix_gem38_h2"
        d, note = F.decide_pr(i, half, fix, orig[fix])
        c[d] += 1
        if d not in F.USABLE or (F.RUNS / "triage_v1_pr" / f"{i}_pr.json").exists():
            continue
        t = json.loads((F.J / "pr/texts" / f"{i}.json").read_text())["problem_statement"].strip()
        rows.append({"instance_id": f"{i}_pr", "repo": r["repo"], "created_at": r["created_at"],
                     "problem_statement": t + ("\n\n" + note if note else ""), "patch": r["patch"],
                     "test_patch": r["test_patch"], "hints_text": ""})
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(f"V1PR decisions {dict(c)}; new rows for triage {len(rows)} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
