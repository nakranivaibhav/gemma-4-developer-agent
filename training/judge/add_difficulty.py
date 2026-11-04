"""Add (or refresh) a `difficulty` column in a task CSV from the triage labels (2026-11-03).

difficulty = label.difficulty of the Opus triage agent (training/judge/run_triage.py, prompt v2): 1 (trivial) to 5
(very hard) "for a small coding agent with about 30 tool calls". It was judged on the task text the triage packet
held (outside train: issue text + note, hints shown in a separate file before 2026-11-03; Kaggle: its PR text), the
reference fix, the test changes and a size table; no repo. Empty when a task has no label.

usage: envs/judge/bin/python -I training/judge/add_difficulty.py CSV [--id-col id] [--runs triage_train,triage_v2_cal,triage_v2_cand]
The CSV is rewritten in place with the same columns plus `difficulty` (last).
"""
import argparse, csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]


def labels(runs):
    d = {}
    for run in runs:                       # earlier runs win: triage_train before the calibration runs
        for f in (ROOT / "runs/judge" / run).glob("*.json"):
            if f.name == "run.json":
                continue
            o = json.loads(f.read_text())
            v = (o.get("label") or {}).get("difficulty")
            if v is not None and o["id"] not in d:
                d[o["id"]] = str(v)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--runs", default="triage_train,triage_v2_cal,triage_v2_cand")
    a = ap.parse_args()
    d = labels(a.runs.split(","))
    with open(a.csv, newline="") as f:
        rd = csv.DictReader(f); cols = [c for c in rd.fieldnames if c != "difficulty"] + ["difficulty"]; rows = list(rd)
    n = 0
    for r in rows:
        r["difficulty"] = d.get(r[a.id_col], ""); n += bool(r["difficulty"])
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"{a.csv}: difficulty for {n} of {len(rows)} rows")


if __name__ == "__main__":
    main()
