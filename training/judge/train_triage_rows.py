"""Rows for triaging the outside training pool (2026-11-02): every usable train task (tasks/outside_manifest.csv
split=train, approved=1, gold=valid) with the text it shows in training, for training/judge/triage_packets.py.

usage: envs/judge/bin/python -I training/judge/train_triage_rows.py [--out /home/vaibhav/data/gemma4/judge/triage/train_rows.jsonl]

Text = the task's issue text, plus "\\n\\n" + its approved "Requirements:" note when it has one
(data/outside/approved_addenda.json), the way repaired tasks are shown. Sources: SWE-rebench V1 (filtered + test) and
the leaderboard (first source holding an id wins, as in export_tasks.py); an id ending in "_interface" is the V2 task
of that name with its interface text appended (V2 rows from data/outside/candidates/norm/v2py.parquet).
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
O = Path("/home/vaibhav/data/gemma4/outside")
SOURCES = [str(O / "swe-rebench/data/filtered-00000-of-00001.parquet"),
           *sorted(glob.glob(str(O / "swe-rebench/data/test-*.parquet"))),
           *sorted(glob.glob(str(O / "swe-rebench-leaderboard/data/20*.parquet")))]
COLS = ["instance_id", "repo", "created_at", "problem_statement", "hints_text", "patch", "test_patch"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/vaibhav/data/gemma4/judge/triage/train_rows.jsonl")
    a = ap.parse_args()
    man = [r for r in csv.DictReader(open(ROOT / "tasks/outside_manifest.csv"))
           if r["split"] == "train" and r["approved"] == "1" and r["gold"] == "valid"]
    want = {r["id"] for r in man}
    addenda = json.load(open(ROOT / "data/outside/approved_addenda.json"))
    found = {}
    for src in SOURCES:
        left = want - set(found)
        if not left:
            break
        d = pd.read_parquet(src)
        for r in d[d.instance_id.isin(left)].reindex(columns=COLS).to_dict(orient="records"):
            found.setdefault(r["instance_id"], r)
    iface = {i for i in want - set(found) if i.endswith("_interface")}
    if iface:
        v2 = pd.read_parquet(ROOT / "data/outside/candidates/norm/v2py.parquet")
        raw = pd.read_parquet(ROOT / "data/outside/candidates/nebius_SWE-rebench-V2_1.parquet",
                              columns=["instance_id", "interface"]).set_index("instance_id")
        base = {i.removesuffix("_interface"): i for i in iface}
        for r in v2[v2.instance_id.isin(base)].reindex(columns=COLS).to_dict(orient="records"):
            i = base[r["instance_id"]]
            text = raw.interface.get(r["instance_id"])
            r["problem_statement"] = (r["problem_statement"] or "").rstrip() + (
                "\n\n" + str(text).strip() if isinstance(text, str) and text.strip() else "")
            r["instance_id"] = i
            found[i] = r
    missing = sorted(want - set(found))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_note = 0
    with open(out, "w") as f:
        for i in sorted(found):
            r = found[i]
            ps = (r.get("problem_statement") or "").rstrip()
            if i in addenda:
                ps += "\n\n" + addenda[i].strip()
                n_note += 1
            f.write(json.dumps({"instance_id": i, "repo": r["repo"], "created_at": str(r.get("created_at") or ""),
                                "problem_statement": ps, "hints_text": r.get("hints_text") or "",
                                "patch": r.get("patch") or "", "test_patch": r.get("test_patch") or ""}) + "\n")
    print(f"{len(found)} of {len(want)} usable train tasks written to {out} ({n_note} with their note); "
          f"missing {len(missing)}: {missing[:8]}")


if __name__ == "__main__":
    main()
