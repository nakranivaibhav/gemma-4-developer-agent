"""Judge packets for test_v3 tasks shown as PR text (2026-11-02): the judge must see exactly the text the agent will.

usage: envs/judge/bin/python -I training/judge/v3_judge_packets.py --ids-file F [--out DIR]

For each id: TASK.md is written with the PR title + body (cand_rows.jsonl problem_statement) as the issue and no hints
(the agent never sees hints). The repo and diffs are hard-linked from the task's existing judge packet
(/home/vaibhav/data/gemma4/judge/packets/<id>) when there is one; otherwise build_packets.py swerebench fetches the
repo at base_commit into DIR first (sources: SWE-rebench V1, the leaderboard, and V2 normalized by new_sources.py).
Writes the ids it could not build to stdout as FAILED lines.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = Path("/home/vaibhav/data/gemma4/judge")
sys.path.insert(0, str(Path(__file__).parent))
from build_packets import TASK_MD  # noqa: E402

SOURCES = ",".join(["/home/vaibhav/data/gemma4/outside/swe-rebench/data/*.parquet",
                    "/home/vaibhav/data/gemma4/outside/swe-rebench-leaderboard/data/*.parquet",
                    str(ROOT / "data/outside/candidates/norm/v2py.parquet")])
REQUIRED = ("The tests listed in REQUIRED_TESTS.txt (FAIL_TO_PASS: they fail before the fix and must pass after it).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--out", default=str(J / "packets_v3pr"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = Path(a.ids_file).read_text().split()
    rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(J / "triage/cand_rows.jsonl")}
    fetch = []
    for i in ids:
        d, old = out / i, J / "packets" / i
        if (d / "repo").exists():
            continue
        if (old / "repo").exists():
            d.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-al", str(old / "repo"), str(d / "repo")], check=True)
            for f in ("REFERENCE_FIX.diff", "TEST_CHANGES.diff", "REQUIRED_TESTS.txt"):
                if (old / f).exists():
                    shutil.copy2(old / f, d / f)
        else:
            fetch.append(i)
    if fetch:
        lst = out / "_fetch.ids"
        lst.write_text("\n".join(fetch) + "\n")
        subprocess.run([sys.executable, str(ROOT / "training/judge/build_packets.py"), "swerebench", "--ids-file",
                        str(lst), "--out", str(out), "--parquet", SOURCES, "--workers", "6"], check=False)
    for i in ids:
        d, r = out / i, rows[i]
        if not (d / "repo").exists():
            print("FAILED", i, flush=True)
            continue
        (d / "TASK.md").write_text(TASK_MD.format(id=i, repo=r["repo"], commit=r["base_commit"],
                                                  issue=r["problem_statement"].strip(), hints="(none)",
                                                  required=REQUIRED))
    print("packets ready in", out)


if __name__ == "__main__":
    main()
