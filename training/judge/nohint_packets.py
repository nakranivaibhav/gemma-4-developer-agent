"""Judge packets for re-judging train tasks WITHOUT hints (2026-11-03): train_v1 blanks hints_text (Kaggle's are
always empty), but the judge approved those texts with the hints shown. TASK.md = the train_v1 problem_statement
(with its approved note, if any), hints "(none)"; repo and diffs hard-linked / copied from the issue packet.

usage: envs/judge/bin/python -I training/judge/nohint_packets.py --ids-file F [--out /home/vaibhav/data/gemma4/judge/packets_nohint]
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
J = Path("/home/vaibhav/data/gemma4/judge")
sys.path.insert(0, str(Path(__file__).parent))
from build_packets import TASK_MD  # noqa: E402
REQUIRED = "The tests listed in REQUIRED_TESTS.txt (FAIL_TO_PASS: they fail before the fix and must pass after it)."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--out", default=str(J / "packets_nohint"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    rows = {}
    for l in open(ROOT / "data/outside/train_v1/train_v1.jsonl"):
        r = json.loads(l); rows[r["instance_id"]] = r
    bad = 0
    for i in ids:
        d, old, r = out / i, J / "packets" / i, rows[i]
        if (d / "TASK.md").exists():
            continue
        if not (old / "repo").exists():
            print("FAILED", i, "no issue packet"); bad += 1; continue
        assert not (r.get("hints_text") or "").strip(), f"{i}: train_v1 row still has hints"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "repo").exists():
            subprocess.run(["cp", "-al", str(old / "repo"), str(d / "repo")], check=True)
        for f in ("REFERENCE_FIX.diff", "TEST_CHANGES.diff", "REQUIRED_TESTS.txt"):
            if (old / f).exists():
                shutil.copy2(old / f, d / f)
        (d / "TASK.md").write_text(TASK_MD.format(id=i, repo=r["repo"], commit=r["base_commit"],
                                                  issue=r["problem_statement"].strip(), hints="(none)", required=REQUIRED))
    print(f"packets ready in {out}; failed {bad}")


if __name__ == "__main__":
    main()
