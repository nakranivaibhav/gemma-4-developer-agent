"""Second opinion on notes whose trim step dropped every line (2026-11-03, after the Opus QA of Gemini's notes).

run_fixer.py ships the untrimmed note when the trim empties it; the trimmer was in effect saying "this text needs no
note". QA found one borderline leak among those, and Opus on the original PR text agreed with the trimmer on 32 of 43.
Rule: re-judge the ORIGINAL text with Opus; R7=yes -> train on the text as is (no note); otherwise keep the note.

usage: envs/judge/bin/python -I training/judge/second_opinion.py --fixer-run pr_fix_gem38 --packets J/packets_pr
         [--judge-run <fixer-run>_trimempty_opus] [--out J/pr/<fixer-run>.trim_emptied_decision.json]
"""
import argparse, glob, json, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
J = Path("/home/vaibhav/data/gemma4/judge")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixer-run", required=True)
    ap.add_argument("--packets", required=True, help="packets with the ORIGINAL text (no note)")
    ap.add_argument("--judge-run", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    run = a.judge_run or f"{a.fixer_run}_trimempty_opus"
    out = Path(a.out or J / "pr" / f"{a.fixer_run}.trim_emptied_decision.json")
    fx = [json.loads(Path(f).read_text()) for f in glob.glob(str(ROOT / "runs/judge" / a.fixer_run / "*.json"))
          if not f.endswith("run.json")]
    ids = sorted(o["id"] for o in fx if o.get("trim_emptied") and o.get("final_addendum"))
    idf = J / "pr" / f"{a.fixer_run}.trim_emptied.ids"
    idf.write_text("\n".join(ids) + "\n")
    print(f"{a.fixer_run}: {len(ids)} notes shipped after an empty trim", flush=True)
    if ids:
        subprocess.run([str(ROOT / "envs/judge/bin/python"), str(ROOT / "training/judge/run_judge.py"), "--run", run,
                        "--packets", a.packets, "--ids-file", str(idf), "--concurrency", str(a.concurrency)], check=True)
    dec = {"use_original_text": [], "keep_note": [], "no_verdict": []}
    for i in ids:
        f = ROOT / "runs/judge" / run / f"{i}.json"
        v = (json.loads(f.read_text()).get("verdict") or {}) if f.exists() else {}
        r7 = (v.get("R7") or {}).get("answer")
        dec["use_original_text" if r7 == "yes" else "keep_note" if r7 == "no" else "no_verdict"].append(i)
    out.write_text(json.dumps(dec, indent=1))
    print(f"SECOND_OPINION_DONE use_original_text {len(dec['use_original_text'])} keep_note {len(dec['keep_note'])} "
          f"no_verdict {len(dec['no_verdict'])} -> {out}", flush=True)


if __name__ == "__main__":
    main()
