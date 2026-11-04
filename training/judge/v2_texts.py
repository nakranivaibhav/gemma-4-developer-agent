"""V2 intake: the text each ready task trains on, decided from the run artifacts (2026-11-04).

usage: envs/judge/bin/python -I training/judge/v2_texts.py [--ids J/v2/ready.ids]
Per task (form = PR text, or the issue text when the task has no PR on GitHub), first match wins:
  as_is                the judge found the text solvable as written (R7 yes)
  as_is_second_opinion the trim emptied the note and Opus, re-judging the original text, found it solvable
                       (J/pr/v2_fix_<form>.trim_emptied_decision.json use_original_text)
  drop_no_note         the fixer gave no note (not fixable)
  drop_leak            the blind leak check says the note gives away the implementation
  note                 the trimmed note passed the blind re-judge (runs/judge/v2_fix_<form>_rejudge)
  full_note            the untrimmed note passed the fallback re-judge (runs/judge/v2_fix_<form>_rejudge_full)
  drop_note_fails      both re-judges said not solvable
  pending              a step has not run yet
Text shown = the base text, plus "\\n\\n" + the note for note / full_note (the way run_fixer.py builds fixed packets).
Writes J/v2/text_decisions.tsv (id, form, decision), J/v2/final_texts.jsonl ({id, form, decision, note,
problem_statement}) and J/v2/triage_note_rows_new.jsonl: rows for training/judge/triage_packets.py for every task with
a note and no label yet in runs/judge/triage_v2_note (user 2026-11-04: triage noted tasks on the text with the note;
the first V2 triage, runs/judge/triage_v2, read the PR text without it).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
J = Path("/home/vaibhav/data/gemma4/judge")
V = J / "v2"
RUNS = ROOT / "runs/judge"


def load(run, i):
    f = RUNS / run / f"{i}.json"
    return json.loads(f.read_text()) if f.exists() else None


def r7(run, i):
    o = load(run, i)
    return (((o or {}).get("verdict") or {}).get("R7") or {}).get("answer")


def decide(i, form, orig):
    if r7("v2_issue_gem38" if form == "issue" else "v2_pr_gem38", i) == "yes":
        return "as_is", ""
    if i in orig[form]:
        return "as_is_second_opinion", ""
    o = load(f"v2_fix_{form}", i)
    if o is None:
        return "pending", ""
    if not o.get("final_addendum"):
        return "drop_no_note", ""
    if (o.get("leak") or {}).get("leaks_implementation") == "yes":
        return "drop_leak", ""
    a = r7(f"v2_fix_{form}_rejudge", i)
    if a == "yes":
        return "note", o["final_addendum"].strip()
    # like the chain: anything but yes (no, or no verdict, e.g. the re-judge hit its turn limit) goes to the fallback
    b = r7(f"v2_fix_{form}_rejudge_full", i)
    if b == "yes":
        return "full_note", (o.get("fix") or {}).get("addendum", "").strip()
    return ("drop_note_fails", "") if b else ("pending", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=str(V / "ready.ids"))
    a = ap.parse_args()
    ids = open(a.ids).read().split()
    nopr = set(open(V / "noprtext.ids").read().split()) if (V / "noprtext.ids").exists() else set()
    skipped = {l.split("\t")[0] for l in open(V / "packets_pr/_skipped.tsv")}
    orig = {}
    for form in ("pr", "issue"):
        f = J / "pr" / f"v2_fix_{form}.trim_emptied_decision.json"
        orig[form] = set(json.loads(f.read_text())["use_original_text"]) if f.exists() else set()
    want = set(ids)
    pq_rows = {r["instance_id"]: r for r in pq.read_table(
        ROOT / "data/outside/candidates/norm/v2py.parquet",
        columns=["instance_id", "repo", "created_at", "problem_statement", "patch", "test_patch"]).to_pylist()
        if r["instance_id"] in want}
    out, dec_lines, rows_new, c = [], [], [], Counter()
    for i in ids:
        form = "issue" if (i in nopr or i in skipped) else "pr"
        d, note = decide(i, form, orig)
        c[d] += 1
        base = (pq_rows[i]["problem_statement"] if form == "issue"
                else json.loads((V / "texts" / f"{i}.json").read_text())["problem_statement"]).strip()
        text = base + ("\n\n" + note if note else "")
        dec_lines.append(f"{i}\t{form}\t{d}\n")
        out.append({"id": i, "form": form, "decision": d, "note": note, "problem_statement": text})
        if note and not (RUNS / "triage_v2_note" / f"{i}.json").exists():
            r = dict(pq_rows[i]); r["problem_statement"] = text; r["hints_text"] = ""; r["created_at"] = str(r["created_at"])
            rows_new.append(r)
    (V / "text_decisions.tsv").write_text("id\tform\tdecision\n" + "".join(dec_lines))
    (V / "final_texts.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    (V / "triage_note_rows_new.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_new))
    print(f"TEXTS {len(ids)}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + f"; new for note triage {len(rows_new)}",
          flush=True)


if __name__ == "__main__":
    main()
