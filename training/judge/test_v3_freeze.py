"""Freeze test_v3 (2026-11-02): apply the gold and text checks to the selection (v3_plan.json), swap in spares for
picks that fail, and write the test set files.

usage: python3 training/judge/test_v3_freeze.py [--write]      # without --write: report only

Checks, per task:
  gold (new tasks, runs/outside/gold_test_v3*/gold/gold.jsonl): the reference fix resolves the task on both runs,
       strictly (exit 0, nothing failed or errored: the Kaggle scorer's rule), and an empty patch does not.
  text (tasks shown as PR text; runs/judge/test_v3_judge, fix2_test_v3[_rejudge[_full]]): clean when the judge says
       solvable as written (R7 yes); else, unless the environment is at fault (R6), the fixer's note must be
       fixable, pass the blind leak check and pass a blind re-judge (trimmed note first, the full note as fallback).
A pick that fails is replaced by a spare from the same cell (category, size bin), then from the same category. A
converted test_v2 task whose PR text fails keeps its checked bug-report text instead.

Writes (with --write):
  tasks/test_v3.csv                         id, block, source, repo, category, size_bin, tok_added, text, created, checks
  tasks/test_v3_notes.jsonl                 per PR-text task: judge result, flags, status, note
  data/outside/test_v3/test_v3_outside.{ids,jsonl,images}   outside rows, problem_statement = the text shown
  data/outside/test_v3/test_v3_kaggle.{ids,jsonl}           the Kaggle holdout ids; all 129 Kaggle rows with notes
"""
import argparse
import collections
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from test_v3_checks import TEXT_FAIL, gold_status, judge_flags, text_status  # noqa: E402
J = Path("/home/vaibhav/data/gemma4/judge")
OUT = ROOT / "data/outside/test_v3"


def size_bin(tok):
    return next(n for top, n in [(50, "<=50"), (200, "51-200"), (1000, "201-1k"), (2000, "1k-2k"), (10 ** 9, ">2k")]
                if tok <= top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(J / "triage/v3_plan.json"))
    rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(J / "triage/cand_rows.jsonl")}

    final, log = [], []
    spares = list(plan["spares"])
    used = set()

    def take_spare(p):
        for same_cell in (True, False):
            for s in spares:
                if s["id"] in used or s["category"] != p["category"] or (same_cell and s["bin"] != p["bin"]):
                    continue
                ts, note = text_status(s["id"])
                if gold_status(s["id"]) == "ok" and note is not None:
                    used.add(s["id"])
                    return s, ts, note
        return None, None, None

    for p in plan["picks"]:
        i = p["id"]
        if p["block"] == "A":
            final.append(dict(p, status="kaggle", note_text=None))
            continue
        if p["block"] == "B" and p["form"].startswith("issue_text"):
            final.append(dict(p, status="issue_text_kept", note_text=None))
            continue
        ts, note = text_status(i)
        if p["block"] == "B":
            if note is None:
                log.append(f"{i}: PR text {ts}; keeps its checked bug-report text")
                final.append(dict(p, form="issue_text", status=f"pr_text_{ts}", note_text=None))
            else:
                final.append(dict(p, form="pr_text+note" if note else "pr_text", status=ts, note_text=note))
            continue
        gs = gold_status(i)
        if gs == "ok" and note is not None:
            final.append(dict(p, form="pr_text+note" if note else "pr_text", status=ts, note_text=note, gold=gs))
            continue
        s, sts, snote = take_spare(p)
        log.append(f"{i}: gold {gs}, text {ts} -> " + (f"spare {s['id']} ({s['category']} {s['bin']})" if s else "no spare"))
        if s:
            q = dict(p, id=s["id"], repo=s["repo"], tok_added=s["tok_added"], bin=s["bin"],
                     size_bin=size_bin(s["tok_added"]), replaced=i)
            final.append(dict(q, form="pr_text+note" if snote else "pr_text", status=sts, note_text=snote, gold="ok"))

    print("\n".join(log) or "no replacements")
    print(f"\nfinal {len(final)}: blocks {collections.Counter(p['block'] for p in final)}")
    print("categories:", collections.Counter(p["category"] for p in final))
    print("forms:", collections.Counter(p["form"] for p in final))
    print("text status:", collections.Counter(p["status"] for p in final))
    print("size bins:", collections.Counter(p["size_bin"] for p in final))
    if not a.write:
        return

    out_rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(ROOT / "data/outside/test_v2/test_v2_outside.jsonl")}
    new_rows = {json.loads(l)["instance_id"]: json.loads(l) for f in sorted(OUT.glob("gold_new*.jsonl")) for l in open(f)}
    v2csv = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/test_v2.csv"))}
    kag_created = {json.loads(l)["instance_id"]: json.loads(l)["created_at"] for l in open(ROOT / "data/tasks.jsonl")}
    OUT.mkdir(parents=True, exist_ok=True)
    outside, notes, table = [], [], []
    for p in final:
        i = p["id"]
        if p["block"] == "A":
            src, checks = "kaggle_holdout", v2csv[i]["checks"]
            created = kag_created[i][:10]
        else:
            src = "outside_heldout" if p["block"] == "B" else "outside_new"
            if p["form"].startswith("issue_text"):
                row = dict(out_rows[i])          # the checked test_v2 text (with its note, if any)
            else:
                row = dict(out_rows.get(i) or new_rows[i])
                row["problem_statement"] = rows[i]["problem_statement"].rstrip() + (
                    "\n\n" + p["note_text"] if p["note_text"] else "")
                notes.append({"id": i, "form": p["form"], "judge": "clean" if p["status"] == "clean" else "flagged",
                              "flags": judge_flags(i), "status": p["status"], "note": p["note_text"] or "",
                              "runs": "judge test_v3_judge, fixer fix2_test_v3, re-judge fix2_test_v3_rejudge[_full] "
                                      "(2026-11-02)"})
            outside.append(row)
            checks = (v2csv[i]["checks"] if p["block"] == "B" else
                      "gold_passes=yes;gold_strict=yes;empty_fails=yes") + f";text={p['status']}"
            created = str(row.get("created_at", ""))[:10]
        table.append({"id": i, "block": p["block"], "source": src, "repo": p["repo"], "category": p["category"],
                      "size_bin": p["size_bin"], "tok_added": p["tok_added"], "text": p["form"],
                      "created": created, "checks": checks})
    with open(ROOT / "tasks/test_v3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with open(ROOT / "tasks/test_v3_notes.jsonl", "w") as f:
        for n in notes:
            f.write(json.dumps(n) + "\n")
    with open(OUT / "test_v3_outside.jsonl", "w") as f:
        for r in outside:
            f.write(json.dumps(r) + "\n")
    (OUT / "test_v3_outside.ids").write_text("\n".join(r["instance_id"] for r in outside) + "\n")
    (OUT / "test_v3_outside.images").write_text("\n".join(r["docker_image"] for r in outside) + "\n")
    (OUT / "test_v3_kaggle.ids").write_text("\n".join(p["id"] for p in final if p["block"] == "A") + "\n")
    shutil.copy(ROOT / "data/outside/test_v2/test_v2_kaggle.jsonl", OUT / "test_v3_kaggle.jsonl")
    print(f"wrote tasks/test_v3.csv ({len(table)}), tasks/test_v3_notes.jsonl ({len(notes)}), "
          f"{OUT}/test_v3_outside.* ({len(outside)}), test_v3_kaggle.ids ({sum(p['block'] == 'A' for p in final)})")


if __name__ == "__main__":
    main()
