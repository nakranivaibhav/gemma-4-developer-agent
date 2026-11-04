"""Freeze train_v2 (2026-11-04): train_v1_1 (issue text) + a PR-text version of each train_v1_1 task whose PR text
passed (Kaggle's form) + the V2 intake (PR text; issue text only where the task has no PR on GitHub).

usage: uv run python -I training/judge/train_v2_freeze.py [--name train_v2] [--v2-ids results/train_triage/v2_keep.ids]
           [--write]        (without --write: report only)

Text decision per text form, first match wins (the same rules as training/judge/v2_texts.py):
  as_is (judge R7 yes) | as_is_second_opinion (the trim emptied the note; Opus re-judged the original text solvable)
  | drop_no_note | drop_leak | note (trimmed note passed the blind re-judge) | full_note (untrimmed note passed the
  fallback re-judge) | drop_note_fails | pending.
  V1 PR texts: verdicts runs/judge/pr_judge_gem38 (half 1) / pr_judge_gem38_h2 (half 2), notes pr_fix_gem38[_h2],
  second opinion J/pr/pr_fix_gem38[_h2].trim_emptied_decision.json, texts J/pr/texts/<id>.json.
  V2: J/v2/final_texts.jsonl (training/judge/v2_texts.py), rows from data/outside/v2pick.jsonl.
Rows:
  <id>        train_v1_1's row unchanged (issue text, its own note if any)            text_form issue, source v1
  <id>_pr     the same row (image, fix, tests), problem_statement = PR text [+ note]  text_form pr,    source v1
  <id>        a V2 row, problem_statement = PR text [+ note] (issue text when no PR)  source v2
Every row gains base_id (the task id without _pr), text_form and note (none | note | full_note); hints are empty.
The harness reads only the task fields it knows (swegemma.models.load_tasks), so the extra fields are inert.
A task with two rows is ONE task: a sampler should draw one of its forms, not both (main's side).

Columns (tasks/<name>.csv), one per row: id, base_id, source, text_form, note, repo, category, size_bin, tok_code,
tier, repaired, had_hints, nohint, difficulty, location_given, fix_spec, domain_knowledge, needs_new_api,
names_stated, confidence (user 2026-11-04). Triage labels: V1 issue rows runs/judge/triage_train; V2 rows
runs/judge/triage_v2, or runs/judge/triage_v2_note when the row has a note (labelled on text + note). The
text-dependent fields (difficulty, location_given, fix_spec, names_stated) of a V1 _pr row are left empty: they were
labelled on the issue text; the text-independent ones (category, host flags, domain_knowledge, needs_new_api, sizes)
are copied.

Refuses to write if any base id fails training/rl/sampler.py's train-only guard, if a version of that name exists,
or if any decision is still pending (unless --allow-pending).
Writes data/outside/<name>/<name>.{ids,jsonl,images}, FROZEN.json, decisions.tsv and tasks/<name>.csv.
"""
import argparse
import csv
import datetime
import glob
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.rl.sampler import check_outside_train_only  # noqa: E402

J = Path("/home/vaibhav/data/gemma4/judge")
RUNS = ROOT / "runs/judge"
BASE = ROOT / "data/outside/train_v1_1/train_v1_1.jsonl"
BASE_CSV = ROOT / "tasks/train_v1_1.csv"
TRIAGE_FIELDS = ["location_given", "fix_spec", "domain_knowledge", "needs_new_api", "names_stated", "confidence"]
TEXT_DEPENDENT = {"difficulty", "location_given", "fix_spec", "names_stated"}
COLS = ["id", "base_id", "source", "text_form", "note", "repo", "category", "size_bin", "tok_code", "tier", "repaired",
        "had_hints", "nohint", "difficulty"] + TRIAGE_FIELDS
USABLE = {"as_is", "as_is_second_opinion", "note", "full_note"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(run, i):
    f = RUNS / run / f"{i}.json"
    return json.loads(f.read_text()) if f.exists() else None


def r7(run, i):
    return ((((load(run, i) or {}).get("verdict") or {}).get("R7")) or {}).get("answer")


def labels(run):
    out = {}
    for f in glob.glob(str(RUNS / run / "*.json")):
        if not f.endswith("run.json"):
            o = json.loads(Path(f).read_text())
            if o.get("label"):
                out[o["id"]] = o["label"]
    return out


def decide_pr(i, verdict_run, fix_run, orig):
    """The V1 PR-text decision (same rules as v2_texts.decide)."""
    a = r7(verdict_run, i)
    if a is None:
        return "pending", ""
    if a == "yes":
        return "as_is", ""
    if i in orig:
        return "as_is_second_opinion", ""
    o = load(fix_run, i)
    if o is None:
        return "pending", ""
    if not o.get("final_addendum"):
        return "drop_no_note", ""
    if (o.get("leak") or {}).get("leaks_implementation") == "yes":
        return "drop_leak", ""
    b = r7(f"{fix_run}_rejudge", i)
    if b == "yes":
        return "note", o["final_addendum"].strip()
    if b is None:
        return "pending", ""
    c = r7(f"{fix_run}_rejudge_full", i)
    if c == "yes":
        return "full_note", (o.get("fix") or {}).get("addendum", "").strip()
    return ("drop_note_fails", "") if c else ("pending", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="train_v2")
    ap.add_argument("--v2-ids", default=str(ROOT / "results/train_triage/v2_keep.ids"))
    ap.add_argument("--allow-pending", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    base = [json.loads(l) for l in open(BASE)]
    bcsv = {r["id"]: r for r in csv.DictReader(open(BASE_CSV))}
    tl_v1, tl_v2, tl_v2n = labels("triage_train"), labels("triage_v2"), labels("triage_v2_note")
    skipped = {l.split("\t")[0] for l in open(J / "packets_pr/_skipped.tsv")} if (J / "packets_pr/_skipped.tsv").exists() else set()
    orig = {}
    for fr in ("pr_fix_gem38", "pr_fix_gem38_h2"):
        f = J / "pr" / f"{fr}.trim_emptied_decision.json"
        orig[fr] = set(json.loads(f.read_text())["use_original_text"]) if f.exists() else set()

    rows, csv_rows, dec_lines, c_v1pr, c_v2 = [], [], [], Counter(), Counter()

    def csv_row(r, src, form, note, lab, text_dep_ok, extra):
        b = dict(extra)
        out = {"id": r["instance_id"], "base_id": b.get("base_id", r["instance_id"]), "source": src, "text_form": form,
               "note": note, "repo": r["repo"]}
        for k in ("category", "size_bin", "tok_code", "tier", "repaired", "had_hints", "nohint", "difficulty"):
            out[k] = b.get(k, "")
        for k in TRIAGE_FIELDS:
            out[k] = (lab or {}).get(k, "")
        if not text_dep_ok:
            for k in TEXT_DEPENDENT:
                out[k] = ""
        return out

    # 1. train_v1_1 rows (issue text), unchanged + the new fields
    for r in base:
        i = r["instance_id"]
        b = bcsv[i]
        note = "note" if b["repaired"] == "1" else "none"
        rows.append({**r, "base_id": i, "text_form": "issue", "note": note, "hints_text": ""})
        csv_rows.append(csv_row(r, "v1", "issue", note, tl_v1.get(i), True, b))
    # 2. their PR-text versions
    for r in base:
        i = r["instance_id"]
        if i in skipped or not (J / "pr/texts" / f"{i}.json").exists():
            d, note = "no_pr_text", ""
        else:
            half = "pr_judge_gem38" if load("pr_judge_gem38", i) else "pr_judge_gem38_h2"
            fix = "pr_fix_gem38" if half == "pr_judge_gem38" else "pr_fix_gem38_h2"
            d, note = decide_pr(i, half, fix, orig[fix])
        c_v1pr[d] += 1
        dec_lines.append(f"{i}_pr\tv1\tpr\t{d}\n")
        if d not in USABLE:
            continue
        t = json.loads((J / "pr/texts" / f"{i}.json").read_text())["problem_statement"].strip()
        ps = t + ("\n\n" + note if note else "")
        nk = "full_note" if d == "full_note" else "note" if note else "none"
        rows.append({**r, "instance_id": f"{i}_pr", "problem_statement": ps, "hints_text": "", "repaired": bool(note),
                     "base_id": i, "text_form": "pr", "note": nk})
        b = dict(bcsv[i]); b["base_id"] = i; b["repaired"] = "1" if note else "0"; b["nohint"] = ""
        csv_rows.append(csv_row(rows[-1], "v1", "pr", nk, tl_v1.get(i), False, b))
    # 3. V2
    v2ids = set(open(a.v2_ids).read().split())
    ft = {o["id"]: o for o in map(json.loads, open(J / "v2/final_texts.jsonl"))}
    v2rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(ROOT / "data/outside/v2pick.jsonl")}
    v2lab = {r["id"]: r for r in csv.DictReader(open(ROOT / "results/train_triage/v2_labels.tsv"), delimiter="\t")}
    for i in sorted(v2ids):
        o = ft.get(i)
        d = o["decision"] if o else "pending"
        c_v2[d] += 1
        dec_lines.append(f"{i}\tv2\t{(o or {}).get('form', '')}\t{d}\n")
        if d not in USABLE:
            continue
        nk = "full_note" if d == "full_note" else "note" if o["note"] else "none"
        r = {**v2rows[i], "problem_statement": o["problem_statement"], "hints_text": "", "repaired": bool(o["note"]),
             "base_id": i, "text_form": o["form"], "note": nk}
        rows.append(r)
        lab = tl_v2n.get(i) if o["note"] else tl_v2.get(i)
        lab = lab or tl_v2.get(i) or {}
        L = v2lab[i]
        b = {"category": lab.get("category", L["category"]), "size_bin": L["size_bin"], "tok_code": L["tok_code"],
             "tier": L["tier"], "repaired": "1" if o["note"] else "0", "had_hints": "0", "nohint": "",
             "difficulty": lab.get("difficulty", "")}
        csv_rows.append(csv_row(r, "v2", o["form"], nk, lab, True, b))

    pend = c_v1pr["pending"] + c_v2["pending"]
    ids = [r["instance_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate row ids"
    check_outside_train_only(sorted({r["base_id"] for r in rows}))
    print(f"{a.name}: {len(rows)} rows, {len({r['base_id'] for r in rows})} tasks")
    print("  v1 issue rows", len(base))
    print("  v1 PR versions:", dict(c_v1pr))
    print("  v2:", dict(c_v2))
    print("  rows by source/text_form/note:", dict(Counter((x["source"], x["text_form"], x["note"]) for x in csv_rows)))
    print("  difficulty (rows with one):", dict(sorted(Counter(x["difficulty"] for x in csv_rows if x["difficulty"]).items())))
    print("  category:", dict(Counter(x["category"] for x in csv_rows if x["text_form"] != "pr" or x["source"] == "v2").most_common(6)))
    if pend:
        print(f"  PENDING decisions: {pend}" + ("" if a.allow_pending else " -> not writing"))
    if not a.write or (pend and not a.allow_pending):
        return
    out = ROOT / "data/outside" / a.name
    if out.exists():
        sys.exit(f"{out} exists: a frozen version is never overwritten")
    out.mkdir(parents=True)
    with open(out / f"{a.name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / f"{a.name}.ids").write_text("".join(i + "\n" for i in ids))
    (out / f"{a.name}.images").write_text("".join(sorted({r["docker_image"] + "\n" for r in rows})))
    (out / "decisions.tsv").write_text("row_id\tsource\tform\tdecision\n" + "".join(dec_lines))
    with open(ROOT / "tasks" / f"{a.name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(csv_rows)
    inputs = [BASE, BASE_CSV, J / "v2/final_texts.jsonl", ROOT / "data/outside/v2pick.jsonl", Path(a.v2_ids),
              ROOT / "results/train_triage/v2_labels.tsv"] + [J / "pr" / f"{fr}.trim_emptied_decision.json" for fr in orig]
    frozen = {"name": a.name, "frozen": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
              "base": "train_v1_1", "rows": len(rows), "tasks": len({r["base_id"] for r in rows}),
              "v1_pr_decisions": dict(c_v1pr), "v2_decisions": dict(c_v2),
              "hints": "empty on every row",
              "text_forms": "v1: issue row + <id>_pr row when its PR text passed; v2: PR text (issue text if no PR)",
              "inputs": {str(p): sha(p) for p in inputs if Path(p).exists()},
              "outputs": {f"{a.name}.jsonl": sha(out / f"{a.name}.jsonl"), f"{a.name}.ids": sha(out / f"{a.name}.ids")}}
    (out / "FROZEN.json").write_text(json.dumps(frozen, indent=1) + "\n")
    print(f"FROZEN {out}")


if __name__ == "__main__":
    main()
