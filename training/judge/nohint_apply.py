"""Apply the no-hints re-judge to a frozen train set and freeze the result as a new version (2026-11-03; user: "a
clean train set, not only the RL pool"). train_v1 is hint-free, but the judge approved its texts with the hints shown;
this applies what the no-hints re-judge (docs/task_intake.md step 3b) found.

usage: envs/judge/bin/python -I training/judge/nohint_apply.py [--base train_v1] [--name train_v1_1] [--write]

Per task of the base set (first match wins):
  not_rejudged      low-risk hinted task (solvable with hints, evidence never cited them) or no hints: kept as is
                    (user, 2026-11-03: re-judge high + medium risk only)
  solvable          no-hints verdict R7=yes: kept as is
  unverified        no usable no-hints verdict (error after the retry): DROPPED
  env               R7=no with R6=yes (environment problem): DROPPED
  note_not_needed   the new note's trim emptied it and Opus found the text solvable as is (second_opinion.py): kept
  new_note          a leak-free new note passed the blind re-judge (trimmed note, or the full one as fallback):
                    kept, the note appended to problem_statement
  failed            flagged and no note passed: DROPPED
Runs: verdicts nohint_gem38, fixer nohint_fix_gem38, re-judges nohint_fix_gem38_rejudge(_full), second opinion
J/pr/nohint_fix_gem38.trim_emptied_decision.json. The test-set guard of training/rl/sampler.py runs before writing.
Writes data/outside/<name>/{<name>.ids,.jsonl,.images,FROZEN.json,decisions.tsv} and tasks/<name>.csv.
"""
import argparse, csv, datetime, hashlib, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.rl.sampler import check_outside_train_only  # noqa: E402
J = Path("/home/vaibhav/data/gemma4/judge")


def load(run):
    d = {}
    for f in (ROOT / "runs/judge" / run).glob("*.json"):
        if f.name != "run.json":
            o = json.loads(f.read_text()); d[o["id"]] = o
    return d


def r7(o):
    return (((o or {}).get("verdict") or {}).get("R7") or {}).get("answer")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="train_v1")
    ap.add_argument("--name", default="train_v1_1")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    base = ROOT / "data/outside" / a.base
    rows = [json.loads(l) for l in open(base / f"{a.base}.jsonl")]
    rejudged = set((J / "pr/nohint_rejudge.ids").read_text().split())
    V, F = load("nohint_gem38"), load("nohint_fix_gem38")
    RJ, RJF = load("nohint_fix_gem38_rejudge"), load("nohint_fix_gem38_rejudge_full")
    so_f = J / "pr/nohint_fix_gem38.trim_emptied_decision.json"
    so = json.loads(so_f.read_text()) if so_f.exists() else {"use_original_text": [], "keep_note": []}
    out_rows, dec = [], []
    for r in rows:
        i = r["instance_id"]; note = ""
        if i not in rejudged:
            why = "not_rejudged"
        elif not V.get(i) or V[i].get("error") or not r7(V[i]):
            why = "unverified"
        elif r7(V[i]) == "yes":
            why = "solvable"
        elif ((V[i]["verdict"].get("R6") or {}).get("answer")) == "yes":
            why = "env"
        elif i in so["use_original_text"]:
            why = "note_not_needed"
        else:
            fx = F.get(i) or {}
            leak = (fx.get("leak") or {}).get("leaks_implementation") == "yes"
            if fx.get("final_addendum") and not leak and r7(RJ.get(i)) == "yes":
                why, note = "new_note", fx["final_addendum"]
            elif fx.get("final_addendum") and not leak and r7(RJF.get(i)) == "yes":
                why, note = "new_note", fx["fix"]["addendum"]
            else:
                why = "failed"
        keep = why in ("not_rejudged", "solvable", "note_not_needed", "new_note")
        dec.append((i, why, int(keep)))
        if keep:
            r = dict(r)
            if note:
                r["problem_statement"] = r["problem_statement"].rstrip() + "\n\n" + note.strip()
                r["nohint_note"] = True
            out_rows.append(r)
    c = Counter(w for _, w, _ in dec)
    print(f"{a.base} {len(rows)} -> {a.name} {len(out_rows)} |", ", ".join(f"{k} {v}" for k, v in c.most_common()))
    ids = [r["instance_id"] for r in out_rows]
    check_outside_train_only(ids)
    if not a.write:
        return
    out, csv_out = ROOT / "data/outside" / a.name, ROOT / "tasks" / f"{a.name}.csv"
    if out.exists() or csv_out.exists():
        sys.exit(f"{a.name} exists: a frozen set is never overwritten")
    out.mkdir(parents=True)
    with open(out / f"{a.name}.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    (out / f"{a.name}.ids").write_text("\n".join(ids) + "\n")
    (out / f"{a.name}.images").write_text("\n".join(sorted({r["docker_image"] for r in out_rows})) + "\n")
    with open(out / "decisions.tsv", "w") as f:
        f.write("id\tdecision\tkept\n"); f.writelines(f"{i}\t{w}\t{k}\n" for i, w, k in dec)
    base_csv = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks" / f"{a.base}.csv"))}
    nn = {r["instance_id"] for r in out_rows if r.get("nohint_note")}
    with open(csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(base_csv.values())).keys()) + ["nohint"])
        w.writeheader()
        for i, why, k in dec:
            if k:
                w.writerow(dict(base_csv[i], nohint=why))
    inputs = [base / f"{a.base}.jsonl", J / "pr/nohint_rejudge.ids"] + ([so_f] if so_f.exists() else [])
    (out / "FROZEN.json").write_text(json.dumps({
        "name": a.name, "frozen": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "base": a.base, "tasks": len(out_rows), "decisions": dict(c), "new_notes": len(nn),
        "hints": "dropped (hints_text blanked), and every high/medium-risk text re-judged without them",
        "judge": "Gemini 3.8 Flash, judge v3 prompt (678be810); notes: Gemini fixer v2, Opus leak check, Gemini blind re-judge",
        "inputs": {str(p.relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p): sha(p) for p in inputs},
        "outputs": {f"{a.name}.jsonl": sha(out / f"{a.name}.jsonl"), f"{a.name}.ids": sha(out / f"{a.name}.ids")}},
        indent=1))
    print("wrote", out, csv_out)


if __name__ == "__main__":
    main()
