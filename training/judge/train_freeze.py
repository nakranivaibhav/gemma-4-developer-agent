"""Freeze a train set version: the cleaned outside pool (results/train_triage/keep.ids, training/judge/train_filter.py)
as task rows, frozen under a version name. A new set is a new version (train_v2, ...), never an edit of a frozen one.

usage: uv run python -I training/judge/train_freeze.py --name train_v1 [--keep-hints] [--write]
       (without --write: report only)

Rows: kits/swe-agent/outside/export_tasks.py (the same exporter every pass uses), then the approved repair addendum
appended to problem_statement (data/outside/approved_addenda.json, as manifest.py does), then hints_text blanked
unless --keep-hints (Kaggle's 129 public tasks all have empty hints; ours are often PR bot comments that name the fix
branch or quote the reference fix). The outside agent shows hints_text to the model (outside.py), so blanking it is
what makes a set hint-free.

Refuses to write if any id is in an outside test set or comes from a test repo (training/rl/sampler.py's guard).

Writes (with --write):
  data/outside/<name>/<name>.{ids,jsonl,images}   the rows, as the RL sampler and hist.sh read them
  data/outside/<name>/FROZEN.json                 inputs and their sha256, counts, hints policy, date
  tasks/<name>.csv                                id, repo, category, size_bin, tok_code, tier, repaired, had_hints
"""
import argparse
import csv
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.rl.sampler import check_outside_train_only  # noqa: E402

KEEP = ROOT / "results/train_triage/keep.ids"
LABELS = ROOT / "results/train_triage/labels.tsv"
ADDENDA = ROOT / "data/outside/approved_addenda.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--keep-hints", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    out = ROOT / "data/outside" / a.name
    csv_out = ROOT / "tasks" / f"{a.name}.csv"
    if a.write and (out.exists() or csv_out.exists()):
        sys.exit(f"{a.name} already exists: a frozen set is never rewritten; use a new version name")

    ids = KEEP.read_text().split()
    if len(ids) != len(set(ids)):
        sys.exit("keep.ids has duplicate ids")
    check_outside_train_only(ids)
    labels = {r["id"]: r for r in csv.DictReader(open(LABELS), delimiter="\t")}
    missing = [i for i in ids if i not in labels]
    if missing:
        sys.exit(f"{len(missing)} kept ids have no label row, e.g. {missing[:3]}")
    add = json.load(open(ADDENDA))

    tmp = ROOT / "data/outside" / f".{a.name}.export.jsonl"
    ids_tmp = ROOT / "data/outside" / f".{a.name}.export.ids"
    ids_tmp.write_text("\n".join(ids) + "\n")
    subprocess.run([str(ROOT / "envs/judge/bin/python"), "-I", str(ROOT / "kits/swe-agent/outside/export_tasks.py"),
                    "--ids", str(ids_tmp), "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL)
    rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(tmp)}
    tmp.unlink()
    ids_tmp.unlink()
    if set(rows) != set(ids):
        sys.exit(f"export gave {len(rows)} rows for {len(ids)} ids")

    table, n_rep, n_hint = [], 0, 0
    for i in ids:
        r = rows[i]
        rep = i in add
        if rep:
            r["problem_statement"] = r["problem_statement"].rstrip() + "\n\n" + add[i]
            r["repaired"] = True
            n_rep += 1
        had = bool((r.get("hints_text") or "").strip())
        n_hint += had
        if not a.keep_hints:
            r["hints_text"] = ""
        lb = labels[i]
        table.append({"id": i, "repo": lb["repo"], "category": lb["category"], "size_bin": lb["size_bin"],
                      "tok_code": lb["tok_code"], "tier": lb["tier"], "repaired": int(rep), "had_hints": int(had)})
    images = sorted({rows[i]["docker_image"] for i in ids})
    hints = "kept" if a.keep_hints else "dropped (hints_text blanked)"
    print(f"{a.name}: {len(ids)} tasks, {len(images)} images, repaired text {n_rep}, had hints {n_hint}, hints {hints}")
    if not a.write:
        return

    out.mkdir(parents=True)
    with open(out / f"{a.name}.jsonl", "w") as f:
        for i in ids:
            f.write(json.dumps(rows[i]) + "\n")
    (out / f"{a.name}.ids").write_text("\n".join(ids) + "\n")
    (out / f"{a.name}.images").write_text("\n".join(images) + "\n")
    with open(csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    meta = {
        "name": a.name, "frozen": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "tasks": len(ids), "images": len(images), "repaired_text": n_rep, "had_hints": n_hint, "hints": hints,
        "text_form": "issue text (SWE-rebench problem_statement) + approved repair addendum",
        "note": "judge approved the texts with hints shown; a no-hints re-judge is pending on the data session's side",
        "inputs": {str(p.relative_to(ROOT)): sha(p) for p in (KEEP, LABELS, ADDENDA)},
        "outputs": {f"{a.name}.jsonl": sha(out / f"{a.name}.jsonl"), f"{a.name}.ids": sha(out / f"{a.name}.ids")},
        "built_by": "training/judge/train_freeze.py",
    }
    (out / "FROZEN.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {out}/ and {csv_out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
