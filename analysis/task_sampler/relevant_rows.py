"""The task rows of the judged set as one file (docs/train_set_relevant.md section 12): the file a run on the set
names as ext.tasks.outside_jsonl (tasks/relevant_judged.yaml).

  a task of train_v3      its row of data/outside/train_v3/train_v3.jsonl, copied as it is
  a written PR text       (results/written_pr_texts.jsonl) its task's issue row with the id <task>_pr, the written text
                          as problem_statement, text_form "pr", note "written" and repaired true. Nothing else changes:
                          the image, the fix and the tests are the task's own.
  a folded PR text        (results/folded_pr_texts.jsonl) a PR row of train_v3 that needs its "Requirements:" note:
                          its row with the text that has the note worked in as problem_statement, and note "folded".
                          The id stays the row's id.

usage: python3 analysis/task_sampler/relevant_rows.py     -> data/outside/relevant_judged/relevant_judged.jsonl
data/ is local only, so a new checkout builds the file with this script. The rows come out in the pool files' order
and the same bytes each time; the sha256 is printed.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POOLS = ROOT / "training/verl_ext/pools"
FILES = ("outside_train_v3_pr_relevant_fair.txt", "outside_train_v3_pr_similar.txt", "outside_train_v3_pr_hard.txt")
ROWS = ROOT / "data/outside/train_v3/train_v3.jsonl"
WRITTEN = ROOT / "results/written_pr_texts.jsonl"
FOLDED = ROOT / "results/folded_pr_texts.jsonl"
OUT = ROOT / "data/outside/relevant_judged/relevant_judged.jsonl"


def written_row(base: dict, w: dict) -> dict:
    """The issue row of a task as its PR row with the written text."""
    assert base["instance_id"] == base["base_id"] == w["base_id"] and base["text_form"] == "issue", w["id"]
    return {**base, "instance_id": w["id"], "problem_statement": w["text"], "text_form": "pr", "note": "written",
            "repaired": True}


def folded_row(row: dict, text: str) -> dict:
    """A with-note PR row with the text that has its note worked in."""
    assert row["text_form"] == "pr" and row["note"] in ("note", "full_note"), row["instance_id"]
    return {**row, "problem_statement": text, "note": "folded"}


def main():
    ids = [t for f in FILES for t in (POOLS / f).read_text().split()]
    written = {w["id"]: w for w in map(json.loads, open(WRITTEN))}
    folded = {w["id"]: w["text"] for w in map(json.loads, open(FOLDED))} if FOLDED.exists() else {}
    need = set(ids) | {w["base_id"] for w in written.values()}
    line = {}
    with open(ROWS) as fh:
        for raw in fh:
            t = json.loads(raw)["instance_id"]
            if t in need:
                line[t] = raw if raw.endswith("\n") else raw + "\n"
    assert not set(written) & set(line), "a written id is already a row of train_v3"
    assert set(written) <= set(ids), "a written text is in no pool file"
    noted = [t for t in ids if t not in written and json.loads(line[t])["note"] != "none"]
    assert set(noted) <= set(folded), f"a with-note row of the set has no folded text: {sorted(set(noted) - set(folded))[:3]}"
    out = [json.dumps(written_row(json.loads(line[written[t]["base_id"]]), written[t])) + "\n" if t in written
           else json.dumps(folded_row(json.loads(line[t]), folded[t])) + "\n" if t in noted
           else line[t] for t in ids]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(out))
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"wrote {OUT}: {len(out)} rows ({len(written)} with a written PR text, {len(noted)} with a folded note), "
          f"{OUT.stat().st_size / 2**20:.1f} MB, sha256 {sha[:16]}")


if __name__ == "__main__":
    main()
