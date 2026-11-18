"""Per sampling step of a verl run, how its tries behaved: read from each try's rows.json and ledger row.

    python -m training.verl_ext.ops.try_stats runs/rl/<run> [--steps 1-12] [--recount <model dir>] [--json out.json]

One line per step folder (tries/step_NNNN: the policy step whose prompts these tries answer). Columns:
  tries      tries with a verdict (left: tries left out for a machine reason, not in the other columns)
  solved     share with reward 1
  calls      median model calls of a try
  edit@      median model call of the first edit_file call, over the tries that edited (1-based)
  by12       share of tries whose first edit_file call came by model call 12
  noedit     share of tries without an edit_file call
  failed     refused edits (FileEditError) / edit_file calls
  masked     share of the trainable tokens the failed-edit mask left out (ext.reward.mask_failed_edits)
  stop50     share ended by the tool-call budget stop (row kaggle_call_stop)
  budget     share ended on the harness's own tool-budget error (the stop off)
  cut        share cut by the Kaggle clock
  empty      share of the unsolved tries with an empty patch
The edit columns come from the try's stats (rows.py: edit_calls, failed_edit_calls, first_edit_call), written since
2026-11-18. --recount <model dir> counts them from the captured calls for tries without them (a run from before),
with that model's tokenizer; e4b_small1's 10,000 tries take a few minutes on 16 processes.
Why: e4b_small1 (2026-11-17) collapsed by editing later each step (edit@ 5 at step 1, 30 at step 12, past the 50-call
budget from step 14), docs/fast_step.md."""
from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LEFT_IN = (None, "too_long_for_training", "nothing_to_train")     # rows.COUNTED: a verdict, nothing trained
EDIT_KEYS = ("edit_calls", "failed_edit_calls", "first_edit_call")
_TOK = {}


def recount(args: tuple[str, str]) -> dict | None:
    """The edit counts of one try from its capture (reward.edits), for a try whose rows.json has none."""
    folder, model = args
    from transformers import AutoTokenizer

    from training.rl import reward, rollouts
    if model not in _TOK:
        _TOK[model] = AutoTokenizer.from_pretrained(model)
    tok = _TOK[model]
    calls, _ = rollouts.read_capture(Path(folder) / "requests.jsonl.gz")
    calls = next(iter(calls.values()), [])
    if not calls or any("error" in c for c in calls):
        return None
    e = reward.edits(calls, tok.convert_tokens_to_ids("<|tool_call>"), tok.convert_tokens_to_ids("<|tool_response>"),
                     tok.decode)
    return {"edit_calls": len(e.calls), "failed_edit_calls": len(e.failed),
            "first_edit_call": e.calls[0] + 1 if e.calls else 0}


def read_try(folder: Path) -> dict | None:
    """One try's note and ledger row; None while it is running (no rows.json yet)."""
    note, ledger = folder / "rows.json", folder / "ledger.jsonl"
    if not note.exists():
        return None
    out = {"folder": str(folder), **json.loads(note.read_text())}
    out["row"] = json.loads(ledger.read_text().splitlines()[0]) if ledger.exists() and ledger.stat().st_size else {}
    return out


def step_line(tries: list[dict]) -> dict:
    kept = [t for t in tries if t.get("exclude") in LEFT_IN and t.get("reward") is not None]
    line = {"tries": len(kept), "left": len(tries) - len(kept)}
    if not kept:
        return line

    def share(xs):
        xs = list(xs)
        return sum(bool(x) for x in xs) / len(xs) if xs else None

    counted = [t for t in kept if all(k in (t.get("stats") or {}) for k in EDIT_KEYS)]
    st = [t["stats"] for t in counted]
    edited = [s["first_edit_call"] for s in st if s["first_edit_call"]]
    edits, failed = sum(s["edit_calls"] for s in st), sum(s["failed_edit_calls"] for s in st)
    masked = sum(t["stats"].get("failed_edit_masked", 0) for t in kept)
    trained = sum(t["stats"].get("trained_tokens", 0) for t in kept)
    unsolved = [t for t in kept if not t.get("solved")]
    line.update(
        solved=share(t.get("solved") for t in kept), calls=statistics.median(t.get("calls", 0) for t in kept),
        edit_at=statistics.median(edited) if edited else None,
        by12=share(0 < s["first_edit_call"] <= 12 for s in st), noedit=share(not s["first_edit_call"] for s in st),
        failed=failed / edits if edits else None, masked=masked / (masked + trained) if masked + trained else None,
        stop50=share(t["row"].get("kaggle_call_stop") for t in kept),
        budget=share(str(t["row"].get("harness_error") or "").startswith("Agent exceeded tool call budget")
                     and not t["row"].get("kaggle_call_stop") for t in kept),
        cut=share(t["row"].get("kaggle_cut") for t in kept),
        empty=share(not t["row"].get("patch_chars") for t in unsolved), edit_counted=len(counted))
    return line


COLS = ("tries", "left", "solved", "calls", "edit_at", "by12", "noedit", "failed", "masked", "stop50", "budget", "cut",
        "empty")
HEAD = ("tries", "left", "solved", "calls", "edit@", "by12", "noedit", "failed", "masked", "stop50", "budget", "cut",
        "empty")
PCT = {"solved", "by12", "noedit", "failed", "masked", "stop50", "budget", "cut", "empty"}


def cell(key: str, v) -> str:
    if v is None:
        return "-"
    return f"{100 * v:.0f}%" if key in PCT else f"{v:g}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="the run folder (holds tries/step_NNNN/)")
    ap.add_argument("--steps", default="", help="e.g. 1-12 or 3,6,10; default every step folder")
    ap.add_argument("--recount", default="", help="model dir: count the edits from the captures where rows.json has none")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--json", type=Path, help="also write the lines here")
    a = ap.parse_args()
    want = set()
    for part in filter(None, a.steps.split(",")):
        lo, _, hi = part.partition("-")
        want |= set(range(int(lo), int(hi or lo) + 1))
    out = {}
    print("step " + " ".join(f"{h:>7}" for h in HEAD))
    for folder in sorted((a.run / "tries").glob("step_*")):
        step = int(folder.name.split("_")[1])
        if want and step not in want:
            continue
        tries = [t for t in map(read_try, sorted(folder.iterdir())) if t]
        if a.recount:
            todo = [t for t in tries if t.get("exclude") in LEFT_IN
                    and not all(k in (t.get("stats") or {}) for k in EDIT_KEYS)]
            with ProcessPoolExecutor(a.workers) as pool:
                for t, got in zip(todo, pool.map(recount, [(t["folder"], a.recount) for t in todo], chunksize=8)):
                    if got:
                        t.setdefault("stats", {}).update(got)
        out[step] = line = step_line(tries)
        print(f"{step:>4} " + " ".join(f"{cell(k, line.get(k)):>7}" for k in COLS), flush=True)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
