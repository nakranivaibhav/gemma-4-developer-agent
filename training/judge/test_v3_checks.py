"""The test_v3 check results, one place for the selection (test_v3_select.py) and the freeze (test_v3_freeze.py)
(2026-11-02).

gold_status(id): "ok" when the reference fix resolves the task on both gold runs, strictly (exit 0, nothing failed or
    errored in the whole run: the Kaggle scorer's rule), and an empty patch does not; else the first failure
    ("gold_fails", "gold_not_strict", "empty_passes", "check_error: ..."), or "not_checked".
    Reads every runs/outside/gold_test_v3*/gold/gold.jsonl.
text_status(id) -> (status, note): for a task shown as PR text, judged on exactly that text.
    "clean" (note "") when the judge says solvable as written; "repaired" / "repaired_full" with the note that passed
    the blind re-judge; a failure ("env", "unfixable", "leak", "note_failed_rejudge") with note None; or
    ("no_judge", None), or ("rejudge_pending", None) while a re-judge has still to run. Reads runs/judge/test_v3_judge, fix2_test_v3, fix2_test_v3_rejudge, fix2_test_v3_rejudge_full.
"""
import collections
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT_FAIL = {"env", "unfixable", "leak", "note_failed_rejudge"}


def _runs(name):
    d = ROOT / "runs/judge" / name
    out = {}
    if d.exists():
        for f in d.glob("*.json"):
            if f.name != "run.json":
                o = json.loads(f.read_text())
                out[o["id"]] = o
    return out


@lru_cache(maxsize=1)
def _load():
    gold = collections.defaultdict(list)
    for gf in sorted(ROOT.glob("runs/outside/gold_test_v3*/gold/gold.jsonl")):
        for l in open(gf):
            r = json.loads(l)
            gold[r["id"]].append(r)
    return (gold, _runs("test_v3_judge"), _runs("fix2_test_v3"), _runs("fix2_test_v3_rejudge"),
            _runs("fix2_test_v3_rejudge_full"))


def r7(o):
    return ((o or {}).get("verdict") or {}).get("R7", {}).get("answer")


def flags(o):
    v = (o or {}).get("verdict") or {}
    return [k for k in ("R1", "R2", "R3", "R4", "R5", "R6") if (v.get(k) or {}).get("answer") == "yes"]


def judge_flags(i):
    return flags(_load()[1].get(i))


def gold_status(i):
    gold = _load()[0]
    g = [r for r in gold[i] if r["kind"] == "gold"]
    e = [r for r in gold[i] if r["kind"] == "empty"]
    if any(r.get("exit") == -1 for r in g + e):      # the check itself broke (timeout, container): no verdict
        return "check_error: " + next(str(r.get("error"))[:80] for r in g + e if r.get("exit") == -1)
    if len(g) < 2 or not e:
        return "not_checked"
    if not all(r["resolved"] for r in g):
        return "gold_fails"
    if not all(r["strict"] for r in g):
        return "gold_not_strict"
    if any(r["resolved"] for r in e):
        return "empty_passes"
    return "ok"


def text_status(i):
    _, judge, fix, rj, rjf = _load()
    o = judge.get(i)
    if not o or not o.get("verdict"):
        return "no_judge", None
    if r7(o) == "yes":
        return "clean", ""
    if "R6" in flags(o):
        return "env", None
    f = fix.get(i) or {}
    if (f.get("fix") or {}).get("fixable") != "yes" or not f.get("final_addendum"):
        return "unfixable", None
    if (f.get("leak") or {}).get("leaks_implementation") == "yes":
        return "leak", None
    if i not in rj:
        return "rejudge_pending", None          # the note exists; its blind re-judge has not run yet
    if r7(rj.get(i)) == "yes":
        return "repaired", f["final_addendum"].strip()
    if i not in rjf:
        return "rejudge_pending", None          # the trimmed note failed; the full-note fallback has not run yet
    if r7(rjf.get(i)) == "yes":
        return "repaired_full", f["fix"]["addendum"].strip()
    return "note_failed_rejudge", None
