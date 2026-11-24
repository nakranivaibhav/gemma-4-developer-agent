"""Per-try facts for the failed-group rubric, read from stored tries (read-only): the patch against the gold patch,
test counts, load errors in the test log, and what the agent did after its last applied edit.

usage: python3 training/rl/rubric/try_facts.py <tries_root> <out.jsonl> [first_step last_step]
  tries_root = runs/rl/<run>_box/tries (one folder per step, one per try: rows.json, ledger.jsonl, task.jsonl,
  patches/, test_outputs/, traces/). Excluded tries are skipped. One JSON row per try.

The code-answered rubric questions come from these fields:
  file    place_file   the patch edits a source file the gold patch edits
  loads   not load_fail (a load error in the test log and no test passes)
  target  f2p_pass / f2p_total
  old     p2p_pass / p2p_total
"""
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

LOAD_ERR = re.compile(r"SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError|ERROR collecting|"
                      r"errors? during collection|Interrupted: \d+ error")


def diff_files(diff: str) -> set[str]:
    return set(re.findall(r"^diff --git a/(\S+) b/", diff, flags=re.M))


def is_test(path: str) -> bool:
    p = path.lower()
    return "test" in p.split("/")[-1] or "/tests/" in "/" + p or "/test/" in "/" + p


def hunk_contexts(diff: str) -> set[str]:
    return {m.strip() for m in re.findall(r"^@@ [^@]+ @@ ?(.*)$", diff, flags=re.M) if m.strip()}


def is_test_cmd(args: dict) -> bool:
    x = json.dumps(args).lower()
    return "pytest" in x or "unittest" in x or "tox" in x or "manage.py test" in x


def score_facts(d: str) -> dict:
    """What the rubric score needs from one try folder, read from the files the harness and the verifier wrote
    (ledger.jsonl, task.jsonl, patches/, test_outputs/). No rows.json and no trace needed, so it also works inside
    a run, right after the try's verifier."""
    led = json.loads(open(f"{d}/ledger.jsonl").readline())
    o = led.get("outside") or {}
    task = json.loads(open(f"{d}/task.jsonl").readline())
    gold = task.get("patch") or ""
    pf = glob.glob(f"{d}/patches/*.diff")
    patch = open(pf[0], errors="replace").read() if pf else ""
    lf = glob.glob(f"{d}/test_outputs/*.log")
    log = open(lf[0], errors="replace").read() if lf else ""
    gold_src = {x for x in diff_files(gold) if not is_test(x)}
    f2p_pass, p2p_pass, p2p_total = o.get("f2p_pass") or 0, o.get("p2p_pass") or 0, o.get("p2p_total") or 0
    empty = not patch.strip()
    return dict(dir=d, task=led.get("id"), empty=empty,
                place_file=bool(gold_src & diff_files(patch)), place_func=bool(hunk_contexts(gold) & hunk_contexts(patch)),
                gold_files=len(gold_src), gold_hunks=gold.count("\n@@ "), gold_chars=len(gold),
                f2p_pass=f2p_pass, f2p_total=o.get("f2p_total") or 0, p2p_pass=p2p_pass, p2p_total=p2p_total,
                load_fail=(not empty) and bool(LOAD_ERR.search(log)) and f2p_pass == 0 and p2p_pass == 0,
                call_stop=bool(led.get("kaggle_call_stop")), cut=bool(led.get("kaggle_cut")),
                tool_calls=int(led.get("tool_calls") or 0))


def one(d: str) -> dict | None:
    name = os.path.basename(d)
    m = re.match(r".*_s\d+_([0-9a-f]+)_p(\d+)$", name)
    row = json.load(open(f"{d}/rows.json"))
    row = row[0] if isinstance(row, list) else row
    if row.get("exclude"):
        return None
    led = json.loads(open(f"{d}/ledger.jsonl").readline())
    ts = led.get("trace_stats") or {}
    task = json.loads(open(f"{d}/task.jsonl").readline())
    f = dict(step=int(os.path.basename(os.path.dirname(d))[5:]), gid=m.group(1),
             repo=task.get("repo"), text_form=task.get("text_form"), issue_chars=len(task.get("problem_statement") or ""),
             solved=bool(row.get("solved")), test_chars=len(task.get("test_patch") or ""),
             calls=ts.get("llm_calls"), submit=(ts.get("submit_patch_calls") or 0) > 0,
             blind=(row.get("stats") or {}).get("blind_retry_calls") or 0,
             refused=(row.get("stats") or {}).get("failed_edit_calls") or 0,
             budget_stop=led.get("kaggle_call_stop") is not None, **score_facts(d))
    calls = []
    for s in json.load(open(glob.glob(f"{d}/traces/*.json")[0])).get("steps", []):
        try:
            status = json.loads((s.get("observation") or {}).get("content") or "").get("status")
        except Exception:
            status = None
        calls += [(c.get("function_name"), c.get("arguments") or {}, status) for c in s.get("tool_calls") or []]
    ok_edits = [i for i, (n, a, st) in enumerate(calls) if n == "edit_file" and st == "ok"]
    after = [(a, st) for i, (n, a, st) in enumerate(calls) if ok_edits and i > ok_edits[-1] and n == "run_command"]
    f.update(n_ok_edits=len(ok_edits), ran_after=bool(after), test_after=any(is_test_cmd(a) for a, _ in after),
             edited_test=any(is_test(a.get("filepath") or "") for n, a, st in calls if n == "edit_file" and st == "ok"))
    return f


def safe(d: str) -> dict | None:
    try:
        return one(d)
    except Exception as e:                      # a broken try folder is counted, not fatal
        return {"err": f"{type(e).__name__}: {e}"[:200], "dir": d}


if __name__ == "__main__":
    root, out = sys.argv[1], sys.argv[2]
    a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 10**9)
    dirs = [os.path.dirname(f) for f in sorted(glob.glob(f"{root}/step_*/*/rows.json"))
            if a <= int(f.split("/")[-3][5:]) <= b]
    n = bad = 0
    with Pool(10) as pool, open(out, "w") as fo:
        for r in pool.imap_unordered(safe, dirs, chunksize=64):
            if r is None:
                continue
            if "err" in r:
                bad += 1
                continue
            fo.write(json.dumps(r) + "\n")
            n += 1
    print(f"tries {n}, unreadable {bad}, folders {len(dirs)}")
