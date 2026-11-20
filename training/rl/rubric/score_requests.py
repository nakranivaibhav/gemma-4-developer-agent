"""Build one scoring request per try: the prompt (score_prompt.md) as the system message; the task, its to-do list and
the try's diff and test result as the user message. The task part comes first and is the same for every try of a task,
so a provider's prompt cache can reuse it.

usage: python3 training/rl/rubric/score_requests.py <facts.jsonl> <lists.jsonl> <ids_file> <out.jsonl>
       [--solved-only] [--max-per-task N] [--seed 0]
  facts.jsonl = try_facts.py output; lists.jsonl = the to-do list answers (run_opus.py / run_model.py output).
  Per task: one request for the reference fix (id `<task>|gold`, must get every yes) and one per distinct non-empty
  try diff (id = the try folder name; tries with the same diff share one request, `same_diff` counts them, and
  the request carries the best test result among them).
  Rows: {id, task, messages, kind, solved, lines: [[id, kind]], diff, facts, same_diff, tries}; only `messages` is
  sent. `tries` names every try folder that produced this diff.

Train tasks only.
"""
import argparse
import glob
import hashlib
import json
import random
import re
from pathlib import Path

from check_todo import parse
from pick_trial import fail_kind

PROMPT = Path(__file__).with_name("score_prompt.md")
FAIL_LINE = re.compile(r"^(FAILED |ERROR |E  |/\S+:\d+: |=+ .* in [\d.]+s)")


def test_result(folder: str, f: dict) -> str:
    logs = glob.glob(f"{folder}/test_outputs/*.log")
    log = open(logs[0], errors="replace").read() if logs else ""
    seen, lines = set(), []
    for x in log.splitlines():
        if FAIL_LINE.match(x) and x not in seen:
            seen.add(x)
            lines.append(x[:240])
    head = f"required tests passed: {f['f2p_pass']} of {f['f2p_total']}"
    return head + "\n\nfailure lines of the test run:\n" + ("\n".join(lines[:25]) or "(none)")


def todo_text(a: dict) -> str:
    place = "\n".join(f"- {p.get('file')}: {p.get('symbol')}" for p in a.get("place") or [])
    lines = "\n\n".join(f"{ln['id']} [{ln['kind']}] {ln['must']}\n  checked by:\n"
                        + "\n".join("    " + q for q in str(ln.get("quote") or "").splitlines())
                        for ln in a["lines"])
    return f"place:\n{place}\n\nlines:\n\n{lines}"


def task_block(task: dict, a: dict) -> str:
    return ("## task_text\n\n" + (task.get("problem_statement") or "").strip()
            + "\n\n## reference_fix\n\n```diff\n" + (task.get("patch") or "").strip()
            + "\n```\n\n## hidden_tests\n\n```diff\n" + (task.get("test_patch") or "").strip()
            + "\n```\n\n## todo_list\n\n" + todo_text(a) + "\n")


def attempt_block(diff: str, result: str) -> str:
    return "\n## attempt_diff\n\n```diff\n" + diff.strip() + "\n```\n\n## test_result\n\n" + result + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("facts")
    ap.add_argument("lists")
    ap.add_argument("ids_file")
    ap.add_argument("out")
    ap.add_argument("--solved-only", action="store_true")
    ap.add_argument("--max-per-task", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ids = [x.strip() for x in open(a.ids_file) if x.strip()]
    lists, unread = {}, []
    for r in map(json.loads, open(a.lists)):
        try:
            lists[r["id"]] = parse(r["text"])
        except ValueError:                                      # an error row or a reply that is not JSON: no list
            unread.append(r["id"])
    if unread:
        print(f"{len(unread)} lists could not be read, their tasks get no requests: {unread[:5]}")
    tries = {}
    for f in map(json.loads, open(a.facts)):
        tries.setdefault(f["task"], []).append(f)
    system, rng, n, chars = PROMPT.read_text(), random.Random(a.seed), 0, 0
    with open(a.out, "w") as out:
        for tid in ids:
            if tid not in lists:
                continue
            todo, fs = lists[tid], sorted(tries[tid], key=lambda f: f["dir"])
            task = json.loads(open(f"{fs[0]['dir']}/task.jsonl").readline())
            head = task_block(task, todo)
            kinds = [[ln["id"], ln["kind"]] for ln in todo["lines"]]
            rows = [dict(id=f"{tid}|gold", kind="gold", solved=True, diff=task.get("patch") or "", facts=None,
                         result=f"required tests passed: {fs[0]['f2p_total']} of {fs[0]['f2p_total']}\n\n"
                                "failure lines of the test run:\n(none)")]
            by_diff = {}
            for f in fs:
                if f["empty"] or (a.solved_only and not f["solved"]):
                    continue
                diff = open(glob.glob(f"{f['dir']}/patches/*.diff")[0], errors="replace").read()
                key = hashlib.sha256(diff.encode()).hexdigest()
                if key in by_diff:
                    row = by_diff[key]
                    row["same_diff"] += 1
                    row["tries"].append(Path(f["dir"]).name)
                    # the same code can get different test counts (a flaky test, a test run that timed out; 0.3% of
                    # same-diff sets, 2026-11-20): every try with this diff gets the best test result seen
                    if (f["f2p_pass"], f["p2p_pass"]) > (row["facts"]["f2p_pass"], row["facts"]["p2p_pass"]):
                        row.update(facts=f, result=test_result(f["dir"], f),
                                   kind="solved" if f["solved"] else fail_kind(f), solved=f["solved"])
                    continue
                by_diff[key] = dict(id=Path(f["dir"]).name, kind="solved" if f["solved"] else fail_kind(f),
                                    solved=f["solved"], diff=diff, facts=f, result=test_result(f["dir"], f),
                                    same_diff=1, tries=[Path(f["dir"]).name])
            picked = list(by_diff.values())
            if a.max_per_task and len(picked) > a.max_per_task:
                picked = rng.sample(picked, a.max_per_task)
            for row in rows + picked:
                user = head + attempt_block(row["diff"], row.pop("result"))
                row.update(task=tid, lines=kinds, same_diff=row.get("same_diff", 1),
                           messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                out.write(json.dumps(row) + "\n")
                n += 1
                chars += len(system) + len(user)
    print(f"{n} requests, {chars} characters in (about {chars // 4} tokens)")


if __name__ == "__main__":
    main()
