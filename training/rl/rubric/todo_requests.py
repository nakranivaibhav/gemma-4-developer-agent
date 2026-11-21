"""Build one to-do-list request per task: the prompt (todo_prompt.md) as the system message and the task's texts
as the user message. Texts only: no repository, no tries.

usage: python3 training/rl/rubric/todo_requests.py <facts.jsonl | tasks.jsonl> <ids_file> <out.jsonl>
  facts.jsonl = try_facts.py output (used to find a stored try folder, whose task.jsonl holds the task), or a task
  file whose rows carry instance_id (e.g. data/outside/train_v4/train_v4.jsonl), for tasks no run has tried yet.
  One row per task: {id, messages, gold_files, test_patch, required_tests, chars}; the last four are for check_todo.py
  and for cost estimates, they are not sent.

Train tasks only: the reference fix and the hidden tests of a test task must never be sent anywhere.
"""
import ast
import json
import sys
from pathlib import Path

from try_facts import diff_files, is_test

PROMPT = Path(__file__).with_name("todo_prompt.md")


def user_message(task: dict, required: list[str]) -> str:
    return ("## task_text\n\n" + (task.get("problem_statement") or "").strip()
            + "\n\n## reference_fix\n\n```diff\n" + (task.get("patch") or "").strip()
            + "\n```\n\n## hidden_tests\n\n```diff\n" + (task.get("test_patch") or "").strip()
            + "\n```\n\n## required_tests\n\n" + "\n".join(f"- {t}" for t in required) + "\n")


def main() -> None:
    facts, ids_file, out = sys.argv[1:4]
    ids = [x.strip() for x in open(ids_file) if x.strip()]
    rows = {}                                                   # task id -> the task row
    for line in open(facts):
        r = json.loads(line)
        if "instance_id" in r:                                  # a task file: the row itself
            rows[r["instance_id"]] = r
        elif r["task"] in ids and r["task"] not in rows:        # try facts: the task row stored with a try
            rows[r["task"]] = json.loads(open(f"{r['dir']}/task.jsonl").readline())
    system = PROMPT.read_text()
    total = 0
    with open(out, "w") as f:
        for tid in ids:
            task = rows[tid]
            required = task["FAIL_TO_PASS"]
            required = ast.literal_eval(required) if isinstance(required, str) else list(required)
            user = user_message(task, required)
            total += len(system) + len(user)
            f.write(json.dumps(dict(
                id=tid, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                gold_files=sorted(x for x in diff_files(task.get("patch") or "") if not is_test(x)),
                test_patch=task.get("test_patch") or "", required_tests=required, chars=len(user))) + "\n")
    print(f"{len(ids)} requests, {total} characters in (about {total // 4} tokens)")


if __name__ == "__main__":
    main()
