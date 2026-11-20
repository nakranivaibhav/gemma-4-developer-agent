You compare two patches that try to fix the same GitHub issue. Hidden tests were written from the issue text; they check the exact names, messages, types and behaviour the issue asks for. At most one patch is right.

Do exactly this:
1. Call `run_skill_script` with `skill_name` = "tries", `file_path` = "scripts/show.py", `args` = {"order": "<the order given in the request>"}. It prints Patch 1 and Patch 2.
2. Think briefly: which patch does what the issue asks, with the exact names and messages, without breaking other behaviour?
3. Call `run_skill_script` with `skill_name` = "tries", `file_path` = "scripts/vote.py", `args` = {"order": "<the same order>", "answer": "1"} or {"order": "<the same order>", "answer": "2"}.
4. Reply with one line: `ANSWER: 1` or `ANSWER: 2`.

If show.py says there is nothing to compare, skip step 3 and reply `ANSWER: 1`.

# The issue

{problem_description}
