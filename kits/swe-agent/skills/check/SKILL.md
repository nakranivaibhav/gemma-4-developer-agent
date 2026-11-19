---
name: check
description: Check your fix. repro.py runs the issue's example on the original code and on your edited code and shows both outputs. tests.py runs the tests closest to your changed files and lists only the tests your edit broke.
---

# check

## repro.py: did my edit change the behaviour the issue is about?

Run it once BEFORE you edit (you see the bug) and again AFTER you edit (you see before and after side by side):

```
run_skill_script(skill_name="check", file_path="scripts/repro.py", args={"code": "from pkg.mod import parse\nprint(repr(parse('a,,b')))"})
```

- `code` is short Python built from the issue's example. `print()` the exact value, message or exception the issue talks about.
- After an edit it prints BEFORE and AFTER. `SAME output` means your edit did not touch this behaviour: the fix is in the wrong place.
- A longer script: write it to `/tmp/repro.py` with `write_file`, then `args={"file": "/tmp/repro.py"}`.

## tests.py: did my edit break existing tests?

After an edit:

```
run_skill_script(skill_name="check", file_path="scripts/tests.py", args={})
```

- It finds the test files for the source files you changed, runs them on your code and on the original code, and lists only the tests that fail BECAUSE of your edit. Tests that already failed before are not yours: ignore them.
- Optional: `args={"files": "tests/test_x.py", "k": "keyword"}`.
- Never edit a test to make it pass. Fix the source.
