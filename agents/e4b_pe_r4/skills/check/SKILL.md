---
name: check
description: Check the change before submitting. Runs your one-line test of the new behaviour, compiles the changed files, finds new functions nothing uses, flags touched test files and stray files, runs the closest test file. Prints CHECK_OK or CHECK_FAILED.
---

# check

Run it after your last edit, with one or two Python statements that call your changed code and assert what the issue expects:

```
run_skill_script(skill_name="check", file_path="scripts/check.py", args={"code": "from pkg.mod import func; assert func(2) == 4"})
```

- `CHECK_OK`: call `submit_patch`.
- `CHECK_FAILED`: fix what it names, then run it again.
