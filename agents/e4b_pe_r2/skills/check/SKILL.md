---
name: check
description: Check the change before submitting. Compiles the changed files, finds new functions nothing uses, flags touched test files and stray files, runs the closest test file. Prints CHECK_OK or CHECK_FAILED.
---

# check

Run it after your last edit, with no other argument:

```
run_skill_script(skill_name="check", file_path="scripts/check.py")
```

- `CHECK_OK`: call `submit_patch`.
- `CHECK_FAILED`: fix the lines it names, then run it again.
