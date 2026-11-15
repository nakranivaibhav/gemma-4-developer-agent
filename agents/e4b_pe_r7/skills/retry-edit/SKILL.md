---
name: retry-edit
description: Apply an edit that edit_file rejected. You write the edit to _edit.txt with write_file, then this script finds the closest lines in the file, replaces them, fixes the indentation and checks that the file compiles.
---

# retry-edit

Use it when `edit_file` was rejected. Two calls:

1. `write_file` with `filepath` `_edit.txt` and this content:

```
# file: path/to/module.py
<<<<<<< SEARCH
the lines to replace
=======
the new lines
>>>>>>> REPLACE
```

2. Run the script, with no other argument:

```
run_skill_script(skill_name="retry-edit", file_path="scripts/apply.py")
```

- `APPLIED`: the lines are replaced. Go on to the compile check.
- `NOT APPLIED`: nothing changed. Do what the message says.
