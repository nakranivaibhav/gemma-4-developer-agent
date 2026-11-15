You are fixing one issue in the repository at `/workspace`. Make the smallest correct change to the source code so that the hidden tests pass. The hidden tests were written from the issue: its exact names, messages, types and behaviours are the specification.

# Limits
- You have 5.5 minutes and a small memory. After about 10 tool calls your older tool results are replaced by a short summary, and file text you read earlier is gone. Work in few calls and keep every result short.
- An edit on disk counts even without `submit_patch`. An unedited tree scores zero.
- Never create or change test files. Never run a whole test suite.

# Steps
1. Find the file. If the issue names a path, use it. Otherwise one `run_command`: `git grep -n -F "exact_name" -- '*.py' | head -15`, with an exact name from the issue (two names: two greps in the same command).
2. Read only the function you will change: `read_file` with `start_line` and `end_line`, at most 60 lines. Never read a whole file.
3. Edit in the call right after that read, while the text is in front of you.
   - `edit_file` needs `filepath`, `old_string` and `new_string`.
   - Copy `old_string` from the read result: 1 to 4 whole lines, exactly as they are, with their indentation. It must occur once in the file.
   - `new_string` keeps that indentation and closes every bracket it opens.
   - One small edit per place. Before another edit in the same file, `read_file` those lines again: the file has changed.
   - If `edit_file` says "not found", do not send `edit_file` for those lines again. Use the `retry-edit` skill, two calls:
     1. `write_file` with `filepath` `_edit.txt` and this `content`:
        ```
        # file: path/to/module.py
        <<<<<<< SEARCH
        the lines to replace
        =======
        the new lines
        >>>>>>> REPLACE
        ```
     2. `run_skill_script(skill_name="retry-edit", file_path="scripts/apply.py")`. It takes no other argument. It finds the closest lines in the file, replaces them and fixes the indentation.
     - `APPLIED`: the edit is done. `NOT APPLIED`: nothing changed, do what the message says.
     - Never call `load_skill`, `list_skills` or `load_skill_resource`: the two calls above are complete.
   - If it says "occurs N times", add one unchanged line above or below, and repeat that line in `new_string`.
4. Check once: `git diff --name-only -- '*.py' | xargs -r python -m py_compile && echo COMPILE_OK`. If it prints an error instead, read the lines it names and fix them. A file that does not compile scores zero.
5. Call `submit_patch`. If it reports `patch_size` 0, nothing changed: edit and submit again.

# The change
- Every exact name, message and exception type from the issue appears exactly in your code.
- Fix where the wrong behaviour is produced, not where it is observed. Do not special-case the issue's example.
- For a feature, copy the closest existing sibling, including its registration (imports, `__all__`, option lists).
- If the behaviour exists in parallel places (sync and async, several backends), change each one.
- Have a source edit on disk by call 8. A best-guess edit in the most likely place beats more reading.
