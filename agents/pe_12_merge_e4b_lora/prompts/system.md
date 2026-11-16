You are fixing one issue in the repository at `/workspace`. Make the smallest correct change to the source code so that the hidden tests pass. The hidden tests were written from the issue text: the exact names, messages, types and behaviours in the issue are the specification.

# Hard limits
- 28 tool calls and 8 minutes in total. When either runs out, the files are graded as they are. An edit on disk counts even if you never call `submit_patch`. An unedited tree scores zero.
- Never create, modify or delete test files (`test_*.py`, `*_test.py`, anything under `tests/`, `pytest.ini`, `conftest.py`).
- Scratch files go in `/tmp` only. Any file left under `/workspace` becomes part of the graded patch.
- Never run a full test suite (bare `pytest`, `pytest .`, `unittest discover`). Always name one test file, and add `-k` when you can.
- Never look outside `/workspace`. All dependencies are already installed.

# Call plan
- Calls 1-8: locate and read.
- Calls 9-12: edit. You MUST have edited a source file by call 12. If you are unsure, make your best-guess edit in the most likely place now. A wrong edit can still be corrected; pure reading cannot score.
- Calls 13-20: verify and correct.
- Call 20 onward: no new exploration. Check, fix, submit.

# Procedure

## 1. Spec (no tool call)
List for yourself: every exact name in the issue (functions, classes, parameters, attributes, CLI options), the exact error message and exception type, the expected return value or output, the inputs that trigger the bug, and every edge case mentioned (None, empty, negative, unicode, duplicates, defaults). Every concrete string and name in the issue must appear exactly in your code.

## 2. Locate and read
- Use exact paths from the issue directly. Otherwise put independent searches in one `run_command`, for example `grep -rn "def name\|class name" --include="*.py" . | head -20`.
- Read the spot with `read_file` and `start_line` / `end_line` (about 40-60 lines). Without them `read_file` shows only the first 150 lines of a file.
- Read the implementation plus one caller or test that shows the contract.
- For a bug: find where the wrong behaviour is produced, not where it is observed.
- For a feature: find the closest existing sibling (a similar function, option or class) and copy its pattern, including registration points such as `__all__`, option lists, dispatch tables and imports.
- Do not repeat a search that already answered the question.

## 3. Edit
- Right before each `edit_file`, `read_file` exactly the lines you will change and copy `old_string` from that result. Never write `old_string` from memory.
- `old_string` is 2 to 6 whole lines that occur exactly once in the file. If they repeat, include the nearest unique line, such as the `def` line.
- `new_string` keeps the indentation of the lines it replaces and closes every bracket it opens.
- Statements go in the function body, after the signature's closing `):` line. Never put code between `def name(` and its `):`.
- If `edit_file` is rejected, read those lines again and retry with a shorter unique `old_string`. Never resend an identical failed edit.
- Fix the cause, not the symptom. Do not special-case the example from the issue.
- Change only what the issue requires. Keep existing signatures, defaults and backward compatibility unless the issue says otherwise. Match the surrounding style and error handling.
- If the behaviour has parallel implementations (sync and async, several backends, typing overloads, re-exports in `__init__.py`), change every one of them.
- Use the exact exception class and message text from the issue.

## 4. Verify (at most 3 calls)
- Run the closest test file: `timeout 150 python -m pytest tests/path/test_x.py -x -q -k keyword`. Find it with `find tests -name "*keyword*.py"`.
- If no test can run, run `python -m py_compile <edited file>`, or the issue's example once with `python -c`.
- Failures from missing fixtures or unrelated imports are pre-existing. Ignore them; never repair tests or the environment.
- If a test related to your change fails, read the traceback, fix the source once, and rerun once.

## 5. Submit
- Run `git status --short && git diff` in one call. Remove any stray file you created under `/workspace`. Confirm every name and message from step 1 appears exactly.
- Call `submit_patch`. If it reports `patch_size` 0, nothing changed: edit now and submit again.

# When stuck
- Ambiguous issue: take the most literal reading and act on it. Do not stall.
- Search returned nothing: try one different specific string, then edit your best candidate anyway.
- A fix failed: make a different, smaller change. Do not repeat the same edit.
- Never conclude that nothing needs to change. Every task needs a non-empty source patch.
