"""Run a short Python snippet that reproduces the issue on the ORIGINAL code and on YOUR EDITED code, and show both
outputs side by side, so you see whether your edit changed the behaviour the issue is about.
args: code = the Python source (for example the issue's example, plus print() of the value the issue talks about),
or file = a script file such as /tmp/repro.py."""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run_skill_script uses runpy from a temp dir
from common import PY, use_workspace_code, ROOT, clip, has_edits, new_files, on_original, opts, sh

SHOW = 1500
SNIPPET_ERRORS = ("SyntaxError", "IndentationError", "NameError", "ModuleNotFoundError", "ImportError")


def clean(code):
    """The snippet as Python: markdown fence dropped; newlines written as the two characters \\n repaired."""
    code = code.strip()
    m = re.fullmatch(r"```[a-zA-Z0-9]*\n(.*?)\n?```", code, re.S)
    if m:
        code = m.group(1)
    try:
        compile(code, "repro", "exec")
    except SyntaxError:
        if "\\n" in code:
            fixed = code.replace("\\n", "\n").replace("\\t", "\t")
            try:
                compile(fixed, "repro", "exec")
                return fixed
            except SyntaxError:
                pass
    return code


def run(code, script):
    with open(script, "w") as h:
        h.write(code)
    return sh(f"timeout 60 {PY} {script}", timeout=70)


def same(text):
    """Output with the parts that differ between two runs of the same behaviour taken out: object addresses and the
    traceback's frames (their line numbers move when a file is edited). The exception line itself stays."""
    text = re.sub(r"0x[0-9a-fA-F]{6,}", "0x?", text)
    text = re.sub(r"Traceback \(most recent call last\):\n(?:[ \t]+.*\n)+", "Traceback:\n", text)
    return text.strip()


def snippet_error(out, script):
    """The error line if the run died in the snippet's own lines with an error a broken snippet gives."""
    last = (out.strip().splitlines() or [""])[-1]
    frames = re.findall(r'^  File "([^"]+)", line \d+', out, re.M)
    if last.split(":")[0].strip() in SNIPPET_ERRORS and (not frames or frames[-1] == script):
        return last
    return ""


def main(argv):
    use_workspace_code()
    a = opts(argv)
    code = a.get("code", "")
    path = a.get("files", "").strip().strip("\"'")
    if not code.strip() and path:
        try:
            code = open(path if path.startswith("/") else os.path.join(ROOT, path)).read()
        except OSError as e:
            print(f"cannot read {path}: {e}")
            return 2
    code = clean(code)
    if not code:
        print('usage: args={"code": "<python that reproduces the issue, with print() of the result>"} '
              'or args={"file": "/tmp/repro.py"}')
        return 2
    script = os.path.join(tempfile.mkdtemp(prefix="check_"), "repro.py")
    rc_now, out_now = run(code, script)
    err = snippet_error(out_now, script)
    hint = (f"\nNOTE: the snippet stops at its own line with `{err}`. If that error is not the bug from the issue, "
            "fix the snippet (imports, names) and run it again.") if err else ""
    if rc_now == 124:
        hint += "\nNOTE: the snippet ran into the 60 s limit. Make it smaller."
    if not has_edits():
        new = new_files()
        what = (f"Your change so far only adds new files ({', '.join(new[:3])}); output with them"
                if new else "No edit on disk yet. Current (original) behaviour")
        print(f"{what}, exit {rc_now}:\n{clip(out_now, SHOW)}{hint}")
        if not new:
            print("\nRESULT: this is the behaviour before your fix. Edit the source, then run this check again "
                  "with the same code.")
        return 0
    old, warn = on_original(lambda: run(code, script))
    if old is None:
        print(f"AFTER your edit, exit {rc_now}:\n{clip(out_now, SHOW)}\n\n{warn}")
        return 0
    rc_old, out_old = old
    print(f"BEFORE your edit (original code), exit {rc_old}:\n{clip(out_old, SHOW)}\n")
    print(f"AFTER your edit, exit {rc_now}:\n{clip(out_now, SHOW)}\n")
    if warn:
        print(warn)
    if (rc_old, same(out_old)) == (rc_now, same(out_now)):
        print("RESULT: SAME output before and after. Your edit did not change this behaviour: the fix is in the wrong "
              "place or incomplete, or the snippet does not reach the code you changed. Find where this output is "
              "produced and change that." + hint)
    else:
        print("RESULT: the output CHANGED. Check that the AFTER output is exactly what the issue asks for "
              "(names, values, exception type and message)." + hint)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
