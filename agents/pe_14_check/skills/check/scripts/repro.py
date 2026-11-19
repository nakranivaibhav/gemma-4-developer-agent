"""Run a short Python snippet that reproduces the issue on the ORIGINAL code and on YOUR EDITED code, and show both
outputs side by side, so you see whether your edit changed the behaviour the issue is about.
args: code = the Python source (for example the issue's example, plus print() of the value the issue talks about)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run_skill_script uses runpy from a temp dir
from common import PY, ROOT, clip, has_edits, on_original, opts, sh

SHOW = 1500


def run(code):
    open("/tmp/check_repro.py", "w").write(code)
    return sh(f"timeout 60 {PY} /tmp/check_repro.py", timeout=70)


def main(argv):
    a = opts(argv)
    code = a.get("code", "").strip()
    path = a.get("files", "").strip().strip("\"'")      # or a script file, e.g. one written to /tmp
    if not code and path:
        try:
            code = open(path if path.startswith("/") else ROOT + "/" + path).read()
        except OSError as e:
            print(f"cannot read {path}: {e}")
            return 2
    if not code:
        print('usage: args={"code": "<python that reproduces the issue, with print() of the result>"} or args={"file": "/tmp/repro.py"}')
        return 2
    rc_now, out_now = run(code)
    if not has_edits():
        print(f"No edit on disk yet. Current (original) behaviour, exit {rc_now}:\n{clip(out_now, SHOW)}")
        print("\nRESULT: this is the bug as it stands. Edit the source, then run this check again with the same code.")
        return 0
    (rc_old, out_old), warn = on_original(lambda: run(code))
    print(f"BEFORE your edit (original code), exit {rc_old}:\n{clip(out_old, SHOW)}\n")
    print(f"AFTER your edit, exit {rc_now}:\n{clip(out_now, SHOW)}\n")
    if warn:
        print(warn)
    if (rc_old, out_old.strip()) == (rc_now, out_now.strip()):
        print("RESULT: SAME output before and after. Your edit did not change this behaviour: the fix is in the wrong "
              "place or incomplete. Find where this output is produced and change that.")
    else:
        print("RESULT: the output CHANGED. Check that the AFTER output is exactly what the issue asks for "
              "(names, values, exception type and message).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
