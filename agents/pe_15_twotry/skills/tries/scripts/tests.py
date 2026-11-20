"""Run the existing tests closest to the files you changed, and tell apart tests YOUR EDIT broke from tests that
already failed on the original code.
args (all optional): files = test files to run, space separated (default: found from your changed files);
k = a pytest -k keyword."""
import os
import re
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run_skill_script uses runpy from a temp dir
from common import PY, use_workspace_code, changed_tracked, clip, has_edits, new_files, on_original, opts, put_back, sh, snapshot

MAX_FILES = 3


def is_test(path):
    name = os.path.basename(path)
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in "/" + path or "/test/" in "/" + path


def changed_sources():
    return [f for f in changed_tracked() + new_files() if f.endswith(".py") and not is_test(f)]


def find_tests(sources):
    _, listing = sh("git ls-files -- '*.py'")
    tests = [f for f in listing.split() if is_test(f) and os.path.basename(f) != "conftest.py"]
    scored = {}
    for src in sources:
        stem = os.path.splitext(os.path.basename(src))[0]
        if stem == "__init__":
            stem = os.path.basename(os.path.dirname(src)) or stem
        for t in tests:                                   # the test file named after the module first
            if stem and stem in os.path.basename(t):
                scored[t] = scored.get(t, 0) + 10
        if stem and tests:
            _, hits = sh(f"git grep -l -w -F {shlex.quote(stem)} -- " + " ".join(shlex.quote(t) for t in tests[:2000]))
            for t in hits.split():
                scored[t] = scored.get(t, 0) + 1
    return [t for t, _ in sorted(scored.items(), key=lambda x: (-x[1], x[0]))][:MAX_FILES]


def run_tests(files, k, tb="no", limit=80):
    cmd = (f"timeout {limit} {PY} -m pytest -q -rfE --tb={tb} -p no:cacheprovider --continue-on-collection-errors "
           + " ".join(shlex.quote(f) for f in files))
    if k:
        cmd += " -k " + shlex.quote(k)
    rc, out = sh(cmd, timeout=limit + 10)
    failed = set(re.findall(r"^(?:FAILED|ERROR) (\S+)", out, re.M))
    summary = (re.findall(r"^=* ?(\d+ (?:passed|failed|errors?|skipped|xfailed|deselected)\b.*?|no tests ran.*?) ?=*$", out, re.M) or [""])[-1]
    return rc, failed, summary, out


def main(argv):
    use_workspace_code()
    a = opts(argv)
    files = a.get("files", "").split()
    if not files:
        src = changed_sources()
        if not src:
            print("No changed source file yet. Edit the source first, or pass files=<test file>.")
            return 2
        files = find_tests(src)
        if not files:
            print(f"No test file mentions {', '.join(src)}. Check the behaviour with the repro script instead.")
            return 0
    rc, now, summary, out = run_tests(files, a.get("k"))
    print(f"Ran: {' '.join(files)}\nNow: {summary or 'exit ' + str(rc)}")
    if rc == 124:
        print("The tests timed out (80 s). Pass one file and a -k keyword.")
        return 0
    if not now:
        if rc in (0, 5):
            print("RESULT: no failing test in these files." if rc == 0 else "RESULT: no test was collected.")
        else:
            print("RESULT: pytest could not run these tests (import or collection error):\n" + clip(out, 1200))
        return 0
    old = set()
    warn = ""
    if has_edits():
        before, warn = on_original(lambda: run_tests(files, a.get("k")))
        if before is None:
            print(f"{warn}\nFailing now (not compared with the original code):\n  " + "\n  ".join(sorted(now)[:10]))
            return 0
        rc0, old, summary0, _ = before
        print(f"Before your edit: {summary0 or 'exit ' + str(rc0)}")
    new = sorted(now - old)
    pre = sorted(now & old)
    if warn:
        print(warn)
    if pre:
        print(f"Already failing or erroring before your edit (not your fault, ignore): {len(pre)}")
    flaky = []
    if new:                                               # run them once more: a test that passes now is flaky
        rc2, again, _, detail = run_tests(new[:10], None, tb="short", limit=40)
        if rc2 != 124:
            flaky = [t for t in new[:10] if t not in again]
            new = [t for t in new if t not in flaky]
    if flaky:
        print(f"Failed once but passed when run again (flaky, ignore): {len(flaky)}")
    if new:
        print(f"RESULT: {len(new)} test(s) FAIL or ERROR because of your edit:")
        for t in new[:10]:
            print("  " + t)
        print("\nShort tracebacks:\n" + clip(detail, 1500))
        print("\nFix the source so these pass again. Do not edit the tests.")
    else:
        print("RESULT: your edit broke no test here (every failure was already there before, or is flaky).")
    return 0


if __name__ == "__main__":
    snap = snapshot()
    try:
        code = main(sys.argv[1:])
    finally:
        put_back(snap)
    sys.exit(code)
