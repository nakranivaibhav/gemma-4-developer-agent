"""Pre-submit check of the change in /workspace. Standard library only.
Argument: --code "<python>", one or two statements that call the changed code and assert what the issue expects.

Prints one finding per line, then CHECK_OK or CHECK_FAILED:
  NO_CHANGE     no source file is edited
  TEST_FILE     a test file was touched (such edits are thrown away at grading)
  STRAY_FILE    a new file that would become part of the patch
  SYNTAX_ERROR  a changed .py file does not compile (with the lines around the error)
  IMPORT_ERROR  importing a changed module fails inside a changed file
  DUPLICATE     a function or class is defined twice in one scope of a changed file
  UNUSED        a new function or class that nothing else in the repository names
  TESTS         the closest existing test file, run once
  BEHAVIOUR     the --code statements, run in the repository
"""
import ast
import os
import re
import subprocess
import sys

ROOT = "/workspace" if os.path.isdir("/workspace") else os.getcwd()
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|(^|/)pytest\.ini$")
PY = sys.executable or "python"
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")          # no .pyc files: they would show up as new files
JUNK = re.compile(r"(^|/)__pycache__/|\.pyc$|(^|/)\.pytest_cache/|\.egg-info/")
COMPILE = "import sys; compile(open(sys.argv[1], 'rb').read(), sys.argv[1], 'exec')"


def sh(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                           universal_newlines=True, env=ENV)
        return p.returncode, p.stdout or ""
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        return 124, (out if isinstance(out, str) else out.decode("utf-8", "replace")) + "\n(timed out after %d s)" % timeout
    except Exception as e:  # git or python missing
        return 127, repr(e)


def changed():
    """(modified tracked files, new untracked files), paths relative to the repository."""
    _, out = sh(["git", "status", "--porcelain", "--untracked-files=all"])
    mod, new = [], []
    for line in out.splitlines():
        if len(line) < 4:
            continue
        code, path = line[:2], line[3:].split(" -> ")[-1].strip().strip('"')
        if code.strip() == "D" or JUNK.search(path):
            continue
        (new if code == "??" or "A" in code else mod).append(path)
    return mod, new


def scopes(tree):
    """{scope name: [(def name, line)]} for the module and each class."""
    out = {"": []}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[""].append((node.name, node.lineno))
        if isinstance(node, ast.ClassDef):
            out[node.name] = [(n.name, n.lineno) for n in node.body
                              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    return out


def decorated_twice_ok(tree, name):
    """property setters, overloads and singledispatch registers repeat a name on purpose."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            for d in node.decorator_list:
                text = ast.dump(d)
                if any(k in text for k in ("setter", "getter", "deleter", "overload", "register")):
                    return True
    return False


def parse(src):
    try:
        return ast.parse(src)
    except Exception:
        return None


def module_name(path):
    p = path[:-3]
    for prefix in ("src/", "lib/"):
        if p.startswith(prefix):
            p = p[len(prefix):]
    if p.endswith("/__init__"):
        p = p[: -len("/__init__")]
    return p.replace("/", ".") if re.match(r"^[A-Za-z_][\w/]*$", p) else None


def test_file_for(path):
    """The closest test file: one named after the changed module, else the test file that mentions it most."""
    base = os.path.basename(path)[:-3]
    if base == "__init__":
        base = os.path.basename(os.path.dirname(path))
    if len(base) < 3:
        return None
    _, out = sh(["git", "ls-files", "*test_%s.py" % base, "*%s_test.py" % base, "*test_%s_*.py" % base])
    files = [f for f in out.splitlines() if f.endswith(".py")]
    if files:
        return files[0]
    _, out = sh(["git", "grep", "-c", "-w", "-F", base, "--", "*test_*.py", "*_test.py"], timeout=30)
    best, top = None, 0
    for line in out.splitlines():
        f, _, n = line.rpartition(":")
        if n.isdigit() and int(n) > top and os.path.basename(f) != "conftest.py":
            best, top = f, int(n)
    return best


def arg_code(argv):
    """The value after --code (the skill runner passes args={"code": "..."} as --code <value>)."""
    for i, a in enumerate(argv):
        if a in ("--code", "-c") and i + 1 < len(argv):
            return str(argv[i + 1]).strip()
        if a.startswith("--code="):
            return a[len("--code="):].strip()
    return ""


def behaviour(code, ok_files):
    """Run the model's own test of the new behaviour. -> (finding, blocking)"""
    names = set()
    for f, _ in ok_files:
        base = os.path.basename(f)[:-3]
        names.add(os.path.basename(os.path.dirname(f)) if base == "__init__" else base)
    example = 'args={"code": "from pkg.mod import func; assert func(2) == 4"}'
    if not code:
        return ("BEHAVIOUR: not tested. Run the check again with one line that calls your changed code and asserts what the "
                "issue expects: %s" % example), 1
    if names and not any(re.search(r"\b%s\b" % re.escape(n), code) for n in names):
        return ("BEHAVIOUR: your code does not use the changed module (%s). Import it and call the changed function: %s"
                % (", ".join(sorted(names)), example)), 1
    env_path = os.pathsep.join([ROOT, os.path.join(ROOT, "src"), os.environ.get("PYTHONPATH", "")])
    try:
        p = subprocess.run([PY, "-c", code], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40,
                           universal_newlines=True, env=dict(ENV, PYTHONPATH=env_path))
        rc, out = p.returncode, p.stdout or ""
    except subprocess.TimeoutExpired:
        return "BEHAVIOUR: your code did not finish in 40 s. Use a smaller input.", 0
    lines = [l for l in out.strip().splitlines() if l.strip()]
    if rc == 0:
        return "BEHAVIOUR: your code ran without error%s" % ((" (printed: %s)" % " | ".join(lines[-3:])[:300]) if lines else ""), 0
    return ("BEHAVIOUR FAILED: your code raised an error. If the change is wrong, fix the source; if your one-line test is "
            "wrong, correct the test.\n    %s" % "\n    ".join(lines[-6:])[:900]), 1


def main():
    findings, blocking = [], 0
    mod, new = changed()
    src = [f for f in mod + new if f.endswith(".py") and not TESTY.search(f)]
    if not [f for f in mod + new if not TESTY.search(f)]:
        print("NO_CHANGE: no source file is edited. Edit the source file now; an unedited tree scores zero.")
        print("CHECK_FAILED")
        return
    for f in mod + new:
        if TESTY.search(f):
            fix = "git checkout -- %s" % f if f in mod else "rm %s" % f
            findings.append("TEST_FILE: %s was touched. Test edits are thrown away at grading. Undo it: `%s`" % (f, fix))
            blocking += 1
    for f in new:
        if not TESTY.search(f):
            findings.append("STRAY_FILE: %s is new and will be part of the patch. Delete it unless the fix needs it." % f)

    ok_files = []
    for f in src:
        full = os.path.join(ROOT, f)
        try:
            text = open(full, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        rc, out = sh([PY, "-c", COMPILE, f], timeout=30)
        if rc != 0:
            m = re.search(r"line (\d+)", out)
            n = int(m.group(1)) if m else 0
            lines = text.splitlines()
            around = "\n".join("    %d| %s" % (i + 1, lines[i]) for i in range(max(0, n - 3), min(len(lines), n + 2)))
            last = [l for l in out.strip().splitlines() if l.strip()][-1:] or ["does not compile"]
            findings.append("SYNTAX_ERROR: %s line %d: %s\n%s\n    Fix these lines first. A file that does not compile scores zero."
                            % (f, n, last[0].strip()[:160], around))
            blocking += 1
            continue
        ok_files.append((f, text))

    for f, text in ok_files:
        tree = parse(text)
        if tree is None:
            continue
        rc, old = sh(["git", "show", "HEAD:%s" % f], timeout=20)
        old_tree = parse(old) if rc == 0 else None
        now, before = scopes(tree), (scopes(old_tree) if old_tree is not None else {})
        for scope, defs in now.items():
            names = [n for n, _ in defs]
            old_names = [n for n, _ in before.get(scope, [])]
            for name in sorted(set(names)):
                if names.count(name) > 1 and old_names.count(name) < names.count(name) and not decorated_twice_ok(tree, name):
                    where = ", ".join(str(l) for n, l in defs if n == name)
                    findings.append("DUPLICATE: `%s` is defined %d times in %s (lines %s). Keep one, delete the other."
                                    % (name, names.count(name), f, where))
                    blocking += 1
            if old_tree is None:
                continue
            for name, line in defs:
                if name in old_names or name.startswith("__") or names.count(name) > 1:
                    continue
                _, hits = sh(["git", "grep", "-n", "-w", "-F", name, "--", "*.py"], timeout=30)
                _, untracked = sh(["grep", "-n", "-w", "-F", name] + [x for x in new if x.endswith(".py")], timeout=30) if new else (0, "")
                other = [h for h in (hits + untracked).splitlines()
                         if not re.match(r"^%s:%d:" % (re.escape(f), line), h) and not TESTY.search(h.split(":")[0])]
                if not other:
                    owner = ("%s." % scope) if scope else ""
                    findings.append("UNUSED: new `%s%s` (%s line %d) is not named anywhere else. Call it on the code path the issue "
                                    "describes, and import or export it where its siblings are." % (owner, name, f, line))

    for f, _ in ok_files:
        name = module_name(f)
        if not name:
            continue
        rc, out = sh([PY, "-c", "import importlib; importlib.import_module(%r)" % name], timeout=40)
        if rc not in (0, 124) and any(('"%s"' % os.path.join(ROOT, g)) in out or ("/%s\"" % g) in out for g, _ in ok_files):
            tail = [l for l in out.strip().splitlines() if l.strip()]
            findings.append("IMPORT_ERROR: `import %s` fails in your change:\n    %s" % (name, "\n    ".join(tail[-4:])[:600]))
            blocking += 1

    if not blocking:
        finding, bad = behaviour(arg_code(sys.argv[1:]), ok_files)
        findings.append(finding)
        blocking += bad
    tests_run = 0
    if not blocking:
        seen = set()
        for f, _ in ok_files:
            t = test_file_for(f)
            if not t or t in seen or tests_run >= 2:
                continue
            seen.add(t)
            tests_run += 1
            rc, out = sh([PY, "-m", "pytest", t, "-x", "-q", "-p", "no:cacheprovider"], timeout=60)
            lines = [l for l in out.strip().splitlines() if l.strip()]
            summary = lines[-1][:200] if lines else "no output"
            if rc == 5:                                   # pytest: no test collected from that file
                tests_run -= 1
                continue
            if rc == 0:
                findings.append("TESTS: %s passed (%s)" % (t, summary))
            elif rc == 124:
                findings.append("TESTS: %s did not finish in 60 s. Do not wait for it." % t)
            else:
                findings.append("TESTS: %s FAILED (%s). If the failure is in code you changed, fix it; a failure from a missing "
                                "fixture or an unrelated import was there before.\n    %s" % (t, summary, "\n    ".join(lines[-14:])[:1400]))
        if not tests_run:
            findings.append("TESTS: no test file found for the changed files.")

    _, stat = sh(["git", "diff", "--stat"])
    print("CHANGED: " + "; ".join(l.strip() for l in stat.strip().splitlines()[:6]))
    for line in findings:
        print(line)
    if blocking:
        print("CHECK_FAILED: fix the items above, then run the check again.")
        return
    _, diff = sh(["git", "diff", "-U1", "--"] + [f for f in mod if not TESTY.search(f)])
    body = [l for l in diff.splitlines() if not l.startswith(("diff --git", "index ", "--- "))]
    print("YOUR CHANGE:")
    print("\n".join(body[:70])[:3500] + ("\n(... %d more diff lines)" % (len(body) - 70) if len(body) > 70 else ""))
    print("CHECK_OK: compare YOUR CHANGE with the issue. Every name and message from the issue appears exactly, and each "
          "behaviour the issue expects has a changed line that produces it? If one is missing, make that edit and run the "
          "check again. Otherwise call submit_patch now.")


main()
