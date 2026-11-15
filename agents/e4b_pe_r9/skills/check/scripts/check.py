"""Static pre-submit check of the change in /workspace. Standard library only, no arguments. Runs no test and imports
nothing from the repository.

Prints one finding per line, then CHECK_OK or CHECK_FAILED:
  NO_CHANGE       no source file is edited
  TEST_FILE       a test file was touched (such edits are thrown away at grading)
  STRAY_FILE      a new file that would become part of the patch
  SYNTAX_ERROR    a changed .py file does not compile (with the lines around the error)
  UNDEFINED_NAME  the change uses a name that is defined or imported nowhere in the file (with the import to add)
  DUPLICATE       the change defines a function or class a second time in one scope
  NOT_IN_CHANGE   a line of _spec.txt (the exact strings and names the issue asks for, written there at the start of the
                  task) is in none of the changed files. It fails the check once; _spec.txt is deleted on CHECK_OK.
"""
import ast
import builtins
import os
import re
import subprocess
import sys
import typing

ROOT = "/workspace" if os.path.isdir("/workspace") else os.getcwd()
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|(^|/)pytest\.ini$")
JUNK = re.compile(r"(^|/)__pycache__/|\.pyc$|(^|/)\.pytest_cache/|\.egg-info/")
KNOWN = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__loader__", "__package__", "__path__",
                              "__class__", "__annotations__", "__dict__", "__qualname__", "__module__", "__builtins__"}
SPEC = "_spec.txt"
STDLIB = set(getattr(sys, "stdlib_module_names", ())) or {"os", "sys", "re", "json", "typing", "collections", "itertools",
                                                           "functools", "pathlib", "warnings", "datetime", "math", "logging"}


def sh(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout, universal_newlines=True)
        return p.returncode, p.stdout or ""
    except Exception:  # git missing, or it timed out
        return 127, ""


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


def undefined(tree):
    """{name: first line} of names that are read somewhere in the file and bound nowhere in it. None: cannot tell."""
    bound, used = set(KNOWN), {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load):
                used.setdefault(n.id, n.lineno)
            else:
                bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                if a.name == "*":
                    return None
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            bound.update(n.names)
        elif type(n).__name__ in ("MatchAs", "MatchStar") and getattr(n, "name", None):
            bound.add(n.name)
        elif type(n).__name__ == "MatchMapping" and getattr(n, "rest", None):
            bound.add(n.rest)
    return {k: v for k, v in used.items() if k not in bound}


def import_for(name, own_file):
    """The import line that would define the name, or ''."""
    if name in STDLIB:
        return "import %s" % name
    if name in getattr(typing, "__all__", ()):
        return "from typing import %s" % name
    _, out = sh(["git", "grep", "-n", "-E", r"^(class|def|async def) %s\b|^%s\s*(:[^=]+)?=" % (name, name), "--", "*.py"])
    for hit in out.splitlines():
        f = hit.split(":")[0]
        if f == own_file or TESTY.search(f):
            continue
        mod = re.sub(r"^(src|lib)/", "", f[:-3])
        mod = mod[:-len("/__init__")] if mod.endswith("/__init__") else mod
        if re.match(r"^[A-Za-z_][\w/]*$", mod):
            return "from %s import %s" % (mod.replace("/", "."), name)
    return ""


def scopes(tree):
    """{scope name: [(def name, line, repeats on purpose)]} for the module and each class."""
    def defs(body):
        return [(n.name, n.lineno, any(k in ast.dump(d) for d in getattr(n, "decorator_list", [])
                                       for k in ("setter", "getter", "deleter", "overload", "register")))
                for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    out = {"": defs(tree.body)}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            out[node.name] = defs(node.body)
    return out


def spec_items():
    """(lines of _spec.txt without bullets and quotes, already checked once), or (None, False) without the file."""
    try:
        lines = open(os.path.join(ROOT, SPEC), encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return None, False
    items = []
    for line in lines:
        item = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", line).strip().strip("`\"'").strip()
        if len(item) >= 3 and not item.startswith("#") and item not in items:
            items.append(item)
    return items[:25], any(l.startswith("# checked") for l in lines)


def parse(src):
    try:
        return ast.parse(src), None
    except SyntaxError as e:
        return None, e
    except ValueError as e:
        return None, SyntaxError(str(e))


def main():
    findings = []
    mod, new = changed()
    new = [f for f in new if f != SPEC]
    if not [f for f in mod + new if not TESTY.search(f)]:
        print("NO_CHANGE: no source file is edited. Edit the source file now; an unedited tree scores zero.")
        print("CHECK_FAILED")
        return
    for f in mod + new:
        if TESTY.search(f):
            fix = "git checkout -- %s" % f if f in mod else "rm %s" % f
            findings.append("TEST_FILE: %s was touched. Test edits are thrown away at grading. Undo it: `%s`" % (f, fix))
    for f in new:
        if not TESTY.search(f):
            findings.append("STRAY_FILE: %s is new and will be part of the patch. Delete it unless the fix needs it: `rm %s`" % (f, f))
    blocking = sum(1 for x in findings if x.startswith("TEST_FILE"))
    for f in [x for x in mod + new if x.endswith(".py") and not TESTY.search(x)]:
        try:
            text = open(os.path.join(ROOT, f), encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        tree, err = parse(text)
        if tree is None:
            n, lines = err.lineno or 0, text.splitlines()
            around = "\n".join("    %d| %s" % (i + 1, lines[i]) for i in range(max(0, n - 3), min(len(lines), n + 2)))
            findings.append("SYNTAX_ERROR: %s line %d: %s\n%s\n    Fix these lines first. A file that does not compile scores zero."
                            % (f, n, err.msg, around))
            blocking += 1
            continue
        rc, old = sh(["git", "show", "HEAD:%s" % f])
        old_tree = parse(old)[0] if rc == 0 else None
        now, before = undefined(tree), (undefined(old_tree) if old_tree is not None else {})
        for name, line in sorted((now or {}).items(), key=lambda kv: kv[1]):
            if before is None or name in before:
                continue
            fix = import_for(name, f)
            findings.append("UNDEFINED_NAME: `%s` is used in %s line %d but is defined or imported nowhere in that file. %s"
                            % (name, f, line, ("Add at the top of the file: `%s`" % fix) if fix else "Define it, import it, or fix the spelling."))
            blocking += 1
        old_scopes = scopes(old_tree) if old_tree is not None else {}
        for scope, defs in scopes(tree).items():
            names, old_names = [d[0] for d in defs], [d[0] for d in old_scopes.get(scope, [])]
            for name in sorted(set(names)):
                if names.count(name) > 1 and names.count(name) > old_names.count(name) and not any(d[2] for d in defs if d[0] == name):
                    where = ", ".join(str(d[1]) for d in defs if d[0] == name)
                    findings.append("DUPLICATE: `%s` is defined %d times in %s (lines %s). Keep one, delete the other."
                                    % (name, names.count(name), f, where))
                    blocking += 1
    items, checked = spec_items()
    if items:
        texts = []
        for f in mod + new:
            try:
                texts.append(open(os.path.join(ROOT, f), encoding="utf-8", errors="replace").read())
            except OSError:
                pass
        missing = [i for i in items if not any(i in t for t in texts)]
        if missing:
            findings.append("NOT_IN_CHANGE: these lines of %s are in none of the files you changed: %s. If the issue says the "
                            "code must contain them (an error message, a new name, an option), add them exactly as written."
                            % (SPEC, ", ".join("`%s`" % m[:80] for m in missing[:8])))
            if not checked:
                blocking += 1
                with open(os.path.join(ROOT, SPEC), "a", encoding="utf-8") as f:
                    f.write("\n# checked once\n")
    if not blocking and items is not None:
        os.remove(os.path.join(ROOT, SPEC))               # never part of the patch
    _, stat = sh(["git", "diff", "--stat"])
    print("CHANGED: " + "; ".join(l.strip() for l in stat.strip().splitlines()[:6]))
    for line in findings:
        print(line)
    print("CHECK_FAILED: fix the items above, then run the check again." if blocking else "CHECK_OK: call submit_patch now.")


main()
