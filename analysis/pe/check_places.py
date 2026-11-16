"""Static pre-submit check of the change in /workspace. Standard library only, no arguments. Runs no test and imports
nothing from the repository.

Prints one finding per line, then CHECK_OK or CHECK_FAILED:
  NO_CHANGE       no source file is edited
  TEST_FILE       a test file was touched (such edits are thrown away at grading)
  STRAY_FILE      a new file that would become part of the patch
  SYNTAX_ERROR    a changed .py file does not compile (with the lines around the error)
  UNDEFINED_NAME  the change uses a name that is defined or imported nowhere in the file (with the import to add)
  DUPLICATE       the change defines a function or class a second time in one scope
  OTHER_PLACES    a function the change touches is also defined somewhere else (a sibling class, a sync/async twin,
                  another backend), or its parameters changed and it has callers. It fails the check once.
"""
import ast
import builtins
import os
import re
import subprocess
import sys
import tempfile
import typing

ROOT = "/workspace" if os.path.isdir("/workspace") else os.getcwd()
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|(^|/)pytest\.ini$")
JUNK = re.compile(r"(^|/)__pycache__/|\.pyc$|(^|/)\.pytest_cache/|\.egg-info/")
KNOWN = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__loader__", "__package__", "__path__",
                              "__class__", "__annotations__", "__dict__", "__qualname__", "__module__", "__builtins__"}
SEEN = os.path.join(tempfile.gettempdir(), "_check_other_places")   # outside the repository: never part of the patch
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


def functions(tree):
    """[(name, first line, last line, text of its parameters)] of the module's functions and its classes' methods."""
    out = []
    for node in tree.body:
        for n in ([node] if not isinstance(node, ast.ClassDef) else node.body):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                last = getattr(n, "end_lineno", None) or max(getattr(x, "lineno", n.lineno) for x in ast.walk(n))
                first = min([n.lineno] + [d.lineno for d in n.decorator_list])
                out.append((n.name, first, last, ast.dump(n.args), n.lineno))
    return out


def changed_lines(f):
    """Line numbers of the current file that the change added or rewrote (for a pure deletion: the line before it)."""
    _, out = sh(["git", "diff", "-U0", "HEAD", "--", f])
    lines = set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, count = int(m.group(1)), int(m.group(2) or 1)
        lines.update(range(start, start + max(count, 1)))
    return lines


def other_places(trees):
    """Findings for functions the change touches: other definitions of the same name, and callers when the parameters
    changed. trees: {file: (tree now, tree at HEAD or None)}."""
    touched, mine = [], set()
    for f, (tree, old_tree) in trees.items():
        lines = changed_lines(f)
        old = dict((x[0], x[3]) for x in functions(old_tree)) if old_tree is not None else {}
        for name, first, last, params, def_line in functions(tree):
            if lines & set(range(first, last + 1)):
                mine.add((f, name))
                if len(name) >= 4 and not name.startswith("__") and name in old:
                    touched.append((f, name, def_line, old[name] != params))
    out = []
    for f, name, def_line, new_params in touched:
        _, hits = sh(["git", "grep", "-n", "-E", r"^\s*(async\s+)?def %s\(" % name, "--", "*.py"])
        twins = []
        for hit in hits.splitlines():
            g, n = hit.split(":")[0], hit.split(":")[1]
            if not TESTY.search(g) and (g, name) not in mine and not (g == f and n == str(def_line)):
                twins.append("%s:%s" % (g, n))
        if 0 < len(twins) <= 6:
            out.append("OTHER_PLACES: you changed `%s` in %s. A function with this name is also defined at %s. If the issue "
                       "applies there too, make the same change there." % (name, f, ", ".join(twins)))
        if new_params:
            _, hits = sh(["git", "grep", "-n", "-E", r"(^|[^A-Za-z0-9_])%s\(" % name, "--", "*.py"])
            calls = ["%s:%s" % (h.split(":")[0], h.split(":")[1]) for h in hits.splitlines()
                     if not TESTY.search(h.split(":")[0]) and not re.search(r"\bdef\s+%s\(" % name, h)]
            if 0 < len(calls) <= 12:
                out.append("OTHER_PLACES: you changed the parameters of `%s` in %s. It is called at %s. Update every call "
                           "that needs the new parameters." % (name, f, ", ".join(calls[:8]) + (" and %d more" % (len(calls) - 8) if len(calls) > 8 else "")))
    return out[:4]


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
    trees = {}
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
        trees[f] = (tree, old_tree)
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
    places = other_places(trees)
    if places:
        findings.extend(places)
        note = "\n".join(places)
        try:
            seen = open(SEEN).read()
        except OSError:
            seen = None
        if seen != note:                                      # new information: fail once, then it is only a note
            try:
                with open(SEEN, "w") as fh:
                    fh.write(note)
                blocking += 1
            except OSError:
                pass
    _, stat = sh(["git", "diff", "--stat"])
    print("CHANGED: " + "; ".join(l.strip() for l in stat.strip().splitlines()[:6]))
    for line in findings:
        print(line)
    print("CHECK_FAILED: fix the items above, then run the check again." if blocking else "CHECK_OK: call submit_patch now.")


main()
