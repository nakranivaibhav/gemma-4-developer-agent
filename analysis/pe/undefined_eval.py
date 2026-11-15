"""On the VM: how many patches of outside-lane tries use a name that is bound nowhere in the file (a NameError at run
time that py_compile does not see)? Files come from the task image (base commit); the try's patch is applied here.
Counts only. usage: envs/harness/bin/python undefined_eval.py <name> [<name> ...]"""
import ast
import builtins
import collections as C
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

tasks = {}
for l in open("data/outside/test_v4/test_v4_outside.jsonl"):
    t = json.loads(l)
    tasks[t["instance_id"]] = t
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
KNOWN = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__loader__", "__package__", "__path__",
                              "__class__", "__annotations__", "__dict__", "__qualname__", "__module__", "__builtins__"}
INNER = ('for d in /testbed "/$R"; do if [ -d "$d/.git" ]; then cd "$d"; break; fi; done; '
         'for f in $FILES; do echo "=====FILE $f====="; git show "HEAD:$f" 2>/dev/null; done')


def undefined(src):
    """{name: first line} of names that are read somewhere in the file and bound nowhere in it. None: cannot tell."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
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


def split(diff):
    """{file: [(first old line, old count, new lines)]} of a unified diff."""
    out, cur, h = C.defaultdict(list), None, None
    for line in (diff or "").split("\n"):
        if line.startswith("+++ "):
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            cur, h = (None if cur == "/dev/null" else cur), None
        elif line.startswith(("--- ", "diff --git", "index ")):
            h = None
        else:
            m = HUNK.match(line)
            if m:
                h = None
                if cur:
                    h = [int(m.group(1)), int(m.group(2) or 1), []]
                    out[cur].append(h)
            elif h is not None and line[:1] in ("+", " "):
                h[2].append(line[1:])
            elif h is not None and line == "":
                h[2].append("")
    return out


def apply(text, hs):
    lines = text.split("\n")
    for start, count, new in sorted(hs, reverse=True):
        at = start - 1 if count else start
        lines[at:at + count] = new
    return "\n".join(lines)


tries, need = [], C.defaultdict(set)
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        if r["id"] not in tasks or not r.get("patch"):
            continue
        try:
            d = split(open(r["patch"]).read())
        except Exception:
            continue
        d = {f: h for f, h in d.items() if f.endswith(".py") and not TESTY.search(f) and " " not in f}
        if d:
            tries.append((r["id"], bool(r.get("resolved_kaggle")), d))
            need[r["id"]].update(d)


def fetch(tid):
    t = tasks[tid]
    cmd = ["docker", "run", "--rm", "--network", "none", "-e", "FILES=" + " ".join(sorted(need[tid])),
           "-e", "R=" + t["repo"].split("/")[1], "--entrypoint", "sh", t["docker_image"], "-c", INNER]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=300).stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return tid, {}
    got, cur = {}, None
    for line in out.split("\n"):
        if line.startswith("=====FILE ") and line.endswith("====="):
            cur = line[10:-5]
            got[cur] = []
        elif cur is not None:
            got[cur].append(line)
    return tid, {k: "\n".join(v[:-1] if v and v[-1] == "" else v) for k, v in got.items()}


with ThreadPoolExecutor(3) as ex:
    base = dict(ex.map(fetch, sorted(need)))
c = C.Counter()
for tid, solved, d in tries:
    tag = "solved" if solved else "unsolved"
    c["tries with a source patch: " + tag] += 1
    new_names, broken, unknown = 0, False, False
    for f, hs in d.items():
        before = base.get(tid, {}).get(f)
        if before is None:
            unknown = True                                # a new file, or not in the base commit
            continue
        after = apply(before, hs)
        ub, ua = undefined(before), undefined(after)
        if ua is None and ub is not None:
            try:
                ast.parse(after)
                unknown = True
            except SyntaxError:
                broken = True
            continue
        if ua is None or ub is None:
            unknown = True
            continue
        new_names += len(set(ua) - set(ub))
    c["  patched file does not parse: " + tag] += broken
    c["  uses a name bound nowhere in the file (new with the patch): " + tag] += new_names > 0 and not broken
    c["  a file could not be judged (new file, star import): " + tag] += unknown and not broken and not new_names
for k, v in sorted(c.items()):
    print(k + ":", v)
