"""On the VM: how long is the function around each edit of outside-lane tries? (A whole-function rewrite must reproduce
that many lines.) The file is rebuilt from the task image (base commit) plus the try's applied edits; the place of a
rejected edit is the closest block (find_block of the retry-edit skill script). Counts only.
usage: python func_size.py <apply.py> <name> [<name> ...]"""
import ast
import collections as C
import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

spec = importlib.util.spec_from_file_location("edit_rescue", sys.argv[1])
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
tasks = {}
for l in open("data/outside/test_v4/test_v4_outside.jsonl"):
    t = json.loads(l)
    tasks[t["instance_id"]] = t
INNER = ('for d in /testbed "/$R"; do if [ -d "$d/.git" ]; then cd "$d"; break; fi; done; '
         'for f in $FILES; do echo "=====FILE $f====="; git show "HEAD:$f" 2>/dev/null; done')

tries, need = [], C.defaultdict(set)
for name in sys.argv[2:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        if r["id"] not in tasks:
            continue
        try:
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        edits = []
        for s in steps:
            o = json.dumps(s.get("observation") or {})
            for x in s.get("tool_calls") or []:
                a = x.get("arguments") or {}
                if x.get("function_name") == "edit_file":
                    path = str(a.get("filepath") or "").lstrip("./")
                    rej = "error_message" in o or '"error' in o[:60]
                    edits.append((path, str(a.get("old_string") or ""), str(a.get("new_string") or ""), "rejected" if rej else "applied"))
                    if path.endswith(".py") and " " not in path:
                        need[r["id"]].add(path)
        tries.append((r["id"], edits))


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
    return tid, {k: "\n".join(v) for k, v in got.items() if v}


def enclosing(text, line):
    """Lines of the innermost function around a 1-based line, or a label."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return "file does not parse"
    best = None
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.lineno <= line <= n.end_lineno:
            size = n.end_lineno - min([n.lineno] + [d.lineno for d in n.decorator_list]) + 1
            best = size if best is None else min(best, size)
    return best if best is not None else "not inside a function (module or class level)"


def bucket(v):
    return v if isinstance(v, str) else "function of 1-15 lines" if v <= 15 else "function of 16-40 lines" if v <= 40 else \
        "function of 41-80 lines" if v <= 80 else "function of 81-150 lines" if v <= 150 else "function of 151+ lines"


with ThreadPoolExecutor(3) as ex:
    base = dict(ex.map(fetch, sorted(need)))
c = {"applied": C.Counter(), "rejected": C.Counter()}
sizes = {"applied": [], "rejected": []}
for tid, edits in tries:
    files = dict(base.get(tid, {}))
    for path, old, new, kind in edits:
        text = files.get(path)
        if text is None or not old.strip():
            continue
        if kind == "applied" and old in text:
            line = text[:text.index(old)].count("\n") + 1
            files[path] = text.replace(old, new, 1)
        else:
            found = E.find_block(text.split("\n"), E.trim_blank(old.split("\n")))
            if not found or found[0][0] < 0.5:
                c[kind]["place not found in the rebuilt file"] += 1
                continue
            line = found[0][1] + 1
        v = enclosing(text, line)
        c[kind][bucket(v)] += 1
        if not isinstance(v, str):
            sizes[kind].append(v)
for kind in ("applied", "rejected"):
    tot = sum(c[kind].values())
    print("%s edits: %d" % (kind, tot))
    for k, v in sorted(c[kind].items()):
        print("   %s: %d (%.0f%%)" % (k, v, 100 * v / max(1, tot)))
    s = sorted(sizes[kind])
    if s:
        print("   function lines: median %d, p75 %d, p90 %d" % (s[len(s) // 2], s[3 * len(s) // 4], s[9 * len(s) // 10]))
