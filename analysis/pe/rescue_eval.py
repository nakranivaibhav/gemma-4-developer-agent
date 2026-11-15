"""On the VM: replay the retry-edit skill script (apply.py: plan) on the real "old_string not found" rejections of outside-lane
tries. The file at the time of the rejection is rebuilt from the task image (base commit) plus the try's applied edits.
Counts only. usage: python rescue_eval.py <apply.py> <name> [<name> ...]"""
import collections as C
import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

spec = importlib.util.spec_from_file_location("edit_skill", sys.argv[1])
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

tasks = {}
for l in open("data/outside/test_v4/test_v4_outside.jsonl"):
    t = json.loads(l)
    tasks[t["instance_id"]] = t
SEP = "=====FILE %s====="
INNER = ('for d in /testbed "/$R"; do if [ -d "$d/.git" ]; then cd "$d"; break; fi; done; '
         'for f in $FILES; do echo "=====FILE $f====="; git show "HEAD:$f" 2>/dev/null; done')

tries = []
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
                    edits.append((path, str(a.get("old_string") or ""), str(a.get("new_string") or ""),
                                  "applied" if not rej else "notfound" if "not found" in o else "other"))
                elif x.get("function_name") in ("write_file", "run_command"):
                    edits.append((str(a.get("filepath") or a.get("command") or "")[:200], "", "", x.get("function_name")))
        if any(e[3] == "notfound" for e in edits):
            tries.append((r["id"], bool(r.get("resolved_kaggle")), edits))
need = C.defaultdict(set)
for tid, _, edits in tries:
    for path, _, _, kind in edits:
        if kind in ("applied", "notfound") and path:
            need[tid].add(path)


def fetch(tid):
    t = tasks[tid]
    files = sorted(f for f in need[tid] if " " not in f and f.endswith((".py", ".pyi", ".md", ".rst", ".txt", ".toml", ".cfg", ".json", ".yaml", ".yml")))
    cmd = ["docker", "run", "--rm", "--network", "none", "-e", "FILES=" + " ".join(files), "-e", "R=" + t["repo"].split("/")[1],
           "--entrypoint", "sh", t["docker_image"], "-c", INNER]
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
    return tid, {k: "\n".join(v[:-1] if v and v[-1] == "" else v) + "\n" for k, v in got.items() if v}


with ThreadPoolExecutor(6) as ex:
    base = dict(ex.map(fetch, sorted(need)))
c = C.Counter()
per_try = C.Counter()
for tid, solved, edits in tries:
    files = dict(base.get(tid, {}))
    drift = set()
    saved = 0
    for i, (path, old, new, kind) in enumerate(edits):
        if kind == "run_command":
            if any(w in path for w in ("sed -i", " > ", ">>", "git checkout", "git stash", "git restore", "patch ")):
                drift.update(files)                      # the shell may have changed files: stop trusting the replay
            continue
        if kind == "write_file":
            drift.add(path.lstrip("./"))
            continue
        if kind == "other":
            continue
        if path not in files:
            c["skipped: file not in the base commit (new file or not text)"] += kind == "notfound"
            continue
        if path in drift:
            c["skipped: replay of this file is not trusted"] += kind == "notfound"
            continue
        text = files[path]
        if kind == "applied":
            if old and text.count(old) >= 1:
                files[path] = text.replace(old, new, 1)
            else:
                drift.add(path)                           # the harness matched flexibly; we cannot replay it exactly
            continue
        c["not-found rejections replayed"] += 1
        if old and old in text:
            c["  old_string IS in our replayed file (replay differs from the real file)"] += 1
            continue
        old_lines, new_lines = E.trim_blank(old.split("\n")), new.split("\n")
        new_text, msg = E.plan(text, old_lines, new_lines)
        head = msg.split(":")[0]
        if new_text is None:
            c["  rescue: " + ("NOT APPLIED, two places fit" if "two places" in msg else "NOT APPLIED, same lines" if "are the same" in msg else "NOT APPLIED, exact text printed" if "closest lines" in msg
                               else "NOT APPLIED, no line matches" if "no SEARCH line" in msg else "NOT APPLIED, other")] += 1
            continue
        if path.endswith(".py") and E.compiles(new_text, path) and not E.compiles(text, path):
            c["  rescue: NOT APPLIED, would break syntax"] += 1
            continue
        c["  rescue: APPLIED"] += 1
        sc0, s0, e0 = E.find_block(text.split("\n"), old_lines)[0]
        blk = text.split("\n")[s0:e0]
        shifted = E.reindent(new_lines[:-1] if len(new_lines) > 1 and new_lines[-1] == "" else new_lines, old_lines, blk)
        c["    of them with a misquoted context line given the file's real text"] += E.keep_real_context(shifted, old_lines, blk) != shifted
        saved += 1
        # does the rescue hit the place the model went on to edit successfully?
        nxt = next((e for e in edits[i + 1:] if e[0] == path and e[3] == "applied"), None)
        if nxt is None:
            c["    no later applied edit of the file to compare with"] += 1
        else:
            sc, s, e = E.find_block(text.split("\n"), old_lines)[0]
            block = "\n".join(text.split("\n")[s:e])
            first = next((l.strip() for l in nxt[1].split("\n") if len(l.strip()) >= 6), "")
            c["    same place as the model's next applied edit" if first and first in block else
              "    a different place than the model's next applied edit"] += 1
    per_try["tries with a not-found rejection: solved=%s" % solved] += 1
    per_try["  of them with at least one rescued edit: solved=%s" % solved] += saved > 0
for k, v in c.items():
    print(k + ":", v)
for k, v in sorted(per_try.items()):
    print(k + ":", v)
