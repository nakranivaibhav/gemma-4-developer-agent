"""On the VM: for tries that edited none of the gold patch's source files ("wrong file"), did the model ever see the
gold file? Counts only.
usage: envs/harness/bin/python wrong_file_diag.py <name> [<name> ...]"""
import collections as C
import json
import os
import re
import sys

tasks = {}
for f in ("data/outside/test_v4/test_v4_kaggle.jsonl", "data/outside/test_v4/test_v4_outside.jsonl"):
    for l in open(f):
        t = json.loads(l)
        tasks[t.get("id") or t.get("instance_id")] = t
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")


def files(diff):
    out = []
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            f = line[4:].strip()
            f = f[2:] if f.startswith("b/") else f
            if f != "/dev/null" and not TESTY.search(f) and f not in out:
                out.append(f)
    return out


c = C.Counter()
rank_read = []
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        t = tasks.get(r["id"])
        if not t:
            continue
        gold = files(t.get("patch"))
        try:
            mine = files(open(r["patch"]).read()) if r.get("patch") else []
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        if not gold or not mine:
            continue
        solved = bool(r.get("resolved_kaggle"))
        c["tries with a source patch"] += 1
        if set(mine) & set(gold):
            c["edited a gold file: %s" % ("solved" if solved else "unsolved")] += 1
            continue
        c["wrong file: %s" % ("solved" if solved else "unsolved")] += 1
        if solved:
            continue
        issue = t.get("problem_statement") or ""
        stems = [os.path.basename(g).rsplit(".", 1)[0] for g in gold]
        named = any(g in issue or os.path.basename(g) in issue for g in gold)
        stem_named = any(len(s) >= 4 and s != "__init__" and re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(s), issue) for s in stems)
        c["wrong file | issue names a gold file (path or file name)"] += named
        c["wrong file | issue has a gold file's module name as a word"] += stem_named and not named
        calls = []
        for s in steps:
            for tc in s.get("tool_calls") or []:
                calls.append((tc.get("function_name"), json.dumps(tc.get("arguments") or {}), json.dumps(s.get("observation") or {})))
        read = any(fn == "read_file" and any(g in a for g in gold) for fn, a, o in calls)
        tried = any(fn in ("edit_file", "write_file") and any(g in a for g in gold) for fn, a, o in calls)
        listed = any(any(g in o for g in gold) for fn, a, o in calls)
        k = ("tried to edit a gold file (rejected or reverted)" if tried else "read a gold file, edited another" if read else
             "a gold file was in a tool result, never opened" if listed else "never saw a gold file")
        c["wrong file | %s" % k] += 1
        c["wrong file | gold patch has %s" % ("1 source file" if len(gold) == 1 else "2+ source files")] += 1
        same_dir = any(os.path.dirname(m) == os.path.dirname(g) for m in mine for g in gold)
        c["wrong file | edited a file in a gold file's folder"] += same_dir
        nread = len(set(re.findall(r'"(?:filepath|file_path|path)": "([^"]+)"', " ".join(a for fn, a, o in calls if fn == "read_file"))))
        rank_read.append(nread)
        searches = sum(1 for fn, a, o in calls if fn == "run_command" and re.search(r"\b(grep|rg|find|ls)\b", a))
        c["wrong file | tries with no grep/find/ls command"] += searches == 0
for k, v in sorted(c.items()):
    print(k + ":", v)
if rank_read:
    s = sorted(rank_read)
    print("distinct files read in a wrong-file try: median %d, p75 %d" % (s[len(s) // 2], s[3 * len(s) // 4]))
