"""On the VM: for unsolved tries that touched some but not all hunks of the gold patch, would a listing of "every place
that mentions a function or class you changed" have pointed at the missed gold hunks? Patch text only: the names a try
changed are the def/class names in its hunks and in its hunk headings (the enclosing function git prints after @@);
a missed gold hunk is "reached" when its lines (context, removed, added, heading) mention one of them. Counts only.
usage: envs/harness/bin/python reach_eval.py <name> [<name> ...]"""
import collections as C
import json
import re
import sys

tasks = {}
for f in ("data/outside/test_v4/test_v4_kaggle.jsonl", "data/outside/test_v4/test_v4_outside.jsonl"):
    for l in open(f):
        t = json.loads(l)
        tasks[t.get("id") or t.get("instance_id")] = t
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
DEF = re.compile(r"\b(?:def|class)\s+([A-Za-z_]\w*)")
DUNDER = {"__init__", "__call__", "__repr__", "__str__", "__new__", "__eq__", "__hash__", "__enter__", "__exit__"}


def hunks(diff):
    """[(file, first old line, last old line, heading, every line of the hunk)] of a unified diff, tests left out."""
    out, cur, h = [], None, None
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            cur, h = (None if cur == "/dev/null" or TESTY.search(cur) else cur), None
        elif line.startswith(("--- ", "diff --git", "index ")):
            h = None
        else:
            m = HUNK.match(line)
            if m:
                h = None
                if cur:
                    a, n = int(m.group(1)), int(m.group(2) or 1)
                    h = (cur, a, a + max(n, 1) - 1, m.group(5), [])
                    out.append(h)
            elif h is not None and line[:1] in "+- ":
                h[4].append(line[1:])
    return out


def changed_names(hs):
    names = set()
    for f, a, b, head, lines in hs:
        names.update(DEF.findall(head))
        for x in lines:
            names.update(DEF.findall(x))
    return set(n for n in names if len(n) >= 4 and n not in DUNDER)


c = C.Counter()
n_names = []
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        t = tasks.get(r["id"])
        if not t or r.get("resolved_kaggle"):
            continue
        try:
            mine = hunks(open(r["patch"]).read()) if r.get("patch") else []
        except Exception:
            mine = []
        gold = hunks(t.get("patch"))
        hit = [any(m[0] == g[0] and m[1] <= g[2] + 3 and g[1] <= m[2] + 3 for m in mine) for g in gold]
        if not any(hit) or all(hit):
            continue
        names = changed_names(mine)
        n_names.append(len(names))
        missed = [g for g, h in zip(gold, hit) if not h and g[0].endswith(".py")]
        other = sum(1 for g, h in zip(gold, hit) if not h and not g[0].endswith(".py"))
        c["tries with some gold hunks touched and some missed"] += 1
        c["missed gold hunks, not .py"] += other
        if not missed:
            c["tries whose missed hunks are all outside .py files"] += 1
            continue
        reached = []
        for g in missed:
            text = g[3] + "\n" + "\n".join(g[4])
            ok = any(re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(n), text) for n in names)
            reached.append(ok)
            c["missed .py hunks"] += 1
            c["missed .py hunks that mention a function or class the try changed"] += ok
            my_files = set(m[0] for m in mine)
            c["missed .py hunks in a file the try edited"] += g[0] in my_files
            c["missed .py hunks in a file the try edited, mentioning a changed name"] += ok and g[0] in my_files
            c["missed .py hunks in another file, mentioning a changed name"] += ok and g[0] not in my_files
        b = "1-2 missed" if len(missed) <= 2 else "3+ missed"
        k = "every missed hunk mentions a changed name" if all(reached) else "some do" if any(reached) else "none does"
        c["tries, %s .py hunks: %s" % (b, k)] += 1
for k, v in sorted(c.items()):
    print(k + ":", v)
s = sorted(n_names)
if s:
    print("functions and classes a try changed: median %d, p75 %d" % (s[len(s) // 2], s[3 * len(s) // 4]))
