"""On the VM: for unsolved tries that touched some but not all places of the gold patch, what the missed gold hunks are
(same file or another, imports, new code, duplicated code, a name the touched hunks introduce). Counts only.
usage: envs/harness/bin/python missed_hunks.py <name> [<name> ...]"""
import collections as C
import json
import keyword
import re
import sys

tasks = {}
for f in ("data/outside/test_v4/test_v4_kaggle.jsonl", "data/outside/test_v4/test_v4_outside.jsonl"):
    for l in open(f):
        t = json.loads(l)
        tasks[t.get("id") or t.get("instance_id")] = t
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


def hunks(diff):
    """[(file, first old line, last old line, removed lines, added lines)] of a unified diff, test files left out."""
    out, cur, h = [], None, None
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            cur = None if cur == "/dev/null" or TESTY.search(cur) else cur
            h = None
        elif line.startswith("--- "):
            h = None
        else:
            m = HUNK.match(line)
            if m:
                h = None
                if cur:
                    a, n = int(m.group(1)), int(m.group(2) or 1)
                    h = (cur, a, a + max(n, 1) - 1, [], [])
                    out.append(h)
            elif h is not None and line[:1] == "-":
                h[3].append(line[1:].strip())
            elif h is not None and line[:1] == "+":
                h[4].append(line[1:].strip())
    return out


def words(lines):
    return set(w for l in lines for w in WORD.findall(l) if not keyword.iskeyword(w))


c, per_try = C.Counter(), C.Counter()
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
        hit = [any(f == g[0] and a <= g[2] + 3 and g[1] <= b + 3 for f, a, b, _, _ in mine) for g in gold]
        if not any(hit) or all(hit):
            continue
        per_try["tries with some gold hunks touched and some missed"] += 1
        touched = [g for g, h in zip(gold, hit) if h]
        t_files = set(g[0] for g in touched)
        t_removed = set(x for g in touched for x in g[3] if len(x) >= 12)
        new_names = words(x for g in touched for x in g[4]) - words(x for g in touched for x in g[3])
        my_files = set(m[0] for m in mine)
        kinds_try = set()
        for g, h in zip(gold, hit):
            if h:
                continue
            f, _, _, rem, add = g
            code = [x for x in rem + add if x and not x.startswith("#")]
            where = "same file as a touched hunk" if f in t_files else "a file the try edited elsewhere" if f in my_files else "a file the try never edited"
            c["missed hunk is in: " + where] += 1
            if not f.endswith(".py"):
                k = "not a .py file (docs, config, stubs)"
            elif code and all(re.match(r"(from\s+\S+\s+import|import\s)", x) or x in ("(", ")") or re.match(r"^[\w.]+,?$", x) for x in code):
                k = "imports only"
            elif any(x in t_removed for x in rem):
                k = "removes the same line text as a touched hunk (duplicated code)"
            elif words(add) & new_names:
                k = "uses a name that the touched hunks introduce (wiring)"
            elif not [x for x in rem if x]:
                k = "only adds lines (new code, no name shared with the touched hunks)"
            else:
                k = "changes existing lines (no name shared with the touched hunks)"
            c["missed hunk: " + k] += 1
            kinds_try.add(k)
        n_miss = hit.count(False)
        b = "1" if n_miss == 1 else "2" if n_miss == 2 else "3-5" if n_miss <= 5 else "6+"
        per_try["tries by missed gold hunks: %s" % b] += 1
        if n_miss <= 2:
            for k in kinds_try:
                per_try["  1-2 missed, kind: " + k] += 1
            per_try["  1-2 missed, all in files the try edited"] += all(g[0] in my_files for g, h in zip(gold, hit) if not h)
        for k in kinds_try:
            per_try["tries with a missed hunk of kind: " + k] += 1
        per_try["tries where every missed hunk is imports, non-.py or wiring"] += all(
            k.startswith(("imports", "not a .py", "uses a name")) for k in kinds_try)
for k, v in sorted(per_try.items()):
    print(k + ":", v)
tot = sum(v for k, v in c.items() if k.startswith("missed hunk: "))
for k, v in c.most_common():
    print("   %s: %d (%.0f%%)" % (k, v, 100 * v / max(1, tot)))
