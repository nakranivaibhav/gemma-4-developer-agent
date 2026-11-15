"""On the VM: does a try's patch carry the names and strings that the issue text spells out and the gold patch adds?
"Spec items" of a task = string literals (6+ chars) and new identifiers (4+ chars) on the gold patch's added lines that
also occur word for word in the issue text. Counts only.
usage: envs/harness/bin/python spec_adherence.py <name> [<name> ...]"""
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
STRING = re.compile(r"""(?:"([^"\\\n]{6,})"|'([^'\\\n]{6,})')""")


def parts(diff):
    """(added lines, removed lines, {file: [(first old line, last old line)]}) of the source part of a unified diff."""
    add, rem, hs, cur = [], [], C.defaultdict(list), None
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            cur = None if cur == "/dev/null" or TESTY.search(cur) or not cur.endswith(".py") else cur
        elif line.startswith("--- "):
            continue
        elif cur:
            m = HUNK.match(line)
            if m:
                a, n = int(m.group(1)), int(m.group(2) or 1)
                hs[cur].append((a, a + max(n, 1) - 1))
            elif line[:1] == "+":
                add.append(line[1:])
            elif line[:1] == "-":
                rem.append(line[1:])
    return add, rem, hs


def near(mine, gold, pad=3):
    return any(f in gold and any(a <= d + pad and c <= b + pad for a, b in hs for c, d in gold[f]) for f, hs in mine.items())


c = C.Counter()
n_items = []
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        t = tasks.get(r["id"])
        if not t:
            continue
        issue = t.get("problem_statement") or ""
        g_add, g_rem, g_h = parts(t.get("patch"))
        names = set(w for x in g_add for w in WORD.findall(x) if not keyword.iskeyword(w)) - set(w for x in g_rem for w in WORD.findall(x))
        strings = set(a or b for x in g_add for a, b in STRING.findall(x))
        spec = [("name", w) for w in sorted(names) if re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(w), issue)]
        spec += [("string", s) for s in sorted(strings) if s in issue]
        try:
            diff = open(r["patch"]).read() if r.get("patch") else ""
        except Exception:
            diff = ""
        m_add, _, m_h = parts(diff)
        if not m_h:
            continue
        solved = bool(r.get("resolved_kaggle"))
        k = ("solved" if solved else "wrong file" if not set(m_h) & set(g_h) else
             "gold lines, wrong fix" if near(m_h, g_h) else "right file, other lines")
        text = "\n".join(m_add)
        if not spec:
            c["%s | the issue spells out nothing the gold patch adds" % k] += 1
            continue
        n_items.append(len(spec))
        missing = [(kind, s) for kind, s in spec if s not in text]
        c["%s | %s" % (k, "every spec item is in the try's patch" if not missing else
                       "some spec items missing" if len(missing) < len(spec) else "no spec item is in the try's patch")] += 1
        c["%s | spec items total" % k] += len(spec)
        c["%s | spec items missing" % k] += len(missing)
        if any(x == "string" for x, _ in spec):
            c["%s | tries where the issue spells out a string the gold patch adds: %s" % (
                k, "all of them in the try's patch" if not any(x == "string" for x, _ in missing) else "one or more missing")] += 1
        for kind in ("name", "string"):
            c["%s | missing spec %ss" % (k, kind)] += sum(1 for x, _ in missing if x == kind)
            c["%s | spec %ss" % (k, kind)] += sum(1 for x, _ in spec if x == kind)
for k, v in sorted(c.items()):
    print(k + ":", v)
if n_items:
    s = sorted(n_items)
    print("spec items per try with any: median %d, p75 %d" % (s[len(s) // 2], s[3 * len(s) // 4]))
