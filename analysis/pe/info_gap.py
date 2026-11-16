"""On the VM: for unsolved tries, do the existing names the gold patch relies on ever reach the model?
"Existing names" of a task = identifiers (4+ chars) on the gold patch's added lines that are not on its removed lines
and that the added lines do not themselves define (def, class, assignment or loop target, parameter, import alias):
helpers, attributes, exceptions and options that already live in the repository or its libraries.
A try is binned by the existing names missing from its own patch: none missing; all missing ones were in a tool result
the model saw (or in the issue); some were never in any tool result nor in the issue. Counts only.
usage: envs/harness/bin/python info_gap.py <name> [<name> ...]"""
import builtins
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
SKIP = set(dir(builtins)) | set(keyword.kwlist) | {"self", "args", "kwargs", "None", "True", "False", "return", "__init__"}
STR = re.compile(r"""("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')""")


def parts(diff):
    """(added lines, removed lines, {file: [(first old line, last old line)]}) of the .py source part of a diff."""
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


def code_words(lines):
    out = set()
    for x in lines:
        x = STR.sub('""', x.split("#")[0])
        out.update(w for w in WORD.findall(x) if w not in SKIP)
    return out


def defined(lines):
    out = set()
    for x in lines:
        x = x.split("#")[0]
        out.update(re.findall(r"\b(?:def|class)\s+([A-Za-z_]\w*)", x))
        out.update(re.findall(r"^\s*(?:self\.)?([A-Za-z_]\w*)\s*(?::[^=]+)?=[^=]", x))
        out.update(re.findall(r"\bfor\s+([A-Za-z_]\w*)", x))
        out.update(re.findall(r"\bas\s+([A-Za-z_]\w*)", x))
        m = re.search(r"\bdef\s+\w+\((.*)", x)
        if m:
            out.update(re.findall(r"([A-Za-z_]\w*)\s*[:=,)]", m.group(1)))
        if re.match(r"^\s+[A-Za-z_]\w*\s*(?::[^=,]+)?(?:=[^=]+)?,\s*$", x):    # a parameter on its own line
            out.update(re.findall(r"^\s+([A-Za-z_]\w*)", x))
        out.update(re.findall(r"\b([A-Za-z_]\w*)=", x))                         # keyword argument or default
    return out


def near(mine, gold, pad=3):
    return any(f in gold and any(a <= d + pad and c <= b + pad for a, b in hs for c, d in gold[f]) for f, hs in mine.items())


c = C.Counter()
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        t = tasks.get(r["id"])
        if not t:
            continue
        g_add, g_rem, g_h = parts(t.get("patch"))
        try:
            diff = open(r["patch"]).read() if r.get("patch") else ""
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        m_add, _, m_h = parts(diff)
        if not m_h or not g_h:
            continue
        solved = bool(r.get("resolved_kaggle"))
        k = ("solved" if solved else "wrong file" if not set(m_h) & set(g_h) else
             "gold lines, wrong fix" if near(m_h, g_h) else "right file, other lines")
        need = code_words(g_add) - code_words(g_rem) - defined(g_add)
        c["%s | tries" % k] += 1
        if not need:
            c["%s | gold patch relies on no existing name outside its own lines" % k] += 1
            continue
        mine = code_words(m_add)
        missing = need - mine
        c["%s | existing names the gold patch relies on" % k] += len(need)
        c["%s | of those, missing from the try's patch" % k] += len(missing)
        if not missing:
            c["%s | try uses every existing name the gold patch relies on" % k] += 1
            continue
        seen_text = (t.get("problem_statement") or "") + "\n" + "\n".join(json.dumps(s.get("observation") or {}) for s in steps)
        seen_words = set(WORD.findall(seen_text))
        unseen = missing - seen_words
        c["%s | of the missing, never in a tool result nor in the issue" % k] += len(unseen)
        c["%s | %s" % (k, "every missing name was in front of the model (tool result or issue)" if not unseen else
                       "some missing names were never in front of the model" if len(unseen) < len(missing) else
                       "no missing name was ever in front of the model")] += 1
for k, v in sorted(c.items()):
    print(k + ":", v)
