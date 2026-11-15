"""On the VM: where unsolved tries fail, against the gold patch: no patch, wrong file, right file but other lines, or the
gold lines themselves with a wrong fix. Split by whether the task was solved in another try. Counts only.
usage: envs/harness/bin/python fail_bins.py <name> [<name> ...]"""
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
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def hunks(diff):
    """{file: [(first old line, last old line)]} of a unified diff, test files left out."""
    out, cur = C.defaultdict(list), None
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            cur = None if cur == "/dev/null" or TESTY.search(cur) else cur
        else:
            m = HUNK.match(line)
            if m and cur:
                a, n = int(m.group(1)), int(m.group(2) or 1)
                out[cur].append((a, a + max(n, 1) - 1))
    return out


def near(mine, gold, pad=3):
    return any(f in gold and any(a <= d + pad and c <= b + pad for a, b in hs for c, d in gold[f]) for f, hs in mine.items())


by = C.defaultdict(list)
cover = C.Counter()
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        t = tasks.get(r["id"])
        if not t:
            continue
        try:
            diff = open(r["patch"]).read() if r.get("patch") else ""
        except Exception:
            diff = ""
        gold, mine = hunks(t.get("patch")), hunks(diff)
        solved = bool(r.get("resolved_kaggle"))
        k = ("solved" if solved else "no source patch" if not mine else "wrong file" if not set(mine) & set(gold) else
             "right file, the gold lines (within 3), wrong fix" if near(mine, gold) else "right file, other lines")
        by[r["id"]].append((k, bool(r.get("kaggle_cut")), len(gold), sum(len(v) for v in gold.values())))
        if "gold lines" in k or solved:
            n_gold = sum(len(v) for v in gold.values())
            hit = sum(any(a <= d + 3 and c <= b + 3 for a, b in mine.get(f, [])) for f, hs in gold.items() for c, d in hs)
            changed = lambda d: sum(1 for x in (d or "").splitlines() if x[:1] in "+-" and x[:3] not in ("+++", "---"))
            ratio = changed(diff) / max(1, changed(t.get("patch")))
            cover["%s | gold patch has %s | the try touches %s" % (
                "solved" if solved else "gold lines, wrong fix", "1 hunk" if n_gold == 1 else "2+ hunks",
                "all gold hunks" if hit == n_gold else "some gold hunks")] += 1
            cover["%s | changed lines against the gold patch: %s" % ("solved" if solved else "gold lines, wrong fix",
                  "under half" if ratio < 0.5 else "half to double" if ratio <= 2 else "over double")] += 1
groups = {"tasks solved in another try": lambda v: any(k == "solved" for k, *_ in v),
          "tasks never solved": lambda v: not any(k == "solved" for k, *_ in v)}
for label, pick in groups.items():
    rows = [x for v in by.values() if pick(v) for x in v if x[0] != "solved"]
    c = C.Counter(k for k, *_ in rows)
    print("%s: %d tasks, %d unsolved tries" % (label, sum(1 for v in by.values() if pick(v)), len(rows)))
    for k, n in c.most_common():
        print("   %s: %d (%.0f%%)" % (k, n, 100 * n / max(1, len(rows))))
    print("   of them cut by the clock: %d" % sum(cut for _, cut, *_ in rows))
never = [v for v in by.values() if not any(k == "solved" for k, *_ in v)]
ever = [v for v in by.values() if any(k == "solved" for k, *_ in v)]
for label, vs in (("ever solved", ever), ("never solved", never)):
    files, hk = [v[0][2] for v in vs], [v[0][3] for v in vs]
    print("%s tasks: gold patch in 1 file %d, 2 files %d, 3+ files %d | 1 hunk %d, 2-3 hunks %d, 4+ hunks %d" % (
        label, sum(f == 1 for f in files), sum(f == 2 for f in files), sum(f >= 3 for f in files),
        sum(h == 1 for h in hk), sum(2 <= h <= 3 for h in hk), sum(h >= 4 for h in hk)))
best = C.Counter()
for v in never:
    ks = [k for k, *_ in v]
    best["closest any try got: " + ("the gold lines" if any("gold lines" in k for k in ks) else "the right file" if any("other lines" in k for k in ks)
                                    else "a wrong file" if any(k == "wrong file" for k in ks) else "no patch")] += 1
for k, n in best.most_common():
    print("never solved tasks,", k + ":", n)
for k, n in sorted(cover.items()):
    print("  ", k + ":", n)
