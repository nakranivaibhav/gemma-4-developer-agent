"""Audit of the E4B SFT pool (minimax takeover: pilot + ab2 + r1): which tasks end up in training, by the shape of
their reference fix, and how the trained turns behave next to the Kaggle clock. Counts only.
usage: python sft_data_audit.py <main checkout>"""
import collections as C
import json
import re
import statistics as S
import sys

M = sys.argv[1]
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")


def shape(diff):
    files, hunks, cur = set(), 0, None
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            cur = None if cur == "/dev/null" or TESTY.search(cur) or not cur.endswith(".py") else cur
        elif cur and line.startswith("@@ "):
            hunks += 1
            files.add(cur)
    return len(files), hunks


def hb(h):
    return "1 hunk" if h <= 1 else "2-3 hunks" if h <= 3 else "4+ hunks"


def fb(f):
    return "1 file" if f <= 1 else "2 files" if f == 2 else "3+ files"


gold = {}
for name in ("train_v3/train_v3.jsonl", "relevant_judged/relevant_judged.jsonl"):
    for l in open(M + "/data/outside/" + name):
        t = json.loads(l)
        gold.setdefault(t["instance_id"], shape(t.get("patch")))
test = [shape(json.loads(l).get("patch")) for l in open(M + "/data/outside/test_v4/test_v4_outside.jsonl")]

trained = set()
rows_by_author = C.Counter()
thought = C.defaultdict(list)
tool = C.defaultdict(C.Counter)
pyc = C.Counter()
teacher_share = C.defaultdict(lambda: [0, 0])
for run in ("e4b_pilot_minimax_m3", "e4b_ab2_minimax_m3", "e4b_r1_minimax_m3"):
    for l in open(M + "/runs/sft/%s/whole_in.jsonl" % run):
        r = json.loads(l)
        trained.add(r["task"])
        a = r["author"]
        rows_by_author[a] += 1
        teacher_share[r["rollout_id"]][a == "teacher"] += 1
        thought[a].append(len(r.get("target_thought") or "") / 3.8)
        full = r.get("target_full") or ""
        m = re.search(r"call:(\w+)", full)
        name = m.group(1) if m else "no call"
        tool[a][name] += 1
        if name == "run_command":
            pyc[a + " python -c"] += "python -c" in full or "python3 -c" in full
            pyc[a + " pytest"] += "pytest" in full
            pyc[a + " grep"] += "grep" in full

pool = []
for run in ("e4b_pilot_minimax_m3", "e4b_ab2_minimax_m3", "e4b_r1_minimax_m3"):
    for l in open(M + "/runs/%s/ledger.jsonl" % run):
        r = json.loads(l)
        if r["id"] in gold:
            pool.append(r)
print("pool tries", len(pool), "| tasks with training rows", len(trained), "| pool tries on those tasks",
      sum(r["id"] in trained for r in pool))


def dist(label, shapes):
    n = len(shapes)
    h = C.Counter(hb(s[1]) for s in shapes)
    f = C.Counter(fb(s[0]) for s in shapes)
    print("%-34s n %4d | %s | %s" % (label, n, "  ".join("%s %2.0f%%" % (k, 100 * h[k] / n) for k in ("1 hunk", "2-3 hunks", "4+ hunks")),
                                     "  ".join("%s %2.0f%%" % (k, 100 * f[k] / n) for k in ("1 file", "2 files", "3+ files"))))


print("\nShape of the reference fix (.py source part)")
dist("test_v4 outside lane", test)
dist("SFT pool, all tasks tried", [gold[r["id"]] for r in pool])
tr = [r for r in pool if r["id"] in trained]
dist("SFT pool, tasks that reach training", [gold[r["id"]] for r in tr])
print("\nTeacher-assisted solve rate in the pool, by shape")
for k in ("1 hunk", "2-3 hunks", "4+ hunks"):
    g = [r for r in pool if hb(gold[r["id"]][1]) == k]
    print("  %-10s %4d tries, in training %4d (%2.0f%%)" % (k, len(g), sum(r["id"] in trained for r in g), 100 * sum(r["id"] in trained for r in g) / max(len(g), 1)))
for k in ("1 file", "2 files", "3+ files"):
    g = [r for r in pool if fb(gold[r["id"]][0]) == k]
    print("  %-10s %4d tries, in training %4d (%2.0f%%)" % (k, len(g), sum(r["id"] in trained for r in g), 100 * sum(r["id"] in trained for r in g) / max(len(g), 1)))


def q(a, x):
    a = sorted(a)
    return a[int(x * (len(a) - 1))] if a else 0


print("\nThe %d training tries against the Kaggle clock (330 s)" % len(tr))
ks = [r.get("kaggle_s") or 0 for r in tr]
print("  Kaggle-seconds per try: median %.0f, p75 %.0f, p90 %.0f | above 330 s: %d (%.0f%%) | flagged kaggle_cut: %d" % (
    q(ks, .5), q(ks, .75), q(ks, .9), sum(x > 330 for x in ks), 100 * sum(x > 330 for x in ks) / len(ks), sum(bool(r.get("kaggle_cut")) for r in tr)))
tc = [r.get("tool_calls") or 0 for r in tr]
print("  tool calls per try: median %d, p75 %d, p90 %d | above 12: %.0f%% | above 20: %.0f%%" % (q(tc, .5), q(tc, .75), q(tc, .9), 100 * sum(x > 12 for x in tc) / len(tc), 100 * sum(x > 20 for x in tc) / len(tc)))
ot = [(r.get("trace_stats") or {}).get("completion_tokens") or 0 for r in tr]
print("  output tokens per try: median %d, p90 %d" % (q(ot, .5), q(ot, .9)))
print("  tries with a history summary: %.0f%%" % (100 * sum(bool(r.get("kaggle_summary_calls")) for r in tr) / len(tr)))
ne = [len((r.get("trace_stats") or {}).get("files_edited") or []) for r in tr]
print("  tries that edit 2+ files: %d (%.0f%%)" % (sum(x >= 2 for x in ne), 100 * sum(x >= 2 for x in ne) / len(ne)))
mf = [r for r in tr if gold[r["id"]][0] >= 2]
print("  tries whose reference fix has 2+ files: %d; of those the try edits 2+ files: %d" % (len(mf), sum(len((r.get("trace_stats") or {}).get("files_edited") or []) >= 2 for r in mf)))
bt = C.Counter()
for r in tr:
    bt.update((r.get("trace_stats") or {}).get("by_tool") or {})
n = sum(bt.values())
print("  calls by tool: " + ", ".join("%s %.0f%%" % (k, 100 * v / n) for k, v in bt.most_common(6)))

print("\nTrained turns by author:", dict(rows_by_author))
for a in rows_by_author:
    t = thought[a]
    n = sum(tool[a].values())
    print("  %-9s thought tokens per turn: median %d, p75 %d, p90 %d | calls: %s" % (a, q(t, .5), q(t, .75), q(t, .9), ", ".join("%s %.0f%%" % (k, 100 * v / n) for k, v in tool[a].most_common(6))))
    rc = max(tool[a]["run_command"], 1)
    print("            of its run_command turns: python -c %.0f%%, pytest %.0f%%, grep %.0f%%" % (100 * pyc[a + " python -c"] / rc, 100 * pyc[a + " pytest"] / rc, 100 * pyc[a + " grep"] / rc))
ts = [v[1] / (v[0] + v[1]) for v in teacher_share.values()]
print("  share of a try's trained turns written by the teacher: median %.0f%%, p25 %.0f%%, p75 %.0f%% | tries with no teacher turn: %d of %d" % (
    100 * S.median(ts), 100 * q(ts, .25), 100 * q(ts, .75), sum(x == 0 for x in ts), len(ts)))
