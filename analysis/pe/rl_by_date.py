"""RL run e4b_m2, early steps (policy still close to base E4B): solve rate by the year of the task and by the shape of
its reference fix. Counts only. usage: python rl_by_date.py <main checkout> [last step]"""
import collections as C
import glob
import json
import re
import sys

M = sys.argv[1]
LAST = int(sys.argv[2]) if len(sys.argv) > 2 else 8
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


meta = {}
for name in ("train_v3/train_v3.jsonl", "relevant_judged/relevant_judged.jsonl"):
    for l in open(M + "/data/outside/" + name):
        t = json.loads(l)
        meta.setdefault(t["instance_id"], ((t.get("created_at") or "????")[:4], shape(t.get("patch"))))
year, hunks, files = C.defaultdict(lambda: [0, 0]), C.defaultdict(lambda: [0, 0]), C.defaultdict(lambda: [0, 0])
n = miss = 0
for f in glob.glob(M + "/runs/rl/e4b_m2_box/run/tries/step_*/*/ledger.jsonl"):
    step = int(re.search(r"step_(\d+)", f).group(1))
    if step > LAST:
        continue
    for l in open(f):
        r = json.loads(l)
        if r.get("harness_error") and "required test" not in str(r.get("harness_error")) and "timeout" not in str(r.get("harness_error")):
            continue
        if r["id"] not in meta:
            miss += 1
            continue
        y, (nf, nh) = meta[r["id"]]
        s = bool(r.get("resolved_kaggle") or r.get("resolved_at_cut"))
        n += 1
        for d, k in ((year, y), (hunks, "1 hunk" if nh <= 1 else "2-3 hunks" if nh <= 3 else "4+ hunks"),
                     (files, "1 file" if nf <= 1 else "2 files" if nf == 2 else "3+ files")):
            d[k][0] += s
            d[k][1] += 1
print("tries", n, "| tasks not in the train files", miss, "| steps 1 to", LAST)
for label, d in (("by year of the task", year), ("by hunks in the reference fix", hunks), ("by files in the reference fix", files)):
    print(label)
    for k in sorted(d):
        print("  %-10s solved %4d of %5d tries (%4.1f%%)" % (k, d[k][0], d[k][1], 100 * d[k][0] / max(d[k][1], 1)))
