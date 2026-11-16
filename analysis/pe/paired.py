"""On the VM: paired comparison of two arms over the tasks both ran. Per task the solve rate of its tries in each arm;
bootstrap over tasks (B 5000) for P(arm A > arm B), by lane and both. Counts only.
usage: python paired.py <names of arm A, comma separated> <names of arm B, comma separated>"""
import collections as C
import json
import random
import sys

kaggle = set()
for l in open("data/outside/test_v4/test_v4_kaggle.jsonl"):
    t = json.loads(l)
    kaggle.add(t.get("id") or t.get("instance_id"))


def arm(names):
    by = C.defaultdict(list)
    for name in names.split(","):
        for l in open("runs/rl/%s/ledger.jsonl" % name):
            r = json.loads(l)
            by[r["id"]].append(1.0 if r.get("resolved_kaggle") else 0.0)
    return by


a, b = arm(sys.argv[1]), arm(sys.argv[2])
rng = random.Random(0)
for lane, pick in (("Kaggle", lambda t: t in kaggle), ("outside", lambda t: t not in kaggle), ("both", lambda t: True)):
    ids = sorted(t for t in a if t in b and pick(t))
    if not ids:
        continue
    da = [sum(a[t]) / len(a[t]) for t in ids]
    db = [sum(b[t]) / len(b[t]) for t in ids]
    diff = [x - y for x, y in zip(da, db)]
    n = len(ids)
    wins = 0
    means = []
    for _ in range(5000):
        s = [diff[rng.randrange(n)] for _ in range(n)]
        m = sum(s) / n
        means.append(m)
        wins += m > 0
    means.sort()
    print("%-7s tasks %3d | A %.1f%% (%d of %d tries) | B %.1f%% (%d of %d) | A-B %+.1f points, 90%% interval %+.1f to %+.1f | "
          "P(A > B) %.2f | tasks A better %d, B better %d"
          % (lane, n, 100 * sum(da) / n, sum(sum(a[t]) for t in ids), sum(len(a[t]) for t in ids), 100 * sum(db) / n,
             sum(sum(b[t]) for t in ids), sum(len(b[t]) for t in ids), 100 * sum(diff) / n, 100 * means[250], 100 * means[4750],
             wins / 5000.0, sum(d > 0 for d in diff), sum(d < 0 for d in diff)))
