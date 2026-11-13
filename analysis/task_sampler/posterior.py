"""Per-task pass-rate posterior from past E4B tries and how well it predicts a later 8-try group being mixed.
Leave-one-run-out over e4b_v9, e4b_v9c, e4b_v9h, e4b_long1 (same pool, same shuffled order). Scratchpad only."""
import json, sys, collections, math
import numpy as np
from pathlib import Path
from math import lgamma
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only
sys.path.insert(0, str(HERE))
import common as C

M = C.meta()
old = json.load(open(HERE / "old_groups.json"))
RUNS = ["e4b_v9", "e4b_v9c", "e4b_v9h", "long1"]
ev = collections.defaultdict(dict)                      # task -> run -> (k, n)
for run in RUNS[:3]:
    for step, t, k, n in old[run]:
        if n >= 6 and t in M:
            ev[t][run] = (k, n)
for g in C.groups():
    if g["kind"] != "short" and g["task"] and g["n"] >= 6:
        ev[g["task"]]["long1"] = (g["k"], g["n"])


def lbeta(a, b):
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def p_mixed(k, n, a0, b0, m=8):
    """P(a new group of m tries is mixed) when p ~ Beta(a0 + k, b0 + n - k)."""
    a, b = a0 + k, b0 + n - k
    all_pass = math.exp(lbeta(a + m, b) - lbeta(a, b))
    all_fail = math.exp(lbeta(a, b + m) - lbeta(a, b))
    return 1.0 - all_pass - all_fail


def prior(t):
    """A weak per-difficulty prior from the label alone (mean solve share d1 0.48, d2 0.12), worth ~1 try."""
    return (0.5, 0.5) if M[t]["difficulty"] == "1" else (0.15, 0.85)


if __name__ == "__main__":
    print("tasks with evidence", len(ev), "by number of runs", sorted(collections.Counter(len(v) for v in ev.values()).items()))
    rows = []
    for t, d in ev.items():
        for held in RUNS:
            if held not in d:
                continue
            others = [d[r] for r in RUNS if r != held and r in d]
            if not others:
                continue
            k = sum(o[0] for o in others); n = sum(o[1] for o in others)
            a0, b0 = prior(t)
            kh, nh = d[held]
            rows.append((p_mixed(k, n, a0, b0), 1.0 if 0 < kh < nh else 0.0, held, t, k, n, kh, nh))
    P = np.array([r[0] for r in rows]); Y = np.array([r[1] for r in rows])
    print("leave-one-run-out predictions", len(rows), "mean predicted", P.mean().round(3), "actual mixed", Y.mean().round(3))
    print("\ncalibration (all held-out runs): predicted P(mixed) bin -> actual mixed rate")
    for lo, hi in [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)]:
        s = (P >= lo) & (P < hi)
        if s.sum():
            print(f"  {lo:.1f}-{hi:.1f}: n={s.sum():5d}  predicted {P[s].mean():.3f}  actual {Y[s].mean():.3f}")
    print("\nsame, held-out run = long1 only (prediction from the 3 older runs, the real situation before long1):")
    s1 = np.array([r[2] == "long1" for r in rows])
    for lo, hi in [(0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .8), (.8, .9), (.9, 1.01)]:
        s = s1 & (P >= lo) & (P < hi)
        if s.sum():
            print(f"  {lo:.1f}-{hi:.1f}: n={s.sum():5d}  predicted {P[s].mean():.3f}  actual {Y[s].mean():.3f}")
    # the next run's view: all four runs as evidence
    out = {}
    for t, d in ev.items():
        k = sum(v[0] for v in d.values()); n = sum(v[1] for v in d.values())
        a0, b0 = prior(t)
        out[t] = {"k": k, "n": n, "runs": len(d), "p_mean": (a0 + k) / (a0 + b0 + n), "p_mixed": p_mixed(k, n, a0, b0)}
    json.dump(out, open(HERE / "posterior.json", "w"))
    pm = np.array([v["p_mixed"] for v in out.values()])
    print("\nnext run's view (all 4 runs as evidence): tasks", len(out))
    for thr in (0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1):
        s = pm >= thr
        print(f"  posterior P(mixed) >= {thr}: {s.sum():4d} tasks, expected mixed groups if each is dealt once {pm[s].sum():6.1f} (mean {pm[s].mean():.3f})")
    print("  tasks with 0 solves in all tries:", sum(1 for v in out.values() if v["k"] == 0), " mean predicted P(mixed) for them", np.mean([v["p_mixed"] for v in out.values() if v["k"] == 0]).round(3))
