"""Fit the two knobs of the per-task pass-rate posterior on held-out runs: the prior's weight (in tries) and a
discount on tries from OTHER runs (a different adapter saw them). Leave-one-run-out beta-binomial likelihood of the
held-out group's solved count. Scratchpad only."""
import json, sys, collections, math
import numpy as np
from math import lgamma
from pathlib import Path
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only
sys.path.insert(0, str(HERE))
import common as C
from posterior import ev, RUNS, M, lbeta

MU = {"1": 0.48, "2": 0.12}


def ll_bb(k, n, a, b):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + lbeta(a + k, b + n - k) - lbeta(a, b)


def pm(a, b, m=8):
    return 1.0 - math.exp(lbeta(a + m, b) - lbeta(a, b)) - math.exp(lbeta(a, b + m) - lbeta(a, b))


rows = []
for t, d in ev.items():
    for held in RUNS:
        if held in d:
            others = [d[r] for r in RUNS if r != held and r in d]
            if others:
                rows.append((t, held, sum(o[0] for o in others), sum(o[1] for o in others), d[held][0], d[held][1]))
print("held-out rows", len(rows))
print(f"{'prior tries':>11s} {'discount':>8s} {'loglik/row':>11s} {'Brier(mixed)':>12s} | calibration in the top bin (pred >= 0.9): n, predicted, actual | bin 0.1-0.3: n, predicted, actual")
best = None
for s in (0.5, 1.0, 2.0, 4.0):
    for lam in (0.25, 0.35, 0.5, 0.7, 1.0):
        ll = 0.0; P = []; Y = []
        for t, held, k, n, kh, nh in rows:
            mu = MU[M[t]["difficulty"]]
            a, b = s * mu + lam * k, s * (1 - mu) + lam * (n - k)
            ll += ll_bb(kh, nh, a, b); P.append(pm(a, b, nh)); Y.append(1.0 if 0 < kh < nh else 0.0)
        P, Y = np.array(P), np.array(Y)
        top = P >= 0.9; low = (P >= 0.1) & (P < 0.3)
        print(f"{s:11.1f} {lam:8.2f} {ll/len(rows):11.4f} {np.mean((P-Y)**2):12.4f} | {top.sum():4d} {P[top].mean() if top.any() else 0:.3f} {Y[top].mean() if top.any() else 0:.3f} | {low.sum():4d} {P[low].mean():.3f} {Y[low].mean():.3f}")
        if best is None or ll > best[0]:
            best = (ll, s, lam)
print("best by likelihood: prior tries", best[1], "discount", best[2])
json.dump({"prior_tries": best[1], "discount": best[2], "mu": MU}, open(HERE / "post_fit.json", "w"))
