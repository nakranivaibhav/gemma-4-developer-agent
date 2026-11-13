"""Replay of deck orders on e4b_long1's REAL group outcomes (999 judged groups). Each policy may use only what was on
file before long1 started: the labels and the tries of e4b_v9, e4b_v9c, e4b_v9h. We walk the policy's order and read
each task's real long1 outcome and real output tokens, until N mixed groups are collected.
Assumption: a task's outcome does not depend on when in the run it is dealt (the pool solve rate was flat over the
run: 27.2 / 27.4 / 28.4 % by thirds). Scratchpad only."""
import json, sys, collections, math
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only
sys.path.insert(0, str(HERE))
import common as C
from fit_post import pm, MU

M = C.meta()
FIT = json.load(open(HERE / "post_fit.json"))
S, LAM = FIT["prior_tries"], FIT["discount"]
old = json.load(open(HERE / "old_groups.json"))
OLD = ["e4b_v9", "e4b_v9c", "e4b_v9h"]
ev = collections.defaultdict(dict)
for run in OLD:
    for step, t, k, n in old[run]:
        if n >= 6 and t in M:
            ev[t][run] = (k, n)

G = [g for g in C.groups() if g["kind"] != "short" and g["task"]]
G.sort(key=lambda g: (g["dir_step"], g["start"] or 0))
seen = set(); GG = []
for g in G:                      # one group per task (2 tasks were dealt twice around the resume: keep the first)
    if g["task"] not in seen:
        seen.add(g["task"]); GG.append(g)
G = GG
for g in G:
    g["tok"] = sum((t.get("completion_tokens") or 0) for t in g["tries"])
    g["mixed"] = g["kind"] == "mixed"
print("groups", len(G), "mixed", sum(g["mixed"] for g in G), "output tokens M", round(sum(g["tok"] for g in G) / 1e6, 1))


def loc2(t): return "given" if M[t]["location_given"] in ("symbol", "file") else "not_given"
def cat3(t):
    c = M[t]["category"]; return c if c == "bug_fix" else ("feat_enh" if c in ("feature", "enhancement") else "other")
def diff(t): return "d" + M[t]["difficulty"]

# label-cell prior for tasks with no older tries: mixed rate of the cell in the older runs only
cell = collections.defaultdict(lambda: [0, 0])
for t, d in ev.items():
    for k, n in d.values():
        c = cell[(diff(t), loc2(t))]; c[0] += 0 < k < n; c[1] += 1
CELL = {c: v[0] / v[1] for c, v in cell.items()}
print("older-run mixed rate by cell:", {c: round(v, 3) for c, v in sorted(CELL.items())})


def p_hat(t):
    d = ev.get(t)
    if not d:
        return CELL[(diff(t), loc2(t))]
    k = sum(v[0] for v in d.values()); n = sum(v[1] for v in d.values())
    mu = MU[M[t]["difficulty"]]
    return pm(S * mu + LAM * k, S * (1 - mu) + LAM * (n - k))


for g in G:
    g["p_hat"] = p_hat(g["task"])
    d = ev.get(g["task"], {})
    g["v9_uniform"] = "e4b_v9" in d and d["e4b_v9"][1] >= 8 and d["e4b_v9"][0] in (0, d["e4b_v9"][1])
    kk = sum(v[0] for v in d.values()); nn = sum(v[1] for v in d.values())
    g["old_uniform"] = nn >= 8 and kk in (0, nn)


def walk(order, n_target):
    """Deal in this order until n_target mixed groups; -> stats or None if the stock runs out."""
    got = []; tok = 0; deals = 0
    for g in order:
        deals += 1; tok += g["tok"]
        if g["mixed"]:
            got.append(g)
            if len(got) == n_target:
                break
    if len(got) < n_target:
        return None
    return stats(got, deals, tok)


def stats(got, deals, tok):
    n = len(got)
    return {"deals": deals, "tok": tok, "n": n,
            "d1": sum(diff(g["task"]) == "d1" for g in got) / n,
            "given": sum(loc2(g["task"]) == "given" for g in got) / n,
            "bug": sum(cat3(g["task"]) == "bug_fix" for g in got) / n,
            "fe": sum(cat3(g["task"]) == "feat_enh" for g in got) / n,
            "other": sum(cat3(g["task"]) == "other" for g in got) / n,
            "k1": sum(g["k"] == 1 for g in got) / n, "kmean": float(np.mean([g["k"] / g["n"] for g in got])),
            "repos": len({M[g["task"]]["repo"] for g in got}),
            "sig": float(np.mean([g["k"] * (g["n"] - g["k"]) / g["n"] ** 2 for g in got])),
            "sig_tok": float(sum(g["k"] * (g["n"] - g["k"]) / g["n"] ** 2 for g in got) / (tok / 1e6))}


def quota(order_in_class, classf, target, n_target):
    """Deficit counter on the TRAINED mix: deal next from the class whose trained share is furthest below its target
    (pending deals do not exist in a replay: each deal's outcome is read at once)."""
    queues = collections.defaultdict(list)
    for g in order_in_class:
        queues[classf(g["task"])].append(g)
    pos = collections.Counter(); got_c = collections.Counter(); got = []; deals = 0; tok = 0
    while len(got) < n_target:
        live = [c for c in target if pos[c] < len(queues[c])]
        if not live:
            return None
        c = max(live, key=lambda c: target[c] * (len(got) + 1) - got_c[c])
        g = queues[c][pos[c]]; pos[c] += 1; deals += 1; tok += g["tok"]
        if g["mixed"]:
            got.append(g); got_c[c] += 1
    return stats(got, deals, tok)


shuffle = G
by_p = sorted(G, key=lambda g: -g["p_hat"])
POL = {
    "shuffle (as run)": lambda n: walk(shuffle, n),
    "difficulty 1 only, shuffled": lambda n: walk([g for g in shuffle if diff(g["task"]) == "d1"], n),
    "drop tasks uniform in e4b_v9 (8 tries), shuffled": lambda n: walk([g for g in shuffle if not g["v9_uniform"]], n),
    "drop tasks uniform over the 3 older runs, shuffled": lambda n: walk([g for g in shuffle if not g["old_uniform"]], n),
    "likely-mixed first (posterior from older runs)": lambda n: walk(by_p, n),
    "likely-mixed first + trained mix 50% d2": lambda n: quota(by_p, diff, {"d1": 0.5, "d2": 0.5}, n),
    "likely-mixed first + trained mix 70% d2": lambda n: quota(by_p, diff, {"d1": 0.3, "d2": 0.7}, n),
    "likely-mixed first + location mix as Kaggle (63% not given)": lambda n: quota(by_p, loc2, {"given": 0.37, "not_given": 0.63}, n),
    "likely-mixed first + category mix as Kaggle (68/22/10)": lambda n: quota(by_p, cat3, {"bug_fix": 0.681, "feat_enh": 0.218, "other": 0.101}, n),
    "shuffle + location mix as Kaggle (63% not given)": lambda n: quota(shuffle, loc2, {"given": 0.37, "not_given": 0.63}, n),
    "shuffle + trained mix 50% d2": lambda n: quota(shuffle, diff, {"d1": 0.5, "d2": 0.5}, n),
}
base = {}
for n_target in (240, 400):
    print(f"\n=== first {n_target} trained (mixed) groups = {n_target // 8} steps of 8 groups ===")
    print(f"{'policy':62s} {'deals':>6s} {'deals/mixed':>11s} {'out tok M':>9s} {'vs shuffle':>10s} | trained mix: {'d1':>5s} {'loc given':>9s} {'bug':>5s} {'f+e':>5s} {'other':>5s} | {'k=1 share':>9s} {'mean solve':>10s} {'repos':>5s} {'var/group':>9s} {'var/Mtok':>8s}")
    for name, f in POL.items():
        s = f(n_target)
        if s is None:
            print(f"{name:62s}  stock runs out before {n_target} mixed groups"); continue
        if name.startswith("shuffle (as"):
            base[n_target] = s["tok"]
        print(f"{name:62s} {s['deals']:6d} {s['deals']/s['n']:11.2f} {s['tok']/1e6:9.1f} {100*s['tok']/base[n_target]:9.0f}% | "
              f"            {100*s['d1']:4.0f}% {100*s['given']:8.0f}% {100*s['bug']:4.0f}% {100*s['fe']:4.0f}% {100*s['other']:4.0f}% | {100*s['k1']:8.0f}% {100*s['kmean']:9.0f}% {s['repos']:5d} {s['sig']:9.3f} {s['sig_tok']:8.2f}")
# the head of the likely-mixed order
print("\nlikely-mixed-first order, cumulative on long1's real outcomes:")
cm = 0; ct = 0
for i, g in enumerate(by_p, 1):
    cm += g["mixed"]; ct += g["tok"]
    if i in (100, 200, 300, 400, 500, 600, 800, 999):
        print(f"  first {i:4d} deals: {cm:3d} mixed ({100*cm/i:5.1f}%), min p_hat {g['p_hat']:.2f}, tokens {ct/1e6:5.1f} M")
