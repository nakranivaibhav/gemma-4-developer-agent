"""Monte-Carlo of the NEXT run's deck over the real pool (outside_train_v3_v1_l12, 4,885 tasks).
Truth model (fitted and checked on held-out runs in fit_post.py): a task has a pass probability p that stays fixed
over the run; a group of 8 tries solves Binomial(8, p).
  - task with past E4B tries (k of n over e4b_v9, v9c, v9h, long1): p ~ Beta(prior + discount*k, prior + discount*(n-k))
  - task never tried: it copies a random tried task of the same cell (difficulty x location given or not x fix spec
    exact or not), then p is drawn from that twin's Beta. The tried tasks are the first ~1,160 of a seed-0 shuffle of
    the pool, so they are a random sample of it.
The policy sees labels and past tries only, never p. Scratchpad only; nothing here touches a GPU or the repo."""
import json, sys, collections, math, random
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only
sys.path.insert(0, str(HERE))
import common as C
from fit_post import pm, MU
from posterior import ev

M = C.meta()
FIT = json.load(open(HERE / "post_fit.json"))
S, LAM = FIT["prior_tries"], FIT["discount"]
POOL = open(C.ROOT / "training/rl/pools/outside_train_v3_v1_l12.txt").read().split()
LONG1 = {g["task"]: (g["k"], g["n"]) for g in C.groups() if g["kind"] != "short" and g["task"] and g["n"] >= 8}


def loc2(t): return "given" if M[t]["location_given"] in ("symbol", "file") else "not_given"
def cat3(t):
    c = M[t]["category"]; return c if c == "bug_fix" else ("feat_enh" if c in ("feature", "enhancement") else "other")
def diff(t): return "d" + M[t]["difficulty"]
def cell(t): return (diff(t), loc2(t), M[t]["fix_spec"] == "exact")


W = {"long1": 0.5, "e4b_v9": 0.3, "e4b_v9c": 0.3, "e4b_v9h": 0.3}   # what one try of that run is worth for the next
# run: 0.5 inside one start adapter (fitted between v9, v9c, v9h), 0.3 across start adapters (v9 family -> long1)


def ab(t):
    d = ev[t]; mu = MU[M[t]["difficulty"]]
    k = sum(W[r] * v[0] for r, v in d.items()); f = sum(W[r] * (v[1] - v[0]) for r, v in d.items())
    return S * mu + k, S * (1 - mu) + f


KNOWN = [t for t in POOL if t in ev]
UNSEEN = [t for t in POOL if t not in ev]
AB = {t: ab(t) for t in KNOWN}
PHAT = {t: pm(*AB[t]) for t in KNOWN}
by_cell = collections.defaultdict(list)
for t in KNOWN:
    by_cell[cell(t)].append(t)
CELL_P = {c: float(np.mean([PHAT[t] for t in v])) for c, v in by_cell.items()}
for t in UNSEEN:
    PHAT[t] = CELL_P[cell(t)]
# output tokens of a group by (difficulty, outcome kind), from long1
tk = collections.defaultdict(list)
for g in C.groups():
    if g["kind"] != "short" and g["task"] and g["n"] >= 8:
        tk[(diff(g["task"]), g["kind"])].append(sum((x.get("completion_tokens") or 0) for x in g["tries"]))
TOK = {c: float(np.mean(v)) for c, v in tk.items()}
TOK_S = 54.9e6 / (47.8 * 3600)          # long1's output tokens per second over the whole run (319)


def run(seed, steps, B, eligible=None, rank="p_hat", explore=None, quota=None, feedback=True, lag=20, repeats=1, cooldown=10, d2_scale=1.0, d1_scale=1.0):
    """-> stats. eligible: task filter. rank: 'shuffle' or 'p_hat'. explore: share of deals sent to never-tried tasks
    (None: one queue, the two kinds mixed by their score). quota: (class function, {class: target share of TRAINED
    groups}). feedback False = the counter adds the expected outcome at deal time (a fixed order, no hook)."""
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    p = {}
    for t in KNOWN:
        p[t] = nrng.beta(*AB[t])
    for t in UNSEEN:
        p[t] = nrng.beta(*AB[rng.choice(by_cell[cell(t)])])
    if d2_scale != 1.0 or d1_scale != 1.0:        # the next run's policy differs from what the past tries say
        p = {t: min(0.999, v * (d2_scale if diff(t) == "d2" else d1_scale)) for t, v in p.items()}
    tasks = [t for t in POOL if eligible is None or eligible(t)]
    rng.shuffle(tasks)
    if rank == "p_hat":
        tasks.sort(key=lambda t: -PHAT[t])
    classf, target = quota if quota else ((lambda t: "all"), {"all": 1.0})
    q = collections.defaultdict(list)          # (class, kind) -> tasks, best first
    for t in tasks:
        kind = ("known" if t in ev else "unseen") if explore is not None else "one"
        q[(classf(t), kind)].append(t)
    pos = collections.Counter(); got_c = collections.Counter(); exp_c = collections.Counter()
    pending = []                               # (deal number, task, class, mixed, k)
    trained = []; deals = 0; tok = 0.0; n_dealt = collections.Counter(); last = {}; explored = 0; again = []
    need = steps * B

    def take(c, kind):
        nonlocal again
        key = (c, kind)
        # a task whose cooldown is over and that came back mixed may be dealt again (repeats > 1)
        if repeats > 1 and kind != "unseen":
            step_now = len(trained) // B
            for i, (t, cc) in enumerate(again):
                if cc == c and n_dealt[t] < repeats and step_now - last[t] >= cooldown:
                    again.pop(i); return t
        if pos[key] < len(q[key]):
            t = q[key][pos[key]]; pos[key] += 1; return t
        return None

    while len(trained) < need:
        # outcomes the policy can see now
        while pending and (deals - pending[0][0] >= lag):
            _, t, c, mixed, k = pending.pop(0)
            if feedback:
                exp_c[c] -= PHAT[t]; got_c[c] += mixed
        live = [c for c in target if any(pos[(c, kd)] < len(q[(c, kd)]) for kd in ("known", "unseen", "one"))
                or (repeats > 1 and any(cc == c for _, cc in again))]
        if not live:
            break
        tot = sum(got_c.values()) + sum(exp_c.values())
        c = max(live, key=lambda c: target[c] * (tot + 1) - (got_c[c] + exp_c[c]))
        t = None
        if explore is None:
            t = take(c, "one")
        else:
            ku, kk = (c, "unseen"), (c, "known")
            nu = PHAT[q[ku][pos[ku]]] if pos[ku] < len(q[ku]) else -1.0
            nk = PHAT[q[kk][pos[kk]]] if pos[kk] < len(q[kk]) else -1.0
            if repeats > 1 and any(cc == c and n_dealt[tt] < repeats and len(trained) // B - last[tt] >= cooldown for tt, cc in again):
                nk = 1.0
            first = "unseen" if (rng.random() < explore or nu > nk) else "known"
            t = take(c, first) or take(c, "known" if first == "unseen" else "unseen")
        if t is None:
            target = {k_: v for k_, v in target.items() if k_ != c}
            if not target:
                break
            continue
        deals += 1; n_dealt[t] += 1; last[t] = len(trained) // B
        k = int(nrng.binomial(8, p[t])); mixed = 0 < k < 8
        kind = "mixed" if mixed else ("all_fail" if k == 0 else "all_pass")
        tok += TOK.get((diff(t), kind), TOK[("d2", kind)])
        if t not in ev and n_dealt[t] == 1:
            explored += 1
        exp_c[c] += PHAT[t]
        if feedback:
            pending.append((deals, t, c, mixed, k))
        if mixed:
            trained.append((t, k, c))
            if repeats > 1:
                again.append((t, c))
    n = len(trained)
    if n == 0:
        return None
    ts = [t for t, _, _ in trained]
    out = {"trained": n, "deals": deals, "tok": tok, "hours": tok / TOK_S / 3600, "explored": explored,
           "distinct": len(set(ts)), "d1": np.mean([diff(t) == "d1" for t in ts]), "given": np.mean([loc2(t) == "given" for t in ts]),
           "bug": np.mean([cat3(t) == "bug_fix" for t in ts]), "fe": np.mean([cat3(t) == "feat_enh" for t in ts]),
           "other": np.mean([cat3(t) == "other" for t in ts]), "k1": np.mean([k == 1 for _, k, _ in trained]),
           "unseen_share": np.mean([t not in ev for t in ts]), "maxrep": max(n_dealt.values()),
           "sig": float(np.mean([k * (8 - k) / 64 for _, k, _ in trained])),
           "sig_tok": float(sum(k * (8 - k) / 64 for _, k, _ in trained) / (tok / 1e6))}
    if quota:
        # worst gap between the trained share and its target, over windows of 5 steps
        gaps = []
        for i in range(0, n - 5 * B + 1, 5 * B):
            w = collections.Counter(c for _, _, c in trained[i:i + 5 * B])
            gaps.append(max(abs(w[c] / (5 * B) - quota[1][c]) for c in quota[1]))
        out["gap5"] = float(np.mean(gaps)) if gaps else float("nan")
        whole = collections.Counter(c for _, _, c in trained)
        out["gap_run"] = max(abs(whole[c] / n - quota[1][c]) for c in quota[1])
    return out


def mean_run(n_seeds=12, **kw):
    rs = [run(s, **kw) for s in range(n_seeds)]
    rs = [r for r in rs if r]
    return {k: float(np.mean([r[k] for r in rs if k in r])) for k in rs[0]}


long1_uniform = {t for t, (k, n) in LONG1.items() if k in (0, n)}
KAG_CAT = {"bug_fix": 0.681, "feat_enh": 0.218, "other": 0.101}
KAG_LOC = {"given": 0.37, "not_given": 0.63}
POLICIES = [
    ("A shuffle, whole pool (as long1)", dict(rank="shuffle")),
    ("B difficulty 1 only, minus long1's uniform tasks, shuffled", dict(rank="shuffle", eligible=lambda t: diff(t) == "d1" and t not in long1_uniform)),
    ("C d1+d2 minus long1's uniform tasks, shuffled (change 3)", dict(rank="shuffle", eligible=lambda t: t not in long1_uniform)),
    ("C2 d1+d2 minus tasks with P(mixed) < 0.15 on all runs, shuffled", dict(rank="shuffle", eligible=lambda t: PHAT[t] >= 0.15)),
    ("D likely-mixed first, one queue", dict()),
    ("E likely-mixed first, at least 25% of deals to never-tried", dict(explore=0.25)),
    ("F likely-mixed first, at least 50% of deals to never-tried", dict(explore=0.5)),
    ("G as E + trained mix 50% d2 (live counter)", dict(explore=0.25, quota=(diff, {"d1": 0.5, "d2": 0.5}))),
    ("H as E + trained mix 50% d2 (fixed order, no feedback)", dict(explore=0.25, quota=(diff, {"d1": 0.5, "d2": 0.5}), feedback=False)),
    ("I as E + trained mix 70% d2 (live counter)", dict(explore=0.25, quota=(diff, {"d1": 0.3, "d2": 0.7}))),
    ("R as E + trained mix 36% d2, as long1 (live counter)", dict(explore=0.25, quota=(diff, {"d1": 0.64, "d2": 0.36}))),
    ("J as E + category mix as Kaggle (live counter)", dict(explore=0.25, quota=(cat3, KAG_CAT))),
    ("K as E + category mix as Kaggle (fixed order)", dict(explore=0.25, quota=(cat3, KAG_CAT), feedback=False)),
    ("L as E + location mix as Kaggle, 63% not given (live)", dict(explore=0.25, quota=(loc2, KAG_LOC))),
    ("M shuffle + location mix as Kaggle (live counter)", dict(rank="shuffle", quota=(loc2, KAG_LOC))),
    ("N shuffle + trained mix 50% d2 (live counter)", dict(rank="shuffle", quota=(diff, {"d1": 0.5, "d2": 0.5}))),
    ("O as E, a mixed task may be dealt 3 times (10 steps apart)", dict(explore=0.25, repeats=3)),
    ("P as G (50% d2), mixed tasks up to 3 times", dict(explore=0.25, quota=(diff, {"d1": 0.5, "d2": 0.5}), repeats=3)),
    ("Q as E + 50% d2 and 45% location not given (live)", dict(explore=0.25, quota=(lambda t: (diff(t), loc2(t)),
        {("d1", "given"): 0.275, ("d1", "not_given"): 0.225, ("d2", "given"): 0.275, ("d2", "not_given"): 0.225}))),
]

if __name__ == "__main__":
    print(f"pool {len(POOL)}: tried before {len(KNOWN)}, never tried {len(UNSEEN)}; prior {S} tries, try weights {W}")
    print("known tasks by score:", {thr: sum(1 for t in KNOWN if PHAT[t] >= thr) for thr in (0.9, 0.7, 0.5, 0.3, 0.15)}, "by difficulty at >= 0.5:", dict(collections.Counter(diff(t) for t in KNOWN if PHAT[t] >= 0.5)))
    print("expected mixed rate of a never-tried task by cell (difficulty, location, exact spec):",
          {str(c): round(v, 2) for c, v in sorted(CELL_P.items())})
    print("output tokens per group (k):", {str(c): round(v / 1e3, 1) for c, v in sorted(TOK.items())})
    for steps, B in ((60, 8), (60, 32)):
        print(f"\n=== next run: {steps} steps x {B} trained groups = {steps*B} mixed groups ===")
        print(f"{'policy':66s} {'deals':>6s} {'per mixed':>9s} {'tok M':>6s} {'hours':>6s} {'vs A':>5s} | {'d1':>4s} {'given':>5s} {'bug':>4s} {'f+e':>4s} {'oth':>4s} | {'k=1':>4s} {'tasks':>5s} {'new':>5s} {'from new':>8s} | {'5-step gap':>10s} {'run gap':>7s} | {'var/group':>9s} {'var/Mtok':>8s}")
        base = None
        for name, kw in POLICIES:
            r = mean_run(steps=steps, B=B, **kw)
            if base is None:
                base = r["tok"]
            short = "" if r["trained"] >= steps * B - 0.5 else f"  (stock ran out at {r['trained']:.0f})"
            g5 = f"{100*r['gap5']:9.1f}p" if "gap5" in r and r["gap5"] == r["gap5"] else "         -"
            gr = f"{100*r['gap_run']:6.1f}p" if "gap_run" in r else "      -"
            print(f"{name:66s} {r['deals']:6.0f} {r['deals']/r['trained']:9.2f} {r['tok']/1e6:6.1f} {r['hours']:6.1f} {100*r['tok']/base:4.0f}% | {100*r['d1']:3.0f}% {100*r['given']:4.0f}% {100*r['bug']:3.0f}% {100*r['fe']:3.0f}% {100*r['other']:3.0f}% | {100*r['k1']:3.0f}% {r['distinct']:5.0f} {r['explored']:5.0f} {100*r['unseen_share']:7.0f}% | {g5} {gr} | {r['sig']:9.3f} {r['sig_tok']:8.2f}{short}")
