"""How well can we predict, before dealing a task, that its 8 tries will be MIXED? Target: e4b_long1's 999 judged
groups. Feature sets from cheap (labels) to rich (past tries). 5x repeated 5-fold CV. Scratchpad only."""
import json, sys, collections
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
import warnings; warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only
sys.path.insert(0, str(HERE))
import common as C

F = json.load(open(HERE / "features.json"))
G = [g for g in C.groups() if g["kind"] != "short" and g["task"] and g["task"] in F]
y = np.array([g["kind"] == "mixed" for g in G], int)
print("groups", len(G), "mixed share", y.mean().round(3))

CATS = {"category": ["bug_fix", "feature", "enhancement"], "size_bin": ["<=50", "51-200", "201-1k"],
        "location_given": ["symbol", "file", "behaviour_only"], "fix_spec": ["exact", "clear"],
        "domain_knowledge": ["none", "library"]}

def row(f, sets):
    x = []
    if "diff" in sets:
        x += [f["difficulty"]]
    if "labels" in sets:
        for k, vals in CATS.items():
            x += [1.0 if f[k] == v else 0.0 for v in vals]
        x += [np.log1p(f["tok_code"]), 1.0 if f["needs_new_api"] == "yes" else 0.0, 1.0 if f["note"] != "none" else 0.0,
              float(f["had_hints"]), 1.0 if f["confidence"] == "high" else 0.0]
    if "static" in sets:
        x += [np.log1p(f["n_f2p"]), np.log1p(f["n_p2p"]), np.log1p(f["gold_files"]), np.log1p(f["gold_add"] + f["gold_rem"]),
              np.log1p(f["ps_chars"]), f["ps_names_file"], f["ps_has_code"]]
    if "sim" in sets:
        x += [f["sim_pr_any"] or 0.5, f["sim_pr_same"] or 0.5, f["sim_issue_any"] or 0.5]
    if "e2b" in sets:
        n, k = f["e2b_n"], f["e2b_k"]
        x += [1.0 if n else 0.0, (k + 0.5) / (n + 2.0), 1.0 if k > 0 else 0.0, np.log1p(n)]
    if "e4b" in sets:
        k = sum(a[1] for r in ("e4b_v9", "e4b_v9c", "e4b_v9h") for a in f["old"].get(r, []))
        n = sum(a[2] for r in ("e4b_v9", "e4b_v9c", "e4b_v9h") for a in f["old"].get(r, []))
        p = (k + 0.5) / (n + 2.0)
        nm = sum(1 for r in ("e4b_v9", "e4b_v9c", "e4b_v9h") for a in f["old"].get(r, []) if 0 < a[1] < a[2])
        ng = sum(1 for r in ("e4b_v9", "e4b_v9c", "e4b_v9h") for a in f["old"].get(r, []))
        x += [1.0 if n else 0.0, p, 1 - p**8 - (1 - p)**8, nm / max(1, ng), 1.0 if k == 0 and n else 0.0, 1.0 if k == n and n else 0.0, np.log1p(n)]
    return x

def cv(sets, model="lr"):
    X = np.array([row(F[g["task"]], sets) for g in G], float)
    aucs, picks = [], collections.defaultdict(list)
    oof = np.zeros(len(y)); cnt = np.zeros(len(y))
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(X, y):
        if model == "lr":
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        else:
            m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=6, min_child_samples=20, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4)
        m.fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p)); oof[te] += p; cnt[te] += 1
        o = np.argsort(-p)
        for q in (0.25, 0.5, 0.75):
            top = o[: max(1, int(q * len(te)))]
            picks[q].append(y[te][top].mean())
    return np.mean(aucs), {q: float(np.mean(v)) for q, v in picks.items()}, oof / cnt

res = {}
print(f"\n{'features':44s} {'model':5s} {'AUC':>6s} | mixed rate among the top 25% / 50% / 75% by predicted P(mixed)  -> deals per mixed group")
for name, sets in [("difficulty only", ["diff"]), ("labels", ["diff", "labels"]), ("labels + task stats", ["diff", "labels", "static"]),
                   ("labels + stats + Kaggle-sim", ["diff", "labels", "static", "sim"]),
                   ("labels + stats + E2B tries", ["diff", "labels", "static", "e2b"]),
                   ("E4B past tries only (v9, v9c, v9h)", ["e4b"]),
                   ("labels + stats + E2B + E4B past tries", ["diff", "labels", "static", "e2b", "e4b"])]:
    for model in ("lr", "gbm"):
        if name == "difficulty only" and model == "gbm":
            continue
        auc, pk, oof = cv(sets, model)
        res[(name, model)] = oof
        print(f"{name:44s} {model:5s} {auc:6.3f} | " + "   ".join(f"{100*pk[q]:4.1f}% -> {1/pk[q]:.2f}" for q in (0.25, 0.5, 0.75)))
np.save(HERE / "oof_labels_stats_e2b.npy", res[("labels + stats + E2B tries", "lr")])
np.save(HERE / "oof_all.npy", res[("labels + stats + E2B + E4B past tries", "lr")])
# coefficients of the label model for reading
X = np.array([row(F[g["task"]], ["diff", "labels", "static", "e2b"]) for g in G], float)
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(X, y)
names = ["difficulty"] + [f"{k}={v}" for k, vals in CATS.items() for v in vals] + ["log tok_code", "needs_new_api", "has note", "had_hints", "conf high",
        "log n_f2p", "log n_p2p", "log gold_files", "log gold_lines", "log ps_chars", "ps names gold file", "ps has code", "e2b any", "e2b rate", "e2b solved>0", "log e2b n"]
co = m[-1].coef_[0]
print("\nstandardised logistic coefficients (labels + stats + E2B), largest first:")
for i in np.argsort(-np.abs(co))[:14]:
    print(f"  {names[i]:22s} {co[i]:+.2f}")
