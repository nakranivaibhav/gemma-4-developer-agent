"""Kaggle-similarity score per outside train task (base id), from the Qwen3-Embedding-8B vectors on disk.
score = mean of the 3 highest cosines to Kaggle tasks (same category, or any). Variants: which Kaggle tasks (all 119 of
test_v4, or the 77 tune tasks only), which text space (pr / issue). Output: sim.json in runs/analysis/task_sampler."""
import csv, json, collections, sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only
lab = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "results/task_map/labels.jsonl")}
t4 = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/test_v4.csv")) if r["source"].startswith("kaggle")}
train = {}
for r in csv.DictReader(open(ROOT / "tasks/train_v3.csv")):
    train.setdefault(r["base_id"], {})[r["text_form"]] = r
out = {}
for space in ["pr", "issue"]:
    d = ROOT / f"runs/task_similarity_qwen8b_{space}"
    items = [json.loads(l) for l in open(d / "items.jsonl")]
    V = np.load(d / "vectors.npy")
    nrm = np.linalg.norm(V, axis=1)
    print(space, V.shape, "norm min/max", nrm.min(), nrm.max())
    V = V / nrm[:, None]
    kag = [i for i, it in enumerate(items) if it["group"].startswith("kaggle") and it["id"] in t4]
    tr = [i for i, it in enumerate(items) if it["group"] == "outside_train" and it["id"] in train]
    print(" kaggle used", len(kag), "train with vectors in train_v3", len(tr), "train_v3 bases", len(train))
    S = V[tr] @ V[kag].T                                   # (train, kaggle)
    kcat = np.array([lab[items[i]["id"]]["category"] for i in kag])
    ksplit = np.array([items[i]["group"] for i in kag])
    krepo = np.array([items[i]["repo"] for i in kag])
    for j, i in enumerate(tr):
        tid = items[i]["id"]
        rows = train[tid]
        cat = (rows.get("issue") or rows.get("pr"))["category"]
        s = S[j]
        rec = out.setdefault(tid, {"category": cat})
        def top3(mask):
            v = np.sort(s[mask])[::-1][:3]
            return float(v.mean()) if len(v) else None
        same = kcat == cat
        rec[f"{space}_any"] = top3(np.ones(len(kag), bool))
        rec[f"{space}_same"] = top3(same)
        rec[f"{space}_same_n"] = int(same.sum())
        tune = ksplit == "kaggle_tune"
        rec[f"{space}_any_T"] = top3(tune)
        rec[f"{space}_same_T"] = top3(same & tune)
        rec[f"{space}_any_A"] = top3(~tune)
        rec[f"{space}_top1"] = float(s.max())
        rec[f"{space}_top1_repo"] = str(krepo[int(s.argmax())])
        rec[f"{space}_mean"] = float(s.mean())
json.dump(out, open(HERE / "sim.json", "w"))
print("tasks scored", len(out))
