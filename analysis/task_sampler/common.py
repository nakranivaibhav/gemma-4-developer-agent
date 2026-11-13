"""Shared loaders for the sampler study (outputs in runs/analysis/task_sampler, local only)."""
import collections, csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only


def meta():
    return {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/train_v3.csv"))}


def tries():
    return [json.loads(l) for l in open(HERE / "tries.jsonl")]


def trained_groups():
    """{uid8: step trained} from the run's trained.jsonl."""
    out = {}
    for l in open(ROOT / "runs/rl/e4b_long1_box/run/trained.jsonl"):
        r = json.loads(l)
        for g in r["groups"]:
            out[g[:8]] = r["step"]
    return out


def groups(outcome="strict"):
    """One record per dealt group (uid8): task, the 8 tries' rewards, kind (mixed / all_fail / all_pass / short)."""
    key = "strict_reward" if outcome == "strict" else "atcut_reward"
    g = collections.OrderedDict()
    for t in tries():
        d = g.setdefault(t["uid8"], {"uid8": t["uid8"], "dir_step": t["dir_step"], "tries": [], "ids": set()})
        d["tries"].append(t)
        if t.get("id"):
            d["ids"].add(t["id"])
        elif t.get("task_ids"):
            d["ids"].update(t["task_ids"])
    tg = trained_groups()
    out = []
    for u, d in g.items():
        ids = sorted(d["ids"])
        scored = [t for t in d["tries"] if not t.get("no_ledger") and t[key] is not None]
        k = sum(1 for t in scored if t[key] == 1.0)
        n = len(scored)
        if n < 2:
            kind = "short"
        elif 0 < k < n:
            kind = "mixed"
        elif k == 0:
            kind = "all_fail"
        else:
            kind = "all_pass"
        starts = [t["start"] for t in d["tries"] if t.get("start")]
        ends = [t["led_mtime"] for t in d["tries"] if t.get("led_mtime")]
        out.append({"uid8": u, "dir_step": d["dir_step"], "task": ids[0] if ids else None, "n_ids": len(ids),
                    "n_folders": len(d["tries"]), "n": n, "k": k, "kind": kind, "trained_step": tg.get(u),
                    "start": min(starts) if starts else None, "end": max(ends) if ends else None,
                    "tries": d["tries"]})
    return out
