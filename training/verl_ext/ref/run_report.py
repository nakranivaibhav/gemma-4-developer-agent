"""What a verl_ext run did, from its files (docs/async_rl.md phase 5): per queue step, its tries, the calls a weight
push cut off and H2 sent again, the policy versions their tokens were sampled under (H4) and the prompt tokens vLLM
prefilled again for them; per training step, verl's timing and staleness metrics and ours (M1).

    python3 training/verl_ext/ref/run_report.py runs/rl/<run>

Reads only tries/step_NNNN/<run id>/{rows.json, ledger.jsonl, requests.jsonl.gz} (agent_loop.py) and the run's
metrics_*.jsonl. step_NNNN is the step a try's prompt was queued at; in the async modes its calls can be sampled under
later versions. A resent part's prompt is the call's prompt plus all it sampled before the cut, and the engine
prefills all of it again: the pause before a push clears the prefix cache, and colocate's sleep frees the KV cache.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

METRICS = ("timing_s/gen", "timing_s/update_actor", "timing_s/update_weights", "timing_s/step",
           "training/off_policy/trajectory_staleness/min", "training/off_policy/trajectory_staleness/max")


def calls(capture: Path):
    """The capture's recorded calls (the proxy's tito records); calls it could not record are skipped."""
    with gzip.open(capture, "rt") as fh:
        for line in fh:
            rec = json.loads(line).get("tito") or {}
            if "prompt_ids" in rec:
                yield rec


def reprefill(rec: dict) -> int:
    """Prompt tokens prefilled again for a call's resent parts: each part after the first starts from the call's
    prompt plus every token sampled before it."""
    total, done = 0, 0
    for i, (_, n) in enumerate(rec.get("versions") or []):
        if i:
            total += len(rec["prompt_ids"]) + done
        done += n
    return total


def step_report(folder: Path) -> dict:
    c, versions, exclude, errors, walls = Counter(), Counter(), Counter(), Counter(), []
    for d in sorted(p for p in folder.iterdir() if p.is_dir()):
        c["tries"] += 1
        rows = json.loads((d / "rows.json").read_text()) if (d / "rows.json").exists() else {"exclude": "no rows.json"}
        exclude[rows.get("exclude") or "trained"] += 1
        c["solved"] += bool(rows.get("solved"))
        c["harness_exit_not_0"] += rows.get("harness_exit", 0) != 0
        if (d / "ledger.jsonl").exists():
            for line in (d / "ledger.jsonl").read_text().splitlines():
                r = json.loads(line)
                walls.append(float(r.get("wall_seconds") or 0))
                c["kaggle_cut"] += bool(r.get("kaggle_cut"))
                if r.get("harness_error"):
                    errors[str(r["harness_error"])[:80]] += 1
        seen = set()
        if (d / "requests.jsonl.gz").exists():
            for rec in calls(d / "requests.jsonl.gz"):
                c["calls"] += 1
                v = rec.get("versions")
                if v is None:
                    c["calls_without_versions"] += 1
                    continue
                if len(v) > 1:
                    c["resent_calls"] += 1
                    c["resent_parts"] += len(v) - 1
                    c["reprefill_tokens"] += reprefill(rec)
                for ver, n in v:
                    versions[ver] += n
                    seen.add(ver)
        c["tries_spanning_versions"] += len(seen) > 1
    walls.sort()
    return {"counts": dict(c), "exclude": dict(exclude), "harness_errors": dict(errors),
            "tokens_per_version": dict(sorted(versions.items(), key=lambda kv: (kv[0] is None, kv[0]))),
            "wall_s_median": walls[len(walls) // 2] if walls else None, "wall_s_max": walls[-1] if walls else None}


def metrics(run: Path) -> list[dict]:
    out = []
    for f in sorted(run.glob("metrics_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            d = r.get("data", {})
            keep = {k: d[k] for k in METRICS if k in d}
            keep.update({k: d[k] for k in sorted(d) if k.startswith("verl_ext/staleness/")})
            out.append({"step": r.get("step"), **keep})
    return out


def main(run: Path) -> None:
    for folder in sorted((run / "tries").glob("step_*")):
        print(folder.name, json.dumps(step_report(folder)))
    for m in metrics(run):
        print("metrics", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
