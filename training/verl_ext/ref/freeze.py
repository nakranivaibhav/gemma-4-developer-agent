"""Phase 0 reference (docs/async_rl.md section 9): freeze a small, exact slice of a saved sync-loop step.

    envs/verl/bin/python -m training.verl_ext.ref.freeze                  # run 9 step 14, 4 mixed groups, seed 0
    envs/verl/bin/python -m training.verl_ext.ref.freeze --check          # re-hash everything, fail on any change

Writes runs/rl/ref/<name>/ (local, not in git):
  step/batch.json.gz     the step's batch cut to the chosen groups: their tries and segments unchanged, n_tries and
                         n_tokens recounted with the loop's own rules (checked first on the full step, exactly)
  captures.jsonl.gz      the proxy capture records of those tries (for the phase 3 agent-loop replay)
  config.yaml            the run's config, as the run used it
  manifest.json          sha256 of every input and output file, the selection, the full step's own measured
                         numbers (loss, grad norm, mismatch, support) and the code state of training/rl
The adapters stay where they are (533 MB each) and are pinned by sha256: adapter_in = the policy that rolled out
the step, adapter_out = what the real step produced from the full batch.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha(path: Path) -> dict:
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(path.rglob("*")) if p.is_file()}


def counted_tokens(capture: dict, rollout_ids: set[str]) -> int:
    """n_tokens as training/rl/batch.make counts it: completion tokens of every call the loop keeps."""
    return sum(len(c.get("completion_ids", [])) for rid in rollout_ids for c in capture.get(rid, []))


def code_state() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "training/rl"], cwd=ROOT, capture_output=True,
                           text=True).stdout.splitlines()
    files = {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "training/rl").glob("*.py"))}
    return {"git_head": head, "training_rl_uncommitted": dirty, "training_rl_sha256": files}


def freeze(run: Path, step: int, groups: int, seed: int, out: Path) -> dict:
    from training.rl.rollouts import read_capture

    sd = run / f"step_{step:04d}"
    prev = run / f"step_{step - 1:04d}"
    batch = json.load(gzip.open(sd / "batch.json.gz", "rt"))
    metrics = next(json.loads(x) for x in open(run / "metrics.jsonl") if json.loads(x)["step"] == step)
    rollout_done = json.loads((sd / "rollout.done").read_text())
    run_id = Path(rollout_done["capture"]).parent.name                      # rl_<name>_s<step>
    cap_path = run / "traces_box" / run_id / "requests.jsonl.gz"
    capture, cap_stats = read_capture(cap_path)

    # the recount rules reproduce the full step exactly before they are trusted on a slice
    valid = {t["rollout_id"] for t in batch["tries"] if t["exclude"] is None}
    assert len(valid) == batch["n_tries"], (len(valid), batch["n_tries"])
    assert counted_tokens(capture, valid) == batch["n_tokens"], (counted_tokens(capture, valid), batch["n_tokens"])

    by_task = defaultdict(list)
    for t in batch["tries"]:
        by_task[t["task"]].append(t)
    mixed = sorted(task for task, ts in by_task.items() if any(t["adv"] != 0 for t in ts))
    chosen = sorted(random.Random(seed).sample(mixed, groups))
    tries = [t for t in batch["tries"] if t["task"] in chosen]
    ids = {t["rollout_id"] for t in tries}
    segs = [s for s in batch["segments"] if s["rollout_id"] in ids]
    sub_valid = {t["rollout_id"] for t in tries if t["exclude"] is None}
    sub = {**batch, "tries": tries, "segments": segs, "n_tries": len(sub_valid),
           "n_tokens": counted_tokens(capture, sub_valid),
           "stats": {"note": "slice of the full step; stats of the full step are in manifest.json full_step"}}

    adapter_in = prev / "adapter_out"
    adapter_out = sd / "adapter_out"
    assert sha256(adapter_in / "adapter_model.safetensors")[:16] == batch["policy_sha"], "adapter_in is not the policy"
    assert sha256(adapter_out / "adapter_model.safetensors")[:16] == metrics["train"]["adapter_out"]

    if out.exists():
        shutil.rmtree(out)
    (out / "step").mkdir(parents=True)
    with gzip.open(out / "step/batch.json.gz", "wt") as fh:
        json.dump(sub, fh)
    with gzip.open(cap_path, "rt") as src, gzip.open(out / "captures.jsonl.gz", "wt") as dst:
        for line in src:
            if json.loads(line).get("rollout_id") in ids:
                dst.write(line)
    shutil.copy(run / "config.yaml", out / "config.yaml")

    seg_len = [len(s["ids"]) for s in segs]
    manifest = {
        "name": out.name,
        "source": {"run": str(run.relative_to(ROOT)), "step": step, "capture": str(cap_path.relative_to(ROOT)),
                   "capture_stats": cap_stats},
        "selection": {"groups": groups, "seed": seed, "rule": "random.Random(seed).sample(sorted mixed tasks)",
                      "tasks": chosen, "tries": len(tries), "segments": len(segs),
                      "trained_segments": sum(1 for s in segs if any(s["mask"][1:]) and (s["adv"] != 0 or s.get("adv_spans"))),
                      "segment_tokens": sum(seg_len), "max_segment_tokens": max(seg_len),
                      "target_tokens": sum(sum(s["mask"]) for s in segs),
                      "with_adv_spans": sum(1 for s in segs if s.get("adv_spans")),
                      "with_back": sum(1 for s in segs if any(s.get("back") or [])),
                      "kinds": sorted({t["kind"] for t in tries}), "n_tries": sub["n_tries"], "n_tokens": sub["n_tokens"]},
        "full_step": {"n_tries": batch["n_tries"], "n_tokens": batch["n_tokens"], "segments": len(batch["segments"]),
                      "stats": batch["stats"], "train": metrics["train"], "measured_on": "the run's own box, " +
                      "one GPU (trainer.num_processes 1), main .venv of that time"},
        "adapter_in": tree_sha(adapter_in),
        "adapter_out_full_step": tree_sha(adapter_out),
        "files": {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()},
        "inputs": {str(p.relative_to(ROOT)): sha256(p) for p in
                   [sd / "batch.json.gz", cap_path, run / "config.yaml", sd / "rollout_server.json", run / "metrics.jsonl"]},
        "code": code_state(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def check(out: Path, groups=("inputs", "adapter_in", "adapter_out_full_step")) -> list[str]:
    """Every hash in the manifest still matches: the slice's own files and the pinned groups a caller uses. Returns the
    paths that changed or are gone. Run 9's step-13 adapter (e4b_v9_s0014_g4's adapter_in) was deleted from disk in a
    cleanup on 2026-11-09; callers name the groups they read."""
    m = json.loads((out / "manifest.json").read_text())
    bad = [p for p, h in m["files"].items() if sha256(out / p) != h]
    for group in groups:
        bad += [p for p, h in m[group].items() if not (ROOT / p).exists() or sha256(ROOT / p) != h]
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=ROOT / "runs/rl/e4b_v9")
    ap.add_argument("--step", type=int, default=14)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or ROOT / "runs/rl/ref" / f"{a.run.name}_s{a.step:04d}_g{a.groups}"
    if a.check:
        bad = check(out)
        print("REF_CHECK " + ("ok" if not bad else "CHANGED " + " ".join(bad)))
        raise SystemExit(1 if bad else 0)
    run = a.run if a.run.is_absolute() else ROOT / a.run      # not resolved: runs/ may be a symlink
    m = freeze(run, a.step, a.groups, a.seed, out)
    print("REF_FROZEN " + json.dumps({"out": str(out.relative_to(ROOT)), **m["selection"]}))


if __name__ == "__main__":
    main()
