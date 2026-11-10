"""Phase 0 reference, GPU half (docs/async_rl.md section 9): run today's trainer on the frozen slice, twice, and keep
everything later phases compare against. Needs one free GPU (~30 GB); nothing else runs on it meanwhile.

    envs/verl/bin/python -m training.verl_ext.ref.replay                      # 2 runs with the main .venv, 1 with envs/verl
    envs/verl/bin/python -m training.verl_ext.ref.replay --dry                # checks and plan only, no GPU
    envs/verl/bin/python -m training.verl_ext.ref.replay --resume             # keep finished runs
    envs/verl/bin/python -m training.verl_ext.ref.replay --adapter adapter_out_full_step --labels verl_a
    envs/verl/bin/python -m training.verl_ext.ref.replay --adapter adapter_out_full_step --grads    # phase 4's floors

Each run is training/rl/train_step.py, unchanged, on runs/rl/ref/<name>/step/batch.json.gz from the step's adapter_in,
with the run's own config. A thin wrapper records the trainer's per-token log-probs of every trained segment on the
way (epoch 1 runs at adapter_in, so they are the log-probs at the rollout policy). Per run, under replays/<label>/:
train_metrics.json (loss, grad norm, mismatch, support), adapter_out/, logprobs.pt. Then noise.json: the spread
between the two runs of the same env (the phase 4 tolerance), the spread across envs (main .venv vs envs/verl: torch
2.11 vs 2.10, transformers 5.12.1 vs 5.13.1, compressed-tensors 0.19.0 vs 0.15.0.1, safetensors 0.7.0 vs 0.8.0), and
the size of the update itself, so a spread can be read against it.

--adapter adapter_out_full_step starts from the step's output instead (labels get "_out"; no noise.json), for checks
that need the trainer's log-probs under an adapter still on disk: run 9's step-13 adapter, adapter_in, was deleted in
a cleanup on 2026-11-09. Each such run names that adapter as the rollout policy in its own copy of the batch, past
run 9's on-policy guard (train_step.py:309), so it scores the step's tokens under it; its loss and mismatch are
off-policy and mean nothing. replays/verl_a_out/logprobs.pt is test_actor_parity.py's reference.

--grads also saves each run's LoRA gradient as the trainer has it just before the clip (grads.pt, name -> fp32 tensor),
under replays/grads/<label>/ so the parity reference is left alone, and writes replays/grads/noise.json with the
gradient spreads phase 4 sets its bars from: norm gap, cosine and the difference's l2, same env and across envs. With
adapter_out_full_step it also says whether verl_a_out's log-probs came out bitwise equal to the parity reference's.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REF = ROOT / "runs/rl/ref/e4b_v9_s0014_g4"
RUNS = [("venv_a", ROOT / ".venv/bin/python"), ("venv_b", ROOT / ".venv/bin/python"),
        ("verl_a", ROOT / "envs/verl/bin/python")]
SUFFIX = {"adapter_in": "", "adapter_out_full_step": "_out"}       # replays/<label><suffix>


def one(argv) -> None:
    """In the child: train_step.main with a recording scorer."""
    sys.path.insert(0, str(ROOT))
    import torch

    from training.rl import logprob, train_step

    dump, argv = pop(argv, "--dump")
    grads, argv = pop(argv, "--grads")
    rec: list = []
    held: dict = {}
    orig = logprob.Scorer.from_config

    class Recording:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, ids, mask, temperature, **kw):
            lp, raw = self.inner(ids, mask, temperature, **kw)
            rec.append(lp.detach().float().cpu())
            return lp, raw

        def __getattr__(self, name):              # .last (support stats) and anything else the loop reads
            return getattr(self.inner, name)

    def from_config(model, cfg):
        held["model"] = model
        return Recording(orig(model, cfg))

    logprob.Scorer.from_config = staticmethod(from_config)
    if grads:
        clip = train_step.Dist.clip

        def dumping_clip(self, params, max_norm):           # once: ppo_epochs is 1 in run 9's config
            assert not grads.exists(), "the clip ran twice"
            torch.save({n: p.grad.detach().float().cpu() for n, p in held["model"].named_parameters()
                        if p.grad is not None}, grads)
            return clip(self, params, max_norm)

        train_step.Dist.clip = dumping_clip
    train_step.main(argv)
    assert not grads or grads.exists(), "the trainer never clipped"
    batch = train_step.read_batch(Path(argv[argv.index("--step-dir") + 1]) / "batch.json.gz")
    idx = [i for i, s in enumerate(batch.segments) if train_step.trained(s)]
    assert len(rec) == len(idx), (len(rec), len(idx))
    assert "training.verl_ext" not in sys.modules, "the reference ran with our verl patches imported"
    torch.save({"segments": idx, "logprobs": rec}, dump)


def pop(argv: list[str], flag: str) -> tuple[Path | None, list[str]]:
    """The value after `flag` (None when absent) and argv without the two."""
    if flag not in argv:
        return None, argv
    i = argv.index(flag)
    return Path(argv[i + 1]), argv[:i] + argv[i + 2:]


def gpu_free_mb() -> int:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        return max(int(x) for x in out.split())
    except Exception:
        return 0


def adapter_diff(a: Path, b: Path) -> dict:
    from safetensors.torch import load_file
    x, y = load_file(str(a / "adapter_model.safetensors")), load_file(str(b / "adapter_model.safetensors"))
    assert x.keys() == y.keys()
    d = [(x[k].float() - y[k].float()).abs() for k in x]
    return {"max_abs": max(t.max().item() for t in d),
            "mean_abs": sum(t.sum().item() for t in d) / sum(t.numel() for t in d),
            "l2": sum((t ** 2).sum().item() for t in d) ** 0.5}


def logprob_diff(a: Path, b: Path) -> dict:
    import torch
    x, y = torch.load(a), torch.load(b)
    assert x["segments"] == y["segments"]
    d = torch.cat([(p - q).abs() for p, q in zip(x["logprobs"], y["logprobs"])])
    return {"n": d.numel(), "max_abs": d.max().item(), "mean_abs": d.mean().item(),
            "p99_abs": d.quantile(0.99).item() if d.numel() < 2 ** 24 else None}


def grad_diff(a, b) -> dict:
    """Two runs' LoRA gradients as single vectors (float64 sums): their norms, the relative norm gap, the cosine, and
    the l2 of their difference relative to the first's norm. a, b: grads.pt paths or {name: tensor}."""
    import torch
    x, y = (p if isinstance(p, dict) else torch.load(p) for p in (a, b))
    assert x.keys() == y.keys() and all(x[k].shape == y[k].shape for k in x)
    dot = nx = ny = nd = 0.0
    for k in x:
        p, q = x[k].double(), y[k].double()
        dot, nx, ny = dot + (p * q).sum().item(), nx + (p * p).sum().item(), ny + (q * q).sum().item()
        nd += ((p - q) ** 2).sum().item()
    nx, ny, nd = nx ** 0.5, ny ** 0.5, nd ** 0.5
    cos = dot / (nx * ny)
    return {"tensors": len(x), "numel": sum(v.numel() for v in x.values()), "norm": [nx, ny],
            "norm_rel_gap": abs(nx - ny) / nx, "cos": cos, "one_minus_cos": 1 - cos, "diff_l2_rel": nd / nx}


def metrics_diff(a: dict, b: dict) -> dict:
    ea, eb = a["epochs"][0], b["epochs"][0]
    return {"loss": [ea["loss"], eb["loss"], abs(ea["loss"] - eb["loss"])],
            "grad_norm": [ea["grad_norm"], eb["grad_norm"], abs(ea["grad_norm"] - eb["grad_norm"])],
            "k3_kl": [a.get("mismatch", {}).get("k3_kl"), b.get("mismatch", {}).get("k3_kl")]}


def name_policy(batch_gz: Path, adapter: Path) -> None:
    """Name `adapter` as the rollout policy in a run's own copy of the batch (sha256, first 16 hex, as run 9 pins it)."""
    import gzip
    import hashlib

    with gzip.open(batch_gz, "rt") as f:
        b = json.load(f)
    b["policy_sha"] = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()[:16]
    with gzip.open(batch_gz, "wt") as f:
        json.dump(b, f)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--one":
        return one(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, default=REF)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--resume", action="store_true", help="keep runs that already wrote train_metrics.json")
    ap.add_argument("--need-mb", type=int, default=30000)
    ap.add_argument("--adapter", choices=list(SUFFIX), default="adapter_in", help="the slice's adapter to start from")
    ap.add_argument("--labels", nargs="+", choices=[label for label, _ in RUNS], help="only these runs (no noise.json)")
    ap.add_argument("--grads", action="store_true", help="also save each run's LoRA gradient; runs go to replays/grads/")
    a = ap.parse_args(argv)
    m = json.loads((a.ref / "manifest.json").read_text())
    from training.verl_ext.ref.freeze import check
    bad = check(a.ref, ("inputs", a.adapter))
    if bad:
        raise SystemExit(f"reference changed since it was frozen: {bad}")
    adapter_in = ROOT / Path(next(iter(m[a.adapter]))).parent
    step = m["source"]["step"]
    plan = []
    for label, py in RUNS:
        if a.labels and label not in a.labels:
            continue
        label += SUFFIX[a.adapter]
        work = a.ref / "replays" / ("grads" if a.grads else "") / label
        cmd = [str(py), str(Path(__file__).resolve()), "--one",        # a script, not -m: training.verl_ext stays unimported
               "--config", str(a.ref / "config.yaml"),
               "--step-dir", str(work), "--adapter-in", str(adapter_in), "--step", str(step),
               "--dump", str(work / "logprobs.pt"), *(["--grads", str(work / "grads.pt")] if a.grads else [])]
        plan.append((label, work, cmd))
    free = gpu_free_mb()
    print(f"REPLAY_PLAN ref={a.ref.name} {a.adapter}={adapter_in.relative_to(ROOT)} step={step} gpu_free_mb={free}")
    for label, work, cmd in plan:
        print(f"  {label}: {' '.join(c.replace(str(ROOT) + '/', '') for c in cmd)}")
    if a.dry:
        return
    if free < a.need_mb:
        raise SystemExit(f"need {a.need_mb} MB free on one GPU, have {free}")
    for label, work, cmd in plan:
        if a.resume and (work / "train_metrics.json").exists():
            print(f"REPLAY_KEEP {label} (train_metrics.json present)", flush=True)
            continue
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        shutil.copy(a.ref / "step/batch.json.gz", work / "batch.json.gz")
        if a.adapter != "adapter_in":
            name_policy(work / "batch.json.gz", adapter_in)
        # without VERL_USE_EXTERNAL_MODULES: the trainer imports verl, which would then import our patches
        env = {**{k: v for k, v in os.environ.items() if k != "VERL_USE_EXTERNAL_MODULES"}, "PYTHONPATH": str(ROOT)}
        print(f"REPLAY_RUN {label}", flush=True)
        # the child's output goes to its own train.log AND to stdout: a watchdog on our log must see it live
        with open(work / "train.log", "w") as log, subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(f"[{label}] {line}", end="", flush=True)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    if a.labels or (a.adapter != "adapter_in" and not a.grads):
        print("REPLAY_DONE " + " ".join(label for label, _, _ in plan))
        return
    sfx = SUFFIX[a.adapter]
    runs = {label: (work, json.loads((work / "train_metrics.json").read_text())) for label, work, _ in plan}
    (wa, ma), (wb, mb), (wc, mc) = runs["venv_a" + sfx], runs["venv_b" + sfx], runs["verl_a" + sfx]

    def spread(w1, m1, w2, m2) -> dict:
        out = {"metrics": metrics_diff(m1, m2), "logprobs": logprob_diff(w1 / "logprobs.pt", w2 / "logprobs.pt"),
               "adapter_out": adapter_diff(w1 / "adapter_out", w2 / "adapter_out")}
        return {**out, "grads": grad_diff(w1 / "grads.pt", w2 / "grads.pt")} if a.grads else out

    noise = {"start": a.adapter, "same_env": spread(wa, ma, wb, mb), "across_env": spread(wa, ma, wc, mc),
             "update_size": adapter_diff(adapter_in, wa / "adapter_out")}
    parity_ref = a.ref / "replays/verl_a_out/logprobs.pt"
    if a.grads and sfx == "_out" and parity_ref.exists():
        noise["verl_a_out_vs_parity_ref"] = logprob_diff(wc / "logprobs.pt", parity_ref)
    (a.ref / "replays" / ("grads" if a.grads else "") / "noise.json").write_text(json.dumps(noise, indent=1))
    print("REPLAY_DONE " + json.dumps(noise))


if __name__ == "__main__":
    main()
