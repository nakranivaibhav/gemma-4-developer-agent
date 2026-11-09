"""Phase 0 reference, GPU half (docs/async_rl.md section 9): run today's trainer on the frozen slice, twice, and keep
everything later phases compare against. Needs one free GPU (~30 GB); nothing else runs on it meanwhile.

    envs/verl/bin/python -m training.verl_ext.ref.replay                      # 2 runs with the main .venv, 1 with envs/verl
    envs/verl/bin/python -m training.verl_ext.ref.replay --dry                # checks and plan only, no GPU
    envs/verl/bin/python -m training.verl_ext.ref.replay --resume             # keep finished runs

Each run is training/rl/train_step.py, unchanged, on runs/rl/ref/<name>/step/batch.json.gz from the step's adapter_in,
with the run's own config. A thin wrapper records the trainer's per-token log-probs of every trained segment on the
way (epoch 1 runs at adapter_in, so they are the log-probs at the rollout policy). Per run, under replays/<label>/:
train_metrics.json (loss, grad norm, mismatch, support), adapter_out/, logprobs.pt. Then noise.json: the spread
between the two runs of the same env (the phase 4 tolerance), the spread across envs (main .venv vs envs/verl: torch
2.11 vs 2.10, transformers 5.12.1 vs 5.13.1, compressed-tensors 0.19.0 vs 0.15.0.1, safetensors 0.7.0 vs 0.8.0), and
the size of the update itself, so a spread can be read against it.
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


def one(argv) -> None:
    """In the child: train_step.main with a recording scorer."""
    sys.path.insert(0, str(ROOT))
    import torch

    from training.rl import logprob, train_step

    dump = Path(argv[argv.index("--dump") + 1])
    argv = [a for i, a in enumerate(argv) if a != "--dump" and (i == 0 or argv[i - 1] != "--dump")]
    rec: list = []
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

    logprob.Scorer.from_config = staticmethod(lambda model, cfg: Recording(orig(model, cfg)))
    train_step.main(argv)
    batch = train_step.read_batch(Path(argv[argv.index("--step-dir") + 1]) / "batch.json.gz")
    idx = [i for i, s in enumerate(batch.segments) if train_step.trained(s)]
    assert len(rec) == len(idx), (len(rec), len(idx))
    assert "training.verl_ext" not in sys.modules, "the reference ran with our verl patches imported"
    torch.save({"segments": idx, "logprobs": rec}, dump)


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


def metrics_diff(a: dict, b: dict) -> dict:
    ea, eb = a["epochs"][0], b["epochs"][0]
    return {"loss": [ea["loss"], eb["loss"], abs(ea["loss"] - eb["loss"])],
            "grad_norm": [ea["grad_norm"], eb["grad_norm"], abs(ea["grad_norm"] - eb["grad_norm"])],
            "k3_kl": [a.get("mismatch", {}).get("k3_kl"), b.get("mismatch", {}).get("k3_kl")]}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--one":
        return one(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, default=REF)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--resume", action="store_true", help="keep runs that already wrote train_metrics.json")
    ap.add_argument("--need-mb", type=int, default=30000)
    a = ap.parse_args(argv)
    m = json.loads((a.ref / "manifest.json").read_text())
    from training.verl_ext.ref.freeze import check
    bad = check(a.ref)
    if bad:
        raise SystemExit(f"reference changed since it was frozen: {bad}")
    adapter_in = ROOT / Path(next(iter(m["adapter_in"]))).parent
    step = m["source"]["step"]
    plan = []
    for label, py in RUNS:
        work = a.ref / "replays" / label
        cmd = [str(py), str(Path(__file__).resolve()), "--one",        # a script, not -m: training.verl_ext stays unimported
               "--config", str(a.ref / "config.yaml"),
               "--step-dir", str(work), "--adapter-in", str(adapter_in), "--step", str(step),
               "--dump", str(work / "logprobs.pt")]
        plan.append((label, work, cmd))
    free = gpu_free_mb()
    print(f"REPLAY_PLAN ref={a.ref.name} adapter_in={adapter_in.relative_to(ROOT)} step={step} gpu_free_mb={free}")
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
    runs = {label: (work, json.loads((work / "train_metrics.json").read_text())) for label, work, _ in plan}
    (wa, ma), (wb, mb), (wc, mc) = runs["venv_a"], runs["venv_b"], runs["verl_a"]
    noise = {
        "same_env": {"metrics": metrics_diff(ma, mb), "logprobs": logprob_diff(wa / "logprobs.pt", wb / "logprobs.pt"),
                     "adapter_out": adapter_diff(wa / "adapter_out", wb / "adapter_out")},
        "across_env": {"metrics": metrics_diff(ma, mc), "logprobs": logprob_diff(wa / "logprobs.pt", wc / "logprobs.pt"),
                       "adapter_out": adapter_diff(wa / "adapter_out", wc / "adapter_out")},
        "update_size": adapter_diff(adapter_in, wa / "adapter_out"),
    }
    (a.ref / "replays/noise.json").write_text(json.dumps(noise, indent=1))
    print("REPLAY_DONE " + json.dumps(noise))


if __name__ == "__main__":
    main()
