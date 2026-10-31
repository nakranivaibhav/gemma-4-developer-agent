"""One RL update: adapter vN + the step's batch -> adapter vN+1 (+ optimizer state, metrics).

usage: uv run python -m training.rl.train_step --config C.yaml --step-dir runs/rl/<name>/step_0003 \
           --adapter-in DIR [--optim-in FILE] --step 3

Per epoch: zero_grad; for every segment: forward, verl policy loss with the step's global counts, backward
(gradient accumulation); then one clip + optimizer step. Epoch 1 runs at the rollout weights, so its detached
log-probs are the "old" log-probs (ratio exactly 1, verl-style recompute); later epochs reuse them (PPO).
vLLM's own log-probs are raw (temperature 1, before top-k/top-p): they are only compared, at temperature 1, as the
rollout-vs-trainer mismatch metric. (vLLM's processed_logprobs mode would switch its top-k/top-p sampler from
FlashInfer to the PyTorch path: a sampling change, so it stays off.)

KL (algo.use_kl_loss): before epoch 1, one no-grad pass scores every trained segment under the frozen reference
(RefScorer: algo.kl_ref "init" = init_adapter loaded as a second adapter "ref", "base" = adapter disabled); every
epoch then adds kl_coef * KL(policy || ref) to the loss, scaled like the policy loss (losses.kl_segment_loss).
Only trained segments (advantage != 0) carry the KL term: a zero-advantage try is not forwarded at all.

The on-policy guard: the batch was rolled out with adapter sha X; the adapter loaded here must be X.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before torch import

import torch

from . import config as C, losses
from .batch import Batch
from .publish import sha16


def lr_at(optim, step: int) -> float:
    return optim.lr * min(1.0, (step + 1) / optim.warmup_steps) if optim.warmup_steps else optim.lr


def trained(segment) -> bool:
    """A segment the loss sees: it has sampled target tokens and a non-zero advantage."""
    return any(segment["mask"][1:]) and segment["adv"] != 0


def train_batch(score, params, opt, batch: Batch, algo, temperature: float, max_grad_norm: float,
                log_mismatch: bool = True, device="cuda", ref=None) -> dict:
    """score(ids, mask, temperature, raw) -> (logp (T-1,), raw_logp (T-1,) | None). Returns metrics.
    ref(segments, temperature) -> [ref logp (T-1,)] per segment, no grad: needed when algo.use_kl_loss."""
    cfg = losses.make_config(algo, batch.n_tries, batch.n_tokens)
    use_kl = bool(getattr(algo, "use_kl_loss", False))
    old: dict[int, torch.Tensor] = {}
    ref_lp: dict[int, torch.Tensor] = {}
    diffs: list[torch.Tensor] = []
    epochs = []
    out = {}
    if use_kl:
        if ref is None:
            raise ValueError("algo.use_kl_loss needs a reference scorer")
        t0 = time.time()
        idx = [i for i, s in enumerate(batch.segments) if trained(s)]
        for i, r in zip(idx, ref([batch.segments[i] for i in idx], temperature)):
            ref_lp[i] = r.detach()
        out["ref_seconds"] = round(time.time() - t0, 1)
    for epoch in range(algo.ppo_epochs):
        opt.zero_grad(set_to_none=True)
        t0, loss_sum, n_seg, agg = time.time(), 0.0, 0, {}
        kl_sum, kl_loss_sum = 0.0, 0.0
        for i, s in enumerate(batch.segments):
            if not trained(s):
                continue
            resp = torch.tensor(s["mask"][1:], device=device)
            lp, raw = score(s["ids"], s["mask"], temperature, raw=log_mismatch and epoch == 0)
            if epoch == 0:
                old[i] = lp.detach()
            loss, m = losses.segment_loss(algo.policy_loss, lp, old[i], s["adv"], resp, cfg)
            if use_kl:
                kl_loss, kl_tok = losses.kl_segment_loss(lp, ref_lp[i], resp, cfg, algo.kl_type)
                loss = loss + algo.kl_coef * kl_loss
                kl_sum += kl_tok
                kl_loss_sum += kl_loss.item()
            loss.backward()
            loss_sum += loss.item()
            n_seg += 1
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v * float(resp.sum())
            if raw is not None:
                v_old = torch.tensor([x if x is not None else 0.0 for x in s["old_logp"][1:]], device=device)
                diffs.append((raw - v_old)[resp.bool()].float().cpu())
            del lp, raw, loss
        grads = [p.grad for p in params if p.grad is not None]
        gn = torch.nn.utils.clip_grad_norm_(params, max_grad_norm).item() if grads else 0.0
        if not math.isfinite(gn):
            raise FloatingPointError(f"epoch {epoch}: grad norm {gn}")
        opt.step()
        tok = sum(sum(s["mask"]) for s in batch.segments if s["adv"] != 0)
        e = {"loss": loss_sum, "grad_norm": gn, "segments": n_seg, "seconds": round(time.time() - t0, 1),
             **{k: v / max(tok, 1) for k, v in agg.items()}}
        if use_kl:                 # kl: mean per-token KL estimate at this epoch's start weights; kl_loss: unscaled
            e.update(kl=kl_sum / max(tok, 1), kl_loss=kl_loss_sum, kl_coef=algo.kl_coef)
        epochs.append(e)
    out.update(epochs=epochs, n_tries=batch.n_tries, n_tokens=batch.n_tokens,
               trained_target_tokens=sum(sum(s["mask"]) for s in batch.segments if s["adv"] != 0))
    if diffs:
        d = torch.cat(diffs)
        r = d.exp()
        out["mismatch"] = {"n": d.numel(), "mean_diff": d.mean().item(), "mean_abs_diff": d.abs().mean().item(),
                           "p99_abs_diff": d.abs().quantile(0.99).item() if d.numel() < 2 ** 24 else None,
                           "k3_kl": (r - 1 - d).mean().item(),   # KL(vLLM || trainer) estimate at temperature 1
                           "ratio_in_0.8_1.2": ((r > 0.8) & (r < 1.2)).float().mean().item()}
    return out


def load_policy(cfg: C.RLConfig, adapter_dir: Path):
    from peft import PeftModel

    from training import gemma_lora

    base = gemma_lora.load_base(C.ROOT / cfg.model.model_dir, offload_ple=cfg.model.offload_ple)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    for m in model.modules():                 # pi here = the policy vLLM sampled from: vLLM has no dropout
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


class RefScorer:
    """Reference log-probs for the KL term, on the policy model itself (no second copy of the base weights).
    adapter_dir: a frozen second adapter "ref" (e.g. the SFT or zero-init start); None: the base (adapter disabled).
    PEFT traps handled here, both measured 2026-10-30 in the notebook:
    - load_adapter(is_trainable=False) ends with model.eval(), which turns gradient checkpointing OFF (HF only
      checkpoints when model.training): one 2.4k-token segment peaked at 25.6 GB instead of 11.8. model.train() again.
    - set_adapter(name) freezes every other adapter; the exact trainable set is restored and checked after a pass.
    - the loaded adapter's lora_dropout is live again after model.train(): set to 0, like load_policy does."""

    def __init__(self, model, score, adapter_dir: Path | None):
        self.model, self.score, self.base = model, score, adapter_dir is None
        self.trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        if adapter_dir is not None:
            model.load_adapter(str(adapter_dir), adapter_name="ref", is_trainable=False)
            model.train()
            for mod in model.modules():       # the new adapter brings its own lora_dropout (0.05): in train mode it
                if isinstance(mod, torch.nn.Dropout):   # would make the reference log-probs random
                    mod.p = 0.0
            if any(".ref." in n for n in self._trainable_now()):
                raise RuntimeError("reference adapter is trainable")

    def _trainable_now(self):
        return {n for n, p in self.model.named_parameters() if p.requires_grad}

    def __call__(self, segments, temperature: float) -> list[torch.Tensor]:
        m = self.model
        try:
            if self.base:
                ctx = m.disable_adapter()
            else:
                m.set_adapter("ref", inference_mode=True)
                ctx = contextlib.nullcontext()
            with ctx, torch.no_grad():
                return [self.score(s["ids"], s["mask"], temperature)[0].detach() for s in segments]
        finally:
            if not self.base:
                m.set_adapter("default")
            for n, p in m.named_parameters():
                p.requires_grad_(n in self.trainable)
            if self._trainable_now() != self.trainable or m.active_adapter != "default" or not m.training:
                raise RuntimeError("policy state changed by the reference pass")


def read_batch(path: Path) -> Batch:
    with gzip.open(path, "rt") as fh:
        return Batch.from_dict(json.load(fh))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--step-dir", type=Path, required=True)
    ap.add_argument("--adapter-in", type=Path, required=True)
    ap.add_argument("--optim-in", type=Path)
    ap.add_argument("--step", type=int, required=True)
    a = ap.parse_args(argv)
    cfg = C.load(a.config, a.set)
    sd = a.step_dir
    batch = read_batch(sd / "batch.json.gz")
    sha_in = sha16(a.adapter_in / "adapter_model.safetensors")
    if batch.policy_sha != sha_in:
        raise SystemExit(f"on-policy guard: batch rolled out with {batch.policy_sha}, adapter-in is {sha_in}")

    from training import gemma_lora
    from .logprob import Scorer

    torch.manual_seed(a.step)
    model = load_policy(cfg, a.adapter_in)
    params = [p for p in model.parameters() if p.requires_grad]
    o = cfg.optim
    opt = torch.optim.AdamW(params, lr=lr_at(o, a.step), betas=tuple(o.betas), eps=o.eps, weight_decay=o.weight_decay)
    if a.optim_in:
        opt.load_state_dict(torch.load(a.optim_in, map_location="cuda"))
        for g in opt.param_groups:
            g["lr"] = lr_at(o, a.step)
    score = Scorer(model, cfg.model.logit_softcap)
    ref = None
    if cfg.algo.use_kl_loss:
        ref = RefScorer(model, score, None if cfg.algo.kl_ref == "base" else C.ROOT / cfg.init_adapter)
    if not model.training:                    # eval mode = no gradient checkpointing = OOM on long segments
        raise RuntimeError("policy is in eval mode before training")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with gemma_lora.sdpa_ctx():               # forward AND the checkpoint recompute in backward
        metrics = train_batch(score, params, opt, batch, cfg.algo, cfg.temperature, o.max_grad_norm,
                              cfg.model.log_mismatch, ref=ref)
    out = sd / "adapter_out"
    model.save_pretrained(out, selected_adapters=["default"])   # not the frozen "ref" adapter (would land in out/ref)
    torch.save(opt.state_dict(), sd / "optim.pt")
    metrics.update(step=a.step, lr=lr_at(o, a.step), seconds=round(time.time() - t0, 1),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), adapter_in=sha_in,
                   adapter_out=sha16(out / "adapter_model.safetensors"))
    (sd / "train_metrics.json").write_text(json.dumps(metrics, indent=1))
    print("TRAIN_DONE " + json.dumps({k: v for k, v in metrics.items() if k != "epochs"}), flush=True)


if __name__ == "__main__":
    main()
