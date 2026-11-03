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

Multi-GPU (trainer.num_processes > 1, loop.py launches torchrun): each rank trains its share of the segments and
the gradients are summed across ranks once per epoch (dist.py: DDP or FSDP2 through Accelerate). One process: as
before, segments in batch order.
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
from .dist import Dist, schedule
from .publish import sha16


def lr_at(optim, step: int) -> float:
    return optim.lr * min(1.0, (step + 1) / optim.warmup_steps) if optim.warmup_steps else optim.lr


def trained(segment) -> bool:
    """A segment the loss sees: it has sampled target tokens and a non-zero advantage (or turn-mode nudge spans)."""
    return any(segment["mask"][1:]) and (segment["adv"] != 0 or bool(segment.get("adv_spans")))


def target_adv(segment, device="cuda") -> float | torch.Tensor:
    """The segment's advantage per predicted position (T-1,): the try's number, overwritten on turn-mode nudge spans
    (target ids[i] is predicted at position i - 1). A plain float when there are no spans."""
    spans = segment.get("adv_spans") or []
    if not spans:
        return segment["adv"]
    a = torch.full((len(segment["ids"]) - 1,), float(segment["adv"]), device=device)
    for start, end, value in spans:
        if not 1 <= start < end <= len(segment["ids"]):
            raise ValueError(f"adv span [{start}, {end}) outside targets 1..{len(segment['ids']) - 1}")
        a[start - 1:end - 1] = float(value)
    return a


def train_batch(score, params, opt, batch: Batch, algo, temperature: float, max_grad_norm: float,
                log_mismatch: bool = True, device="cuda", ref=None, dist: Dist | None = None) -> dict:
    """score(ids, mask, temperature, raw) -> (logp (T-1,), raw_logp (T-1,) | None). Returns metrics.
    ref(segments, temperature) -> [ref logp (T-1,)] per segment, no grad: needed when algo.use_kl_loss.
    dist: this rank's share of the segments + the cross-rank gradient sum (None = one process)."""
    dist = dist or Dist()
    cfg = losses.make_config(algo, batch.n_tries, batch.n_tokens)
    use_kl = bool(getattr(algo, "use_kl_loss", False))
    if use_kl and dist.world > 1:
        raise ValueError("algo.use_kl_loss is single-GPU only")
    idx = [i for i, s in enumerate(batch.segments) if trained(s)]
    # this rank's segments (None = a filler pass, so every rank runs the same number of passes)
    mine = [None if j is None else idx[j] for j in schedule([len(batch.segments[i]["ids"]) for i in idx],
                                                            dist.world, dist.rank)]
    filler = min(idx, key=lambda i: len(batch.segments[i]["ids"])) if idx else None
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
        for k, i in enumerate(mine):
            with dist.sync(last=k == len(mine) - 1):     # forward too: DDP reads the flag in forward
                if i is None:                             # filler: the shortest segment, zero gradient
                    s = batch.segments[filler]
                    lp, _ = score(s["ids"], s["mask"], temperature)
                    (lp.sum() * 0.0).backward()
                    del lp
                    continue
                s = batch.segments[i]
                resp = torch.tensor(s["mask"][1:], device=device)
                lp, raw = score(s["ids"], s["mask"], temperature, raw=log_mismatch and epoch == 0)
                if epoch == 0:
                    old[i] = lp.detach()
                loss, m = losses.segment_loss(algo.policy_loss, lp, old[i], target_adv(s, device), resp, cfg)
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
        if grads:
            dist.finish_grads(params)               # multi-GPU: cross-rank average -> sum
        gn = dist.clip(params, max_grad_norm) if grads else 0.0
        loss_sum, n_seg, kl_sum, kl_loss_sum = dist.sum_floats([loss_sum, n_seg, kl_sum, kl_loss_sum])
        n_seg, agg = int(n_seg), dist.sum_dict(agg)
        if not math.isfinite(gn):
            raise FloatingPointError(f"epoch {epoch}: grad norm {gn}")
        opt.step()
        tok = sum(sum(s["mask"]) for s in batch.segments if trained(s))
        e = {"loss": loss_sum, "grad_norm": gn, "segments": n_seg, "seconds": round(time.time() - t0, 1),
             **{k: v / max(tok, 1) for k, v in agg.items()}}
        if use_kl:                 # kl: mean per-token KL estimate at this epoch's start weights; kl_loss: unscaled
            e.update(kl=kl_sum / max(tok, 1), kl_loss=kl_loss_sum, kl_coef=algo.kl_coef)
        epochs.append(e)
    out.update(epochs=epochs, n_tries=batch.n_tries, n_tokens=batch.n_tokens,
               trained_target_tokens=sum(sum(s["mask"]) for s in batch.segments if trained(s)))
    diffs = dist.cat_cpu(diffs)
    if diffs:
        d = torch.cat(diffs)
        r = d.exp()
        out["mismatch"] = {"n": d.numel(), "mean_diff": d.mean().item(), "mean_abs_diff": d.abs().mean().item(),
                           "p99_abs_diff": d.abs().quantile(0.99).item() if d.numel() < 2 ** 24 else None,
                           "k3_kl": (r - 1 - d).mean().item(),   # KL(vLLM || trainer) estimate at temperature 1
                           "ratio_in_0.8_1.2": ((r > 0.8) & (r < 1.2)).float().mean().item()}
    return out


def load_policy(cfg: C.RLConfig, adapter_dir: Path, device: str = "cuda"):
    from peft import PeftModel

    from training import gemma_lora

    base = gemma_lora.load_base(C.ROOT / cfg.model.model_dir, offload_ple=cfg.model.offload_ple,
                                attention=cfg.model.attention, device=device)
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

    dist = Dist(cfg.trainer.strategy)
    torch.manual_seed(a.step)
    model = load_policy(cfg, a.adapter_in, device=dist.load_device)
    params = [p for p in model.parameters() if p.requires_grad]
    o = cfg.optim
    opt = torch.optim.AdamW(params, lr=lr_at(o, a.step), betas=tuple(o.betas), eps=o.eps, weight_decay=o.weight_decay)
    model, opt = dist.prepare(model, opt)    # DDP wrapper / FSDP2 shards; one process: unchanged
    params = [p for p in model.parameters() if p.requires_grad]   # FSDP2 swaps in sharded parameters
    if a.optim_in:
        dist.load_optim(model, opt, a.optim_in)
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
                              cfg.model.log_mismatch, ref=ref, dist=dist)
    out = sd / "adapter_out"
    dist.save_adapter(model, out)             # selected_adapters=["default"]: not the frozen "ref" adapter
    dist.save_optim(model, opt, sd / "optim.pt")
    peak = dist.max_float(torch.cuda.max_memory_allocated() / 1e9)
    if dist.main:
        metrics.update(step=a.step, lr=lr_at(o, a.step), seconds=round(time.time() - t0, 1),
                       peak_gb=round(peak, 2), adapter_in=sha_in, adapter_out=sha16(out / "adapter_model.safetensors"))
        if dist.world > 1:
            metrics.update(world=dist.world, strategy=dist.strategy)
        (sd / "train_metrics.json").write_text(json.dumps(metrics, indent=1))
        print("TRAIN_DONE " + json.dumps({k: v for k, v in metrics.items() if k != "epochs"}), flush=True)
    dist.end()


if __name__ == "__main__":
    main()
