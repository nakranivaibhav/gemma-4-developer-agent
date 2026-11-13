"""One RL update: adapter vN + the step's batch -> adapter vN+1 (+ optimizer state, metrics).

usage: uv run python -m training.rl.train_step --config C.yaml --step-dir runs/rl/<name>/step_0003 \
           --adapter-in DIR [--optim-in FILE] --step 3 [--allow-logprobs-mode-mismatch]

Per epoch: zero_grad; for every segment: forward, verl policy loss with the step's global counts, backward
(gradient accumulation); then one clip + optimizer step. Epoch 1 runs at the rollout weights, so its detached
log-probs are the "old" log-probs (ratio exactly 1, verl-style recompute); later epochs reuse them (PPO).
vLLM's own log-probs (old_logp in the batch) are only compared, as the rollout-vs-trainer mismatch metric:
- model.score_support full: the trainer scores the full softmax (liger); vLLM's log-probs are raw_logprobs
  (temperature 1, before top-k/top-p), so the comparison is one extra no-grad full-softmax pass at temperature 1.
- model.score_support topk_topp: the trainer scores log pi_S over the sampling support S (top-k, then top-p, at the
  rollout temperature; logprob.py) and the rollout server runs --logprobs-mode processed_logprobs, so vLLM reports
  log mu_S(y) on the same footing: the mismatch is lp - old_logp directly, no extra pass. Also logged: the share of
  sampled tokens outside the trainer's S, log Z_S (full-vocab mass of S), entropy over S and over the full vocabulary,
  the share of targets with |S| = 1. Two thirds of sampled tokens can have old_logp == 0.0 exactly (vLLM's S held
  only y; the trainer then reads 0 too), which dilutes the mismatch: mismatch.nontrivial repeats it on old_logp < 0,
  trivial_zero_frac is that share.
  processed_logprobs does not change sampling: vLLM 0.19.1 samples on the PyTorch path (forward_native) unless
  VLLM_USE_FLASHINFER_SAMPLER=1, which no serve script sets; that path already builds the filtered logits and the mode
  only adds their log_softmax. Checked 2026-11-03 in-process (tests/vllm_keep_check.py): the same logits and seeded
  generators give identical ids in both modes (PyTorch and Triton top-k/top-p paths). A live-server A/B cannot show
  it: the server itself is not run-to-run deterministic with fixed seeds (raw vs raw again: 6/20 identical).
A batch whose logprobs_mode does not match the scoring is refused (--allow-logprobs-mode-mismatch: offline comparisons
only; the mismatch metric is then skipped).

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


def score_kw(segment) -> dict:
    """Extra scorer arguments a segment carries: "back" (segments.py channel_shift: target ids[i] is predicted from
    position i - 1 - back[i]). Passed only when present, so a batch without it scores exactly as before; a scorer
    that cannot take it fails loudly instead of silently scoring the shifted targets from the wrong position."""
    back = segment.get("back")
    return {"back": back} if back and any(back) else {}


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
                log_mismatch: bool = True, device="cuda", ref=None, dist: Dist | None = None,
                support: str = "full") -> dict:
    """score(ids, mask, temperature, raw[, back]) -> (logp (T-1,), raw_logp (T-1,) | None). Returns metrics.
    back: only for segments that carry it (score_kw); every pass of that segment (policy, filler, reference) gets it.
    ref(segments, temperature) -> [ref logp (T-1,)] per segment, no grad: needed when algo.use_kl_loss.
    dist: this rank's share of the segments + the cross-rank gradient sum (None = one process).
    support: the scorer's mode (logprob.SUPPORTS). "full": the mismatch compares a raw temperature-1 pass with vLLM's
    raw log-probs; "topk_topp": lp itself with vLLM's processed log-probs, plus score.last's per-token support stats."""
    in_support = support == "topk_topp"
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
    olds: list[torch.Tensor] = []                 # vLLM's old_logp of the same targets (0.0 = vLLM's S held only y)
    sup: dict[str, list[torch.Tensor]] = {}       # support mode: per-token stats of the trained targets (epoch 0)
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
                    lp, _ = score(s["ids"], s["mask"], temperature, **score_kw(s))
                    (lp.sum() * 0.0).backward()
                    del lp
                    continue
                s = batch.segments[i]
                resp = torch.tensor(s["mask"][1:], device=device)
                lp, raw = score(s["ids"], s["mask"], temperature,
                                raw=log_mismatch and epoch == 0 and not in_support, **score_kw(s))
                if epoch == 0:
                    old[i] = lp.detach()
                    if in_support:
                        rb = resp.bool()
                        for key, v in (getattr(score, "last", None) or {}).items():
                            sup.setdefault(key, []).append(v[rb].float().cpu())
                        if log_mismatch:            # both sides over S at the rollout temperature
                            raw = lp.detach()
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
                olds.append(v_old[resp.bool()].float().cpu())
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
    out["score_support"] = support
    diffs, olds = dist.cat_cpu(diffs), dist.cat_cpu(olds)     # every rank calls both (a rank may have none)
    if diffs:
        d, o = torch.cat(diffs), torch.cat(olds)
        nz = o < 0               # targets where vLLM's distribution had more than y (old_logp == 0.0: |S_vLLM| = 1)
        out["mismatch"] = {**mismatch_stats(d), "basis": f"support_T{temperature}" if in_support else "full_T1",
                           "trivial_zero_frac": (o == 0).float().mean().item(),
                           "nontrivial": mismatch_stats(d[nz]) if nz.any() else {"n": 0}}
    if in_support:                # every rank gathers every key (a rank with only filler passes has none)
        from .logprob import STAT_KEYS
        cat = {key: dist.cat_cpu(sup.get(key, [])) for key in STAT_KEYS}
        cat = {key: torch.cat(v) if v else torch.zeros(0) for key, v in cat.items()}
    if in_support and cat["log_z"].numel():
        z = cat["log_z"]
        out["support"] = {"n": z.numel(), "outside_frac": cat["outside"].mean().item(),
                          "support_size1_frac": (cat["size"] == 1).float().mean().item(),
                          "log_z_mean": z.mean().item(),
                          "log_z_p1": z.quantile(0.01).item() if z.numel() < 2 ** 24 else None,
                          "ent_s_mean": cat["ent_s"].mean().item(), "ent_full_mean": cat["ent_full"].mean().item(),
                          "size_mean": cat["size"].mean().item(), "tie_overflow": int(cat["tie_overflow"].sum())}
    return out


def mismatch_stats(d: torch.Tensor) -> dict:
    """Per-token lp - old_logp (trainer minus vLLM) on the trained targets, token-weighted."""
    r = d.exp()
    return {"n": d.numel(), "mean_diff": d.mean().item(), "mean_abs_diff": d.abs().mean().item(),
            "p99_abs_diff": d.abs().quantile(0.99).item() if d.numel() < 2 ** 24 else None,
            "k3_kl": (r - 1 - d).mean().item(),   # KL(vLLM || trainer) estimate, on `basis`
            "ratio_in_0.8_1.2": ((r > 0.8) & (r < 1.2)).float().mean().item()}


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
                return [self.score(s["ids"], s["mask"], temperature, **score_kw(s))[0].detach() for s in segments]
        finally:
            if not self.base:
                m.set_adapter("default")
            for n, p in m.named_parameters():
                p.requires_grad_(n in self.trainable)
            if self._trainable_now() != self.trainable or m.active_adapter != "default" or not m.training:
                raise RuntimeError("policy state changed by the reference pass")


def check_logprobs_mode(batch: Batch, cfg: C.RLConfig, allow_mismatch: bool = False) -> bool:
    """True when the batch's old_logp were made the way this config scores (vLLM raw_logprobs for score_support full,
    processed_logprobs for topk_topp). A mismatch is an error, unless allow_mismatch (offline comparisons): then False
    (the caller skips the mismatch metric, which would compare different quantities)."""
    if batch.logprobs_mode == cfg.logprobs_mode:
        return True
    msg = (f"logprobs-mode guard: the batch was rolled out with {batch.logprobs_mode}, but model.score_support "
           f"{cfg.model.score_support} needs {cfg.logprobs_mode}")
    if not allow_mismatch:
        raise SystemExit(msg + " (--allow-logprobs-mode-mismatch for an offline comparison only)")
    print(f"WARNING {msg}; allowed, mismatch metric skipped", flush=True)
    return False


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
    ap.add_argument("--allow-logprobs-mode-mismatch", action="store_true",
                    help="offline comparisons only: score a batch whose logprobs_mode differs from model.score_support "
                         "(the mismatch metric is then skipped)")
    a = ap.parse_args(argv)
    cfg = C.load(a.config, a.set)
    sd = a.step_dir
    batch = read_batch(sd / "batch.json.gz")
    sha_in = sha16(a.adapter_in / "adapter_model.safetensors")
    if batch.policy_sha != sha_in:
        raise SystemExit(f"on-policy guard: batch rolled out with {batch.policy_sha}, adapter-in is {sha_in}")
    mode_ok = check_logprobs_mode(batch, cfg, a.allow_logprobs_mode_mismatch)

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
    score = Scorer.from_config(model, cfg)
    ref = None
    if cfg.algo.use_kl_loss:
        ref = RefScorer(model, score, None if cfg.algo.kl_ref == "base" else C.ROOT / cfg.init_adapter)
    if not model.training:                    # eval mode = no gradient checkpointing = OOM on long segments
        raise RuntimeError("policy is in eval mode before training")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with gemma_lora.sdpa_ctx():               # forward AND the checkpoint recompute in backward
        metrics = train_batch(score, params, opt, batch, cfg.algo, cfg.temperature, o.max_grad_norm,
                              cfg.model.log_mismatch and mode_ok, ref=ref, dist=dist,
                              support=cfg.model.score_support)
    out = sd / "adapter_out"
    dist.save_adapter(model, out)             # selected_adapters=["default"]: not the frozen "ref" adapter
    dist.save_optim(model, opt, sd / "optim.pt")
    peak = dist.max_float(torch.cuda.max_memory_allocated() / 1e9)
    if dist.main:
        metrics.update(logprobs_mode=batch.logprobs_mode, **({} if mode_ok else {"logprobs_mode_override": True}))
        metrics.update(step=a.step, lr=lr_at(o, a.step), seconds=round(time.time() - t0, 1),
                       peak_gb=round(peak, 2), adapter_in=sha_in, adapter_out=sha16(out / "adapter_model.safetensors"))
        if dist.world > 1:
            metrics.update(world=dist.world, strategy=dist.strategy)
        (sd / "train_metrics.json").write_text(json.dumps(metrics, indent=1))
        print("TRAIN_DONE " + json.dumps({k: v for k, v in metrics.items() if k != "epochs"}), flush=True)
    dist.end()


if __name__ == "__main__":
    main()
