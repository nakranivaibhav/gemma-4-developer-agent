"""Per-token log-probabilities of a segment under the trainer's policy, without keeping the full logits.

logp[j] = log pi(ids[j + 1] | ids[:j + 1]) for j in 0..T-2, from the final hidden state. Gemma's logit softcap and the
sampling temperature are both folded in exactly: (cap/T) * tanh((z/T) / (cap/T)) = cap * tanh(z/cap) / T.
Positions whose target is not a sampled token (mask[j + 1] == 0) come back as 0.

Two modes (model.score_support):
- "full": liger's fused linear cross-entropy on hidden / T with softcap cap / T, the softmax over the whole vocabulary
  (chunked over tokens; checked against the model's own logits in tests/test_gpu.py).
- "topk_topp": the softmax over vLLM's sampling support S only, log pi_S(y) = z_y - logsumexp_{v in S} z_v
  (support_logp below). S is chosen the way vLLM 0.19.1 chooses it, on vLLM's own numeric chain: x = h @ W^T in W's
  dtype (bf16), then in that dtype x / cap, tanh, * cap (model_executor/layers/logits_processor.py), then fp32 / T
  (v1/sample/sampler.py), then apply_top_k_top_p (v1/sample/ops/topk_topp_sampler.py): keep the top-k logits (every
  token tied with the k-th value too), then top-p on the probabilities renormalised over those: a token is dropped
  when its own probability plus everything ranked below it is <= 1 - p; the top token always stays. The value and its
  gradient are computed on the smooth fp32 path z = (cap/T) * tanh(fp32(x) / cap) over that S; the gradient only
  touches the rows of W in S plus the sampled token. The score function is zero-mean on what vLLM can sample.
  On identical hidden states the trainer's S is vLLM's S up to the tie rule in support_keep. The server's hidden
  states are not identical (vLLM runs its own W4A16 kernels), so a sampled token can fall outside the trainer's S:
  it is then added to S and counted ("outside").
"""
from __future__ import annotations

import torch

from training import gemma_lora

SUPPORTS = ("full", "topk_topp")
STAT_KEYS = ("outside", "log_z", "ent_s", "ent_full", "size", "tie_overflow")   # support_logp's per-token stats
TIE_EXTRA = 16          # top-k ties: look this far past the k-th logit first; rows with more ties widen their chunk


def vllm_logits(x: torch.Tensor, temperature: float, cap: float) -> torch.Tensor:
    """vLLM 0.19.1's sampling logits from x = h @ W^T (x in the LM head's dtype): softcap in x's dtype with the same
    eager torch ops as LogitsProcessor (x / cap, tanh, * cap), then fp32 and an in-place divide by an fp32 temperature
    tensor (Sampler.apply_temperature). -> fp32 (n, V)."""
    z = torch.tanh(x / cap) * cap
    return z.float().div_(torch.tensor(temperature, dtype=torch.float32, device=x.device))


def support_keep(vals: torch.Tensor, k: int, p: float) -> torch.Tensor:
    """vLLM's keep mask on logits already sorted descending (n, K) at the sampling temperature; K must reach every
    entry tied with the k-th value (select_support widens K when it does not).
    top-k: every entry >= the k-th value (ties kept, vLLM's PyTorch path); top-p (p < 1): on the softmax over the top-k
    entries, drop an entry when its probability plus all below it is <= 1 - p (vLLM: ascending cumsum <= 1 - p); the
    first entry is kept. One deliberate difference: when the top-p cut falls inside a group of exactly tied logits
    (common with bf16 logits), vLLM's PyTorch path keeps the part of the group its unstable sort happens to put on
    top, and its Triton kernel (batches >= 8 rows) cuts before whole groups; here the whole group is kept, so on
    identical logits the result is a superset of vLLM's S by tied tokens only (tests/test_support.py)."""
    kk = min(k, vals.shape[-1])
    in_k = vals >= vals[:, kk - 1:kk]
    if p >= 1.0:
        return in_k
    pr = vals.masked_fill(~in_k, float("-inf")).softmax(-1)
    tail = pr.flip(-1).cumsum(-1).flip(-1)            # ascending sum from the smallest, like vLLM
    thresh = 1 - torch.tensor(p, dtype=torch.float32, device=vals.device)   # vLLM: 1 - p on a float32 tensor
    keep = in_k & (tail > thresh)
    keep[:, 0] = True                                 # tail is non-increasing: keep is a prefix of the sorted row
    last = vals.gather(1, keep.sum(-1, keepdim=True) - 1)
    return in_k & (vals >= last)                      # the whole tie group of the last kept value


def select_support(zsel: torch.Tensor, k: int, p: float):
    """S on vLLM's sampling logits zsel (n, V) fp32 -> (idx (n, Kc) candidate ids sorted by zsel, keep (n, Kc) bool,
    overflow (n,) bool). Kc = k + TIE_EXTRA, widened for the whole chunk when a row has more tokens tied with its k-th
    value (vLLM's PyTorch path keeps them all). overflow: such a row whose cut reaches the k-th value."""
    V = zsel.shape[-1]
    kk = min(k, V)
    K = min(k + TIE_EXTRA, V)
    vals, idx = zsel.topk(K, dim=-1)                   # descending
    n_ge = (zsel >= vals[:, kk - 1:kk]).sum(-1)
    wide = int(n_ge.max()) if n_ge.numel() else 0
    if wide > K:                                       # rare: recompute the chunk wide enough for every tie
        vals, idx = zsel.topk(min(wide, V), dim=-1)
    keep = support_keep(vals, k, p)
    return idx, keep, (n_ge > K) & keep[:, kk - 1]


class _SupportLogp(torch.autograd.Function):
    """log pi_S(y) per token; the backward is the analytic gradient (one-hot(y) - pi_S) * dz/dx on the rows of S.
    Saves only per-chunk (m, Kc+1) row ids and coefficients, so a 32k-token segment costs a few MB, not (n, K+1, d)."""

    @staticmethod
    def forward(ctx, h, W, y, T, cap, k, p, chunk, stats):
        n = h.shape[0]
        c = cap / T
        dev = h.device
        logp = torch.zeros(n, dtype=torch.float32, device=dev)
        parts = []                                   # (start, rows (m, Kc+1), coef (m, Kc+1)) per scored chunk
        st = {key: torch.zeros(n, dtype=torch.float32, device=dev) for key in STAT_KEYS}
        with torch.no_grad():
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                yc = y[s:e]
                valid = yc >= 0
                if not valid.any():
                    continue
                y0 = yc.clamp_min(0)
                x = h[s:e] @ W.T                           # vLLM's lm_head matmul, in W's dtype
                idx, keep, overflow = select_support(vllm_logits(x, T, cap), k, p)
                z = x.float()
                del x
                z.div_(cap).tanh_().mul_(c)                # the smooth fp32 path: (cap/T) tanh(x/cap)
                lse_full = z.logsumexp(-1)
                zy = z.gather(1, y0[:, None])[:, 0]
                vals = z.gather(1, idx)
                pf = (z - lse_full[:, None]).exp_()
                ent_full = lse_full - pf.mul_(z).sum(-1)
                del z, pf
                hit = (idx == y0[:, None]) & keep
                out = ~hit.any(-1)                         # y outside the trainer's S: added to S
                r = torch.cat([idx, y0[:, None]], 1)
                zv = torch.cat([vals, zy[:, None]], 1)
                smask = torch.cat([keep, out[:, None]], 1)
                zs = zv.masked_fill(~smask, float("-inf"))
                lse_s = zs.logsumexp(-1)
                pi = (zs - lse_s[:, None]).exp()           # 0 off S
                onehot = ((r == y0[:, None]) & smask).float()
                g = (onehot - pi) * (1 - (zv / c) ** 2) / T    # d logp / d x on S: (one-hot - pi_S) * tanh' / T
                vf = valid.float()
                logp[s:e] = (zy - lse_s) * vf
                parts.append((s, r, g * vf[:, None]))
                st["outside"][s:e] = out.float()
                st["log_z"][s:e] = lse_s - lse_full
                st["ent_s"][s:e] = lse_s - (pi * zv).sum(-1)
                st["ent_full"][s:e] = ent_full
                st["size"][s:e] = smask.sum(-1).float()
                st["tie_overflow"][s:e] = overflow.float()
        stats.update(st)
        ctx.save_for_backward(W)
        ctx.parts, ctx.n, ctx.h_dtype = parts, n, h.dtype
        return logp

    @staticmethod
    def backward(ctx, grad):
        (W,) = ctx.saved_tensors
        gh = torch.zeros(ctx.n, W.shape[1], dtype=torch.float32, device=grad.device)
        for s, rows, coef in ctx.parts:
            e = s + rows.shape[0]
            gh[s:e] = torch.einsum("nk,nkd->nd", grad[s:e, None] * coef, W[rows].float())
        return gh.to(ctx.h_dtype), None, None, None, None, None, None, None, None


def support_logp(h: torch.Tensor, W: torch.Tensor, y: torch.Tensor, temperature: float, cap: float, k: int, p: float,
                 chunk: int = 512) -> tuple[torch.Tensor, dict]:
    """h: (n, d) final hidden states in W's dtype (not divided by T); W: (V, d) LM head (no gradient: frozen);
    y: (n,) targets, -100 = not scored; cap: the logit softcap. -> (log pi_S(y) (n,) fp32, 0 where y = -100,
    {key: (n,) fp32 per token, no grad}): outside (1 = y not in the trainer's S, added), log_z = log of the full-vocab
    mass of S (<= 0), ent_s / ent_full = entropy over S / over the whole vocabulary at T, size = |S|, tie_overflow
    (1 = more than k + TIE_EXTRA tokens tie with the k-th logit and the cut reaches it; S is still exact there)."""
    if W.requires_grad and torch.is_grad_enabled():
        raise NotImplementedError("score_support topk_topp: the LM head must be frozen (no gradient for W)")
    if k < 1 or not 0 < p <= 1 or chunk < 1 or not temperature > 0:
        raise ValueError(f"top_k {k} >= 1, 0 < top_p {p} <= 1, chunk {chunk} >= 1, temperature {temperature} > 0")
    stats: dict = {}
    lp = _SupportLogp.apply(h, W.detach(), y, float(temperature), float(cap), int(k), float(p), int(chunk), stats)
    return lp, stats


class Scorer:
    def __init__(self, model, softcap: float, support: str = "full", top_k: int | None = None,
                 top_p: float | None = None, chunk: int = 512):
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

        if support not in SUPPORTS:
            raise ValueError(f"score support {support!r} not in {SUPPORTS}")
        if support == "topk_topp" and (top_k is None or top_p is None):
            raise ValueError("score support topk_topp needs top_k and top_p (the sampler's)")
        self.model, self.softcap = model, softcap
        self.support, self.top_k, self.top_p, self.chunk = support, top_k, top_p, chunk
        self.last: dict | None = None          # topk_topp: per-token stats of the last call (support_logp)
        self._ce = {}
        self._make = lambda t: LigerFusedLinearCrossEntropyLoss(softcap=softcap / t, reduction="none")

    @classmethod
    def from_config(cls, model, cfg) -> "Scorer":
        """The scorer a run config asks for: model.score_support, with top_k / top_p from the agent's sampling.yaml."""
        m = cfg.model
        if m.score_support == "full":
            return cls(model, m.logit_softcap)
        return cls(model, m.logit_softcap, m.score_support, cfg.top_k, cfg.top_p)

    def _loss(self, temperature):
        if temperature not in self._ce:
            self._ce[temperature] = self._make(temperature)
        return self._ce[temperature]

    def __call__(self, ids: list[int], mask: list[int], temperature: float, raw: bool = False,
                 back: list[int] | None = None):
        """-> (logp (T-1,) float32 with grad if grad is enabled, raw_logp (T-1,) or None). raw: the full-softmax
        log-prob at temperature 1 (vLLM's raw_logprobs), no grad, in either mode. back (Segment.back): target ids[i]
        is predicted from position i - 1 - back[i] instead of i - 1 (channel_shift); logp keeps its indexing."""
        if len(ids) != len(mask) or len(ids) < 2 or (back is not None and len(back) != len(ids)):
            raise ValueError(f"segment of {len(ids)} ids / {len(mask)} mask values"
                             f"{'' if back is None else f' / {len(back)} back values'}")
        dev = "cuda"
        x = torch.tensor([ids], device=dev)
        y = torch.tensor(ids[1:], device=dev).masked_fill(torch.tensor(mask[1:], device=dev) == 0, -100)
        masks = gemma_lora.attention_masks(self.model, len(ids))   # None under SDPA; per-layer masks under flex_swa
        with gemma_lora.final_hidden(self.model) as grab, gemma_lora.sdpa_ctx():
            self.model(input_ids=x, logits_to_keep=1,          # logits_to_keep=1: skip the 262k-wide logits
                       **({"attention_mask": masks} if masks else {}))
        W = gemma_lora.lm_head_weight(self.model)              # after the forward: gathered there under FSDP2
        h = grab["h"][0, :-1].to(W.dtype)                      # position j predicts ids[j + 1]
        if back is not None and any(back):
            src = torch.arange(len(ids) - 1, device=dev) - torch.tensor(back[1:], device=dev)
            if int(src.min()) < 0:
                raise ValueError("back reaches before the first position")
            h = grab["h"][0].to(W.dtype)[src]                  # ... or j - back[j + 1] for a shifted target
        if self.support == "full":
            logp = -self._loss(temperature)(W, h / temperature, y).float()
            self.last = None
        else:
            logp, self.last = support_logp(h, W, y, temperature, self.softcap, self.top_k, self.top_p, self.chunk)
        raw_lp = None
        if raw:
            with torch.no_grad():
                raw_lp = -self._loss(1.0)(W, h.detach(), y).float()
        return logp, raw_lp
