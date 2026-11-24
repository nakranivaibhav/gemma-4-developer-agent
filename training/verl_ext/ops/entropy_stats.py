"""M3: exact kept-set Shannon entropy H(pi_S) per step, split into thought vs answer tokens.

Computed directly from the trainer's kept-set log-probs `head` (ops/kept_scorer.py) at zero extra forward cost:
  H_i = -sum_{v in S_i} exp(log pi_S(v)) * log pi_S(v)
Each micro-batch emits SUM metrics (verl_ext/m3/{all,thought,ans}/{n,h}); T8 reduces them in finish() into
verl_ext/entropy/{all,thought,ans,thought_share}. Watching H_ans separately catches tool-call entropy collapse or
line-number jitter (which doubled H_ans from 0.029 -> 0.059 nats in e4b_rubric1b Leg 2 while H_thought stayed flat).
"""
from __future__ import annotations

import torch

from training.verl_ext.ops.staleness import total

PREFIX = "verl_ext/m3/"


def thought_mask(ids: torch.Tensor, t: torch.Tensor, open_id: int | None, close_id: int | None,
                 turn_end_id: int | None = None) -> torch.Tensor | None:
    """Boolean mask of shape (len(t),): True where position t[k] (predicting ids[t[k] + 1]) lies inside a
    <|channel>...<channel|> thinking block. Returns None when channel token ids are unavailable."""
    if open_id is None or close_id is None or open_id < 0 or close_id < 0:
        return None
    seq = ids.tolist()
    in_t = False
    state = [False] * len(seq)
    for i, tok in enumerate(seq):
        if tok == open_id:
            in_t = True
        elif tok == close_id or (turn_end_id is not None and tok == turn_end_id):
            in_t = False
        state[i] = in_t
    return torch.tensor([state[int(j)] for j in t.tolist()], dtype=torch.bool, device=t.device)


def sums(head_logp: torch.Tensor, in_s: torch.Tensor, is_thought: torch.Tensor | None = None) -> dict[str, float]:
    """Per-micro-batch entropy sums over trained tokens: {PREFIX + "<part>/{n,h}": value}."""
    if head_logp.numel() == 0:
        return {}
    lp = head_logp.detach().float()
    p = lp.exp().masked_fill(~in_s, 0.0)
    lp_safe = lp.masked_fill(~in_s, 0.0)
    h = -(p * lp_safe).sum(-1).double()                                 # (n,) exact fp64 Shannon entropy in nats
    out = {f"{PREFIX}all/n": float(h.numel()), f"{PREFIX}all/h": float(h.sum().item())}
    if is_thought is not None:
        th = is_thought.to(h.device)
        ans = ~th
        if th.any():
            out[f"{PREFIX}thought/n"] = float(th.sum().item())
            out[f"{PREFIX}thought/h"] = float(h[th].sum().item())
        if ans.any():
            out[f"{PREFIX}ans/n"] = float(ans.sum().item())
            out[f"{PREFIX}ans/h"] = float(h[ans].sum().item())
    return out


def finish(metrics: dict, prefix: str = "actor/") -> dict[str, float]:
    """Reduce actor SUM entropy metrics into verl_ext/entropy/{all,thought,ans,thought_share}."""
    head = prefix + PREFIX
    raw = {k[len(head):]: total(metrics.pop(k)) for k in [k for k in metrics if k.startswith(head)]}
    if not raw:
        return {}
    out: dict[str, float] = {}
    all_n = raw.get("all/n", 0.0)
    for part in ("all", "thought", "ans"):
        n = raw.get(f"{part}/n", 0.0)
        if n > 0:
            out[f"verl_ext/entropy/{part}"] = raw[f"{part}/h"] / n
    if all_n > 0 and ("thought/n" in raw or "ans/n" in raw):
        out["verl_ext/entropy/thought_share"] = raw.get("thought/n", 0.0) / all_n
    return out
