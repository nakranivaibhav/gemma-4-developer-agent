"""M2: what the teacher says about the tokens a distillation step trains (docs/opd.md section 5).

Per trained token, from T4's micro-batch: lq = log pi_S of the sampled token (the student at the rollout temperature
over its kept set S, what the loss trains), lt = the teacher's log-prob of it (vLLM's prompt log-probs: temperature 1,
whole vocabulary) and |S|. Over a step's trained tokens:
- k1: mean of lq - lt, the value verl's k1 loss turns into the token's advantage, -(lq - lt), before its clamp;
- clamped_share: share of tokens with |lq - lt| above the clamp (distillation_loss.loss_max_clamp);
- teacher_below_half: share of tokens the teacher gives p < 0.5;
- one_token_share: share of tokens whose kept set is that one token. There lq = 0 whatever the weights, so the loss
  has no gradient at that position, whatever the teacher says;
- one_token_teacher_below_half: of those, the share the teacher gives p < 0.5: disagreement the loss cannot act on;
- one_token_k1 / multi_token_k1: mean k1 at the one-token positions and at the others;
- shifted_share: share of tokens T6 scores from an earlier position (a channel-shift join, back > 0). The teacher
  scores every token from the position right before it, so there the two log-probs have different contexts;
- k1_tau / clamped_share_tau: k1 and its clamped share with the teacher's log-prob divided by the rollout
  temperature, lq - lt / tau: the advantage of option B in docs/opd.md section 4 (the teacher at the student's
  temperature, up to a term that depends on the context alone).
Each micro-batch reports sums as SUM metrics, as M1 does (ops/staleness.py: verl adds them over micro-batches and
divides by the rank count, which every ratio here cancels); T8 turns them into these numbers (finish).
"""
from __future__ import annotations

import math

import torch

from training.verl_ext.ops.staleness import total

PREFIX = "verl_ext/m2/"
STATS = ("n", "k1", "clamped", "below_half", "one_n", "one_below_half", "one_k1", "shifted", "k1_tau",
         "clamped_tau")


def sums(lq: torch.Tensor, lt: torch.Tensor, kept: torch.Tensor, shifted: torch.Tensor,
         clamp: float | None, tau: float) -> dict[str, float]:
    """Sums over one micro-batch's trained tokens. lq, lt: (n,) log-probs; kept: (n,) |S|; shifted: (n,) bool;
    tau: the rollout temperature."""
    lq, lt = lq.detach().double(), lt.detach().double()
    if not (lq.shape == lt.shape == kept.shape == shifted.shape) or lq.dim() != 1:
        raise ValueError(f"verl_ext M2: shapes {tuple(lq.shape)}, {tuple(lt.shape)}, {tuple(kept.shape)}, "
                         f"{tuple(shifted.shape)}")
    k1, k1_tau = lq - lt, lq - lt / tau
    one, below = kept == 1, lt < math.log(0.5)
    clamp = math.inf if clamp is None else clamp
    got = (k1.numel(), k1.sum(), (k1.abs() > clamp).sum(), below.sum(), one.sum(), (one & below).sum(),
           k1[one].sum(), shifted.sum(), k1_tau.sum(), (k1_tau.abs() > clamp).sum())
    return {PREFIX + k: float(v) for k, v in zip(STATS, got)}


def finish(metrics: dict, prefix: str = "actor/") -> dict[str, float]:
    """Takes the sums out of a step's actor metrics -> verl_ext/teacher/{the numbers in the module docstring}; {} when
    the step has none (no distillation)."""
    head = prefix + PREFIX
    raw = {k[len(head):]: total(metrics.pop(k)) for k in [k for k in metrics if k.startswith(head)]}
    if not raw:
        return {}
    n, one = raw["n"], raw["one_n"]
    nan = float("nan")
    return {"verl_ext/teacher/k1": raw["k1"] / n,
            "verl_ext/teacher/clamped_share": raw["clamped"] / n,
            "verl_ext/teacher/teacher_below_half": raw["below_half"] / n,
            "verl_ext/teacher/one_token_share": one / n,
            "verl_ext/teacher/one_token_teacher_below_half": raw["one_below_half"] / one if one else nan,
            "verl_ext/teacher/one_token_k1": raw["one_k1"] / one if one else nan,
            "verl_ext/teacher/multi_token_k1": (raw["k1"] - raw["one_k1"]) / (n - one) if n > one else nan,
            "verl_ext/teacher/shifted_share": raw["shifted"] / n,
            "verl_ext/teacher/k1_tau": raw["k1_tau"] / n,
            "verl_ext/teacher/clamped_share_tau": raw["clamped_tau"] / n}
