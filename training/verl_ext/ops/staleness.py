"""M1: off-policy metrics per staleness bucket (docs/async_rl.md phase 5).

A trained token's staleness is how many pushes its policy is behind the one being trained: (step - 1) - version,
with version the push count of the policy that sampled it (H4: verl's vLLMHttpServer.global_steps when the engine
admitted the call part) and step verl's step counter, as verl counts a row's (trainer_base.py _compute_metrics). The
recipe keeps it at most 4 (trainer.v1.sampler.max_off_policy_threshold 5); a bucket outside 0-4 shows up as its own.

Per bucket, over its trained tokens, with log_ratio = log pi_train - log pi_rollout and w = exp(log_ratio), as verl
defines its rollout_corr metrics (rollout_corr_helper.py):
- k3: mean of w - log_ratio - 1, the k3 estimate of KL(pi_rollout || pi_train);
- tis_cap_share: share of tokens with w above the TIS cap (rollout_is_threshold), whose weight the cap cuts;
- ess: (sum w_c)^2 / (n * sum w_c^2), w_c = min(w, cap): the effective sample size of the capped weights, as a share;
- token_share: the bucket's share of the step's trained tokens.
Each micro-batch reports per-bucket sums as SUM metrics; verl adds them over micro-batches and over ranks divides by
the rank count (Metric.aggregate_dp; T18 for unequal counts), which every ratio here cancels. T8 turns them into the
four numbers per bucket (finish).
"""
from __future__ import annotations

import torch

PREFIX = "verl_ext/m1/"
STATS = ("n", "k3", "capped", "w", "w2")


def sums(log_ratio: torch.Tensor, staleness: torch.Tensor, cap: float) -> dict[str, float]:
    """Per-bucket sums over one micro-batch's trained tokens: {PREFIX + "s<b>/<stat>": value}."""
    out = {}
    for b in staleness.unique().tolist():
        r = log_ratio[staleness == b].detach().double()
        w = r.exp()
        wc = w.clamp(max=cap)
        got = (r.numel(), (w - r - 1).sum(), (w > cap).sum(), wc.sum(), wc.square().sum())
        out.update({f"{PREFIX}s{b}/{k}": float(v) for k, v in zip(STATS, got)})
    return out


def total(value) -> float:
    """A SUM metric as T8 gets it: a Metric (no data-parallel group), or one value per mini-batch."""
    from verl.utils.metric.utils import Metric

    if isinstance(value, Metric):
        return float(value.aggregate())
    return float(sum(value)) if isinstance(value, list | tuple) else float(value)


def finish(metrics: dict, prefix: str = "actor/") -> dict[str, float]:
    """Takes the per-bucket sums out of a step's actor metrics -> verl_ext/staleness/s<b>/{k3, tis_cap_share, ess,
    token_share}."""
    head = prefix + PREFIX
    raw = {k[len(head):]: total(metrics.pop(k)) for k in [k for k in metrics if k.startswith(head)]}
    buckets = sorted({k.split("/")[0] for k in raw}, key=lambda b: int(b[1:]))
    all_n = sum(raw[f"{b}/n"] for b in buckets)
    out = {}
    for b in buckets:
        n, w, w2 = raw[f"{b}/n"], raw[f"{b}/w"], raw[f"{b}/w2"]
        out.update({f"verl_ext/staleness/{b}/k3": raw[f"{b}/k3"] / n,
                    f"verl_ext/staleness/{b}/tis_cap_share": raw[f"{b}/capped"] / n,
                    # every capped weight 0 (log ratios of -inf): no effective sample, not a ZeroDivisionError
                    f"verl_ext/staleness/{b}/ess": w * w / (n * w2) if w2 > 0 else 0.0,
                    f"verl_ext/staleness/{b}/token_share": n / all_n})
    return out
