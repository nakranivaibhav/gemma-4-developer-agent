"""Per-try advantages from verl's estimator registry (verl/trainer/ppo/core_algos.py), chosen by name.

Only outcome estimators that give ONE number per try are allowed: they are called with a one-slot reward row per
try, and the number is then spread over the try's sampled tokens by the loss. Token-level estimators (GAE,
REINFORCE++ whitening, OPO's length weights) would compute something else with a one-slot row, so they are refused.

Our one change to verl: a group with fewer than `min_group_size` valid tries gets advantage 0. verl's RLOO returns
the raw reward for a group of one, which would push a lone success up with no baseline (excluded tries can leave a
group that small). And a group whose rewards are all equal gets exactly 0 (not float32 residue).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

SUPPORTED = {"rloo", "rloo_vectorized", "grpo", "grpo_vectorized", "maxrl"}


def compute(rewards: list[float], groups: list[str], estimator: str = "rloo", norm_adv_by_std: bool = False,
            min_group_size: int = 2, maxrl_scale: float = 1.0) -> list[float]:
    if estimator not in SUPPORTED:
        raise ValueError(f"advantage estimator {estimator!r} not supported; use one of {sorted(SUPPORTED)}")
    if len(rewards) != len(groups):
        raise ValueError(f"{len(rewards)} rewards for {len(groups)} group ids")
    if not rewards:
        return []
    if any(r is None or not np.isfinite(r) for r in rewards):
        raise ValueError("rewards must be finite numbers (excluded tries are removed before this)")
    size = Counter(groups)
    seen: dict[str, set] = {}
    for r, g in zip(rewards, groups):
        seen.setdefault(g, set()).add(float(r))
    if estimator == "maxrl":
        if not np.isfinite(maxrl_scale) or maxrl_scale <= 0:
            raise ValueError(f"maxrl_scale must be finite and > 0, got {maxrl_scale!r}")
        by_g: dict[str, list[float]] = {}
        for r, g in zip(rewards, groups):
            by_g.setdefault(g, []).append(float(r))
        stats = {g: (sum(rs) / len(rs), sum(max(x, 0.0) for x in rs) / len(rs)) for g, rs in by_g.items()}
        out = []
        for r, g in zip(rewards, groups):
            if size[g] < min_group_size or len(seen[g]) == 1:
                out.append(0.0)
            else:
                mean_r, pos_mean = stats[g]
                out.append(maxrl_scale * (float(r) - mean_r) / pos_mean if pos_mean > 0 else 0.0)
        return out
    from verl.trainer.ppo.core_algos import get_adv_estimator_fn

    fn = get_adv_estimator_fn(estimator)
    scores = torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1)    # (n, 1): outcome reward in one slot
    mask = torch.ones_like(scores)
    kw = {"norm_adv_by_std_in_grpo": norm_adv_by_std} if estimator.startswith("grpo") else {}
    adv, _ = fn(token_level_rewards=scores, response_mask=mask, index=np.array(groups, dtype=object), **kw)
    out = adv[:, 0].tolist()
    # a group whose rewards are all equal teaches nothing: exactly 0 (float32 RLOO leaves ~1e-8 for equal rewards
    # that are not 0 or 1, e.g. [-0.2] * 8 -> 1.5e-8, which `adv == 0` checks downstream would miss)
    return [0.0 if size[g] < min_group_size or len(seen[g]) == 1 else a for a, g in zip(out, groups)]
