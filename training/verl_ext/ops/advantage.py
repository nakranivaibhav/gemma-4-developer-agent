"""Run 9's advantages on verl's rows (patches T7 and T20, docs/async_rl.md 6).

verl's rows reach the trainer keyed `{uid}_{session}_{index}`: uid = the task's group, session = one try, index = the
row within the try. Every row of a try carries the try's reward and outcome (agent_loop.outputs). The advantage is
run 9's (training/rl/batch.py make), computed once per try and spread over the try's trained tokens:
- RLOO over the tries of a group, by run 9's own function (training/rl/advantage.py compute): 0 for a group of fewer
  than min_group_size tries or with equal rewards. verl's GRPO without std is (n - 1) / n of it, exact only for full
  groups, and gives a lone try its reward (block D review);
- with the thinking cap on, 0 for a group not mixed by outcome (batch.py outcome_mixed);
- where a row sets a turn floor (T20: the answer tokens of a nudged call), min(the try's advantage, the floor), so a
  try with advantage 0 still trains its nudged answers at -turn_penalty (batch.py turn_spans, train_step.py:65).
`tries` counts the tries in the batch: the loss's divisor (T8), as run 9's n_tries with count_zero_adv_tries.
"""
from __future__ import annotations

from collections import Counter

import torch

from training.rl import advantage


def try_of(key: str) -> tuple[str, str]:
    """verl's row key -> (group, try)."""
    uid, session, _ = key.rsplit("_", 2)
    return uid, f"{uid}_{session}"


def try_advantages(keys: list[str], rewards: list[float], solved: list[bool], floors: torch.Tensor,
                   response_mask: torch.Tensor, *, min_group_size: int, outcome_mixed_only: bool
                   ) -> tuple[torch.Tensor, dict]:
    """keys, rewards, solved: one per row; floors (n, R) float, nan = no floor; response_mask (n, R).
    -> advantages (n, R) float32, zero off the mask, and counts (tries, groups, mixed groups, floored tokens, tokens
    with a nonzero advantage: 0 means the step teaches nothing, T8)."""
    if not (len(keys) == len(rewards) == len(solved) == floors.shape[0] == response_mask.shape[0]):
        raise ValueError(f"{len(keys)} keys, {len(rewards)} rewards, {len(solved)} outcomes, "
                         f"{floors.shape[0]} floor rows, {response_mask.shape[0]} mask rows")
    if floors.shape != response_mask.shape:
        raise ValueError(f"floors {tuple(floors.shape)} vs response_mask {tuple(response_mask.shape)}")
    tries: dict[str, tuple[str, float, bool]] = {}
    for key, r, s in zip(keys, rewards, solved):
        group, t = try_of(key)
        if t in tries and tries[t][1:] != (r, s):
            raise ValueError(f"try {t}: rows disagree on reward/outcome {tries[t][1:]} vs {(r, s)}")
        tries[t] = (group, r, s)
    names = list(tries)
    adv = advantage.compute([tries[t][1] for t in names], [tries[t][0] for t in names], "rloo",
                            min_group_size=min_group_size)
    n, won = Counter(g for g, _, _ in tries.values()), Counter(g for g, _, s in tries.values() if s)
    mixed = {g for g in n if n[g] >= min_group_size and 0 < won[g] < n[g]}
    if outcome_mixed_only:
        adv = [a if tries[t][0] in mixed else 0.0 for t, a in zip(names, adv)]
    of = dict(zip(names, adv))
    a = torch.tensor([of[try_of(k)[1]] for k in keys], dtype=torch.float32)[:, None].expand(response_mask.shape)
    floored = torch.isfinite(floors) & response_mask.bool()
    out = torch.where(floored, torch.minimum(a, floors.float()), a) * response_mask.float()
    return out, {"tries": len(names), "groups": len(n), "mixed_groups": len(mixed),
                 "floored_tokens": int(floored.sum()), "zero_adv_tries": sum(1 for x in adv if x == 0),
                 "signal_tokens": int((out != 0).sum())}
