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

The failed-group rubric (ext.reward.rubric_size > 0, training/rl/rubric): rubric_rewards adds size x rubric score to
the reward of every try of a group where no try passed, before the RLOO. Such a group then trains like a mixed one.
"""
from __future__ import annotations

from collections import Counter

import torch

from training.rl import advantage


def try_of(key: str) -> tuple[str, str]:
    """verl's row key -> (group, try)."""
    uid, session, _ = key.rsplit("_", 2)
    return uid, f"{uid}_{session}"


def rubric_group(tries: list[tuple[bool, float | None, float | None]], min_group_size: int
                 ) -> tuple[str, list[float] | None]:
    """Whether a group takes the rubric. tries: (solved, rubric score or None when unscored, diff id or None), one per
    try. -> (kind, the tries' scores after same-diff sharing, for "taken" only). kind: "pass" (a try passed: never
    touched), "small" (fewer than min_group_size tries), "unscored" (a try has no score: left as it is, so a judge
    failure never makes a try look worst), "flat" (every try ends with the same score) or "taken". Tries with the same
    diff share their best score: the same code must not be ranked apart by a flaky test (5 of 1,625 same-diff sets,
    2026-11-20). The trainer (rubric_rewards, T7) and the group filter (T21) both decide with this function, so a group
    the trainer would leave without signal never takes a batch slot."""
    if any(s for s, _, _ in tries):
        return "pass", None
    if len(tries) < min_group_size:
        return "small", None
    if any(score is None for _, score, _ in tries):
        return "unscored", None
    ids = [diff if diff is not None else ("try", i) for i, (_, _, diff) in enumerate(tries)]   # no id: shares with nobody
    best: dict = {}
    for (_, score, _), d in zip(tries, ids):
        best[d] = max(best.get(d, 0.0), score)
    got = [best[d] for d in ids]
    if len(set(got)) == 1:
        return "flat", None
    return "taken", got


def rubric_rewards(keys: list[str], rewards: list[float], solved: list[bool], scores: list[float | None],
                   diff_ids: list[float | None], size: float, *, min_group_size: int
                   ) -> tuple[list[float], set[str], dict]:
    """keys, rewards, solved, scores, diff_ids: one per row. scores = the try's rubric score, 0 to 1, None when it
    has none (training/rl/rubric/live.py). -> the rewards with size x score added in the groups that take the
    rubric (rubric_group), those groups, and counts."""
    tries: dict[str, tuple[str, bool, float | None, float | None]] = {}
    for key, s, score, diff in zip(keys, solved, scores, diff_ids, strict=True):
        group, t = try_of(key)
        tries[t] = (group, s, score, diff)
    groups: dict[str, list[str]] = {}
    for t, (group, *_) in tries.items():
        groups.setdefault(group, []).append(t)
    add, taken, counts = {}, set(), Counter()
    for group, names in groups.items():
        kind, got = rubric_group([tries[t][1:] for t in names], min_group_size)
        if kind in ("pass", "small"):
            continue
        counts["rubric_nopass_groups"] += 1
        if kind != "taken":
            counts[f"rubric_{kind}_groups"] += 1
            continue
        taken.add(group)
        add.update(zip(names, got))
    out = [r + size * add.get(try_of(k)[1], 0.0) for k, r in zip(keys, rewards)]
    mean = sum(add.values()) / len(add) if add else 0.0
    return out, taken, {"rubric_nopass_groups": counts["rubric_nopass_groups"], "rubric_groups": len(taken),
                        "rubric_flat_groups": counts["rubric_flat_groups"],
                        "rubric_unscored_groups": counts["rubric_unscored_groups"], "rubric_tries": len(add),
                        "rubric_mean_score": round(mean, 4)}


MIX_ESTIMATORS = ("rloo", "maxrl")


def try_advantages(keys: list[str], rewards: list[float], solved: list[bool], floors: torch.Tensor,
                   response_mask: torch.Tensor, *, min_group_size: int, outcome_mixed_only: bool,
                   rubric_groups: frozenset[str] | set[str] = frozenset(),
                   mix_estimator: str = "rloo", maxrl_scale: float = 0.25) -> tuple[torch.Tensor, dict]:
    """keys, rewards, solved: one per row; floors (n, R) float, nan = no floor; response_mask (n, R).
    rubric_groups: groups whose rewards carry the rubric (rubric_rewards); they train like mixed groups (always RLOO).
    mix_estimator: "rloo" (default) or "maxrl" (arXiv:2602.02710, scaled by maxrl_scale, applied to mixed pass/fail
    groups only using exact pass rate won[g]/n[g] as denominator so think-cap penalties never flip or explode it).
    -> advantages (n, R) float32, zero off the mask, and counts (tries, groups, mixed groups, floored tokens, tokens
    with a nonzero advantage: 0 means the step teaches nothing, T8)."""
    if mix_estimator not in MIX_ESTIMATORS:
        raise ValueError(f"mix_estimator {mix_estimator!r}: one of {MIX_ESTIMATORS}")
    if mix_estimator == "maxrl" and (not (0.0 < float(maxrl_scale) < float("inf"))):
        raise ValueError(f"maxrl_scale must be finite and > 0, got {maxrl_scale!r}")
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
    if mix_estimator == "maxrl" and mixed:
        # Exact scaled MaxRL on mixed pass/fail groups only (never rubric groups): A_i = scale * (r_i - mean_r) / p_hat,
        # where p_hat = won[g] / n[g] > 0. Zero-sum within every group even when think_cap shifts failed rewards < 0.
        r_sum: dict[str, float] = {}
        r_vals: dict[str, set[float]] = {}
        for g, r, _ in tries.values():
            if g in mixed:
                r_sum[g] = r_sum.get(g, 0.0) + float(r)
                r_vals.setdefault(g, set()).add(float(r))
        adv = [
            (0.0 if len(r_vals[g]) == 1 else float(maxrl_scale) * (float(r) - r_sum[g] / n[g]) / (won[g] / n[g]))
            if g in mixed else a
            for (g, r, _), a in zip(tries.values(), adv)
        ]
    if outcome_mixed_only:
        adv = [a if tries[t][0] in mixed or tries[t][0] in rubric_groups else 0.0 for t, a in zip(names, adv)]
    of = dict(zip(names, adv))
    a = torch.tensor([of[try_of(k)[1]] for k in keys], dtype=torch.float32)[:, None].expand(response_mask.shape)
    floored = torch.isfinite(floors) & response_mask.bool()
    out = torch.where(floored, torch.minimum(a, floors.float()), a) * response_mask.float()
    return out, {"tries": len(names), "groups": len(n), "mixed_groups": len(mixed),
                 "floored_tokens": int(floored.sum()), "zero_adv_tries": sum(1 for x in adv if x == 0),
                 "signal_tokens": int((out != 0).sum())}
