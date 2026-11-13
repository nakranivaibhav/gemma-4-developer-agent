"""Rollouts -> the training batch of one step: advantages, segments of the tries that teach something, and the
global counts the loss needs.

Counting rules (all tested):
- n_tries (B): valid (not excluded) tries; with count_zero_adv_tries=False only tries with advantage != 0.
- n_tokens: sampled tokens of the same tries (used by the token-mean / token-sum modes).
- Tries with advantage 0 are not trained (their gradient is exactly 0) but still count when count_zero_adv_tries.
- A try with any segment longer than max_train_tokens is not trained at all (never half a try) but still counts.
- Thinking cap (rollouts: think_on, mask_forced + forced): the <channel|> tokens vLLM forced at the thinking budget
  get mask 0 (segments.mask_targets); n_tokens still counts them, as it counts template-dropped ids.
- Turn mode (rollouts: nudge_turns + turn_penalty): the answer tokens of a nudged call get advantage
  min(try's advantage, -turn_penalty) instead of the try's (the min since 2026-11-04); a segment lists them as adv_spans [[start, end, value], ...] over its ids (targets ids[i],
  i in [start, end)). A try with advantage 0 but a nudged call is trained on those spans only.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

from . import advantage, segments as seg_mod
from .reward import answer_start
from .rollouts import Rollout


LOGPROBS_MODES = ("raw_logprobs", "processed_logprobs")


@dataclass
class Batch:
    policy_sha: str
    n_tries: int
    n_tokens: int
    segments: list[dict] = field(default_factory=list)   # {"rollout_id", "adv", "adv_spans", "ids", "mask", "old_logp"}
                                                         # + "back" when channel_shift moved a target (segments.py)
    tries: list[dict] = field(default_factory=list)      # per try: id, task, reward, adv, kind, exclude, segments
    stats: dict = field(default_factory=dict)
    logprobs_mode: str = "raw_logprobs"   # what old_logp is: vLLM raw_logprobs (temperature 1, full softmax) or
                                          # processed_logprobs (rollout temperature, over the top-k/top-p support);
                                          # batches written before 2026-11-03 have no field and are raw

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Batch":
        return cls(**d)


def make(rollouts: list[Rollout], algo, max_train_tokens: int, policy_sha: str,
         newline_ids: frozenset, channel_id: int, newline_runs: bool = False,
         rules: seg_mod.JoinRules | None = None, logprobs_mode: str = "raw_logprobs") -> Batch:
    if logprobs_mode not in LOGPROBS_MODES:
        raise ValueError(f"logprobs_mode {logprobs_mode!r} not in {LOGPROBS_MODES}")
    valid = [r for r in rollouts if not r.exclude]
    adv = advantage.compute([r.reward for r in valid], [r.task for r in valid], algo.adv_estimator,
                            algo.norm_adv_by_std, algo.min_group_size)
    adv_of = {r.rollout_id: a for r, a in zip(valid, adv)}
    think_on = any(r.think_on for r in valid)
    if think_on:
        # the cap's penalties can make an all-fail (or all-solved) group look mixed: one that lost its only solve to a
        # later exclusion (rollouts.build: tito_missing, restarted, ...) would train on penalty differences alone.
        # With the cap on, only groups mixed BY OUTCOME over their valid tries are trained; the rest get advantage 0.
        mixed = outcome_mixed(valid, algo.min_group_size)
        unmixed = len({r.task for r in valid if adv_of[r.rollout_id] != 0 and r.task not in mixed})
        adv_of = {r.rollout_id: (adv_of[r.rollout_id] if r.task in mixed else 0.0) for r in valid}

    counted = [r for r in valid if algo.count_zero_adv_tries or adv_of[r.rollout_id] != 0 or turned(r)]
    n_tokens = sum(len(c["completion_ids"]) for r in counted for c in r.calls)
    b = Batch(policy_sha=policy_sha, n_tries=len(counted), n_tokens=n_tokens, logprobs_mode=logprobs_mode)
    stats = Counter()
    for r in rollouts:
        info = {"rollout_id": r.rollout_id, "task": r.task, "kind": r.outcome.kind, "exclude": r.exclude,
                "reward": r.reward, "adv": adv_of.get(r.rollout_id), "n_calls": len(r.calls), "segments": 0,
                "nudges": r.nudges}
        if r.think_on:
            info["think_penalty"] = r.think_penalty
        b.tries.append(info)
        stats[f"kind:{r.outcome.kind}"] += 1
        if r.exclude:
            stats[f"excluded:{r.exclude}"] += 1
            continue
        stats["nudges"] += r.nudges
        stats["nudged_tries"] += r.nudges > 0
        a = adv_of[r.rollout_id]
        if a == 0 and not turned(r):
            stats["zero_adv"] += 1
            continue
        starts = {k: answer_start(r.calls[k]["completion_ids"], channel_id) for k in r.nudge_turns} if turned(r) else {}
        stats["nudge_turns"] += len(starts)
        segs = seg_mod.split(r.calls, newline_ids, channel_id, newline_runs, rules)
        n_masked = seg_mod.mask_targets(segs, set(r.forced)) if r.mask_forced and r.forced else 0
        seg_mod.check(segs, r.calls)
        if max(len(s) for s in segs) > max_train_tokens:
            stats["too_long"] += 1
            info["exclude"] = "too_long_for_training"
            continue
        if r.think_on:                               # over the trained tries, as forced_closes
            stats["forced_masked"] += n_masked
            stats["forced_closes"] += len(r.forced)
        info["segments"] = len(segs)
        stats["trained_tries"] += 1
        stats["swaps"] += sum(s.n_swaps for s in segs)
        if rules is not None and rules.active:
            stats["dropped_targets"] += sum(len(s.dropped) for s in segs)
            for s in segs:
                for kind, n in s.joins.items():
                    stats[f"join:{kind}"] += n
        for s in segs:
            # the harsher of the two (2026-11-04 QA): a failing try whose advantage is already below -turn_penalty keeps
            # it on its nudged answer too, so the nudge is never the least-punished part of a fail (run 6: 119/501)
            spans = turn_spans(s, starts, min(a, -r.turn_penalty)) if starts else []
            stats["nudge_turn_tokens"] += sum(e - st for st, e, _ in spans)
            b.segments.append({"rollout_id": r.rollout_id, "adv": a, "adv_spans": spans, "ids": s.ids,
                               "mask": s.mask, "old_logp": s.old_logp, **({"back": s.back} if any(s.back) else {})})
    stats["segments"] = len(b.segments)
    stats["segment_tokens"] = sum(len(s["ids"]) for s in b.segments)
    stats["target_tokens"] = sum(sum(s["mask"]) for s in b.segments)
    stats["valid_tries"] = len(valid)
    stats["mixed_groups"] = (len(mixed) if think_on else
                             len({r.task for r in valid if adv_of[r.rollout_id] != 0}))
    stats["groups"] = len({r.task for r in valid})
    stats["mean_reward"] = round(sum(r.reward for r in valid) / len(valid), 4) if valid else None
    b.stats = dict(stats)
    if think_on:                                     # 0 when nothing was trained
        b.stats.update(think_stats(valid), forced_masked=stats["forced_masked"], forced_closes=stats["forced_closes"],
                       think_unmixed_zeroed=unmixed)   # groups the penalties alone would have trained
    return b


def outcome_mixed(valid: list[Rollout], min_group_size: int) -> set[str]:
    """Tasks whose valid tries are mixed by OUTCOME (0 < solved < valid, at least min_group_size valid tries): the
    sampler's mixed check (sampler.Group.mixed), re-read after the batch's own exclusions."""
    n, solved = Counter(r.task for r in valid), Counter(r.task for r in valid if r.outcome.reward == 1.0)
    return {t for t in n if n[t] >= min_group_size and 0 < solved[t] < n[t]}


def think_stats(valid: list[Rollout]) -> dict:
    """Thinking-cap counts over the valid tries (only when think_cap is on, so a batch without it is unchanged):
    calls penalised (p > 0), calls whose prompt ended inside a thought, tries penalised, tries at try_max, mean penalty of solved / failed
    tries, mean outcome reward (mean_reward includes the penalties)."""
    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None
    solved = [r.think_penalty for r in valid if r.outcome.reward == 1.0]
    failed = [r.think_penalty for r in valid if r.outcome.reward != 1.0]
    return {"think_pen_calls": sum(r.think_calls for r in valid),
            "think_prompt_open": sum(r.think_prompt_open for r in valid),
            "think_pen_tries": sum(r.think_penalty > 0 for r in valid),
            "think_pen_at_max": sum(r.think_at_max for r in valid),
            "think_pen_solved": mean(solved), "think_pen_failed": mean(failed),
            "mean_outcome": mean([r.outcome.reward for r in valid])}


def turned(r: Rollout) -> bool:
    """Turn mode with at least one nudged call in this try."""
    return bool(r.turn_penalty and r.nudge_turns)


def turn_spans(s, starts: dict[int, int], value: float) -> list[list]:
    """[[start, end, value], ...]: maximal runs of this segment's trained targets that are answer tokens of a nudged
    call (call k in starts, completion index >= starts[k])."""
    spans, cur = [], None
    for x in range(len(s.ids)):
        hit = bool(s.mask[x]) and s.call_of[x] in starts and s.pos_of[x] >= starts[s.call_of[x]]
        if hit and cur is None:
            cur = x
        elif not hit and cur is not None:
            spans.append([cur, x, value])
            cur = None
    if cur is not None:
        spans.append([cur, len(s.ids), value])
    return spans


def tokenizer_ids(tok) -> tuple[frozenset, int]:
    """(ids of tokens that are only newlines, id of <channel|>) for the splice rule."""
    channel = tok.convert_tokens_to_ids("<channel|>")
    if channel is None or channel == tok.unk_token_id:
        raise ValueError("tokenizer has no <channel|> token")
    newline = frozenset(i for t, i in tok.get_vocab().items()
                        if tok.convert_tokens_to_string([t]) and set(tok.convert_tokens_to_string([t])) == {"\n"})
    if not newline:
        raise ValueError("tokenizer has no newline-only tokens")
    return newline, channel


def join_rules(tok, model) -> seg_mod.JoinRules | None:
    """The optional segment joins of a model config (newline_version / eos_swap / args_splice), None when all off."""
    if model.newline_version == "model" and not model.eos_swap and not model.args_splice:
        return None
    ids = {t: tok.convert_tokens_to_ids(t) for t in ("<eos>", "<|tool_response>", "<|tool_call>", "<tool_call|>")}
    if any(v is None or v == tok.unk_token_id for v in ids.values()):
        raise ValueError(f"tokenizer lacks a join token: {ids}")
    return seg_mod.JoinRules(
        newline_template=model.newline_version == "template",
        channel_shift=model.channel_shift,
        eos_id=ids["<eos>"] if model.eos_swap else None,
        tool_response_id=ids["<|tool_response>"] if model.eos_swap else None,
        tool_call_id=ids["<|tool_call>"] if model.args_splice else None,
        tool_call_end_id=ids["<tool_call|>"] if model.args_splice else None,
        decode=tok.decode if model.args_splice else None)
