"""One try -> verl's rows (block D, docs/async_rl.md phase 3).

The sync loop's own code makes the segments, so a row trains what run 9's trainer trained: rollouts.build (reward,
nudges, thinking cap, sampling check) and batch.make's per-try rules (segments.split with the joins, forced closes
masked, segments.check, no training for a try with a segment over max_train_tokens). Then three masks the sync loop
does not have, each counted:
- off context (risk 14): a target right after untrained tokens (a template join, a forced close) whose last two
  context tokens are not the two vLLM had shown. On run 9's frozen slice: the 215 <channel|> targets after the
  template's \\n\\n where vLLM had shown \\n, and 7 <|tool_call> targets after a forced close the template put behind
  a \\n; trainer and vLLM differ there by up to 78 nats;
- incomplete kept set: none of the K entries the proxy got is outside S (2.2);
- not in S: the target is not in its own kept set exactly once (T4 would refuse the row).
A fourth mask is a reward rule, off unless Rules.mask_failed_edits (ext.reward.mask_failed_edits): every token of a
reply whose edit_file call the tool refused (reward.edits: FileEditError, nothing written) is left untrained, in
solved and failed tries alike (ext.reward.mask_failed_edits_tries all), or in solved tries only (solved: a failed
try's refused edits stay in the loss and take its negative advantage; e4b_small2, 2026-11-18, masked them in every
try and its refused edits per try went from 1.3 to 14.6 in 15 steps). Every try's edit counts go to its stats either way (edit_calls, failed_edit_calls,
edit_replies_unread, first_edit_call, first_applied_edit_call: 1-based model calls, 0 = none; blind_retry_calls).
A second reward rule, off at 0 (Rules.failed_edit_retry_penalty, ext.reward.failed_edit_retry_penalty): a blind retry
(reward.blind_retries: a refused edit of a file right after a refused edit of that file, no other tool in between)
is never masked; every trained token of its reply gets the floor -penalty, so its advantage is min(the try's,
-penalty) in solved and failed tries alike (turn mode's floor, T20). The try's reward is untouched. The mask rule
above then covers the other refused edits only (the first of a chain, one after a read).
A third reward rule, off by default (Rules.failed_edit_zero_cap, ext.reward.failed_edit_zero_cap): every refused edit
that still trains and is no penalised blind retry gets the floor 0, so its advantage is min(the try's, 0): a try
with a negative advantage still pushes it down, a try with a positive one does not reward it. With the mask in solved
tries this is the failed tries' refused edits, which the failed-group rubric can give a positive advantage
(2026-11-20: steps 25/50/100 of e4b_small3 replayed, 245 failed tries with a positive rubric advantage held 0.92
such edits a try).
A fourth reward rule, off at 0 (Rules.repeat_call_penalty, ext.reward.repeat_call_penalty): a reply that only repeats
tool calls the model already made and can still see the answers to (reward.repeat_calls: same tool, same arguments,
no write that worked and no history summary since) gets a floor on every trained token: 0 the first time, so a good
try does not reward it, and -penalty from the second repeat on, in solved and failed tries alike. The try's reward
is untouched. Where another rule already floors the token, the lower floor holds. Every try's counts go to its stats
either way (repeat_first_calls, repeat_more_calls).
Each segment with a trained token left becomes one row in verl's layout: prompt = the segment up to its first trained
token, response = the rest. Per response token: the sampler's head (K ids, -inf outside S) and whether it holds all of
S, or verl's dummy head where nothing is trained; vLLM's log-prob where trained, else 0; the turn-mode floor (the
advantage there is min(the try's advantage, floor), batch.make's rule; nan = none); the policy version that sampled a
trained token, -1 elsewhere (H4's per-part versions in the capture; None for captures without them). Per row token:
`back` (T6).

A try with a call that ended "abort" is left out ("aborted_call"): a pause cut it and H2 could not send it again (the
abort came after the gate had reopened, or the call was not one H2 can continue), so the agent went on from a cut
reply that no policy sampled whole.

Without those three masks a row equals the segment batch.make makes from the same try (test_agent_loop_replay.py).

A try run 9 counts but trains nothing of (COUNTED: a segment over max_train_tokens, or nothing left after the masks)
gets one reward row (reward_row) in place of its rows, so its reward and outcome still reach the group's baseline and
the loss's divisor, as in batch.make. The off-context rule runs once, over the targets after tokens untrained before
it: the <|tool_call> after a <channel|> it masks keeps its training, its context one token further back off
(46 of 46 in the live run); on the frozen slice that target's log-prob gap is 0.0 nats median, 0.49 at most.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import yaml
from verl.trainer.ppo.padding_utils import SYNTHETIC_PADDING_SEQ_LEN
from verl.trainer.ppo.score_centering import dummy_rollout_topk

from training.rl import batch as batch_mod
from training.rl import rollouts
from training.rl import segments as seg_mod
from training.rl import think_cap as think_cap_mod
from training.rl.config import SAMPLING_KEYS
from training.rl import reward as reward_mod
from training.rl.reward import OUTCOMES, answer_start

NEG = float("-inf")
SENTINEL = -9999.0      # vLLM's server writes a -inf log-prob as -9999 (serving.py:1672,1726): outside S (H3)
COUNTED = ("too_long_for_training", "nothing_to_train")   # valid tries run 9 counts (batch.make) but trains nothing of


def reward_outcome(name: str) -> str:
    """A wrong name stops the run at start, not at the first cut try."""
    if name not in OUTCOMES:
        raise ValueError(f"ext.reward.outcome {name!r}: one of {OUTCOMES}")
    return name


@dataclass(frozen=True)
class Rules:
    """What batch.make and rollouts.build read from the sync loop's config, plus the head size."""
    newline_ids: frozenset
    channel_id: int                       # <channel|>
    tool_call_id: int                     # <|tool_call>, for turn mode
    decode: Callable = field(compare=False)
    joins: seg_mod.JoinRules | None
    newline_runs: bool
    nudge_penalty: float
    nudge_mode: str
    think_cap: think_cap_mod.ThinkCap | None
    sampling: dict                        # {"temperature", "top_k", "top_p"} every call must have been sampled with
    max_train_tokens: int
    k: int                                # head size: top_k + 1 proves S complete (2.2)
    eos_id: int                           # the reward row's tokens, as verl's padding row
    root: Path = field(compare=False)     # ledger rows name their trace relative to this (nudge counts)
    outcome: str = "strict"               # reward.classify's outcome: "strict" | "at_cut" (a cut try graded at the cut)
    full_vocab: bool = False              # ext.support.source full: the sampler keeps every token, rows carry no head
                                          # (k = 0) and the trainer scores over the whole vocabulary (docs/opd.md 4.5)
    tool_response_id: int | None = None   # <|tool_response>: a tool reply starts with it in the next call's prompt
    mask_failed_edits: bool = False       # leave a reply whose edit_file call the tool refused out of the loss
    mask_failed_edits_tries: str = "all"  # in which tries: "all" | "solved" (reward 1; a failed try keeps them)
    failed_edit_retry_penalty: float = 0.0  # a blind retry's reply gets advantage min(the try's, -this); 0 = off
    failed_edit_zero_cap: bool = False    # a refused edit that still trains gets advantage min(the try's, 0)
    repeat_call_penalty: float = 0.0      # a repeated tool call: floor 0 the first time, -this after; 0 = off
    inverted_read_penalty: float = 0.0    # read_file with end_line < start_line or <= 0: floor -this; 0 = off

    @classmethod
    def from_rl_config(cls, cfg, tok, root: Path, k: int = 65) -> "Rules":
        """From a sync-loop config (training/rl/config.py), as its loop.py _batch reads it."""
        r = cfg.rollout
        return cls.build(tok, root, k, joins=cfg.model, nudge_penalty=r.nudge_penalty, nudge_mode=r.nudge_mode,
                         think=dict(per_call=r.think_cap_penalty, ramp_start=r.think_cap_ramp_start,
                                    budget=r.think_cap_budget, try_max=r.think_cap_try_max,
                                    mask_forced=r.mask_forced_think_close),
                         sampling=cfg.sampling_params(), max_train_tokens=cfg.model.max_train_tokens)   # outcome: strict

    @classmethod
    def from_verl_config(cls, config, tok, root: Path) -> "Rules":
        """From our verl run file: ext.reward, ext.model.joins, ext.max_train_tokens, ext.support. The harness sends
        the agent's sampling.yaml with every call; it must be the sampling verl's rollout is configured with (the
        kept set's K). ext.support.source: sampler (the kept set, T4: the head is top_k + 1 entries) or full (no
        top-k, no top-p, no head; docs/opd.md 4.5)."""
        ext, ro = config.ext, config.actor_rollout_ref.rollout
        rw = ext.reward
        sampling = agent_sampling(Path(root) / ext.harness.base_agent)
        served = {"temperature": ro.temperature, "top_k": ro.top_k, "top_p": ro.top_p}
        if sampling != served:
            raise ValueError(f"{ext.harness.base_agent} samples with {sampling}, verl's rollout with {served}")
        source = (ext.get("support") or {}).get("source", "sampler")
        if source == "full":
            if int(ro.top_k) != -1 or float(ro.top_p) != 1.0:
                raise ValueError(f"ext.support.source full: the sampler must keep every token (top_k -1, top_p 1.0), "
                                 f"not top_k {ro.top_k}, top_p {ro.top_p}")
            if int(ro.get("topk_log_probs", 0) or 0) != 0:
                raise ValueError(f"ext.support.source full: rollout.topk_log_probs {ro.topk_log_probs}; no head is "
                                 "read, so it must be 0")
            k = 0
        elif source == "sampler":
            if int(ro.topk_log_probs) != int(ro.top_k) + 1:
                raise ValueError(f"rollout.topk_log_probs {ro.topk_log_probs}: top_k + 1 = {int(ro.top_k) + 1} proves "
                                 "a kept set complete (2.2); with fewer every head looks incomplete and nothing trains")
            k = int(ro.topk_log_probs)
        else:
            raise ValueError(f"ext.support.source {source!r}: sampler (the kept set, T4) or full (the whole "
                             "vocabulary)")
        return cls.build(tok, root, k, joins=ext.model.joins, nudge_penalty=rw.nudge_penalty,
                         nudge_mode=rw.nudge_mode,
                         think=dict(per_call=rw.think_cap_penalty, ramp_start=rw.think_cap_ramp_start,
                                    budget=rw.think_cap_budget, try_max=rw.think_cap_try_max,
                                    mask_forced=rw.mask_forced_think_close),
                         sampling=sampling, max_train_tokens=int(ext.max_train_tokens),
                         outcome=rw.get("outcome", "strict"),     # run files from before 2026-11-13 have no key
                         full_vocab=source == "full", mask_failed_edits=bool(rw.get("mask_failed_edits", False)),
                         mask_failed_edits_tries=str(rw.get("mask_failed_edits_tries", "all")),
                         failed_edit_retry_penalty=rw.get("failed_edit_retry_penalty", 0.0),
                         failed_edit_zero_cap=bool(rw.get("failed_edit_zero_cap", False)),
                         repeat_call_penalty=rw.get("repeat_call_penalty", 0.0),
                         inverted_read_penalty=rw.get("inverted_read_penalty", 0.0))

    @classmethod
    def build(cls, tok, root, k, *, joins, nudge_penalty, nudge_mode, think, sampling, max_train_tokens,
              outcome: str = "strict", full_vocab: bool = False, mask_failed_edits: bool = False,
              mask_failed_edits_tries: str = "all", failed_edit_retry_penalty: float = 0.0,
              failed_edit_zero_cap: bool = False, repeat_call_penalty: float = 0.0,
              inverted_read_penalty: float = 0.0) -> "Rules":
        """joins: anything with newline_runs, newline_version, eos_swap, args_splice, channel_shift."""
        if mask_failed_edits_tries not in ("all", "solved"):
            raise ValueError(f"ext.reward.mask_failed_edits_tries {mask_failed_edits_tries!r}: all or solved")
        penalties = {}
        for key, value in (("failed_edit_retry_penalty", failed_edit_retry_penalty),
                           ("repeat_call_penalty", repeat_call_penalty),
                           ("inverted_read_penalty", inverted_read_penalty)):
            try:
                penalties[key] = float(value)
            except (TypeError, ValueError):
                penalties[key] = math.nan
            if not 0 <= penalties[key] < math.inf:               # nan fails both comparisons
                raise ValueError(f"ext.reward.{key} {value!r}: a number, 0 (off) or more")
        newline_ids, channel_id = batch_mod.tokenizer_ids(tok)
        cap = think_cap_mod.ThinkCap(**think, open_id=tok.convert_tokens_to_ids("<|channel>"), close_id=channel_id)
        return cls(newline_ids=newline_ids, channel_id=channel_id, tool_call_id=tok.convert_tokens_to_ids("<|tool_call>"),
                   decode=tok.decode, joins=batch_mod.join_rules(tok, joins), newline_runs=joins.newline_runs,
                   nudge_penalty=nudge_penalty, nudge_mode=nudge_mode, think_cap=cap if cap.active else None,
                   sampling=dict(sampling), max_train_tokens=max_train_tokens, k=k, eos_id=int(tok.eos_token_id),
                   root=Path(root), outcome=reward_outcome(outcome), full_vocab=full_vocab,
                   tool_response_id=tok.convert_tokens_to_ids("<|tool_response>"),
                   mask_failed_edits=mask_failed_edits, mask_failed_edits_tries=mask_failed_edits_tries,
                   failed_edit_retry_penalty=penalties["failed_edit_retry_penalty"],
                   failed_edit_zero_cap=failed_edit_zero_cap, repeat_call_penalty=penalties["repeat_call_penalty"],
                   inverted_read_penalty=penalties["inverted_read_penalty"])


def agent_sampling(agent_dir: Path) -> dict:
    """The agent's configs/sampling.yaml params the trainer checks (training/rl/config.py sampling_params)."""
    d = yaml.safe_load(open(agent_dir / "configs" / "sampling.yaml")) or {}
    return {key: d.get(key) for key in SAMPLING_KEYS}


@dataclass
class Row:
    """One segment in verl's layout (AgentLoopOutput's fields, plus ours)."""
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]          # 1 = trained
    response_logprobs: list[float]    # vLLM's log-prob where trained, else 0.0
    topk_ids: torch.Tensor | None     # (R, K) int32 per response token: the sampler's head, verl's dummy if untrained;
                                      # None for every head field under Rules.full_vocab (no head)
    topk_logprobs: torch.Tensor | None  # (R, K) float32, -inf outside S
    complete: torch.Tensor | None     # (R,) bool: the head holds all of S
    back: list[int]                   # (P + R,) T6: token i is predicted from position i - 1 - back[i]
    floor: list[float]                # (R,) turn mode: advantage = min(try's, floor) here; nan = none
    versions: list[int] | None = None  # (R,) the policy version that sampled a trained token, -1 elsewhere (H4)

    @property
    def ids(self) -> list[int]:
        return self.prompt_ids + self.response_ids


@dataclass
class Try:
    rollout: rollouts.Rollout
    rows: list[Row] = field(default_factory=list)
    exclude: str | None = None        # why nothing is trained: rollouts.build's reason, too_long_for_training,
    stats: Counter = field(default_factory=Counter)  # or nothing_to_train

    @property
    def reward(self) -> float:
        return self.rollout.reward

    @property
    def solved(self) -> bool:
        return self.rollout.outcome.reward == 1.0


def head(ids: list[int], lps: list[float], k: int) -> tuple[list[int], list[float], bool]:
    """The proxy's top list of one position (V5 cuts it after its first entry outside S) -> K ids, K log-probs with
    -inf outside S, and whether it holds all of S (an entry outside S is in it). Padding ids are ids not in the list."""
    if len(ids) != len(lps) or len(ids) > k:
        raise ValueError(f"top list of {len(ids)} ids and {len(lps)} log-probs, K = {k}")
    lps = [NEG if lp <= SENTINEL else float(lp) for lp in lps]
    taken = set(ids)
    fill = [i for i in range(2 * k) if i not in taken][:k - len(ids)]
    return list(ids) + fill, lps + [NEG] * (k - len(ids)), NEG in lps


def token_versions(call: dict) -> list[int] | None:
    """One policy version per sampled token of a call, from H4's [[version, tokens], ...]; None without them."""
    parts = call.get("versions")
    if parts is None:
        return None
    out = []
    for v, n in parts:
        if n and not isinstance(v, int):
            raise ValueError(f"a call part of {n} tokens with policy version {v!r} (H2 records it at admission)")
        out += [v] * n
    if len(out) != len(call["completion_ids"]):
        raise ValueError(f"versions cover {len(out)} tokens, the call sampled {len(call['completion_ids'])}")
    return out


def off_context(segs: list[seg_mod.Segment], calls: list[dict]) -> list[tuple[int, int]]:
    """(segment, position) of each target right after an untrained token whose last two context tokens are not the
    two vLLM had shown before sampling it (risk 14). A target with back > 0 is read from position i - 1 - back[i], so
    its context is ids[:i - back[i]]."""
    out = []
    for n, s in enumerate(segs):
        for i in range(1, len(s.ids)):
            if s.mask[i] and not s.mask[i - 1]:
                c, e = calls[s.call_of[i]], i - s.back[i]
                shown = (c["prompt_ids"] + c["completion_ids"][:s.pos_of[i]])[-2:]
                if s.ids[max(e - 2, 0):e] != shown:
                    out.append((n, i))
    return out


def untrain(s: seg_mod.Segment, i: int) -> None:
    """Position i stays in the sequence, untrained, as segments.mask_targets leaves a forced close."""
    s.masked.append((s.call_of[i], s.pos_of[i]))
    s.mask[i], s.old_logp[i], s.call_of[i], s.pos_of[i], s.back[i] = 0, None, None, None, 0


def build(row: dict, calls: list[dict], rules: Rules, capture_stats: dict | None = None) -> Try:
    """One try: its ledger row and its captured calls (rollouts.read_capture's records, with the proxy's top lists
    "top_ids" / "top_logprobs" per sampled token) -> rows."""
    rid = f"{row['run_id']}/{row['id']}"
    # The on-policy guard compares the ledger's adapter sha with the batch's. Under verl the policy is the LoRA verl
    # pushed, not a file of the agent folder, and each call carries its own version (H4): the guard gets the ledger's.
    ro = rollouts.build([row], {rid: calls} if calls else {}, rollouts.adapter_sha(row), capture_stats=capture_stats,
                        nudge_penalty=rules.nudge_penalty, root=rules.root, nudge_mode=rules.nudge_mode,
                        tool_call_id=rules.tool_call_id, decode=rules.decode, sampling=rules.sampling,
                        strict_sampling=True, think_cap=rules.think_cap, outcome=rules.outcome)[0]
    t = Try(ro, exclude=ro.exclude)
    ed, retries, repeats, inv_reads = None, (), ((), ()), ()
    if ro.calls and not any("error" in c for c in ro.calls):      # counted for a try left out too (its calls are whole)
        ed = reward_mod.edits(ro.calls, rules.tool_call_id, rules.tool_response_id, rules.decode)
        retries = reward_mod.blind_retries(ro.calls, rules.tool_call_id, rules.tool_response_id, rules.decode)
        t.stats.update(edit_calls=len(ed.calls), failed_edit_calls=len(ed.failed),
                       edit_replies_unread=len(ed.unread), first_edit_call=ed.calls[0] + 1 if ed.calls else 0,
                       first_applied_edit_call=ed.applied[0] + 1 if ed.applied else 0,
                       blind_retry_calls=len(retries))
        repeats = reward_mod.repeat_calls(ro.calls, rules.tool_call_id, rules.tool_response_id, rules.decode)
        inv_reads = reward_mod.inverted_read_files(ro.calls, rules.tool_call_id, rules.decode, rules.channel_id)
        t.stats.update(repeat_first_calls=len(repeats[0]), repeat_more_calls=len(repeats[1]),
                       inverted_read_calls=len(inv_reads))
    if ro.exclude:
        return t
    if any(c.get("finish_reason") == "abort" for c in ro.calls):
        t.exclude = "aborted_call"
        return t
    versions = [token_versions(c) for c in ro.calls]
    if any(v is None for v in versions):
        versions = None
    # batch.make's per-try body, in its order
    starts = ({k: answer_start(ro.calls[k]["completion_ids"], rules.channel_id) for k in ro.nudge_turns}
              if batch_mod.turned(ro) else {})
    segs = seg_mod.split(ro.calls, rules.newline_ids, rules.channel_id, rules.newline_runs, rules.joins)
    t.stats["forced_masked"] = seg_mod.mask_targets(segs, set(ro.forced)) if ro.mask_forced and ro.forced else 0
    # the whole reply (thought and call) of each refused edit, before the checks; a penalised blind retry trains
    penalised = dict.fromkeys(retries, 0) if rules.failed_edit_retry_penalty else {}     # {call: first token}
    capped = ({k: 0 for k in ed.failed if k not in penalised}
              if rules.failed_edit_zero_cap and ed is not None else {})     # ed None: a try with no whole calls
    if rules.mask_failed_edits and (rules.mask_failed_edits_tries == "all" or t.solved):
        t.stats["failed_edit_masked"] = seg_mod.mask_targets(
            segs, {(k, x) for k in ed.failed if k not in penalised for x in range(len(ro.calls[k]["completion_ids"]))})
    seg_mod.check(segs, ro.calls)
    if max(len(s) for s in segs) > rules.max_train_tokens:
        t.exclude = "too_long_for_training"
        return t
    # our three masks
    for n, i in off_context(segs, ro.calls):
        untrain(segs[n], i)
        t.stats["off_context_masked"] += 1
    heads = []
    for s in segs:
        h = {}
        for i in range(len(s.ids)):
            if not s.mask[i]:
                continue
            if rules.full_vocab:                    # no head: scored over the whole vocabulary
                lp = s.old_logp[i]
                if not math.isfinite(lp) or lp <= SENTINEL:     # nothing sampled has p = 0 when every token is kept
                    t.stats["bad_logprob_masked"] += 1
                    untrain(s, i)
                else:
                    h[i] = None
                continue
            c = ro.calls[s.call_of[i]]
            ids, lps, complete = head(c["top_ids"][s.pos_of[i]], c["top_logprobs"][s.pos_of[i]], rules.k)
            hits = [j for j, (x, lp) in enumerate(zip(ids, lps)) if x == s.ids[i] and lp > NEG]
            if not complete:
                t.stats["incomplete_masked"] += 1
                untrain(s, i)
            elif len(hits) != 1:
                t.stats["not_in_s_masked"] += 1
                untrain(s, i)
            else:
                t.stats["head_logprob_differs"] += lps[hits[0]] != s.old_logp[i]
                h[i] = (ids, lps)
        heads.append(h)
    seg_mod.check(segs, ro.calls)
    # a head mask above can leave a <channel|> target right after an untrained token: the off-context rule once more
    for n, i in off_context(segs, ro.calls):
        if segs[n].ids[i] == rules.channel_id:
            untrain(segs[n], i)
            heads[n].pop(i, None)
            t.stats["off_context_masked"] += 1
    left = [(n, i) for n, i in off_context(segs, ro.calls) if segs[n].ids[i] == rules.channel_id]
    assert not left, f"{rid}: <channel|> targets trained off context (risk 14): {left[:5]}"
    for s, h in zip(segs, heads):
        if not any(s.mask):
            t.stats["rows_untrained"] += 1
            continue
        floor = [math.nan] * len(s.ids)
        for a, b, v in batch_mod.turn_spans(s, starts, -ro.turn_penalty) if starts else []:
            floor[a:b] = [v] * (b - a)
        # a blind retry holds a tool call and a nudged reply none, so the two never share a token
        for a, b, v in batch_mod.turn_spans(s, penalised, -rules.failed_edit_retry_penalty) if penalised else []:
            assert all(math.isnan(x) for x in floor[a:b]), f"{rid}: a blind retry's token already has a floor"
            floor[a:b] = [v] * (b - a)
            t.stats["blind_retry_floored"] += b - a
        # a refused edit the mask left in the loss: never rewarded (a masked one has no trained token, so no span)
        for a, b, v in batch_mod.turn_spans(s, capped, 0.0) if capped else []:
            assert all(math.isnan(x) for x in floor[a:b]), f"{rid}: a refused edit's token already has a floor"
            floor[a:b] = [v] * (b - a)
            t.stats["failed_edit_capped"] += b - a
        # a repeated call's whole reply; it can be a refused edit or a blind retry too: the lower floor holds
        for name, ks, v in ((("repeat_capped", repeats[0], 0.0), ("repeat_floored", repeats[1], -rules.repeat_call_penalty))
                            if rules.repeat_call_penalty else ()):
            for a, b, _ in batch_mod.turn_spans(s, dict.fromkeys(ks, 0), v):
                for i in range(a, b):
                    if math.isnan(floor[i]) or v < floor[i]:
                        floor[i] = v
                        t.stats[name] += 1
        # an inverted/non-positive read_file line range: floor -inverted_read_penalty (lower floor wins)
        if rules.inverted_read_penalty and inv_reads:
            v = -rules.inverted_read_penalty
            for a, b, _ in batch_mod.turn_spans(s, dict.fromkeys(inv_reads, 0), v):
                for i in range(a, b):
                    if math.isnan(floor[i]) or v < floor[i]:
                        floor[i] = v
                        t.stats["inverted_read_floored"] += 1
        t.rows.append(to_row(s, h, floor, rules.k, versions))
    t.stats["rows"] = len(t.rows)
    t.stats["trained_tokens"] = sum(sum(r.response_mask) for r in t.rows)
    if not t.rows:
        t.exclude = "nothing_to_train"
    return t


def to_row(s: seg_mod.Segment, heads: dict, floor: list[float], k: int, versions: list | None = None) -> Row:
    """heads: {position: (K ids, K log-probs)} of the trained positions, {position: None} with k = 0 (no head);
    versions: token_versions of each call."""
    p = s.mask.index(1)
    ids = lps = complete = None
    if k:
        ids, lps = dummy_rollout_topk(len(s.ids) - p, k)
        complete = torch.zeros(len(s.ids) - p, dtype=torch.bool)
        at = torch.tensor([i - p for i in heads], dtype=torch.long)
        ids[at] = torch.tensor([x[0] for x in heads.values()], dtype=torch.int32)
        lps[at] = torch.tensor([x[1] for x in heads.values()], dtype=torch.float32)
        complete[at] = True
    r = Row(prompt_ids=s.ids[:p], response_ids=s.ids[p:], response_mask=s.mask[p:],
            response_logprobs=[lp if m else 0.0 for m, lp in zip(s.mask[p:], s.old_logp[p:])],
            topk_ids=ids, topk_logprobs=lps, complete=complete, back=list(s.back), floor=floor[p:],
            versions=None if versions is None else
            [versions[s.call_of[i]][s.pos_of[i]] if s.mask[i] else -1 for i in range(p, len(s.ids))])
    assert sum(r.response_mask) == len(heads) and len(r.ids) == len(r.back)
    return r


def version_span(t: Try, r: Row) -> tuple[int, int]:
    """(oldest, newest) policy version of a row's trained tokens; of every sampled token of the try for a row with
    none (the reward row). verl's min/max_global_steps (trainer_base.py _compute_metrics: staleness)."""
    if any(r.response_mask):
        vs = None if r.versions is None else [v for v, m in zip(r.versions, r.response_mask) if m]
    else:
        per_call = [token_versions(c) for c in t.rollout.calls]
        vs = None if any(v is None for v in per_call) else [v for c in per_call for v in c]
    if not vs:
        raise ValueError("verl_ext H4: no policy versions in the capture (patch H4 reports them per call)")
    return min(vs), max(vs)


def reward_row(eos_id: int, k: int) -> Row:
    """The one row of a COUNTED try: nothing trained, shaped as verl's padding row (SYNTHETIC_PADDING_SEQ_LEN EOS
    tokens, the last one the response), so T4 gives it loss 0; it carries the try's reward and outcome to T7 and T8."""
    P, R = SYNTHETIC_PADDING_SEQ_LEN - 1, 1
    ids, lps = dummy_rollout_topk(R, k) if k else (None, None)       # k = 0: no head (Rules.full_vocab)
    return Row(prompt_ids=[eos_id] * P, response_ids=[eos_id] * R, response_mask=[0] * R, response_logprobs=[0.0] * R,
               topk_ids=ids, topk_logprobs=lps, complete=torch.zeros(R, dtype=torch.bool) if k else None,
               back=[0] * (P + R), floor=[math.nan] * R)
