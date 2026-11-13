"""Thinking-cap penalty and forced-close masking (rollout.think_cap_* / mask_forced_think_close; all off by default).

The agent's thinking_budget (sampling.yaml thinking_config, 4,096) reaches vLLM as thinking_token_budget. vLLM's
ThinkingTokenBudgetLogitsProcessor (vllm/v1/sample/logits_processor/builtin.py) counts the tokens generated after the
reasoning start token <|channel> (the "thought" and "\\n" tokens included, <|channel> itself not) and, once that
count reaches the budget, sets the logit of <channel|> to 1e9: the thought is closed for the model. So a forced close
is the <channel|> with exactly `budget` completion tokens between it and its <|channel>. Measured on run 7 batches
(steps 16/20/25/32, 5,197 closes): every close with >= 4,093 kept tokens before it sits at 4,096 sampled tokens
(1,363 closes, vLLM log-p 0.0 on all), one natural close at 4,093 (log-p -0.16), none above 4,096. The log-p alone does
not tell them apart under processed_logprobs (3,172 of the 5,197 closes have log-p 0.0: |S| = 1), so the length is
the rule: thought length L >= budget.

Per call: L = tokens strictly between <|channel> and its <channel|> in the call's completion ids (the longest thought
of the call; a thought cut by max_tokens counts to the end of the completion). As vLLM counts: from the LAST
<|channel> before the close, and from the prompt's open <|channel> when the prompt ends inside a thought
(prompt_carry; counted in TryScan.prompt_open). Tool-call arguments after the thought never count.
p(L) = 0 below ramp_start, rising linearly to per_call at the budget, per_call at or above it.
Per try: penalty = min(try_max, sum of p over its calls), subtracted from the training reward of solved and failed
tries alike (rollouts.Rollout.reward), never from the outcome (reward.classify), which the sampler's mixed-group
check reads.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ThinkCap:
    per_call: float = 0.0             # p at and above the budget (rollout.think_cap_penalty); 0 = no penalty
    ramp_start: int = 3280            # p = 0 below this thought length
    budget: int = 4096                # the agent's thinking_budget: L >= budget = forced close
    try_max: float = 0.5              # cap of one try's summed penalty
    mask_forced: bool = False         # forced <channel|> targets get mask 0 (batch.make)
    open_id: int | None = None        # <|channel>
    close_id: int | None = None       # <channel|>

    @property
    def active(self) -> bool:
        return self.per_call > 0 or self.mask_forced

    def call_penalty(self, n: int | None) -> float:
        """p(L) for one call's thought length (None = no thought)."""
        if n is None or n < self.ramp_start or not self.per_call:
            return 0.0
        if n >= self.budget:
            return self.per_call
        return self.per_call * (n - self.ramp_start) / (self.budget - self.ramp_start)


def _last(ids: list[int], tok: int) -> int:
    """Index of the last `tok` in ids, -1 if none (C-speed on long prompts)."""
    try:
        return len(ids) - 1 - ids[::-1].index(tok)
    except ValueError:
        return -1


def prompt_carry(prompt_ids: list[int], open_id: int, close_id: int) -> int | None:
    """Thought tokens the prompt already holds when it ends inside a thought (its last <|channel> has no <channel|>
    after it): vLLM's _init_state_entry then starts the call in-thought, but its count starts at 0 for the request
    (check_count_down = budget skips the prompt), so it forces <channel|> at completion index == budget, maybe with no
    <|channel> in the completion (QA 2026-11-06, simulated with vLLM's own state functions). None = not in-thought."""
    o = _last(prompt_ids, open_id)
    return len(prompt_ids) - o - 1 if o >= 0 and o > _last(prompt_ids, close_id) else None


def thoughts(completion_ids: list[int], open_id: int, close_id: int,
             carry: int | None = None) -> list[tuple[int, int | None]]:
    """[(start, index of the <channel|> or None when the completion ends inside the thought)]. start = index of the
    LAST <|channel> before that close: vLLM restarts its count at every <|channel> (_update_think_state). A thought
    the prompt opened (carry = prompt_carry, not None) starts at -1: vLLM counts only this request's tokens, and the
    prompt's thought tokens were already scored in the call that generated them (no double count)."""
    out, start = [], None if carry is None else -1
    for i, t in enumerate(completion_ids):
        if t == open_id:
            start = i
        elif t == close_id and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, None))
    return out


def thought_len(completion_ids: list[int], cap: ThinkCap, carry: int | None = None) -> int | None:
    """L of one call: the longest thought's token count (between the delimiters), None = the call has no thought."""
    spans = thoughts(completion_ids, cap.open_id, cap.close_id, carry)
    if not spans:
        return None
    n = len(completion_ids)
    return max((n if e is None else e) - s - 1 for s, e in spans)


def forced_closes(completion_ids: list[int], cap: ThinkCap, carry: int | None = None) -> list[int]:
    """Completion indices of the <channel|> tokens vLLM forced (thought length >= budget)."""
    return [e for s, e in thoughts(completion_ids, cap.open_id, cap.close_id, carry)
            if e is not None and e - s - 1 >= cap.budget]


@dataclass
class TryScan:
    penalty: float = 0.0              # min(try_max, total)
    total: float = 0.0                # uncapped sum of p over the calls
    calls: int = 0                    # calls with p > 0
    forced: list[tuple[int, int]] = field(default_factory=list)   # (call, completion index) of forced closes
    prompt_open: int = 0              # calls whose prompt ended inside a thought (counted from the prompt's open)


def scan(calls: list[dict], cap: ThinkCap) -> TryScan:
    out = TryScan()
    for k, c in enumerate(calls):
        g = c["completion_ids"]
        carry = prompt_carry(c.get("prompt_ids") or [], cap.open_id, cap.close_id)
        out.prompt_open += carry is not None
        p = cap.call_penalty(thought_len(g, cap, carry))
        out.total += p
        out.calls += p > 0
        out.forced += [(k, x) for x in forced_closes(g, cap, carry)]
    out.penalty = min(cap.try_max, out.total)
    return out
