"""One try's model calls (exact vLLM token ids, from the TITO capture) -> training segments.

A segment is one token sequence that one forward pass can score: every sampled token in it sees exactly (up to the
splice below) the prompt vLLM gave it. Call k joins the open segment when its prompt starts with the segment's ids
so far (the previous prompt + the previous sampled ids); otherwise the history really changed (a nudge made the
template drop old thoughts, the harness dropped a no-tool-call reply) and a new segment starts from call k's full
prompt.

The splice: the model ends a thought with a newline token then <channel|>; vLLM's reasoning parser keeps that
newline in the reasoning text and the chat template re-renders it as thinking_text + "\\n<channel|>", so the next
prompt holds a longer newline token (e.g. 108 "\\n\\n") where the model sampled 107 "\\n". The scorer does the same.
`joins` accepts exactly that difference (a newline token replaced by another newline token, immediately before
<channel|>) and keeps the SAMPLED id, so every trained target is exactly what the model produced; the cost is that
later calls see the sampled newline where vLLM showed the longer one (measured by the drift check).

Optional joins (JoinRules, config model.newline_version / eos_swap / args_splice; all off = the rules above). For each
difference between the open segment and the next prompt, the segment holds ONE version of that turn:
- the MODEL's version (newline splice, args_splice): the sampled ids stay; that call's targets are exact, later calls
  see what the model wrote where vLLM showed them the template's rendering;
- the TEMPLATE's version (newline_version=template, eos_swap): the shown ids go in, untrained; later calls are exact,
  the sampled ids they replace are dropped from training (Segment.dropped) and the same call's targets after them are
  scored with the shown ids to their left.
eos_swap is exact: a sampled <eos> is the call's last token, shown as <|tool_response>; nothing of that call follows.
channel_shift (with newline_version=template): where the model wrote NO newline before <channel|> and the template
shows a run of b newlines, the run goes in untrained as above and that <channel|> target is read b positions earlier
(Segment.back = b): from the last token before the run, whose context is exactly what vLLM saw. A sampled newline of
another length (the template merges it into a longer token) has no exact context in the sequence and is left as is.
args_splice: the same tool call with its arguments in another order (the template sorts them A-Z).

Indexing convention used everywhere downstream: ids[i] is a target where mask[i] == 1, its vLLM log-prob is
old_logp[i], and the model predicts it from position i - 1. mask[0] is always 0.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Segment:
    ids: list[int] = field(default_factory=list)
    mask: list[int] = field(default_factory=list)          # 1 = sampled by the policy (gets loss)
    old_logp: list[float | None] = field(default_factory=list)  # vLLM's log-prob where mask = 1, else None: raw
                                                                # (T 1, full softmax) or processed (rollout T, top-k/
                                                                # top-p support), as the server ran; Batch.logprobs_mode
    call_of: list[int | None] = field(default_factory=list)     # which call sampled the token, else None
    calls: list[int] = field(default_factory=list)
    swapped: set = field(default_factory=set)                # positions where the model's version was kept
    pos_of: list[int | None] = field(default_factory=list)      # index of the token in its call's completion
    dropped: list[tuple[int, int]] = field(default_factory=list)  # (call, index) of sampled ids replaced, untrained
    joins: Counter = field(default_factory=Counter)          # join kinds that made this segment (JoinRules path)
    back: list[int] = field(default_factory=list)            # target ids[i] is predicted from position i - 1 - back[i]
                                                             # (0 everywhere but channel_shift's <channel|> targets)
    masked: list[tuple[int, int]] = field(default_factory=list)   # (call, index) of sampled ids kept in place but
                                                                  # untrained (mask_targets: forced thought closes)

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def n_swaps(self) -> int:
        return len(self.swapped)

    @property
    def n_targets(self) -> int:
        return sum(self.mask)


MAX_RUN = 4    # newline tokens on either side of a run splice
ARGS_LOOKBACK = 4000   # how far back from a difference to look for the <|tool_call> it sits in


@dataclass(frozen=True)
class JoinRules:
    """Joins beyond the newline splice (module docstring). Build with batch.join_rules(tokenizer, model config)."""
    newline_template: bool = False          # newline runs before <channel|>: the template's run, not the sampled one
    channel_shift: bool = False             # with newline_template: read <channel|> from before an inserted run
    eos_id: int | None = None               # with tool_response_id: swap a sampled <eos> for the shown token
    tool_response_id: int | None = None
    tool_call_id: int | None = None         # with tool_call_end_id + decode: splice re-ordered arguments
    tool_call_end_id: int | None = None
    decode: Callable[[list[int]], str] | None = field(default=None, compare=False)

    @property
    def eos(self) -> bool:
        return self.eos_id is not None and self.tool_response_id is not None

    @property
    def args(self) -> bool:
        return None not in (self.tool_call_id, self.tool_call_end_id, self.decode)

    @property
    def active(self) -> bool:
        return self.newline_template or self.eos or self.args


TEMPLATE_KINDS = {"newline_template", "eos"}   # the shown ids go in; every other kind keeps the sampled ids


def joins(seg_ids: list[int], prompt: list[int], newline_ids: frozenset, channel_id: int,
          runs: bool = False) -> tuple[set, int] | None:
    """(positions of spliced newline tokens, how many prompt ids stand for seg_ids) if `prompt` continues
    `seg_ids` (empty set = exact), else None. The caller appends prompt[that count:]."""
    n = len(seg_ids)
    if prompt[:n] == seg_ids:
        return set(), n
    if runs:
        return _joins_runs(seg_ids, prompt, newline_ids, channel_id)
    if len(prompt) < n:
        return None
    swaps = set()
    for i in range(n):
        a, b = seg_ids[i], prompt[i]
        if a == b:
            continue
        if a in newline_ids and b in newline_ids and i + 1 < n and seg_ids[i + 1] == channel_id:
            swaps.add(i)
            continue
        return None
    return swaps, n


def _joins_runs(seg_ids, prompt, newline_ids, channel_id) -> tuple[set, int] | None:
    """The template writes every earlier thought as thinking_text + "\n<channel|>", so the newline run the model
    sampled right before <channel|> (none, "\n", "\n\n", ...) can come back as a run of another LENGTH: the
    model wrote ".<channel|>" and the next prompt shows ".\n<channel|>" (93% of all segment breaks in rl_e2b_v2
    step 9). Two cursors: a run of newline tokens (0..MAX_RUN on each side, not both empty) followed by <channel|> on
    both sides is spliced, the SAMPLED run kept; any other difference is a real history change."""
    n, m = len(seg_ids), len(prompt)
    i = j = 0
    swaps = set()
    while i < n:
        if j < m and seg_ids[i] == prompt[j]:
            i += 1
            j += 1
            continue
        i2, j2 = i, j
        while i2 < n and seg_ids[i2] in newline_ids:
            i2 += 1
        while j2 < m and prompt[j2] in newline_ids:
            j2 += 1
        if (i2 == i and j2 == j) or i2 - i > MAX_RUN or j2 - j > MAX_RUN:
            return None
        if i2 >= n or j2 >= m or seg_ids[i2] != channel_id or prompt[j2] != channel_id:
            return None
        swaps.add(i)
        i, j = i2, j2
    return swaps, j


Q = '<|"|>'   # Gemma's string delimiter in tool-call arguments


def _arg_parts(body: str) -> list[str]:
    """Top-level `key:value` parts of a tool call's argument text (commas inside strings, {} or [] don't split)."""
    out, depth, cur, k = [], 0, "", 0
    while k < len(body):
        if body.startswith(Q, k):
            e = body.find(Q, k + len(Q))
            e = len(body) if e < 0 else e + len(Q)
            cur += body[k:e]
            k = e
            continue
        c = body[k]
        depth += c in "{["
        depth -= c in "}]"
        if c == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
        k += 1
    out.append(cur)
    return out


def _canon(text: str) -> tuple[str, list[str]]:
    """'call:name{a:1,b:2}' -> ('call:name', sorted parts): equal for the same call with arguments re-ordered."""
    name, _, rest = text.partition("{")
    return name, sorted(_arg_parts(rest[:-1] if rest.endswith("}") else rest))


def _same_call(seg, p, i, j, r: JoinRules) -> tuple[int, int] | None:
    """A difference at seg[i] / p[j] inside a tool call whose two versions hold the same arguments in another
    order -> the positions of <tool_call|> in each (where the cursors resume), else None."""
    sa = next((x for x in range(i - 1, max(i - ARGS_LOOKBACK, -1), -1)
               if seg[x] in (r.tool_call_id, r.tool_call_end_id)), None)
    if sa is None or seg[sa] != r.tool_call_id:
        return None
    sp = j - (i - sa)
    if sp < 0 or p[sp:j] != seg[sa:i]:
        return None
    ea = next((x for x in range(i, len(seg)) if seg[x] == r.tool_call_end_id), None)
    ep = next((x for x in range(j, len(p)) if p[x] == r.tool_call_end_id), None)
    if ea is None or ep is None or _canon(r.decode(seg[sa + 1:ea])) != _canon(r.decode(p[sp + 1:ep])):
        return None
    return ea, ep


def _walk(seg_ids, prompt, newline_ids, channel_id, r: JoinRules) -> tuple[list[tuple], int] | None:
    """Two cursors, like _joins_runs, with every JoinRules kind. -> ([(kind, i, i2, j, j2)], prompt ids consumed):
    seg_ids[i:i2] and prompt[j:j2] are the two versions of one difference; None = a real history change."""
    n, m = len(seg_ids), len(prompt)
    i = j = 0
    ops = []
    while i < n:
        if j < m and seg_ids[i] == prompt[j]:
            i += 1
            j += 1
            continue
        i2, j2 = i, j
        while i2 < n and seg_ids[i2] in newline_ids:
            i2 += 1
        while j2 < m and prompt[j2] in newline_ids:
            j2 += 1
        if (i2, j2) != (i, j) and i2 - i <= MAX_RUN and j2 - j <= MAX_RUN and i2 < n and j2 < m \
                and seg_ids[i2] == channel_id and prompt[j2] == channel_id:
            ops.append(("newline_template" if r.newline_template else "newline", i, i2, j, j2))
            i, j = i2, j2
            continue
        if r.eos and j < m and seg_ids[i] == r.eos_id and prompt[j] == r.tool_response_id:
            ops.append(("eos", i, i + 1, j, j + 1))
            i, j = i + 1, j + 1
            continue
        if r.args and j < m:
            ends = _same_call(seg_ids, prompt, i, j, r)
            if ends is not None:
                ops.append(("args", i, ends[0], j, ends[1]))
                i, j = ends
                continue
        return None
    return ops, j


def _rebuild(s: Segment, ops: list[tuple], prompt: list[int], shift: bool = False) -> None:
    """Apply one join's ops to the open segment in place: model kinds keep seg[i:i2] (positions -> swapped),
    template kinds put prompt[j:j2] in, untrained, and list the sampled ids they replace in s.dropped.
    shift (JoinRules.channel_shift): a newline_template op with an empty sampled run (i == i2) sets back = j2 - j on
    the sampled <channel|> right after it."""
    cols = ("ids", "mask", "old_logp", "call_of", "pos_of", "back")
    new = {c: [] for c in cols}
    swapped, kinds, last, shifts = set(), Counter(), 0, []

    def keep(a, b):
        for c in cols:
            new[c] += getattr(s, c)[a:b]

    for kind, i, i2, j, j2 in ops:
        keep(last, i)
        if kind in TEMPLATE_KINDS:
            s.dropped += [(s.call_of[x], s.pos_of[x]) for x in range(i, i2) if s.mask[x]]
            s.joins[kind] += 1                      # happens once: the segment then matches the prompt there
            new["ids"] += prompt[j:j2]
            for c in cols[1:]:
                new[c] += [0 if c in ("mask", "back") else None] * (j2 - j)
            if shift and kind == "newline_template" and i == i2 and s.mask[i2]:
                shifts.append((len(new["ids"]), j2 - j))      # where seg[i2] (<channel|>) lands, run length
        else:
            swapped.add(len(new["ids"]))
            kinds[kind] += 1                        # found again at every later join: count the latest walk
            keep(i, i2)
        last = i2
    keep(last, len(s.ids))
    for x, b in shifts:
        new["back"][x] = b
    for c in cols:
        setattr(s, c, new[c])
    s.swapped = swapped
    for k in ("newline", "args"):
        s.joins[k] = kinds[k]


def split(calls: list[dict], newline_ids: frozenset, channel_id: int, runs: bool = False,
          rules: JoinRules | None = None) -> list[Segment]:
    """calls: [{"prompt_ids", "completion_ids", "logprobs"}] in the order the try made them.
    runs: also splice newline runs of different length before <channel|> (_joins_runs; config model.newline_runs).
    rules: the optional joins (JoinRules); with any of them on, newline runs are always joined."""
    if rules is not None and rules.active:
        return _split_rules(calls, newline_ids, channel_id, rules)
    segs: list[Segment] = []
    for k, c in enumerate(calls):
        p, g = list(c["prompt_ids"]), list(c["completion_ids"])
        lp = c.get("logprobs")
        if not p:
            raise ValueError(f"call {k}: empty prompt")
        if lp is None or len(lp) != len(g):
            raise ValueError(f"call {k}: {0 if lp is None else len(lp)} logprobs for {len(g)} sampled ids")
        s = segs[-1] if segs else None
        joined = joins(s.ids, p, newline_ids, channel_id, runs) if s is not None else None
        if joined is None:
            s = Segment()
            segs.append(s)
            new = p
        else:
            swaps, used = joined
            s.swapped |= swaps
            new = p[used:]                       # keep the sampled ids; only the new tail of the prompt is added
        s.ids += new + g
        s.mask += [0] * len(new) + [1] * len(g)
        s.old_logp += [None] * len(new) + [float(x) for x in lp]
        s.call_of += [None] * len(new) + [k] * len(g)
        s.pos_of += [None] * len(new) + list(range(len(g)))
        s.back += [0] * (len(new) + len(g))
        s.calls.append(k)
    return segs


def _split_rules(calls, newline_ids, channel_id, r: JoinRules) -> list[Segment]:
    segs: list[Segment] = []
    for k, c in enumerate(calls):
        p, g = list(c["prompt_ids"]), list(c["completion_ids"])
        lp = c.get("logprobs")
        if not p:
            raise ValueError(f"call {k}: empty prompt")
        if lp is None or len(lp) != len(g):
            raise ValueError(f"call {k}: {0 if lp is None else len(lp)} logprobs for {len(g)} sampled ids")
        s = segs[-1] if segs else None
        walked = _walk(s.ids, p, newline_ids, channel_id, r) if s is not None else None
        if walked is None:
            s = Segment()
            segs.append(s)
            new = p
        else:
            ops, used = walked
            _rebuild(s, ops, p, r.channel_shift)
            new = p[used:]
        s.ids += new + g
        s.mask += [0] * len(new) + [1] * len(g)
        s.old_logp += [None] * len(new) + [float(x) for x in lp]
        s.call_of += [None] * len(new) + [k] * len(g)
        s.pos_of += [None] * len(new) + list(range(len(g)))
        s.back += [0] * (len(new) + len(g))
        s.calls.append(k)
    return segs


def mask_targets(segs: list[Segment], which: set[tuple[int, int]]) -> int:
    """Take the sampled ids (call, completion index) in `which` out of the loss, in place: the id stays in the
    sequence (later tokens still see it) with mask 0, no old_logp / call_of / pos_of / back, listed in s.masked.
    Used for the <channel|> vLLM forced at the thinking budget (think_cap.py). -> how many targets were masked."""
    n = 0
    for s in segs:
        for x in range(len(s.ids)):
            if s.mask[x] and (s.call_of[x], s.pos_of[x]) in which:
                s.masked.append((s.call_of[x], s.pos_of[x]))
                s.mask[x], s.old_logp[x], s.call_of[x], s.pos_of[x], s.back[x] = 0, None, None, None, 0
                n += 1
    return n


def check(segs: list[Segment], calls: list[dict]) -> None:
    """Invariants every consumer relies on; raises AssertionError with the broken one."""
    trained = [(c, p) for s in segs for c, p, m in zip(s.call_of, s.pos_of, s.mask) if m]
    dropped = [d for s in segs for d in s.dropped] + [d for s in segs for d in s.masked]
    sampled = [(k, x) for k, c in enumerate(calls) for x in range(len(c["completion_ids"]))]
    assert sorted(trained + dropped) == sampled, "every sampled id trained, dropped or masked exactly once"
    assert trained == sorted(trained), "trained ids in the order they were sampled"
    for s in segs:
        assert len(s.ids) == len(s.mask) == len(s.old_logp) == len(s.call_of) == len(s.pos_of) == len(s.back), \
            "parallel lists differ in length"
        for x, b in enumerate(s.back):
            if b:
                assert s.mask[x] and x - 1 - b >= 0 and all(not s.mask[y] for y in range(x - b, x)), \
                    "a shifted target reads from before an untrained run"
        for t, m, lp, c, x in zip(s.ids, s.mask, s.old_logp, s.call_of, s.pos_of):
            if m:
                assert t == calls[c]["completion_ids"][x] and lp == float(calls[c]["logprobs"][x]), \
                    "a target is the sampled id with its vLLM log-prob"
        assert not s.mask or s.mask[0] == 0, "first token has no predecessor and cannot be a target"
        assert all((m == 1) == (lp is not None) == (c is not None)
                   for m, lp, c in zip(s.mask, s.old_logp, s.call_of)), "old_logp / call_of exactly on targets"
