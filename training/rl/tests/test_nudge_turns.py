"""Turn-mode nudge penalty (rollout.nudge_mode = "turn", reward.py doc): only the answer text of a call that made no
tool call before the try's first submit_patch is penalised; the try's reward stays the outcome."""
import json

import pytest
import torch

from training.rl import batch as B, config as C, reward, rollouts as R
from training.rl.batch import Batch
from training.rl.tests.conftest import CH, NEWLINES, NL1, NL2, call, ledger_row
from training.rl.tests.test_rollouts_batch import algo
from training.rl.tests.test_train_core import Tiny, grads_of, seg
from training.rl.train_step import target_adv, trained

TC, SUBMIT, READ = 900, 901, 902                 # <|tool_call>, "call:submit_patch", "call:read_file" (synthetic)
NAMES = {TC: "<|tool_call>", SUBMIT: "call:submit_patch{}<tool_call|>", READ: "call:read_file{}<tool_call|>"}


def decode(ids):
    return "".join(NAMES.get(i, f"<{i}>") for i in ids)


def test_text_calls_before_submit_are_nudge_turns():
    calls = [call([1], [10, CH, TC, READ]),        # tool call
             call([1], [11, CH, 30, 31]),          # text, no submit yet  -> nudged
             call([1], [12, CH, TC, SUBMIT]),      # submit_patch
             call([1], [13, CH, 32])]              # "I have submitted the patch": normal ending
    assert reward.nudge_turns(calls, TC, decode) == [1]


def test_no_submit_ending_marks_every_text_call():
    calls = [call([1], [10, CH, 30]), call([1], [11, CH, 31]), call([1], [12, 32])]
    assert reward.nudge_turns(calls, TC, decode) == [0, 1, 2]


def test_a_tool_call_that_is_not_submit_does_not_end_the_window():
    calls = [call([1], [10, TC, READ]), call([1], [30])]
    assert reward.nudge_turns(calls, TC, decode) == [1]


def test_a_tool_call_the_parser_cannot_read_is_a_nudge_turn():
    """e4b_m2 step 27's broken calls (no `run_command{command:`), an unclosed call and a call in an unclosed brace
    hold <|tool_call> but no call vLLM's gemma4 parser reads: nudged. A well-formed call to any name is not."""
    texts = {700: 'call:git diff --short && git diff<|"|>}<tool_call|>',
             701: 'call:git:diff<|"|>}<tool_call|>',
             702: 'call:run_command{command:<|"|>pytest -x<|"|>}',                      # cut before the close
             703: 'call:run_command{command:<|"|>git diff<|"|>}<tool_call|>',
             704: 'call:git{}<tool_call|>'}                                             # unknown tool: an error, not a nudge
    dec = lambda ids: "".join(texts.get(i) or NAMES.get(i, f"<{i}>") for i in ids)
    calls = [call([1], [10, CH, TC, 700]), call([1], [11, CH, TC, 701]), call([1], [12, CH, TC, 702]),
             call([1], [13, CH, TC, 703]), call([1], [14, CH, TC, 704])]
    assert reward.nudge_turns(calls, TC, dec) == [0, 1, 2]


def test_a_broken_submit_does_not_end_the_window():
    texts = {705: 'call:submit_patch<|"|>}<tool_call|>'}
    dec = lambda ids: "".join(texts.get(i) or NAMES.get(i, f"<{i}>") for i in ids)
    calls = [call([1], [10, TC, 705]), call([1], [11, 30]), call([1], [12, TC, SUBMIT]), call([1], [13, 31])]
    assert reward.nudge_turns(calls, TC, dec) == [0, 1]


def test_answer_start_is_after_the_last_thought():
    assert reward.answer_start([10, CH, 30, 31], CH) == 2
    assert reward.answer_start([10, CH, 11, CH, 30], CH) == 4
    assert reward.answer_start([30, 31], CH) == 0


def _trace(tmp_path, name, n):
    steps = [{"source": "agent", "extra": {}}] + [{"source": "system", "extra": {"event_type": "continuation_nudge"}}] * n
    (tmp_path / name).write_text(json.dumps({"steps": steps}))
    return name


def two_call_try(i):
    """call 0: thought then a text answer (nudged); call 1: thought then submit_patch. Joins into one segment."""
    c0 = call([1, 2, 3], [10 + i, NL1, CH, 30, 31])
    c1 = call([1, 2, 3, 10 + i, NL2, CH, 30, 31, 60], [11, NL1, CH, TC, SUBMIT])
    return [c0, c1]


def tool_try(i):
    c0 = call([1, 2, 3], [10 + i, NL1, CH, TC, READ])
    c1 = call([1, 2, 3, 10 + i, NL2, CH, TC, READ, 60], [11, NL1, CH, TC, SUBMIT])
    return [c0, c1]


def build_group(tmp_path, solved, nudged, mode="turn", penalty=0.5):
    rows, cap = [], {}
    for i, (s, n) in enumerate(zip(solved, nudged)):
        rows.append(ledger_row(f"p{i}", "a", s, trace=_trace(tmp_path, f"t{i}.json", int(n))))
        cap[f"p{i}/a"] = two_call_try(i) if n else tool_try(i)
    return R.build(rows, cap, "aaaa", nudge_penalty=penalty, root=tmp_path, nudge_mode=mode,
                   tool_call_id=TC, decode=decode)


def test_turn_mode_keeps_the_outcome_reward(tmp_path):
    ro = build_group(tmp_path, [True, False, True], [True, False, False])
    assert [r.reward for r in ro] == [1.0, 0.0, 1.0]              # no per-try penalty
    assert ro[0].nudges == 1 and ro[0].nudge_turns == [0] and ro[0].turn_penalty == 0.5
    assert ro[1].nudge_turns == [] and ro[2].nudge_turns == []
    try_mode = build_group(tmp_path, [True, False, True], [True, False, False], mode="try")
    assert [r.reward for r in try_mode] == pytest.approx([0.5, 0.0, 1.0])   # the old behaviour is unchanged


@pytest.mark.parametrize("solved,want", [
    ([False, True, True, True, True], -1.0),     # the only fail among 4 solves: RLOO -1.0, harsher than -0.5
    ([False, True, False, False, False], -0.5),  # 1 solve among the others: RLOO -0.25, the penalty is harsher
    ([True, False, False, False, False], -0.5),  # a nudged SOLVE (+1.0) still gets the penalty on its answer
])
def test_nudge_span_takes_the_harsher_of_try_advantage_and_penalty(tmp_path, solved, want):
    # 2026-11-04 QA: the span REPLACED the try's advantage with -0.5, so a fail at -1.0 had its nudged answer at -0.5
    ro = build_group(tmp_path, solved, [True, False, False, False, False])
    b = B.make(ro, algo(), 10_000, "aaaa", NEWLINES, CH)
    s0 = [s for s in b.segments if s["rollout_id"] == "p0/a"]
    (_, _, value), = s0[0]["adv_spans"]
    assert value == pytest.approx(want)


def test_turn_mode_needs_the_tokenizer_bits(tmp_path):
    with pytest.raises(ValueError, match="tool_call_id"):
        R.build([], {}, "aaaa", nudge_penalty=0.5, nudge_mode="turn")
    with pytest.raises(ValueError, match="nudge_mode"):
        R.build([], {}, "aaaa", nudge_mode="segment")


def test_spans_cover_exactly_the_nudged_answer_tokens(tmp_path):
    ro = build_group(tmp_path, [True, False, True], [True, False, False])
    b = B.make(ro, algo(), 10_000, "aaaa", NEWLINES, CH)
    s0 = [s for s in b.segments if s["rollout_id"] == "p0/a"]
    assert len(s0) == 1
    s = s0[0]
    (start, end, value), = s["adv_spans"]
    assert value == -0.5
    assert s["ids"][start:end] == [30, 31]                      # call 0's answer, not its thought, not call 1
    assert all(s["mask"][start:end])
    assert b.stats["nudge_turns"] == 1 and b.stats["nudge_turn_tokens"] == 2
    others = [x for x in b.segments if x["rollout_id"] != "p0/a"]
    assert all(x["adv_spans"] == [] for x in others)
    a = target_adv(s, device="cpu")
    assert a.shape == (len(s["ids"]) - 1,)
    assert torch.all(a[start - 1:end - 1] == -0.5)
    rest = torch.cat([a[:start - 1], a[end - 1:]])
    assert torch.all(rest == s["adv"]) and s["adv"] > 0          # the solved try keeps its positive advantage


def test_zero_advantage_try_still_learns_its_nudged_answer(tmp_path):
    ro = build_group(tmp_path, [True, True, True], [True, False, False])   # uniform group: try adv 0
    b = B.make(ro, algo(), 10_000, "aaaa", NEWLINES, CH)
    assert {s["rollout_id"] for s in b.segments} == {"p0/a"}
    s = b.segments[0]
    assert s["adv"] == 0 and trained(s)
    a = target_adv(s, device="cpu")
    assert (a != 0).sum().item() == 2 and a.min().item() == -0.5
    assert b.stats["zero_adv"] == 2


def test_try_mode_batches_have_no_spans(tmp_path):
    ro = build_group(tmp_path, [True, False, True], [True, False, False], mode="try")
    b = B.make(ro, algo(), 10_000, "aaaa", NEWLINES, CH)
    assert all(s["adv_spans"] == [] for s in b.segments)
    assert all(isinstance(target_adv(s, device="cpu"), float) for s in b.segments)


def test_bad_span_raises():
    with pytest.raises(ValueError, match="outside targets"):
        target_adv({"adv": 1.0, "ids": [1, 2, 3], "adv_spans": [[0, 2, -1.0]]}, device="cpu")


def test_per_target_advantage_equals_hand_reinforce():
    """train_batch with spans == REINFORCE where each target is weighted by its own advantage."""
    m = Tiny()
    s = seg("a", 1.0, [1, 2, 3, 4, 5, 6], [0, 0, 1, 1, 1, 1])
    s["adv_spans"] = [[3, 5, -0.5]]                               # targets ids[3], ids[4]
    b = Batch(policy_sha="x", n_tries=1, n_tokens=4, segments=[s])
    got = grads_of(m, b)
    m.zero_grad()
    lp, _ = m.score(s["ids"], s["mask"], 0.7)
    w = torch.tensor([0.0, 1.0, -0.5, -0.5, 1.0])                 # per predicted position (targets 1..5)
    (-(w * lp).sum() / (16.0 * 1)).backward()
    for g1, p in zip(got, m.parameters()):
        assert torch.allclose(g1, p.grad, atol=1e-6)


def test_span_on_a_zero_advantage_segment_is_trained():
    m = Tiny()
    s = seg("a", 0.0, [1, 2, 3, 4], [0, 0, 1, 1])
    s["adv_spans"] = [[2, 4, -1.0]]
    g = grads_of(m, Batch("x", 1, 2, [s]))
    assert any(x.abs().sum() > 0 for x in g)


def test_config_accepts_turn_and_rejects_others(tmp_path):
    base = C.load("training/configs/rl_e2b_v4.yaml")
    C.validate(base)
    import dataclasses
    bad = dataclasses.replace(base, rollout=dataclasses.replace(base.rollout, nudge_mode="segment"))
    with pytest.raises(ValueError, match="nudge_mode"):
        C.validate(bad)
    ok = dataclasses.replace(base, rollout=dataclasses.replace(base.rollout, nudge_mode="turn"))
    C.validate(ok)
