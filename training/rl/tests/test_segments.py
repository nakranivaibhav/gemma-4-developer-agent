"""Segments: the place off-by-one bugs live. Synthetic ids: 1-5 system+task, 10.. thoughts/calls, 50 = stop
<|tool_response>, 106 = <turn|>, NL1/NL2 newline tokens, CH = <channel|>."""
import pytest

from training.rl import segments as S
from training.rl.tests.conftest import CH, NEWLINES, NL1, NL2, NL3, call

SYS = [1, 2, 3, 4, 5]


def split(calls):
    segs = S.split(calls, NEWLINES, CH)
    S.check(segs, calls)
    return segs


def test_single_call():
    c = [call(SYS, [10, 11, 50])]
    (s,) = split(c)
    assert s.ids == SYS + [10, 11, 50]
    assert s.mask == [0] * 5 + [1, 1, 1]
    assert s.old_logp[:5] == [None] * 5 and s.old_logp[5:] == pytest.approx([-0.1, -0.2, -0.3])
    assert s.call_of == [None] * 5 + [0, 0, 0]


def test_append_only_history_is_one_segment_and_tool_output_is_unmasked():
    g1, r1, g2 = [10, 11, 50], [60, 61], [20, 106]
    c = [call(SYS, g1), call(SYS + g1 + r1, g2)]
    (s,) = split(c)
    assert s.ids == SYS + g1 + r1 + g2
    assert s.mask == [0] * 5 + [1] * 3 + [0, 0] + [1, 1]
    assert s.call_of[-2:] == [1, 1] and s.calls == [0, 1]


def test_stop_tokens_are_targets():
    c = [call(SYS, [10, 50]), call(SYS + [10, 50, 60], [20, 106])]
    (s,) = split(c)
    assert [t for t, m in zip(s.ids, s.mask) if m] == [10, 50, 20, 106]


def test_newline_swap_before_channel_splices_and_keeps_sampled_id():
    g1 = [10, NL1, CH, 30, 50]                     # thought, "\n", <channel|>, call, stop
    rendered = [10, NL2, CH, 30, 50]               # template re-renders "\n\n"
    c = [call(SYS, g1), call(SYS + rendered + [60], [20, 106])]
    (s,) = split(c)
    assert s.n_swaps == 1
    assert s.ids == SYS + g1 + [60, 20, 106]       # sampled NL1 kept, not the rendered NL2


def test_longer_newline_runs_also_splice():
    g1 = [10, NL2, CH, 30, 50]
    c = [call(SYS, g1), call(SYS + [10, NL3, CH, 30, 50, 60], [20, 106])]
    assert len(split(c)) == 1


def test_newline_swap_not_before_channel_starts_new_segment():
    g1 = [10, NL1, 12, 30, 50]
    c = [call(SYS, g1), call(SYS + [10, NL2, 12, 30, 50, 60], [20, 106])]
    segs = split(c)
    assert len(segs) == 2 and segs[1].ids[:len(SYS) + 5] == SYS + [10, NL2, 12, 30, 50]


def test_non_newline_difference_before_channel_starts_new_segment():
    g1 = [10, 11, CH, 30, 50]
    c = [call(SYS, g1), call(SYS + [10, 12, CH, 30, 50, 60], [20, 106])]
    assert len(split(c)) == 2


def test_swap_at_last_position_is_not_spliced():
    # the differing token must be FOLLOWED by <channel|> inside the segment; at the end there is nothing to check
    g1 = [10, NL1]
    c = [call(SYS, g1, finish="length"), call(SYS + [10, NL2, 60], [20, 106])]
    assert len(split(c)) == 2


def test_nudge_with_dropped_thought_starts_new_segment_from_full_prompt():
    T1, C1, R1, N = [10, 11, NL1, CH], [30, 50], [60], [70]
    c = [call(SYS, T1 + C1),
         call(SYS + T1 + C1 + R1, [20, 106]),             # no tool call -> dropped, nudge follows
         call(SYS + C1 + R1 + N, [40, NL1, CH, 41, 50])]  # thought T1 gone
    segs = split(c)
    assert [x.calls for x in segs] == [[0, 1], [2]]
    assert segs[1].ids[:len(SYS + C1 + R1 + N)] == SYS + C1 + R1 + N
    assert segs[1].mask[:len(SYS + C1 + R1 + N)] == [0] * len(SYS + C1 + R1 + N)


def test_prompt_shorter_than_segment_starts_new_segment():
    c = [call(SYS, [10, 11, 50]), call(SYS[:3], [20, 106])]
    assert len(split(c)) == 2


def test_new_segment_can_be_continued_again():
    c = [call(SYS, [10, 50]), call([1, 9], [20, 50]), call([1, 9, 20, 50, 60], [21, 106])]
    segs = split(c)
    assert [x.calls for x in segs] == [[0], [1, 2]]


def test_length_cut_without_stop_token_is_trained_as_sampled():
    c = [call(SYS, [10, 11, 12], finish="length")]
    (s,) = split(c)
    assert s.mask[-3:] == [1, 1, 1]


def test_empty_completion_adds_no_targets():
    c = [call(SYS, []), call(SYS + [60], [10, 106])]
    segs = split(c)
    assert sum(x.n_targets for x in segs) == 2


def test_logprob_count_mismatch_raises():
    with pytest.raises(ValueError, match="logprobs"):
        S.split([call(SYS, [10, 11], logprobs=[-0.1])], NEWLINES, CH)
    with pytest.raises(ValueError):
        S.split([{"prompt_ids": SYS, "completion_ids": [10]}], NEWLINES, CH)


def test_empty_prompt_raises():
    with pytest.raises(ValueError, match="empty prompt"):
        S.split([call([], [10])], NEWLINES, CH)


def test_first_token_never_a_target_and_invariants_on_random_tries():
    import random
    rng = random.Random(0)
    for _ in range(200):
        calls, hist = [], list(SYS)
        for k in range(rng.randint(1, 8)):
            g = [rng.randint(10, 40) for _ in range(rng.randint(0, 6))] + [50]
            if rng.random() < 0.2:                     # history rewrite
                hist = hist[:rng.randint(1, len(hist))] + [70]
            calls.append(call(hist, g))
            hist = hist + g + [rng.randint(60, 69) for _ in range(rng.randint(1, 3))]
        segs = split(calls)                            # check() asserts every invariant
        assert all(s.mask[0] == 0 for s in segs)


# ---- newline runs of different length before <channel|> (split(..., runs=True); config model.newline_runs) ----
def split_runs(calls):
    segs = S.split(calls, NEWLINES, CH, runs=True)
    S.check(segs, calls)
    return segs


def test_runs_template_added_newline_joins_and_keeps_sampled_ids():
    g1 = [10, CH, 30, 50]                          # the model wrote ".<channel|>"
    rendered = [10, NL1, CH, 30, 50]               # the template shows ".\n<channel|>"
    c = [call(SYS, g1), call(SYS + rendered + [60], [20, 106])]
    (s,) = split_runs(c)
    assert s.ids == SYS + g1 + [60, 20, 106] and s.n_swaps == 1
    assert s.mask == [0] * 5 + [1] * 4 + [0] + [1, 1]


def test_runs_default_off_keeps_the_old_break():
    g1 = [10, CH, 30, 50]
    c = [call(SYS, g1), call(SYS + [10, NL1, CH, 30, 50, 60], [20, 106])]
    assert len(split(c)) == 2


def test_runs_one_token_shown_as_two_and_two_as_one():
    c = [call(SYS, [10, NL1, CH, 30, 50]), call(SYS + [10, NL1, NL1, CH, 30, 50, 60], [20, 106])]
    assert len(split_runs(c)) == 1
    c = [call(SYS, [10, NL1, NL1, CH, 30, 50]), call(SYS + [10, NL2, CH, 30, 50, 60], [20, 106])]
    assert len(split_runs(c)) == 1


def test_runs_old_same_length_swap_still_joins():
    c = [call(SYS, [10, NL1, CH, 30, 50]), call(SYS + [10, NL2, CH, 30, 50, 60], [20, 106])]
    (s,) = split_runs(c)
    assert s.ids == SYS + [10, NL1, CH, 30, 50, 60, 20, 106]


def test_runs_several_splices_over_three_calls_append_only_new_tails():
    g1, g2 = [10, CH, 30, 50], [11, NL1, CH, 31, 50]
    c = [call(SYS, g1),
         call(SYS + [10, NL1, CH, 30, 50] + [60], g2),
         call(SYS + [10, NL1, CH, 30, 50] + [60] + [11, NL2, CH, 31, 50] + [61], [20, 106])]
    (s,) = split_runs(c)
    assert s.ids == SYS + g1 + [60] + g2 + [61, 20, 106] and s.n_swaps == 2


def test_runs_newline_not_before_channel_breaks():
    c = [call(SYS, [10, 12, 30, 50]), call(SYS + [10, NL1, 12, 30, 50, 60], [20, 106])]
    assert len(split_runs(c)) == 2


def test_runs_text_difference_before_channel_breaks():
    c = [call(SYS, [10, 11, CH, 30, 50]), call(SYS + [10, 12, NL1, CH, 30, 50, 60], [20, 106])]
    assert len(split_runs(c)) == 2


def test_runs_too_long_a_run_breaks():
    c = [call(SYS, [10, CH, 30, 50]), call(SYS + [10] + [NL1] * 5 + [CH, 30, 50, 60], [20, 106])]
    assert len(split_runs(c)) == 2


def test_runs_run_at_the_end_of_the_segment_breaks():
    c = [call(SYS, [10, NL1], finish="length"), call(SYS + [10, NL2, NL1, 60], [20, 106])]
    assert len(split_runs(c)) == 2


def test_runs_compaction_and_dropped_thought_still_break():
    T1, C1, R1 = [10, 11, CH], [30, 50], [60]
    c = [call(SYS, T1 + C1), call(SYS + [70, 71], [20, 106])]            # history replaced by a summary
    assert len(split_runs(c)) == 2
    c = [call(SYS, T1 + C1), call(SYS + C1 + R1, [20, 106])]             # thought dropped
    assert len(split_runs(c)) == 2


def test_runs_invariants_on_random_tries_with_rendered_newline_runs():
    import random
    rng = random.Random(1)
    for _ in range(300):
        calls, hist = [], list(SYS)
        for k in range(rng.randint(1, 8)):
            g = [rng.randint(10, 40) for _ in range(rng.randint(0, 4))]
            g += [rng.choice([NL1, NL2, NL3]) for _ in range(rng.randint(0, 2))] + [CH, 30, 50]
            if rng.random() < 0.15:                    # history rewrite
                hist = hist[:rng.randint(1, len(hist))] + [70]
            calls.append(call(hist, g))
            c = g.index(CH)                            # the template re-renders the run before <channel|>
            shown = g[:c].copy()
            while shown and shown[-1] in NEWLINES:
                shown.pop()
            shown += [rng.choice([NL1, NL2])] * rng.randint(1, 2) + g[c:]
            hist = hist + shown + [rng.randint(60, 69)]
        segs = split_runs(calls)                       # check() asserts every invariant
        assert all(s.mask[0] == 0 for s in segs)


# --- optional joins (JoinRules): template newline, <eos> swap, re-ordered arguments ---------------------------------
EOS, TR, TC, TCE = 51, 50, 40, 41                  # <eos>, <|tool_response>, <|tool_call>, <tool_call|>
WORDS = {40: "<|tool_call>", 41: "<tool_call|>", 42: "call:f{", 43: "a:1", 44: ",", 45: "b:2", 46: "}",
         47: 'c:<|"|>x,y<|"|>'}


def decode(ids):
    return "".join(WORDS.get(t, f"<{t}>") for t in ids)


def rules(newline_template=False, eos=False, args=False, channel_shift=False):
    return S.JoinRules(newline_template=newline_template, channel_shift=channel_shift, eos_id=EOS if eos else None,
                       tool_response_id=TR if eos else None, tool_call_id=TC if args else None,
                       tool_call_end_id=TCE if args else None, decode=decode if args else None)


def split_rules(calls, **kw):
    segs = S.split(calls, NEWLINES, CH, runs=True, rules=rules(**kw))
    S.check(segs, calls)
    return segs


def targets(s):
    return [(c, x) for c, x, m in zip(s.call_of, s.pos_of, s.mask) if m]


def test_rules_off_is_the_legacy_path():
    g1 = [10, CH, 30, 50]
    c = [call(SYS, g1), call(SYS + [10, NL1, CH, 30, 50, 60], [20, 106])]
    legacy = S.split(c, NEWLINES, CH, runs=True)
    off = S.split(c, NEWLINES, CH, runs=True, rules=S.JoinRules())
    assert [x.ids for x in legacy] == [x.ids for x in off] and [x.mask for x in legacy] == [x.mask for x in off]


def test_template_newline_puts_the_shown_run_in_untrained_and_later_calls_see_the_prompt_exactly():
    g1 = [10, CH, 30, 50]                          # the model wrote no newline before <channel|>
    p2 = SYS + [10, NL1, CH, 30, 50, 60]           # the template shows one
    g2 = [20, 106]
    (s,) = split_rules([call(SYS, g1), call(p2, g2)], newline_template=True)
    assert s.ids == p2 + g2                        # the sequence IS call 2's prompt + its completion
    assert s.mask == [0] * 5 + [1, 0, 1, 1, 1, 0, 1, 1]
    assert s.dropped == [] and s.joins["newline_template"] == 1 and s.n_swaps == 0


def test_template_newline_drops_a_sampled_newline_of_another_length():
    g1 = [10, NL1, CH, 30, 50]
    p2 = SYS + [10, NL2, CH, 30, 50, 60]
    (s,) = split_rules([call(SYS, g1), call(p2, [20])], newline_template=True)
    assert s.ids == p2 + [20] and s.dropped == [(0, 1)]
    assert targets(s) == [(0, 0), (0, 2), (0, 3), (0, 4), (1, 0)]


def test_model_newline_with_rules_keeps_the_sampled_run():
    g1 = [10, CH, 30, 50]
    (s,) = split_rules([call(SYS, g1), call(SYS + [10, NL1, CH, 30, 50, 60], [20])], eos=True)
    assert s.ids == SYS + g1 + [60, 20] and s.n_swaps == 1 and s.joins["newline"] == 1


def test_eos_swap_shows_tool_response_and_drops_the_eos_target():
    g1 = [10, CH, 30, EOS]
    p2 = SYS + [10, CH, 30, TR, 60]
    (s,) = split_rules([call(SYS, g1), call(p2, [20])], eos=True)
    assert s.ids == p2 + [20] and s.dropped == [(0, 3)] and s.joins["eos"] == 1
    assert s.mask == [0] * 5 + [1, 1, 1, 0, 0, 1]


def test_eos_swap_off_breaks():
    g1 = [10, CH, 30, EOS]
    assert len(split_rules([call(SYS, g1), call(SYS + [10, CH, 30, TR, 60], [20])], newline_template=True)) == 2


def test_eos_not_shown_as_tool_response_breaks():
    g1 = [10, CH, 30, EOS]
    assert len(split_rules([call(SYS, g1), call(SYS + [10, CH, 30, 61, 60], [20])], eos=True)) == 2


def test_args_splice_keeps_the_sampled_order():
    g1 = [10, CH, TC, 42, 43, 44, 45, 46, TCE, TR]          # call:f{a:1,b:2}
    shown = [10, CH, TC, 42, 45, 44, 43, 46, TCE, TR]       # call:f{b:2,a:1}
    (s,) = split_rules([call(SYS, g1), call(SYS + shown + [60], [20])], args=True)
    assert s.ids == SYS + g1 + [60, 20] and s.dropped == [] and s.joins["args"] == 1


def test_args_with_different_values_break():
    g1 = [10, CH, TC, 42, 43, 44, 45, 46, TCE, TR]
    shown = [10, CH, TC, 42, 45, 44, 47, 46, TCE, TR]       # call:f{b:2,c:"x,y"}: not the same call
    assert len(split_rules([call(SYS, g1), call(SYS + shown + [60], [20])], args=True)) == 2


def test_args_difference_outside_a_tool_call_breaks():
    g1 = [10, 11, CH, TC, 42, 43, 46, TCE, TR]
    assert len(split_rules([call(SYS, g1), call(SYS + [10, 12, CH, TC, 42, 43, 46, TCE, TR, 60], [20])],
                           args=True)) == 2


def test_all_three_in_one_turn_as_in_the_real_example():
    # model: thought<channel|> call:f{a:1,b:2} <eos>   shown: thought\n<channel|> call:f{b:2,a:1} <|tool_response>
    g1 = [10, CH, TC, 42, 43, 44, 45, 46, TCE, EOS]
    p2 = SYS + [10, NL1, CH, TC, 42, 45, 44, 43, 46, TCE, TR, 60]
    g2 = [11, CH, TC, 42, 43, 44, 45, 46, TCE, EOS]
    p3 = p2 + g2[:1] + [NL1] + [CH, TC, 42, 45, 44, 43, 46, TCE, TR, 61]
    c = [call(SYS, g1), call(p2, g2), call(p3, [20])]
    (mine,) = split_rules(c, eos=True, args=True)
    (yours,) = split_rules(c, newline_template=True, eos=True, args=True)
    assert mine.joins == {"eos": 2, "newline": 2, "args": 2} and len(mine.dropped) == 2
    assert yours.joins["newline_template"] == 2 and yours.joins["args"] == 2 and len(yours.dropped) == 2
    assert NL1 not in mine.ids and yours.ids.count(NL1) == 2


def test_rules_invariants_on_random_tries_with_all_three_differences():
    import random
    rng = random.Random(2)
    for kw in ({"eos": True}, {"newline_template": True, "eos": True}, {"eos": True, "args": True},
               {"newline_template": True, "eos": True, "args": True}):
        for _ in range(200):
            calls, hist = [], list(SYS)
            for k in range(rng.randint(1, 8)):
                order = [43, 44, 45] if rng.random() < 0.5 else [45, 44, 43]
                g = [rng.randint(10, 30) for _ in range(rng.randint(0, 3))]
                g += [NL1] * rng.randint(0, 1) + [CH, TC, 42] + order + [46, TCE, rng.choice([EOS, TR])]
                if rng.random() < 0.1:
                    hist = hist[:rng.randint(1, len(hist))] + [70]
                calls.append(call(hist, g))
                c = g.index(CH)
                shown = [t for t in g[:c] if t not in NEWLINES] + [NL1, CH, TC, 42, 43, 44, 45, 46, TCE, TR]
                hist = hist + shown + [rng.randint(60, 69)]
            segs = split_rules(calls, **kw)                  # check() asserts every invariant
            assert all(s.mask[0] == 0 for s in segs)
            if kw.get("newline_template") and kw.get("args") is None:
                for s in segs:                               # template newline + eos: segment = the last prompt
                    last = max(s.calls)
                    p = calls[last]["prompt_ids"]
                    assert s.ids[:len(p)] == p


# --- channel_shift: <channel|> after a template-inserted newline run is read from before the run --------------------
def test_channel_shift_reads_channel_from_before_an_inserted_newline():
    g1 = [10, CH, 30, 50]                          # the model wrote no newline before <channel|>
    p2 = SYS + [10, NL1, CH, 30, 50, 60]           # the template shows one
    (s,) = split_rules([call(SYS, g1), call(p2, [20])], newline_template=True, channel_shift=True)
    assert s.ids == p2 + [20]                      # the sequence is unchanged: later calls stay exact
    x = s.ids.index(CH)
    assert s.mask[x] == 1 and s.back[x] == 1 and sum(s.back) == 1
    assert s.ids[x - 1 - s.back[x]] == 10          # read from the last sampled text token: vLLM's exact context


def test_channel_shift_covers_a_longer_inserted_run_and_off_is_unchanged():
    g1 = [10, CH, 30]
    p2 = SYS + [10, NL1, NL1, CH, 30, 60]          # a run of two shown, none sampled
    (on,) = split_rules([call(SYS, g1), call(p2, [20])], newline_template=True, channel_shift=True)
    (off,) = split_rules([call(SYS, g1), call(p2, [20])], newline_template=True)
    assert on.back[on.ids.index(CH)] == 2 and not any(off.back)
    assert (on.ids, on.mask, on.old_logp) == (off.ids, off.mask, off.old_logp)


def test_channel_shift_leaves_a_sampled_newline_of_another_length_alone():
    g1 = [10, NL1, CH, 30, 50]                     # the model wrote one newline; the template merges it into NL2
    p2 = SYS + [10, NL2, CH, 30, 50, 60]
    (s,) = split_rules([call(SYS, g1), call(p2, [20])], newline_template=True, channel_shift=True)
    assert not any(s.back) and s.dropped == [(0, 1)]


def test_channel_shift_survives_later_joins():
    g1 = [10, CH, 30, 50]
    p2 = SYS + [10, NL1, CH, 30, 50, 60]
    g2 = [11, CH, 31]
    p3 = p2 + [11, NL1, CH, 31, 61]
    (s,) = split_rules([call(SYS, g1), call(p2, g2), call(p3, [21])], newline_template=True, channel_shift=True)
    xs = [x for x, t in enumerate(s.ids) if t == CH]
    assert [s.back[x] for x in xs] == [1, 1] and [s.ids[x - 2] for x in xs] == [10, 11]


def test_channel_shift_needs_the_template_version():
    from training.rl.config import Model
    with pytest.raises(ValueError, match="channel_shift"):
        Model(channel_shift=True)
    Model(newline_runs=True, newline_version="template", channel_shift=True)
