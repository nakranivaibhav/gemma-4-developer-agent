"""Thinking-cap penalty (per call, on thought tokens only, capped per try, off the training reward) and the forced
<channel|> mask (training/rl/think_cap.py, rollouts.build, batch.make, segments.mask_targets, config knobs)."""
import json
from pathlib import Path

import pytest
import yaml

from training.rl import batch as B, config as C, rollouts as R, sampler, segments as S, think_cap as T
from training.rl.tests.conftest import CH, NEWLINES, NL1, call, ledger_row
from training.rl.tests.test_rollouts_batch import SYS, algo

OPEN = 100                     # <|channel> (synthetic; CH = 101 is <channel|>)
TOOL = 48                      # stands for tool-call / answer tokens after the thought
REAL = T.ThinkCap(per_call=0.2, ramp_start=3280, budget=4096, try_max=0.5, open_id=OPEN, close_id=CH)
SMALL = T.ThinkCap(per_call=0.2, ramp_start=4, budget=8, try_max=0.5, open_id=OPEN, close_id=CH)


def thought(n, close=True):
    """<|channel> + n thought tokens (+ <channel|>): L = n."""
    return [OPEN] + [5] * n + ([CH] if close else [])


@pytest.mark.parametrize("n, p", [(3279, 0.0), (3280, 0.0), (3688, 0.1), (4095, 0.2 * 815 / 816), (4096, 0.2),
                                  (5000, 0.2), (None, 0.0)])
def test_ramp(n, p):
    assert REAL.call_penalty(n) == pytest.approx(p, abs=1e-12)


def test_only_thought_tokens_count_not_tool_call_args():
    g = thought(10) + [TOOL] * 6000                  # a short thought, then a call writing a big file
    assert T.thought_len(g, REAL) == 10 and REAL.call_penalty(T.thought_len(g, REAL)) == 0.0
    assert T.thought_len([TOOL] * 5000, REAL) is None   # no thought at all: 0
    assert T.forced_closes(g, REAL) == []


def test_vllm_count_excludes_the_open_token_and_forces_at_exactly_budget():
    # vLLM's ThinkingTokenBudgetLogitsProcessor: think_count = tokens after <|channel> ("thought", "\n" included);
    # at think_count >= budget it forces <channel|>. Run 7: forced closes sit at exactly 4,096 tokens in between.
    g = thought(4096) + [TOOL]
    assert T.thought_len(g, REAL) == 4096 and T.forced_closes(g, REAL) == [4097]
    assert T.forced_closes(thought(4095) + [TOOL], REAL) == []          # a natural close one token short
    assert T.thought_len(thought(4100, close=False), REAL) == 4100      # cut inside the thought: counts to the end
    assert T.forced_closes(thought(4100, close=False), REAL) == []      # ... but nothing to mask


def test_longest_thought_of_a_call_is_its_L():
    g = thought(3) + [TOOL] + thought(9) + [TOOL]
    assert T.thought_len(g, SMALL) == 9 and T.forced_closes(g, SMALL) == [len(thought(3)) + 1 + 10]


def one_try(completions, solved, run="p1", task="a", budget=8, **kw):
    hist, calls = list(SYS), []
    for k, g in enumerate(completions):
        calls.append(call(hist, g))
        hist = hist + list(g) + [60 + k]
    row = ledger_row(run, task, solved, **kw)
    row["settings"]["thinking_budget"] = budget          # kits/swe-agent/run/pin.py pins the agent's budget
    return [row], {f"{run}/{task}": calls}


def test_multi_call_sum_cap_and_failed_try_goes_negative():
    full, half = thought(8), thought(6)               # p = 0.2 (forced) and 0.1
    rows, cap = one_try([full + [TOOL], half + [TOOL]], True)
    (r,) = R.build(rows, cap, "aaaa", think_cap=SMALL)
    assert r.think_penalty == pytest.approx(0.3) and r.think_calls == 2 and r.reward == pytest.approx(0.7)
    assert r.forced == [(0, 9)] and not r.think_at_max
    rows, cap = one_try([full + [TOOL]] * 3 + [thought(2) + [TOOL]], False)
    (r,) = R.build(rows, cap, "aaaa", think_cap=SMALL)
    assert r.think_total == pytest.approx(0.6) and r.think_penalty == 0.5 and r.think_at_max
    assert r.reward == -0.5 and r.outcome.reward == 0.0 and r.think_calls == 3 and len(r.forced) == 3


def test_excluded_try_gets_no_penalty_and_nudge_penalty_adds():
    rows, cap = one_try([thought(8)], False, harness_error="litellm.InternalServerError: x")
    (r,) = R.build(rows, cap, "aaaa", think_cap=SMALL)
    assert r.exclude and r.reward is None and r.think_penalty == 0.0 and not r.think_on
    r = R.Rollout("p/a", "a", "p", R.reward.Outcome(1.0, "solved"), nudges=1, nudge_penalty=0.1, think_penalty=0.2)
    assert r.reward == pytest.approx(0.7)


def batch_of(think_cap=None, rules=None, groups=(("a", [1, 0]),), completions=None):
    rows, cap = [], {}
    for task, rewards in groups:
        for i, rw in enumerate(rewards):
            comp = completions(i) if completions else [thought(8) + [TOOL, 50], thought(2) + [TOOL, 50]]
            r, c = one_try(comp, bool(rw), run=f"p{i}", task=task)
            rows += r
            cap.update(c)
    ro = R.build(rows, cap, "aaaa", think_cap=think_cap)
    return ro, B.make(ro, algo(), 100_000, "aaaa", NEWLINES, CH, rules=rules)


def test_knobs_off_is_identical():
    ro0, b0 = batch_of(None)
    for off in (T.ThinkCap(open_id=OPEN, close_id=CH), T.ThinkCap()):       # inactive: per_call 0, mask off
        ro1, b1 = batch_of(off)
        assert json.dumps(b1.to_dict(), sort_keys=True) == json.dumps(b0.to_dict(), sort_keys=True)
        assert [r.reward for r in ro1] == [r.reward for r in ro0] == [1.0, 0.0]
    assert not any(k.startswith(("think_", "forced_")) for k in b0.stats) and "think_penalty" not in b0.tries[0]


def test_forced_close_masked_only_at_the_forced_position():
    ro, b = batch_of(T.ThinkCap(**{**SMALL.__dict__, "mask_forced": True}))
    assert b.stats["forced_closes"] == 2 and b.stats["forced_masked"] == 2
    for s in b.segments:
        closes = [x for x, t in enumerate(s["ids"]) if t == CH]
        assert len(closes) == 2                       # call 0's forced close, call 1's natural close
        forced, natural = closes
        assert s["mask"][forced] == 0 and s["old_logp"][forced] is None
        assert s["mask"][natural] == 1 and s["old_logp"][natural] is not None
        assert s["mask"][forced - 1] == 1 and s["mask"][forced + 1] == 1   # only that one token
    _, b_off = batch_of(SMALL)                        # penalty on, mask off: the same closes stay trained
    assert b_off.stats["forced_closes"] == 2 and b_off.stats["forced_masked"] == 0
    assert all(s["mask"][[x for x, t in enumerate(s["ids"]) if t == CH][0]] == 1 for s in b_off.segments)
    assert sum(sum(s["mask"]) for s in b_off.segments) - sum(sum(s["mask"]) for s in b.segments) == 2


def test_forced_close_with_channel_shift_loses_its_back_and_checks_pass():
    # the template shows "\n<channel|>" where vLLM forced <channel|> right after a thought token: channel_shift sets
    # back = 1 on that target; masked, it must carry back 0 (segments.check: back only on targets)
    rules = S.JoinRules(newline_template=True, channel_shift=True)
    g0, g1 = thought(8) + [TOOL], thought(2) + [TOOL]
    p0 = SYS
    p1 = SYS + [OPEN] + [5] * 8 + [NL1, CH, TOOL] + [60]
    calls = [call(p0, g0), call(p1, g1)]
    segs = S.split(calls, NEWLINES, CH, rules=rules)
    x = next(i for i, t in enumerate(segs[0].ids) if t == CH)
    assert segs[0].back[x] == 1
    assert S.mask_targets(segs, {(0, 9)}) == 1
    S.check(segs, calls)
    assert segs[0].mask[x] == 0 and segs[0].back[x] == 0 and segs[0].masked == [(0, 9)]


def test_batch_logs_think_stats():
    _, b = batch_of(SMALL, groups=(("a", [1, 0, 0]),),
                    completions=lambda i: [thought(8) + [TOOL]] * (3 if i == 2 else 1) + [thought(6) + [TOOL]])
    st = b.stats
    assert st["think_pen_calls"] == 2 + 2 + 4 and st["forced_closes"] == 1 + 1 + 3
    assert st["think_pen_tries"] == 3 and st["think_pen_at_max"] == 1
    assert st["think_pen_solved"] == pytest.approx(0.3) and st["think_pen_failed"] == pytest.approx((0.3 + 0.5) / 2)
    assert st["mean_outcome"] == round(1 / 3, 4) and st["mean_reward"] == round((0.7 - 0.3 - 0.5) / 3, 4)
    assert [t["think_penalty"] for t in b.tries] == pytest.approx([0.3, 0.3, 0.5])


def test_sampler_mixed_check_reads_the_outcome_not_the_penalty():
    # a solved try with a big cap penalty (training reward 0.5) is still solved for the sampler; an all-fail group
    # with penalties is still not mixed (dropped), although its training rewards differ
    heavy = [thought(8) + [TOOL]] * 4
    rows_s, cap_s = one_try(heavy, True, run="p0")
    rows_f, cap_f = one_try([thought(2) + [TOOL]], False, run="p1")
    (rs,), (rf,) = R.build(rows_s, cap_s, "aaaa", think_cap=SMALL), R.build(rows_f, cap_f, "aaaa", think_cap=SMALL)
    assert rs.reward == 0.5 and rf.reward == 0.0
    g = sampler.Group("a", "kaggle", 0, rows_s + rows_f)
    assert g.counts() == (2, 1) and g.mixed(2)
    fail_rows = []
    for i in range(3):
        r, c = one_try(heavy[: i + 1], False, run=f"q{i}", task="b")
        fail_rows += r
        assert R.build(r, c, "aaaa", think_cap=SMALL)[0].reward < 0
    g2 = sampler.Group("b", "kaggle", 0, fail_rows)
    assert g2.counts() == (3, 0) and not g2.mixed(2)


# ------------------------------------------------------------------------------------------------------- config
BASE = {"name": "t", "init_adapter": "runs/rl/base_init/adapter", "base_agent": "agents/rl_start_e2b_zero",
        "rollout": {"tasks": "fastapi_14463", "tries": 4, "concurrency": 8}}
KNOBS = C.OMIT_AT_DEFAULT["rollout"]


def test_config_knobs_off_leave_to_dict_unchanged_and_runs_7_8_still_resume():
    d = C.from_dict(json.loads(json.dumps(BASE))).to_dict()
    assert not set(KNOBS) & set(d["rollout"])
    for run in ("e2b_v7", "e4b_v8"):
        p = C.ROOT / "runs/rl" / run / "config.yaml"
        if not p.exists():
            continue
        assert yaml.safe_dump(C.load(p).to_dict(), sort_keys=True) == p.read_text()   # loop.prepare's guard


def test_config_knobs_on_are_all_written_and_round_trip():
    cfg = C.from_dict({**BASE, "rollout": {**BASE["rollout"], "think_cap_penalty": 0.2,
                                           "mask_forced_think_close": True}})
    d = cfg.to_dict()
    assert {k: d["rollout"][k] for k in KNOBS} == {"think_cap_penalty": 0.2, "think_cap_ramp_start": 3280,
                                                   "think_cap_budget": 4096, "think_cap_try_max": 0.5,
                                                   "mask_forced_think_close": True}
    assert C.from_dict(d).to_dict() == d and cfg.rollout.think_cap_on


@pytest.mark.parametrize("bad, msg", [({"think_cap_penalty": -0.1}, "think_cap_penalty >= 0"),
                                      ({"think_cap_try_max": -1}, "think_cap_penalty >= 0"),
                                      ({"think_cap_ramp_start": 4096}, "ramp_start < think_cap_budget"),
                                      ({"think_cap_ramp_start": -1}, "ramp_start < think_cap_budget"),
                                      ({"think_cap_penalty": 0.2, "think_cap_budget": 8192}, "thinking_budget"),
                                      ({"mask_forced_think_close": True, "think_cap_budget": 4000}, "thinking_budget")])
def test_config_validation(bad, msg):
    with pytest.raises(ValueError, match=msg):
        C.from_dict({**BASE, "rollout": {**BASE["rollout"], **bad}})


def test_budget_check_reads_the_agents_thinking_budget():
    cfg = C.from_dict(json.loads(json.dumps(BASE)))
    d = yaml.safe_load(open(C.ROOT / BASE["base_agent"] / "configs/sampling.yaml"))
    assert cfg.thinking_budget() == d["thinking_config"]["thinking_budget"] == 4096
    # off: a budget that differs from the agent's is allowed (not used)
    C.from_dict({**BASE, "rollout": {**BASE["rollout"], "think_cap_budget": 8192}})


def test_loop_builds_the_think_cap_from_the_tokenizer():
    from types import SimpleNamespace
    from training.rl import loop

    class Tok:
        unk_token_id = 3
        def convert_tokens_to_ids(self, t):
            return {"<|channel>": 100, "<channel|>": 101}.get(t, 3)
    on = C.from_dict({**BASE, "rollout": {**BASE["rollout"], "think_cap_penalty": 0.2}})
    lp = SimpleNamespace(cfg=on, _tokenizer=Tok())
    tc = loop.Loop._think_cap(lp)
    assert (tc.open_id, tc.close_id, tc.per_call, tc.budget, tc.mask_forced) == (100, 101, 0.2, 4096, False)
    assert loop.Loop._think_cap(SimpleNamespace(cfg=C.from_dict(json.loads(json.dumps(BASE))), _tokenizer=Tok())) is None


def test_real_tokenizer_delimiters():
    tok = json.loads((C.ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct/tokenizer.json").read_text())
    added = {t["content"]: t["id"] for t in tok["added_tokens"]}
    assert (added["<|channel>"], added["<channel|>"]) == (100, 101)


# ------------------------------------------------------------------------------------------- fix round (2026-11-06)
def test_group_not_mixed_by_outcome_after_an_exclusion_is_not_trained():
    # fix 1: the sampler kept "a" as mixed, then its only solve was excluded (tito_missing); the fails left differ
    # only by their penalties and must not train; "b" stays mixed by outcome and trains as usual
    rows, cap = [], {}
    for i, (solved, comp) in enumerate([(True, [thought(2) + [TOOL]]), (False, [thought(8) + [TOOL]] * 3),
                                        (False, [thought(2) + [TOOL]])]):
        r, c = one_try(comp, solved, run=f"p{i}", task="a")
        rows += r
        cap.update(c)
    cap["p0/a"] = cap["p0/a"] + [{"utc": 9, "error": "x"}]
    for i, solved in enumerate([True, False]):
        r, c = one_try([thought(8) + [TOOL]], solved, run=f"q{i}", task="b")
        rows += r
        cap.update(c)
    for tc in (SMALL, None):
        ro = R.build(rows, cap, "aaaa", think_cap=tc)
        b = B.make(ro, algo(), 100_000, "aaaa", NEWLINES, CH)
        adv = {t["rollout_id"]: t["adv"] for t in b.tries}
        assert adv["p1/a"] == adv["p2/a"] == 0.0 and adv["p0/a"] is None
        assert {s["rollout_id"].split("/")[1] for s in b.segments} == {"b"} and b.stats["mixed_groups"] == 1
    ro = R.build(rows, cap, "aaaa", think_cap=SMALL)
    assert [r.reward for r in ro if r.task == "a" and not r.exclude] == [-0.5, 0.0]     # would have been mixed
    b = B.make(ro, algo(), 100_000, "aaaa", NEWLINES, CH)
    assert b.stats["think_unmixed_zeroed"] == 1 and b.stats["zero_adv"] == 2


def test_outcome_mixed_respects_min_group_size():
    one = [R.Rollout("p0/a", "a", "p0", R.reward.Outcome(1.0, "solved"))]
    two = one + [R.Rollout("p1/a", "a", "p1", R.reward.Outcome(0.0, "unsolved"))]
    assert B.outcome_mixed(one, 2) == set() and B.outcome_mixed(two, 2) == {"a"} and B.outcome_mixed(two, 3) == set()


def test_equal_rewards_give_exactly_zero_advantage():
    # fix 2: float32 RLOO / GRPO leave ~1e-8 for equal rewards that are not 0 or 1
    from training.rl import advantage as A
    for est in ("rloo", "grpo"):
        for v in (-0.2, -0.1, 0.7, 0.9, 0.0, 1.0):
            assert A.compute([v] * 8, ["a"] * 8, est) == [0.0] * 8
        out = A.compute([1.0, 0.8, 0.0, -0.5] + [-0.2] * 8, ["a"] * 4 + ["b"] * 8, est)
        assert out[4:] == [0.0] * 8 and all(x != 0 for x in out[:4])


def test_equal_group_fix_leaves_outcome_rewards_unchanged():
    # knobs off the rewards are 0 / 1 (turn-mode nudges, no try penalty): verl's own numbers, unchanged
    import random
    import numpy as np
    import torch
    from verl.trainer.ppo.core_algos import get_adv_estimator_fn
    from training.rl import advantage as A
    rng = random.Random(3)
    for _ in range(50):
        groups = [g for g in "abcdef" for _ in range(rng.choice([2, 4, 8]))]
        rewards = [float(rng.random() < 0.4) for _ in groups]
        sc = torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1)
        raw, _ = get_adv_estimator_fn("rloo")(token_level_rewards=sc, response_mask=torch.ones_like(sc),
                                              index=np.array(groups, dtype=object))
        assert A.compute(rewards, groups) == raw[:, 0].tolist()


def test_nested_open_counts_from_the_last_open():
    # fix 3: vLLM restarts think_count at every <|channel> (_find_last_sequence_index)
    g = [OPEN, 5, 5, OPEN] + [5] * 8 + [CH, TOOL]
    assert T.thoughts(g, OPEN, CH) == [(3, 12)]
    assert T.thought_len(g, SMALL) == 8 and T.forced_closes(g, SMALL) == [12]
    g = [OPEN] + [5] * 6 + [OPEN] + [5] * 3 + [CH]
    assert T.thought_len(g, SMALL) == 3 and T.forced_closes(g, SMALL) == []


def test_prompt_inside_a_thought_counts_from_the_completion_start():
    # fix 4 (corrected by QA 2026-11-06 against vLLM's _init_state_entry): the prompt's last <|channel> has no close
    # after it, so vLLM starts in-thought, but its count starts at 0 for the request: it forces <channel|> at
    # completion index == budget (8 here) whatever the prompt holds, maybe with no <|channel> in the completion.
    # The prompt's thought tokens are not counted again (they were scored in the call that generated them).
    assert T.prompt_carry(SYS + [OPEN, 5, 5, 5], OPEN, CH) == 3
    assert T.prompt_carry(SYS + [OPEN, 5, CH, 7], OPEN, CH) is None and T.prompt_carry(SYS, OPEN, CH) is None
    nat = [5] * 5 + [CH, TOOL]                                             # natural close at index 5 < budget
    assert T.thought_len(nat, SMALL, carry=3) == 5 and T.forced_closes(nat, SMALL, carry=3) == []
    g = [5] * 8 + [CH, TOOL]                                               # forced close at index 8 == budget
    assert T.thought_len(g, SMALL, carry=3) == 8 and T.forced_closes(g, SMALL, carry=3) == [8]
    assert T.thought_len(g, SMALL) is None                                 # without the prompt: no thought seen
    calls = [call(SYS + [OPEN, 5, 5, 5], g), call(SYS + [OPEN, 5, CH, 7], thought(2) + [TOOL])]
    sc = T.scan(calls, SMALL)
    assert sc.prompt_open == 1 and sc.forced == [(0, 8)] and sc.penalty == pytest.approx(0.2)
    assert T.scan([call(SYS + [OPEN, 5, 5, 5], nat)], SMALL).penalty == pytest.approx(0.05)   # L 5: (5-4)/4 x 0.2
    rows, cap = one_try([], True)
    cap["p1/a"] = calls
    (r,) = R.build(rows, cap, "aaaa", think_cap=SMALL)
    assert r.think_prompt_open == 1
    b = B.make([r] + R.build(*one_try([thought(2)], False, run="p2"), "aaaa", think_cap=SMALL), algo(), 100_000,
               "aaaa", NEWLINES, CH)
    assert b.stats["think_prompt_open"] == 1


def test_ledger_thinking_budget_must_match():
    # fix 5a: the try ran with another thinking_budget than the cap assumes: fail loudly
    rows, cap = one_try([thought(8)], True, budget=4096)
    with pytest.raises(ValueError, match="settings.thinking_budget 4096.*think_cap_budget 8"):
        R.build(rows, cap, "aaaa", think_cap=SMALL)
    rows[0]["settings"].pop("thinking_budget")
    with pytest.raises(ValueError, match="settings.thinking_budget None"):
        R.build(rows, cap, "aaaa", think_cap=SMALL)
    R.build(rows, cap, "aaaa")                                             # cap off: not checked
    rows, cap = one_try([thought(8)], False, budget=None, harness_error="litellm.InternalServerError: x")
    assert R.build(rows, cap, "aaaa", think_cap=SMALL)[0].exclude         # an excluded try is not checked


@pytest.mark.parametrize("bad", [{"think_cap_penalty": True}, {"think_cap_try_max": "0.5"},
                                 {"think_cap_ramp_start": 3280.0}, {"think_cap_budget": True},
                                 {"mask_forced_think_close": 1}, {"mask_forced_think_close": "yes"}])
def test_config_types(bad):
    with pytest.raises(ValueError, match="numbers.*integers.*true or false"):
        C.from_dict({**BASE, "rollout": {**BASE["rollout"], **bad}})


def test_config_try_max_zero_with_a_penalty():
    with pytest.raises(ValueError, match="try_max must be > 0"):
        C.from_dict({**BASE, "rollout": {**BASE["rollout"], "think_cap_penalty": 0.2, "think_cap_try_max": 0}})
    C.from_dict({**BASE, "rollout": {**BASE["rollout"], "mask_forced_think_close": True, "think_cap_try_max": 0}})


def test_forced_closes_and_masked_count_the_same_trained_tries():
    # fix 5c: an all-fail group's forced closes are not trained, so neither count includes them
    _, b = batch_of(T.ThinkCap(**{**SMALL.__dict__, "mask_forced": True}), groups=(("a", [1, 0]), ("b", [0, 0])))
    assert b.stats["forced_closes"] == b.stats["forced_masked"] == 2
    _, b = batch_of(SMALL, groups=(("a", [1, 0]), ("b", [0, 0])))
    assert b.stats["forced_closes"] == 2 and b.stats["forced_masked"] == 0
