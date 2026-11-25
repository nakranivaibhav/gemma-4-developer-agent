"""Tests for e4b_c420_maxrl features and QA fixes (CPU only, no network):
- Scaled MaxRL (0.25x) on real pass/fail MIX groups only (exact pass-rate denominator under think-cap penalties,
  never applied to rubric groups, T7 + check_try_rloo wiring);
- Genuine-progress rubric (add+f2p only, clean pre-judge gate with 0 LLM calls on dirty tries, graceful F2P-only
  fallback when a task has no to-do list, per-worker solved_uids skip-judge cache);
- Hard rubric batch cap (T21 max_rubric_groups evicting oldest excess with RUBRIC_OVER_CAP + refilling, no T22 trip);
- Answer-only TOOL_CALL matching (thought-block tool-call text ignored) and inverted read_file line-range floor;
- M3 kept-set Shannon entropy H(pi_S) split into thought vs answer tokens;
- QA fixes: Links.alive() uses any(...), Images.evict() reads free_disk(True) only initially and after successful rmi;
- Config & agent composition: e4b_c420_maxrl.yaml, train_v4_blocks.yaml, agents/rl_start_e4b_c420_c32.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_maxrl_genuine.py -q
"""
from __future__ import annotations

import asyncio
import json
import math
import time
import types
import uuid
from pathlib import Path

import pytest
import torch
import yaml
from omegaconf import OmegaConf, open_dict

from training.rl import advantage as rl_adv
from training.rl import reward
from training.rl.rubric import live
import check_score  # noqa: E402  (live puts training/rl/rubric on sys.path)
import try_facts  # noqa: E402
from training.verl_ext import agent_loop, images, rows as rows_mod, sandbox
from training.verl_ext.ops import advantage as ext_adv, entropy_stats
from training.verl_ext.patches import trainer as trainer_patches
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_advantage import Store, config, kv_batch, per_try, trainer_base  # noqa: F401
from training.verl_ext.tests.test_compose import compose
from training.verl_ext.tests.test_filter_groups import buffer, rubric_group, uids_of
from training.verl_ext.tests.test_images import FakeDocker, make as make_images
from training.verl_ext.tests.test_rubric import GOLD, LISTS, OTHER_FILE, TRY, Scripted, reply
from training.verl_ext.tests.test_sandbox import FakeSsh, fake_ssh  # noqa: F401


# ---------------------------------------------------------------------------------------------------- 1. Scaled MaxRL

def test_try_advantages_maxrl_exact_values_and_ratios():
    """Single MaxRL formula in ops/advantage.try_advantages: exact 0.25x values for 1/8, 2/8, 4/8, 7/8, zero-sum,
    exact pass-rate denominator won/n even when a solved try is docked by think_cap, and no duplicate in rl/advantage."""
    keys, rewards, solved = [], [], []
    for k in (1, 2, 4, 7):
        keys += [f"g{k}_{i}_0" for i in range(8)]
        rewards += [1.0] * k + [0.0] * (8 - k)
        solved += [True] * k + [False] * (8 - k)
    # Solved try docked by think_cap (0.8 instead of 1.0): denominator is exact pass rate 1/8 = 0.125, NOT 0.8/8 = 0.10
    keys += [f"dock_{i}_0" for i in range(8)]
    rewards += [0.8] + [0.0] * 7
    solved += [True] + [False] * 7
    keys += [f"all0_{i}_0" for i in range(8)] + [f"all1_{i}_0" for i in range(8)] + ["lone_0_0"]
    rewards += [0.0] * 8 + [1.0] * 8 + [1.0]
    solved += [False] * 8 + [True] * 8 + [True]

    n = len(keys)
    adv, _ = ext_adv.try_advantages(
        keys, rewards, solved,
        torch.full((n, 1), math.nan), torch.ones(n, 1, dtype=torch.long),
        min_group_size=2, outcome_mixed_only=True,
        mix_estimator="maxrl", maxrl_scale=0.25,
    )
    got = per_try(adv, keys)

    # Exact values: 0.25 * (r - k/8) / (k/8) = 0.25 * (8 - k) / k for winners, -0.25 for losers
    for k in (1, 2, 4, 7):
        vals = [got[f"g{k}_{i}"] for i in range(8)]
        assert sum(vals) == pytest.approx(0.0, abs=1e-5)
        assert vals[0] == pytest.approx(0.25 * (8 - k) / k, rel=1e-5)
        assert vals[-1] == pytest.approx(-0.25, rel=1e-5)
    assert got["g1_0"] == pytest.approx(1.75, rel=1e-5)
    assert got["g4_0"] == pytest.approx(0.25, rel=1e-5)
    assert got["g7_0"] == pytest.approx(0.25 / 7.0, rel=1e-5)
    assert got["g1_0"] / got["g4_0"] == pytest.approx(7.0, rel=1e-5)
    # Docked solved try: mean_r = 0.1, p_hat = 1/8 = 0.125 -> winner = 0.25 * 0.7 / 0.125 = 1.40, losers = -0.20
    assert got["dock_0"] == pytest.approx(1.40, rel=1e-5)
    assert got["dock_1"] == pytest.approx(-0.20, rel=1e-5)
    assert all(got[f"all0_{i}"] == 0.0 and got[f"all1_{i}"] == 0.0 for i in range(8))
    assert got["lone_0"] == 0.0

    with pytest.raises(ValueError, match="maxrl_scale"):
        ext_adv.try_advantages(
            ["g_0_0", "g_1_0"], [1.0, 0.0], [True, False],
            torch.full((2, 1), math.nan), torch.ones(2, 1, dtype=torch.long),
            min_group_size=2, outcome_mixed_only=True, mix_estimator="maxrl", maxrl_scale=0.0,
        )
    assert "maxrl" not in rl_adv.SUPPORTED
    with pytest.raises(ValueError, match="not supported"):
        rl_adv.compute([1.0, 0.0], ["g", "g"], "maxrl")


def test_try_advantages_maxrl_think_cap_negative_mean_and_rubric_stays_rloo():
    """Exact pass-rate denominator won[g]/n[g] handles negative failed rewards (think_cap) cleanly without sign flip,
    and rubric_groups ALWAYS stay on plain RLOO even when mix_estimator='maxrl'."""
    # Group m1: 1/8 MIX with think_cap (-0.2 on all 7 failed tries -> mean_r = -0.05 < 0!)
    # Group r0: 0/8 rubric group with rubric rewards [0.8, 0.4, 0.0, 0.0] -> must use plain RLOO!
    keys = [f"m1_{i}_0" for i in range(8)] + [f"r0_{i}_0" for i in range(4)]
    rewards = [1.0] + [-0.2] * 7 + [0.8, 0.4, 0.0, 0.0]
    solved = [True] + [False] * 7 + [False] * 4
    n = len(keys)
    adv, counts = ext_adv.try_advantages(
        keys, rewards, solved,
        torch.full((n, 2), math.nan), torch.ones(n, 2, dtype=torch.long),
        min_group_size=2, outcome_mixed_only=True, rubric_groups={"r0"},
        mix_estimator="maxrl", maxrl_scale=0.25,
    )
    got = per_try(adv, keys)

    # m1: mean_r = (1.0 - 1.4) / 8 = -0.05; p_hat = 1/8 = 0.125
    # winner: 0.25 * (1.0 - (-0.05)) / 0.125 = 2.10; losers: 0.25 * (-0.2 - (-0.05)) / 0.125 = -0.30
    assert got["m1_0"] == pytest.approx(2.10, rel=1e-5)
    for i in range(1, 8):
        assert got[f"m1_{i}"] == pytest.approx(-0.30, rel=1e-5)
    assert sum(got[f"m1_{i}"] for i in range(8)) == pytest.approx(0.0, abs=1e-5)

    # r0: plain RLOO on [0.8, 0.4, 0.0, 0.0]: r_i - (sum - r_i) / 3
    rloo_want = [0.8 - 0.4 / 3, 0.4 - 0.8 / 3, 0.0 - 1.2 / 3, 0.0 - 1.2 / 3]
    for i, want in enumerate(rloo_want):
        assert got[f"r0_{i}"] == pytest.approx(want, rel=1e-5)
    assert counts["mixed_groups"] == 1 and counts["zero_adv_tries"] == 0


def test_t7_and_check_try_rloo_with_maxrl_and_cap(trainer_base, monkeypatch):
    """T7 applies MaxRL to MIX and plain RLOO to rubric groups; check_try_rloo validates the new knobs."""
    extra = {
        "m_0_0": {"reward_extra_info": {"reward": 1.0, "solved": 1.0, "rubric": 0.0, "rubric_ok": 1.0, "diff_id": 0.0}},
        "m_1_0": {"reward_extra_info": {"reward": 0.0, "solved": 0.0, "rubric": 0.0, "rubric_ok": 1.0, "diff_id": 1.0}},
        "m_2_0": {"reward_extra_info": {"reward": 0.0, "solved": 0.0, "rubric": 0.0, "rubric_ok": 1.0, "diff_id": 2.0}},
        "m_3_0": {"reward_extra_info": {"reward": 0.0, "solved": 0.0, "rubric": 0.0, "rubric_ok": 1.0, "diff_id": 3.0}},
        "r_0_0": {"reward_extra_info": {"reward": 0.0, "solved": 0.0, "rubric": 0.5, "rubric_ok": 1.0, "diff_id": 1.0}},
        "r_1_0": {"reward_extra_info": {"reward": 0.0, "solved": 0.0, "rubric": 0.0, "rubric_ok": 1.0, "diff_id": 2.0}},
    }
    store = Store({
        k: {"response_mask": torch.ones(2, dtype=torch.long),
            "rm_scores": torch.tensor([0.0, x["reward_extra_info"]["reward"]]),
            "turn_floor": torch.full((2,), math.nan), "extra_fields": x}
        for k, x in extra.items()
    })
    monkeypatch.setattr(trainer_base, "tq", store)
    cfg = config(ext__reward__rubric_size=0.8, ext__reward__mix_estimator="maxrl", ext__reward__maxrl_scale=0.25)
    metrics = {}
    trainer_base.PPOTrainer._compute_advantage(types.SimpleNamespace(config=cfg, global_steps=1),
                                               kv_batch(list(extra)), metrics)
    adv = [store.put[1]["advantages"][i].tolist()[0] for i in range(6)]
    # m: 1/4 MIX -> winner = 0.25 * (1 - 0.25) / 0.25 = +0.75; losers = -0.25
    # r: 0/2 rubric -> rewards [0.4, 0.0] -> plain RLOO = [+0.4, -0.4]
    assert adv == pytest.approx([0.75, -0.25, -0.25, -0.25, 0.4, -0.4])

    # Validation checks
    with pytest.raises(ValueError, match="mix_estimator"):
        trainer_patches.check_try_rloo(config(ext__reward__mix_estimator="bogus"))
    with pytest.raises(ValueError, match="maxrl_scale"):
        trainer_patches.check_try_rloo(config(ext__reward__mix_estimator="maxrl", ext__reward__maxrl_scale=0.0))
    cfg_cap = config(ext__reward__max_rubric_groups=8)
    with pytest.raises(ValueError, match="max_rubric_groups"):
        trainer_patches.check_try_rloo(cfg_cap)
    with open_dict(cfg_cap):
        cfg_cap.trainer.v1.sampler = {"sampler_kwargs": {"max_rubric_groups": 8}}
    trainer_patches.check_try_rloo(cfg_cap)


# --------------------------------------------------------------------------------------------- 2. Genuine Rubric

def _make_try_folder(root: Path, name: str, diff: str, task: str = "t1", f2p=(0, 2), p2p=(4, 4),
                     log: str = "", call_stop: bool = False, cut: bool = False, tool_calls: int = 10) -> Path:
    d = root / name
    (d / "patches").mkdir(parents=True)
    (d / "test_outputs").mkdir()
    row = {
        "id": task,
        "kaggle_call_stop": call_stop,
        "kaggle_cut": cut,
        "tool_calls": tool_calls,
        "outside": {"f2p_pass": f2p[0], "f2p_total": f2p[1], "p2p_pass": p2p[0], "p2p_total": p2p[1]},
    }
    (d / "ledger.jsonl").write_text(json.dumps(row) + "\n")
    (d / "task.jsonl").write_text(json.dumps({
        "instance_id": task, "problem_statement": "f must return 2", "patch": GOLD, "test_patch": "assert f() == 2"
    }) + "\n")
    (d / "patches" / f"{task}.diff").write_text(diff)
    (d / "test_outputs" / f"{task}.log").write_text(log)
    return d


def _make_judge(tmp_path: Path, *script, mode: str = "genuine", max_calls: int | None = None) -> live.Judge:
    lists = tmp_path / "lists.jsonl"
    lists.write_text("".join(json.dumps(r) + "\n" for r in LISTS))
    return live.Judge(lists, ROOT / "training/rl/rubric/neon_low_schema.yaml",
                      model=Scripted(*script), mode=mode, max_calls=max_calls)


def test_genuine_rubric_clean_gate_zeros_dirty_tries_without_llm_calls(tmp_path):
    """Dirty tries (empty, load_fail, p2p_broken, call_stop, >max_calls) get 0.0 with 0 LLM judge calls."""
    j = _make_judge(tmp_path, mode="genuine", max_calls=28)
    cases = [
        ("empty", dict(diff=""), "empty patch"),
        ("load", dict(diff=TRY, p2p=(0, 4), log="E   ImportError: no module\n"), "load_fail"),
        ("p2p", dict(diff=TRY, p2p=(3, 4)), "p2p_broken"),
        ("stop", dict(diff=TRY, call_stop=True), "call_stop"),
        ("over", dict(diff=TRY, tool_calls=29), "over_calls"),
    ]
    for name, kw, want_why in cases:
        d = _make_try_folder(tmp_path, name, **kw)
        f = try_facts.score_facts(str(d))
        assert live.dirty_reason(f, 28) == want_why
        r = j.score(d)
        assert (r["ok"], r["score"], r["why"]) == (True, 0.0, want_why)
    assert j.model.calls == []                                              # zero LLM calls across all 5 dirty tries


def test_genuine_rubric_formula_drops_place_points_and_weights_add_f2p(tmp_path):
    """No free right_file / right_func points; genuine_score = (0.65 * add + 0.35 * f2p) * (0.5 + 0.5 * keep)."""
    assert check_score.genuine_score(0.0, 0.0, 1.0) == 0.0
    assert check_score.genuine_score(0.5, 0.5, 1.0) == pytest.approx(0.50)
    assert check_score.genuine_score(1.0, 0.0, 0.0) == pytest.approx(0.325)

    # Scripted replies:
    # 1) place="yes", add=0/2, keep="yes" with f2p=0/2 -> 0.0 (place-only gets ZERO!)
    # 2) place="yes", add=1/2, keep="yes" with f2p=1/2 -> 0.65*0.5 + 0.35*0.5 = 0.50
    # 3) place="no",  add=2/2, keep="no"  with f2p=0/2 -> 0.65*1.0 * 0.5 = 0.325
    j = _make_judge(
        tmp_path,
        reply(place="yes", l1="no", l2="no", l3="yes"),
        reply(place="yes", l1="yes", l2="no", l3="yes"),
        reply(place="no", l1="yes", l2="yes", l3="no"),
        mode="genuine", max_calls=28,
    )
    r_place = j.score(_make_try_folder(tmp_path, "p", TRY, f2p=(0, 2), tool_calls=28))
    r_half = j.score(_make_try_folder(tmp_path, "h", TRY, f2p=(1, 2), tool_calls=12))
    r_keep0 = j.score(_make_try_folder(tmp_path, "k", OTHER_FILE, f2p=(0, 2), tool_calls=12))
    assert (r_place["ok"], r_place["score"]) == (True, 0.0)
    assert r_half["ok"] and r_half["score"] == pytest.approx(0.50)
    assert r_keep0["ok"] and r_keep0["score"] == pytest.approx(0.325)
    assert len(j.model.calls) == 3


def test_genuine_rubric_f2p_fallback_for_tasks_without_todo_list(tmp_path):
    """Extending onto ext.ids (no Opus to-do list): genuine mode falls back cleanly to f2p_pass/f2p_total (0 LLM calls)."""
    j_gen = _make_judge(tmp_path, mode="genuine")
    d = _make_try_folder(tmp_path, "ext1", TRY, task="unlisted__repo-99", f2p=(1, 2), p2p=(5, 5))
    r = j_gen.score(d)
    assert r["ok"] is True and r["score"] == pytest.approx(0.5) and r["why"] == "f2p_only_no_todo"
    assert j_gen.model.calls == []

    # Dirty unlisted task still gets 0.0 (clean gate runs first)
    d_dirty = _make_try_folder(tmp_path, "ext2", TRY, task="unlisted__repo-99", f2p=(1, 2), p2p=(4, 5))
    r_dirty = j_gen.score(d_dirty)
    assert (r_dirty["ok"], r_dirty["score"], r_dirty["why"]) == (True, 0.0, "p2p_broken")


def test_rubric_info_skips_judge_when_sibling_try_already_solved(tmp_path):
    """Per-worker solved_uids skips LLM judge calls on failed tries whose prompt uid already has a solved sibling."""
    j = _make_judge(tmp_path, reply(l1="yes", l2="no", l3="yes"), mode="genuine")
    solved_uids: set[str] = set()
    d1 = _make_try_folder(tmp_path, "t_fail_same", TRY, f2p=(1, 2))
    d2 = _make_try_folder(tmp_path, "t_fail_other", TRY, f2p=(1, 2))

    # 1. Sibling try passes for uid="u1"
    r_win = asyncio.run(agent_loop.rubric_info(
        j, 0.8, types.SimpleNamespace(solved=True), tmp_path, uid="u1", solved_uids=solved_uids))
    assert r_win == {"rubric": 0.0, "rubric_ok": 1.0, "diff_id": 0.0, "signal": 1.0}
    assert "u1" in solved_uids and len(j.model.calls) == 0

    # 2. Failed try for same uid="u1": skips judge completely!
    r_skip = asyncio.run(agent_loop.rubric_info(
        j, 0.8, types.SimpleNamespace(solved=False), d1, uid="u1", solved_uids=solved_uids))
    assert r_skip == {"rubric": 0.0, "rubric_ok": 1.0, "diff_id": 0.0, "signal": 0.0}
    assert len(j.model.calls) == 0

    # 3. Failed try for different uid="u2": calls judge normally
    r_other = asyncio.run(agent_loop.rubric_info(
        j, 0.8, types.SimpleNamespace(solved=False), d2, uid="u2", solved_uids=solved_uids))
    assert r_other["rubric_ok"] == 1.0 and r_other["rubric"] == pytest.approx(0.50)
    assert r_other["signal"] == pytest.approx(0.8 * 0.50) and len(j.model.calls) == 1


# --------------------------------------------------------------------------------------------- 3. Hard Rubric Cap (T21)

def _ranked_rubric_group(tq, step: int) -> str:
    uid = rubric_group(tq, [(False, 0.5, 1.0), (False, 0.0, 2.0), (False, 0.0, 3.0)])
    tq.parts["train"][uid][0]["global_steps"] = step
    return uid


def _mixed_group(tq, step: int) -> str:
    uid = rubric_group(tq, [(True, None, 0.0), (False, 0.0, 1.0), (False, 0.0, 2.0)])
    tq.parts["train"][uid][0]["global_steps"] = step
    return uid


@pytest.mark.parametrize("mode, cap, expect_refills", [
    ("colocate_async", 1, [2]),
    ("sync", 1, []),
    ("colocate_async", 0, [3]),
])
def test_t21_max_rubric_groups_evicts_oldest_excess_and_guarantees_mix_slots(monkeypatch, mode, cap, expect_refills):
    """T21 hard cap: keeps only the newest `max_rubric_groups` ranked rubric groups, evicts oldest excess with
    RUBRIC_OVER_CAP, refills them, and guarantees >= batch_size - cap real MIX groups per batch."""
    rb, tq, asked = buffer(monkeypatch, mode, batch=4, inflight=4, metric="signal")
    with open_dict(rb.sampler_kwargs):
        rb.sampler_kwargs["max_rubric_groups"] = cap

    r1 = _ranked_rubric_group(tq, step=1)
    r2 = _ranked_rubric_group(tq, step=2)
    r3 = _ranked_rubric_group(tq, step=3)
    mix = [_mixed_group(tq, step=1), _mixed_group(tq, step=2), _mixed_group(tq, step=3), _mixed_group(tq, step=4)]

    meta, metrics = rb.sample(global_steps=4, partition_id="train", batch_size=4)
    chosen = uids_of(meta)
    assert len(chosen) == 4
    rub_chosen = chosen & {r1, r2, r3}
    mix_chosen = chosen & set(mix)
    assert len(rub_chosen) <= cap and len(mix_chosen) >= 4 - cap
    if cap == 1:
        # Oldest 2 rubric groups (r1, r2) evicted, newest (r3) kept
        assert r1 not in tq.parts["train"] and r2 not in tq.parts["train"]
        assert metrics["training/filter_groups/evicted_samples"] == 2
    else:
        assert rub_chosen == set() and mix_chosen == set(mix)
        assert not any(r in tq.parts["train"] for r in (r1, r2, r3))
        assert metrics["training/filter_groups/evicted_samples"] == 3
    assert asked == expect_refills


def test_rubric_over_cap_evictions_never_trigger_t22_bad_group_stop(monkeypatch):
    """Evicting excess rubric groups (RUBRIC_OVER_CAP) counts as with_rows, never as T22 empty/failed bad groups."""
    monkeypatch.setattr(trainer_patches, "BAD_GROUPS_IN_A_ROW", 4)
    rb, tq, _ = buffer(monkeypatch, "colocate_async", batch=1, inflight=4, metric="signal")
    with open_dict(rb.sampler_kwargs):
        rb.sampler_kwargs["max_rubric_groups"] = 0
    for s in range(1, 7):                                                   # 6 > BAD_GROUPS_IN_A_ROW(4)
        _ranked_rubric_group(tq, step=s)
    m = _mixed_group(tq, step=7)
    meta, _ = rb.sample(global_steps=7, partition_id="train", batch_size=1)
    assert uids_of(meta) == {m}


# ------------------------------------------------------------------ 4. Answer-only TOOL_CALL & inverted read_file

def test_answer_only_tool_call_and_inverted_read_files():
    """Tool-call syntax mentioned inside thinking (<channel|>) is ignored by nudge_turns, edits, repeat_calls, and
    inverted_read_files — both with explicit channel_end_id and with channel_end_id=None (prompt-opened thought)."""
    VOCAB = {
        1: "<|channel>",
        2: "thought\nLet me call ",
        3: "<|tool_call>",
        4: "call:edit_file{filepath:<|\"|>a.py<|\"|>}<tool_call|>",
        5: "<channel|>",
        6: "Actually I will just explain in plain text.",
        7: "call:read_file{filepath:<|\"|>a.py<|\"|>,start_line:50,end_line:10}<tool_call|>",
        8: "call:read_file{filepath:<|\"|>a.py<|\"|>,start_line:10,end_line:50}<tool_call|>",
        9: "call:read_file{filepath:<|\"|>a.py<|\"|>,start_line:0,end_line:20}<tool_call|>",
        10: "call:read_file{filepath:<|\"|>a.py<|\"|>,start_line:1,end_line:-5}<tool_call|>",
        11: "call:read_file{filepath:<|\"|>a.py<|\"|>}<tool_call|>",
        12: "<|tool_response>",
    }
    decode = lambda ids: "".join(VOCAB[i] for i in ids)

    calls = [
        # 0: edit_file ONLY inside thought (with <|channel>), plain text answer -> nudge, NOT an edit!
        {"prompt_ids": [1], "completion_ids": [1, 2, 3, 4, 5, 6]},
        # 1: inverted read_file ONLY inside prompt-opened thought (no <|channel> in completion!), plain text answer
        {"prompt_ids": [1], "completion_ids": [2, 3, 7, 5, 6]},
        # 2: valid read_file (10..50) in answer -> NOT inverted, NOT nudge
        {"prompt_ids": [1], "completion_ids": [2, 5, 3, 8]},
        # 3: inverted read_file (50..10) in answer -> inverted!
        {"prompt_ids": [1], "completion_ids": [2, 5, 3, 7]},
        # 4: start_line:0 in answer -> inverted!
        {"prompt_ids": [1], "completion_ids": [2, 5, 3, 9]},
        # 5: end_line:-5 in answer -> inverted!
        {"prompt_ids": [1], "completion_ids": [2, 5, 3, 10]},
        # 6: read_file without start/end lines -> valid, NOT inverted
        {"prompt_ids": [1], "completion_ids": [2, 5, 3, 11]},
    ]
    for ch_id in (5, None):
        assert reward.nudge_turns(calls, 3, decode, ch_id) == [0, 1]
        assert reward.edits(calls, 3, 12, decode, ch_id).calls == ()
        assert reward.repeat_calls(calls, 3, 12, decode, ch_id) == ((), ())
        assert reward.inverted_read_files(calls, 3, decode, ch_id) == (3, 4, 5)


def test_rows_inverted_read_penalty_validation_and_floor(tmp_path):
    """Rules validates inverted_read_penalty and rows.build floors inverted read_file replies without touching valid calls."""
    assert rows_mod.Rules.__dataclass_fields__["inverted_read_penalty"].default == 0.0
    for bad in (-0.5, "x", float("nan")):
        with pytest.raises(ValueError, match="inverted_read_penalty"):
            rows_mod.Rules.build(None, ".", 65, joins=None, nudge_penalty=0.5, nudge_mode="turn", think={},
                                 sampling={}, max_train_tokens=1, inverted_read_penalty=bad)

    # Minimal synthetic try with 2 calls: call 0 = valid read_file, call 1 = inverted read_file (start:50, end:10)
    VOCAB = {
        0: "<eos>", 1: "P", 2: "t", 3: "<channel|>", 4: "<|tool_call>",
        5: "call:read_file{filepath:<|\"|>a.py<|\"|>,start_line:10,end_line:50}<tool_call|>",
        6: "call:read_file{filepath:<|\"|>a.py<|\"|>,start_line:50,end_line:10}<tool_call|>",
        7: "<|tool_response>", 8: "ok",
    }
    decode = lambda ids: "".join(VOCAB[i] for i in ids)
    k = 3
    def _cap_call(prompt, comp):
        return {
            "prompt_ids": prompt, "completion_ids": comp,
            "logprobs": [-0.1] * len(comp),
            "top_ids": [[tok, 0] for tok in comp],
            "top_logprobs": [[-0.1, -9999.0] for _ in comp],
            "versions": [[0, len(comp)]],
            "finish_reason": "tool_calls", "utc": 1.0,
            "params": {"temperature": 0.7, "top_k": 64, "top_p": 0.95},
        }
    c0 = _cap_call([1], [2, 3, 4, 5])
    c1 = _cap_call([1, 2, 3, 4, 5, 7, 8], [2, 3, 4, 6])
    (tmp_path / "trace.json").write_text(json.dumps({"steps": []}))
    row = {
        "id": "t1", "run_id": "r1", "resolved": True, "resolved_kaggle": True,
        "kaggle_cut": False, "harness_error": None, "trace": "trace.json",
        "settings": {"file_sha": {"adapters/main_lora/adapter_model.safetensors": "aaaa"}},
    }
    base = rows_mod.Rules(
        newline_ids=frozenset(), channel_id=3, tool_call_id=4, decode=decode, joins=None, newline_runs=False,
        nudge_penalty=0.5, nudge_mode="turn", think_cap=None,
        sampling={"temperature": 0.7, "top_k": 64, "top_p": 0.95}, max_train_tokens=1024, k=k, eos_id=0,
        root=tmp_path, tool_response_id=7, inverted_read_penalty=0.0,
    )
    on = rows_mod.Rules(**{**base.__dict__, "inverted_read_penalty": 0.5})
    t_off = rows_mod.build(row, [c0, c1], base)
    t_on = rows_mod.build(row, [c0, c1], on)
    assert t_off.stats["inverted_read_calls"] == 1 and "inverted_read_floored" not in t_off.stats
    assert t_on.stats["inverted_read_calls"] == 1 and t_on.stats["inverted_read_floored"] == 4
    # Single segment holds both calls: c0 tokens (first 4 trained) have nan floor; c1 tokens (last 4) have -0.5
    assert len(t_on.rows) == 1
    fl = t_on.rows[0].floor
    assert all(math.isnan(x) for x in fl[:4])
    assert all(x == -0.5 for x in fl[-4:])


# --------------------------------------------------------------------------------------------- 5. M3 Entropy

def test_m3_entropy_thought_mask_sums_and_finish():
    """Exact kept-set Shannon entropy H(pi_S) split into thought vs answer tokens, weighted across micro-batches."""
    OPEN, CLOSE, TURN = 100, 101, 102
    # ids: [10, OPEN(1), 20(2), 21(3), CLOSE(4), 30(5), 31(6), TURN(7)]
    # Positions t predicting ids[t+1]:
    #   t=1 (OPEN) -> in_t=True (predicts 20, inside thought)
    #   t=2 (20)   -> in_t=True (predicts 21, inside thought)
    #   t=3 (21)   -> in_t=True (predicts CLOSE, end of thought)
    #   t=4 (CLOSE)-> in_t=False (predicts 30, answer!)
    #   t=5 (30)   -> in_t=False (predicts 31, answer!)
    ids = torch.tensor([10, OPEN, 20, 21, CLOSE, 30, 31, TURN])
    t = torch.tensor([1, 2, 3, 4, 5])
    mask = entropy_stats.thought_mask(ids, t, OPEN, CLOSE, TURN)
    assert mask.tolist() == [True, True, True, False, False]
    assert entropy_stats.thought_mask(ids, t, None, CLOSE) is None

    # Micro-batch 1: 3 thought tokens with uniform-over-4 kept set (H = ln 4), 2 answer tokens with 1-hot kept set (H = 0)
    lp_u4 = [math.log(0.25)] * 4 + [float("-inf")]
    lp_1h = [0.0] + [float("-inf")] * 4
    head1 = torch.tensor([lp_u4, lp_u4, lp_u4, lp_1h, lp_1h], dtype=torch.float32)
    in_s1 = torch.isfinite(head1)
    s1 = entropy_stats.sums(head1, in_s1, mask)
    assert s1["verl_ext/m3/all/n"] == 5.0 and s1["verl_ext/m3/all/h"] == pytest.approx(3 * math.log(4))
    assert s1["verl_ext/m3/thought/n"] == 3.0 and s1["verl_ext/m3/thought/h"] == pytest.approx(3 * math.log(4))
    assert s1["verl_ext/m3/ans/n"] == 2.0 and s1["verl_ext/m3/ans/h"] == pytest.approx(0.0)

    # Micro-batch 2: 2 answer tokens with uniform-over-2 kept set (H = ln 2)
    lp_u2 = [math.log(0.5), math.log(0.5)] + [float("-inf")] * 3
    head2 = torch.tensor([lp_u2, lp_u2], dtype=torch.float32)
    s2 = entropy_stats.sums(head2, torch.isfinite(head2), torch.tensor([False, False]))

    # Reduce across both micro-batches (list of values per key, as T8 receives)
    actor_metrics = {f"actor/{k}": [s1[k]] + ([s2[k]] if k in s2 else []) for k in s1}
    actor_metrics["actor/other"] = [1.0]
    done = entropy_stats.finish(actor_metrics)
    assert "actor/other" in actor_metrics and not any("m3/" in k for k in actor_metrics)
    assert done["verl_ext/entropy/thought"] == pytest.approx(math.log(4))
    assert done["verl_ext/entropy/ans"] == pytest.approx(0.5 * math.log(2))           # (0 + 0 + ln2 + ln2) / 4
    assert done["verl_ext/entropy/all"] == pytest.approx((3 * math.log(4) + 2 * math.log(2)) / 7)
    assert done["verl_ext/entropy/thought_share"] == pytest.approx(3 / 7)

    # kept_step.m3_metrics gates on verl_ext_step (matching m1_metrics) and emits SUM Metrics when set
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from training.verl_ext.ops import kept_step

    row = kept_step.Row(ids=ids, t=t, src=t, in_s=in_s1)
    mb = TensorDict({}, batch_size=[1])
    assert kept_step.m3_metrics(mb, row, head1) == {}
    tu.assign_non_tensor_data(mb, "verl_ext_step", 1)
    tu.assign_non_tensor_data(mb, "verl_ext_thought_ids", (OPEN, CLOSE, TURN))
    got_m3 = kept_step.m3_metrics(mb, row, head1)
    assert set(got_m3) == set(s1)
    assert got_m3["verl_ext/m3/thought/h"].aggregate() == pytest.approx(3 * math.log(4))
    assert got_m3["verl_ext/m3/ans/n"].aggregate() == 2.0


# --------------------------------------------------------------------------------------------- 6. QA Fixes #1 & #2

def test_links_alive_requires_any_link_not_all(monkeypatch, fake_ssh):
    """QA fix #1: Links.alive() stays True while at least one link is alive, False only when all links die."""
    monkeypatch.setattr(sandbox.Tunnel, "answers", lambda self: True)
    links = sandbox.Links("qa-links", 3)
    try:
        links.ensure()
        assert links.alive() is True
        # Kill 1 of 3 links -> still alive!
        fake_ssh.started[0].code = 255
        assert links.alive() is True
        # Kill 2nd of 3 links -> still alive!
        fake_ssh.started[1].code = 255
        assert links.alive() is True
        # Kill last link -> now dead!
        fake_ssh.started[2].code = 255
        assert links.alive() is False
    finally:
        links.close()


def test_images_evict_reads_free_disk_once_plus_only_after_successful_rmi(tmp_path):
    """QA fix #2: evict() does not re-SSH free_disk(True) for every skipped in-use/recent image."""
    d = FakeDocker(have={"img/u1", "img/u2", "img/recent", "img/old1", "img/old2"}, disk_gb=100.0, gb=10.0)
    d.used = {"img/u1", "img/u2"}
    calls = []

    async def counting_free_disk(fresh=False):
        calls.append(fresh)
        return d.disk

    im = images.Images(lambda t: f"img/{t}", ["a"], d, counting_free_disk, tmp_path / "images.json",
                       1, 1, 100.0, 1, keep_s=60.0, pull_gb=15.0, retry_waits_s=(0,))
    old = time.time() - 3600
    images.Record(tmp_path / "images.json").update(lambda r: r.update({
        "img/u1": old - 40, "img/u2": old - 30, "img/recent": time.time(),
        "img/old1": old - 20, "img/old2": old - 10,
    }))

    # Case A: need 120 GB (starts at 100, each rmi frees 10 -> must skip u1, u2, recent, then rmi old1 & old2)
    asyncio.run(im.evict(120.0))
    assert "img/old1" not in d.have and "img/old2" not in d.have and d.disk == 120.0
    # Exactly 3 calls: 1 initial + 2 after the 2 successful rmi calls (NOT 5+ for skipped images!)
    assert calls == [True, True, True]

    # Case B: only in-use & recent left -> 0 rmi succeed -> exactly 1 initial free_disk(True) call!
    calls.clear()
    asyncio.run(im.evict(200.0))
    assert calls == [True]


# --------------------------------------------------------------------------------------------- 7. Config & Agent

def test_e4b_c420_maxrl_config_and_agent_folder():
    """e4b_c420_maxrl composes, passes verl + try_rloo validation, and matches every agreed setting."""
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    cfg = compose(config_name="e4b_c420_maxrl")
    OmegaConf.to_container(cfg, resolve=True)
    validate_config(config=cfg, use_reference_policy=need_reference_policy(cfg), use_critic=need_critic(cfg))
    trainer_patches.check_try_rloo(cfg)

    assert cfg.trainer.experiment_name == "e4b_c420_maxrl"
    assert cfg.trainer.total_training_steps == 80
    assert cfg.data.train_batch_size == 32
    assert cfg.actor_rollout_ref.actor.optim.lr == pytest.approx(1.0e-5)
    assert cfg.actor_rollout_ref.actor.optim.lr_scheduler_type == "cosine"
    assert cfg.actor_rollout_ref.actor.optim.min_lr_ratio == pytest.approx(0.2)
    assert cfg.actor_rollout_ref.actor.loss_agg_mode == "seq-mean-token-sum-norm"
    assert cfg.actor_rollout_ref.actor.loss_scale_factor == 4096
    assert cfg.algorithm.filter_groups.enable is True and cfg.algorithm.filter_groups.metric == "signal"
    assert cfg.trainer.v1.sampler.sampler_kwargs.max_rubric_groups == 8

    rw = cfg.ext.reward
    assert rw.outcome == "at_cut"
    assert rw.mix_estimator == "maxrl" and rw.maxrl_scale == pytest.approx(0.25)
    assert rw.rubric_size == pytest.approx(0.8) and rw.rubric_mode == "genuine"
    assert rw.max_rubric_groups == 8
    assert rw.repeat_call_penalty == 0.0 and rw.inverted_read_penalty == pytest.approx(0.5)
    assert rw.mask_failed_edits is True and rw.mask_failed_edits_tries == "solved"
    assert rw.failed_edit_retry_penalty == pytest.approx(0.5) and rw.failed_edit_zero_cap is True
    assert cfg.ext.harness.call_budget_stop is True

    agent_dir = ROOT / cfg.ext.harness.base_agent
    assert cfg.ext.harness.base_agent == "agents/rl_start_e4b_c420_c32"
    eval_cfg = yaml.safe_load((agent_dir / "eval_config.yaml").read_text())
    assert eval_cfg["evaluation"]["max_tool_calls"] == 32
    assert rows_mod.agent_sampling(agent_dir) == {
        "temperature": cfg.actor_rollout_ref.rollout.temperature,
        "top_k": cfg.actor_rollout_ref.rollout.top_k,
        "top_p": cfg.actor_rollout_ref.rollout.top_p,
    }
    adapter = json.loads((agent_dir / "adapters/main_lora/adapter_config.json").read_text())
    assert (adapter["r"], adapter["lora_alpha"]) == (64, 128)

    # TaskDeck loads train_v4_blocks cleanly: train_v4_rest (1,835) first, then train_small_v4 (1,100)
    from training.verl_ext.deck import TaskDeck
    d = TaskDeck(cfg.data.train_files, config=cfg.data)
    rest = set((ROOT / "tasks/test_v5_lists/train_v4_rest.ids").read_text().split())
    small = set((ROOT / "tasks/test_v5_lists/train_small_v4.ids").read_text().split())
    assert len(d.tasks) == 2935 and len(rest) == 1835 and len(small) == 1100
    assert set(d.tasks[:1835]) == rest and set(d.tasks[1835:]) == small
