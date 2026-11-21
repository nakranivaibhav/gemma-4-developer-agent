"""The blind-retry penalty (ext.reward.failed_edit_retry_penalty, rows.py doc; the rule itself: reward.blind_retries,
training/rl/tests/test_failed_edits.py) on run 9's step 14, the slice test_agent_loop_replay.py uses. With the
penalty on, under each mask setting: a blind retry's reply is trained and every trained token of it carries the floor
-penalty; no other token's training or floor changes; the try's reward and outcome are untouched. Then the whole
decision, per kind of reply, through the trainer's own advantage function (ops/advantage.py try_advantages).
The slice holds blind retries in failed and in solved tries (21 and 5 tries); a second pass declares every refused
edit of a try without one a blind retry, which adds solved tries whose mask would have taken the reply. Each call
gets a policy version of its own, so a trained token names its call.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_failed_edit_retry.py -q
"""
from __future__ import annotations

import dataclasses
import math
from collections import Counter, defaultdict

import pytest
import torch
import yaml

from training.rl import advantage, reward
from training.verl_ext import rows as rows_mod
from training.verl_ext.ops.advantage import try_advantages
from training.verl_ext.tests.conftest import CONFIG, ROOT
from training.verl_ext.tests.test_agent_loop_replay import step14  # noqa: F401  (the fixture)
from training.verl_ext.tests.test_failed_edit_mask import numbered, per_call

P = 0.5
MASKS = {"off": dict(mask_failed_edits=False), "all": dict(mask_failed_edits=True, mask_failed_edits_tries="all"),
         "solved": dict(mask_failed_edits=True, mask_failed_edits_tries="solved")}
V2 = dict(MASKS["solved"], failed_edit_retry_penalty=P)          # e4b_async_v2's reward rules


def floors_per_call(t: rows_mod.Try) -> dict:
    """{call: Counter of the floors on its trained tokens} (nan as None)."""
    out = defaultdict(Counter)
    for r in t.rows:
        for v, m, f in zip(r.versions, r.response_mask, r.floor):
            if m:
                out[v - 1000][None if math.isnan(f) else f] += 1
    return dict(out)


def slice_tries(d: dict):
    """(ledger row, numbered calls, edits, blind retries) of every try of the slice whose calls are whole."""
    r = d["rules"]
    for row in d["rows"]:
        calls = numbered(d["cap"].get(f"{row['run_id']}/{row['id']}", []))
        if not calls or any("error" in c for c in calls):
            continue
        yield (row, calls, reward.edits(calls, r.tool_call_id, r.tool_response_id, r.decode),
               reward.blind_retries(calls, r.tool_call_id, r.tool_response_id, r.decode))


def declare_retries(mp):
    """In a try with no blind retry of its own, every refused edit counts as one."""
    real = reward.blind_retries

    def fake(calls, tool_call_id, tool_response_id, decode):
        got = real(calls, tool_call_id, tool_response_id, decode)
        return got or reward.edits(calls, tool_call_id, tool_response_id, decode).failed
    mp.setattr(reward, "blind_retries", fake)


# ---- the config keys ----

def test_off_unless_a_run_file_turns_it_on():
    assert rows_mod.Rules.__dataclass_fields__["failed_edit_retry_penalty"].default == 0.0
    v1 = yaml.safe_load((CONFIG / "e4b_async_v1.yaml").read_text())["ext"]["reward"]
    v2 = yaml.safe_load((CONFIG / "e4b_async_v2.yaml").read_text())["ext"]["reward"]
    assert v1["failed_edit_retry_penalty"] == 0 and v1["mask_failed_edits_tries"] == "all"
    assert v2["failed_edit_retry_penalty"] == P and v2["mask_failed_edits_tries"] == "solved"


def test_from_verl_config_reads_the_key():
    from omegaconf import open_dict
    from transformers import AutoTokenizer

    from training.verl_ext.tests.test_compose import compose
    cfg = compose()
    model = ROOT / cfg.actor_rollout_ref.model.path
    if not model.exists():
        pytest.skip(f"{model} is not on this machine")
    tok = AutoTokenizer.from_pretrained(model)
    assert rows_mod.Rules.from_verl_config(cfg, tok, ROOT).failed_edit_retry_penalty == 0.0
    on = rows_mod.Rules.from_verl_config(compose(["ext.reward.failed_edit_retry_penalty=0.3"]), tok, ROOT)
    assert on.failed_edit_retry_penalty == 0.3 and on.mask_failed_edits_tries == "all"
    with open_dict(cfg):
        del cfg.ext.reward["failed_edit_retry_penalty"]          # a run file from before 2026-11-19
    assert rows_mod.Rules.from_verl_config(cfg, tok, ROOT).failed_edit_retry_penalty == 0.0
    for bad in ("-0.5", "nan", "inf", "half"):
        with pytest.raises(ValueError, match="failed_edit_retry_penalty"):
            rows_mod.Rules.from_verl_config(compose([f"ext.reward.failed_edit_retry_penalty={bad}"]), tok, ROOT)
    v2 = rows_mod.Rules.from_verl_config(compose(config_name="e4b_async_v2"), tok, ROOT)
    assert (v2.mask_failed_edits, v2.mask_failed_edits_tries, v2.failed_edit_retry_penalty, v2.outcome) == \
           (True, "solved", P, "at_cut")
    assert (v2.nudge_mode, v2.nudge_penalty) == ("turn", 0.5) and v2.think_cap is not None


def test_v2_is_v1_with_the_next_runs_settings_and_nothing_else():
    """e4b_async_v2.yaml is a file of its own: composed, it must equal e4b_async_v1 with these overrides, key for key.
    The first eight are e4b_small2's launch settings (runs/rl/e4b_small2/run.sh); the next three are the changes.
    `later` are keys only v2 has, added after e4b_small3 and all off in the file: the failed-group rubric and the
    zero cap on refused edits (2026-11-20), and the repeated-call floor (2026-11-21)."""
    from omegaconf import OmegaConf

    from training.verl_ext.tests.test_compose import compose, leaves
    same_as_small2 = ["topology=separate_5p2", "sandbox=vast_dock", "tasks=train_small_v4",
                      "trainer.experiment_name=e4b_small3", "trainer.default_local_dir=runs/rl/e4b_small3",
                      "data.train_batch_size=16", "actor_rollout_ref.actor.ppo_mini_batch_size=16",
                      "ext.reward.outcome=at_cut"]
    changed = ["actor_rollout_ref.actor.optim.lr=1.0e-5", "ext.reward.mask_failed_edits_tries=solved",
               "ext.reward.failed_edit_retry_penalty=0.5"]
    v2 = compose(config_name="e4b_async_v2")
    later = ["+ext.reward.rubric_size=0.0", "+ext.reward.rubric_lists=runs/rl/rubric/todo_all_opus.jsonl",
             "+ext.reward.rubric_judge=training/rl/rubric/neon_low_schema.yaml",
             "+ext.reward.failed_edit_zero_cap=false", "+ext.reward.repeat_call_penalty=0.0"]
    want = compose(same_as_small2 + changed + later)
    assert dict(leaves(OmegaConf.to_container(v2, resolve=True))) == dict(leaves(OmegaConf.to_container(want, resolve=True)))
    actor = v2.actor_rollout_ref.actor
    assert actor.optim.lr == 1e-5 and actor.optim.lr_scheduler_type == "constant" and actor.optim.clip_grad == 1.0
    assert not actor.use_kl_loss and actor.entropy_coeff == 0 and v2.algorithm.adv_estimator == "try_rloo"
    assert v2.ext.harness.call_budget_stop is True and v2.ext.harness.base_agent == "agents/rl_start_e4b_sft50"
    assert v2.actor_rollout_ref.rollout.n == 8 and v2.data.train_batch_size == 16


# ---- the rows ----

@pytest.mark.parametrize("mask,declared", [("off", False), ("all", False), ("solved", False), ("solved", True)])
def test_only_the_blind_retries_change(step14, mask, declared):
    d, seen = step14, Counter()
    base = dataclasses.replace(d["rules"], **MASKS[mask])
    pen = dataclasses.replace(base, failed_edit_retry_penalty=P)
    plain = dataclasses.replace(d["rules"], mask_failed_edits=False)            # no mask, no penalty
    with pytest.MonkeyPatch.context() as mp:
        if declared:
            declare_retries(mp)
        for row, calls, ed, _ in slice_tries(d):
            rid = f"{row['run_id']}/{row['id']}"
            retries = set(reward.blind_retries(calls, pen.tool_call_id, pen.tool_response_id, pen.decode))
            a, b, c = rows_mod.build(row, calls, base), rows_mod.build(row, calls, pen), rows_mod.build(row, calls, plain)
            assert retries <= set(ed.failed), rid
            assert a.stats["blind_retry_calls"] == b.stats["blind_retry_calls"] == len(retries), rid    # counted off too
            assert "blind_retry_floored" not in a.stats, rid
            assert (b.reward, b.solved) == (a.reward, a.solved) == (c.reward, c.solved), rid       # the reward is untouched
            if c.exclude:                                    # left out before the rules: nothing changes
                assert a.exclude == b.exclude == c.exclude and not b.rows, rid
                continue
            pa, pb, pc = per_call(a), per_call(b), per_call(c)
            fa, fb, fc = floors_per_call(a), floors_per_call(b), floors_per_call(c)
            for k in range(len(calls)):
                if k in retries:
                    # never masked: trained as with no mask at all, every trained token at the floor
                    assert pb[k] == pc[k], f"{rid} call {k}: a blind retry's trained tokens"
                    assert fb.get(k, {}) == ({-P: pc[k]} if pc[k] else {}), f"{rid} call {k}: its floors"
                    assert None in fc.get(k, {None: 0}) and len(fc.get(k, {None: 0})) == 1, rid     # it had no floor
                else:
                    assert pb[k] == pa[k] and fb.get(k) == fa.get(k), f"{rid} call {k}: another call changed"
            assert b.stats.get("blind_retry_floored", 0) == sum(pc[k] for k in retries), rid
            masked = [k for k in ed.failed if k not in retries and MASKS[mask]["mask_failed_edits"]
                      and (mask == "all" or b.solved)]
            assert not set(masked) & set(pb), f"{rid}: a masked refused edit is trained"
            assert b.exclude in ((None,) if sum(pb.values()) else ("nothing_to_train",)), rid
            if not retries:                                  # the penalty changes nothing for this try
                assert a.exclude == b.exclude and len(a.rows) == len(b.rows), rid
                for x, y in zip(a.rows, b.rows):
                    assert (x.ids, x.response_mask, x.back, x.versions) == (y.ids, y.response_mask, y.back, y.versions)
                    assert x.response_logprobs == y.response_logprobs and str(x.floor) == str(y.floor), rid
            else:
                seen["solved try" if b.solved else "failed try"] += 1
                seen["floored tokens"] += b.stats["blind_retry_floored"]
                seen["tokens the mask would have taken"] += sum(pc[k] - pa[k] for k in retries)
            seen["nudged calls"] += len(b.rollout.nudge_turns)
    assert seen["failed try"] and seen["solved try"] and seen["floored tokens"] and seen["nudged calls"], seen
    assert bool(seen["tokens the mask would have taken"]) == (mask != "off"), seen
    print(mask, declared, dict(seen))


def test_a_try_of_blind_retries_only_trains_at_the_floor(step14):
    """Every call counted as a refused edit and a blind retry: with the mask alone nothing is left to train; with
    the penalty every trained token is one of theirs, at the floor."""
    d = step14
    row, calls, _, _ = next(x for x in slice_tries(d) if not rows_mod.build(x[0], x[1], d["rules"]).exclude)
    every = tuple(range(len(calls)))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(reward, "edits", lambda calls, *a: reward.Edits(calls=every, failed=every))
        mp.setattr(reward, "blind_retries", lambda calls, *a: every)
        off = rows_mod.build(row, calls, dataclasses.replace(d["rules"], **MASKS["all"]))
        on = rows_mod.build(row, calls, dataclasses.replace(d["rules"], **MASKS["all"], failed_edit_retry_penalty=P))
    assert off.exclude == "nothing_to_train" and on.exclude is None and on.reward == off.reward
    assert on.stats["failed_edit_masked"] == 0 and on.stats["blind_retry_floored"] == on.stats["trained_tokens"] > 0
    assert all(f == -P for r in on.rows for f, m in zip(r.floor, r.response_mask) if m)


# ---- the decision, through the trainer's advantage ----

def kinds(t: rows_mod.Try, ed: reward.Edits, retries: set, channel_id: int) -> dict:
    """{(call, position in the call): kind} for the sampled tokens of a try, by the rule's own words."""
    out = {}
    for k, c in enumerate(t.rollout.calls):
        start = reward.answer_start(c["completion_ids"], channel_id)
        for x in range(len(c["completion_ids"])):
            out[k, x] = ("blind retry" if k in retries else "refused edit" if k in ed.failed else
                         "nudged answer" if k in t.rollout.nudge_turns and x >= start else "other")
    return out


@pytest.mark.parametrize("declared", [False, True], ids=["as sampled", "retries declared"])
def test_each_kind_of_reply_gets_its_advantage(step14, declared):
    """e4b_async_v2's rules on every group of the slice, rows -> try_advantages (what patch T7 runs):
        blind retry                    min(the try's advantage, -0.5), solved or failed
        refused edit, not a retry      solved try: not trained (advantage 0); failed try: the try's advantage
        nudged answer (turn mode)      min(the try's advantage, -nudge_penalty), as before
        every other trained token      the try's advantage
    and the try's advantage is RLOO over its group's rewards, which the penalty does not touch."""
    d, seen = step14, Counter()
    rules = dataclasses.replace(d["rules"], **V2)
    base = d["rules"]                                                 # run 9's rules: no mask, no penalty
    with pytest.MonkeyPatch.context() as mp:
        if declared:
            declare_retries(mp)
        built = []
        for row, calls, ed, _ in slice_tries(d):
            retries = set(reward.blind_retries(calls, rules.tool_call_id, rules.tool_response_id, rules.decode))
            t = rows_mod.build(row, calls, rules)
            assert t.reward == rows_mod.build(row, calls, base).reward
            if t.exclude is None:
                built.append((t, ed, retries))
    groups = sorted({t.rollout.task for t, _, _ in built})
    keys, rewards, solved, where, R = [], [], [], [], max(len(r.response_ids) for t, _, _ in built for r in t.rows)
    for n, (t, ed, retries) in enumerate(built):
        for i, r in enumerate(t.rows):
            keys.append(f"g{groups.index(t.rollout.task)}_{n}_{i}")
            rewards.append(t.reward)
            solved.append(t.solved)
            where.append((n, r))
    floors, mask = torch.full((len(keys), R), math.nan), torch.zeros(len(keys), R, dtype=torch.long)
    for j, (_, r) in enumerate(where):
        floors[j, :len(r.floor)] = torch.tensor(r.floor)
        mask[j, :len(r.response_mask)] = torch.tensor(r.response_mask)
    adv, counts = try_advantages(keys, rewards, solved, floors, mask, min_group_size=2, outcome_mixed_only=True)
    # the try's advantage, on its own: RLOO per group over the tries built, 0 for a group not mixed by outcome
    own = advantage.compute([t.reward for t, _, _ in built], [t.rollout.task for t, _, _ in built], "rloo",
                            min_group_size=2)
    won, size = Counter(t.rollout.task for t, _, _ in built if t.solved), Counter(t.rollout.task for t, _, _ in built)
    own = [a if 0 < won[t.rollout.task] < size[t.rollout.task] else 0.0 for a, (t, _, _) in zip(own, built)]
    trained = defaultdict(set)
    for j, (n, r) in enumerate(where):
        t, ed, retries = built[n]
        kind = kinds(t, ed, retries, rules.channel_id)
        a = torch.tensor(own[n], dtype=torch.float32)
        for i, (v, m) in enumerate(zip(r.versions, r.response_mask)):
            got = float(adv[j, i])
            if not m:
                assert got == 0.0
                continue
            k = v - 1000
            trained[n].add(k)
            ks = {kind[k, x] for x in range(len(t.rollout.calls[k]["completion_ids"]))}
            side = "solved" if t.solved else "failed"
            if "blind retry" in ks:
                assert got == float(torch.minimum(a, torch.tensor(-P))), (keys[j], i)
                seen[f"blind retry, {side}"] += 1
            elif "refused edit" in ks:
                assert not t.solved and got == float(a), (keys[j], i)       # a solved try's is masked: never here
                seen[f"refused edit, {side}"] += 1
            elif "nudged answer" in ks and math.isfinite(r.floor[i]):
                assert got == float(torch.minimum(a, torch.tensor(-rules.nudge_penalty))), (keys[j], i)
                seen[f"nudged answer, {side}"] += 1
            else:
                assert got == float(a) and math.isnan(r.floor[i]), (keys[j], i)
                seen[f"other, {side}"] += 1
    for n, (t, ed, retries) in enumerate(built):                     # a solved try's first refusals: no trained token
        if t.solved:
            assert not (set(ed.failed) - retries) & trained[n]
            seen["refused edit masked, solved"] += len(set(ed.failed) - retries)
    assert counts["floored_tokens"] == sum(v for k, v in seen.items() if k.startswith(("blind", "nudged")))
    need = ["blind retry, solved", "blind retry, failed", "nudged answer, failed", "other, solved", "other, failed"]
    need += [] if declared else ["refused edit, failed", "refused edit masked, solved"]
    assert all(seen[k] for k in need), seen
    # the sizes: a solved try with a positive advantage has its blind retry pushed down to -P; a failed try whose
    # advantage is below -P keeps it there (the harsher of the two)
    down = [own[n] for n, (t, _, r) in enumerate(built) if r and t.solved and own[n] > 0]
    harsher = [own[n] for n, (t, _, r) in enumerate(built) if r and not t.solved and own[n] < -P]
    assert down and harsher, (down, harsher)
    print(declared, dict(seen), counts)


# ---- the zero cap on refused edits that still train (ext.reward.failed_edit_zero_cap) ----

def test_zero_cap_is_off_unless_a_run_file_turns_it_on():
    from transformers import AutoTokenizer

    from training.verl_ext.tests.test_compose import compose
    assert rows_mod.Rules.__dataclass_fields__["failed_edit_zero_cap"].default is False
    assert yaml.safe_load((CONFIG / "e4b_async_v2.yaml").read_text())["ext"]["reward"]["failed_edit_zero_cap"] is False
    cfg = compose()                                              # e4b_async_v1: a run file without the key
    model = ROOT / cfg.actor_rollout_ref.model.path
    if not model.exists():
        pytest.skip(f"{model} is not on this machine")
    tok = AutoTokenizer.from_pretrained(model)
    assert rows_mod.Rules.from_verl_config(cfg, tok, ROOT).failed_edit_zero_cap is False
    on = compose(["ext.reward.failed_edit_zero_cap=true"], config_name="e4b_async_v2")
    assert rows_mod.Rules.from_verl_config(on, tok, ROOT).failed_edit_zero_cap is True


def test_zero_cap_floors_only_the_refused_edits_that_train(step14):
    """With e4b_small3's rules (mask in solved tries, blind-retry penalty), the cap changes one thing: a refused edit
    of a FAILED try that is no blind retry gets the floor 0 on its trained tokens. What trains, the rewards, the
    blind retries' floors, the nudged replies' floors and every solved try stay as they are."""
    d, seen = step14, Counter()
    base = dataclasses.replace(d["rules"], **MASKS["solved"], failed_edit_retry_penalty=P)
    cap = dataclasses.replace(base, failed_edit_zero_cap=True)
    for row, calls, ed, _ in slice_tries(d):
        rid = f"{row['run_id']}/{row['id']}"
        retries = set(reward.blind_retries(calls, cap.tool_call_id, cap.tool_response_id, cap.decode))
        a, b = rows_mod.build(row, calls, base), rows_mod.build(row, calls, cap)
        assert (a.reward, a.solved, a.exclude) == (b.reward, b.solved, b.exclude), rid
        pa, pb, fa, fb = per_call(a), per_call(b), floors_per_call(a), floors_per_call(b)
        assert pa == pb, f"{rid}: the cap changed what trains"
        capped = [k for k in ed.failed if k not in retries and not b.solved and pb.get(k)]
        for k in range(len(calls)):
            if k in capped:
                assert None in fa[k] and len(fa[k]) == 1, f"{rid} call {k}: it had a floor before the cap"
                assert fb[k] == {0.0: pb[k]}, f"{rid} call {k}: a refused edit's floors"
            else:
                assert fb.get(k) == fa.get(k), f"{rid} call {k}: another call's floors changed"
        assert b.stats.get("failed_edit_capped", 0) == sum(pb[k] for k in capped), rid
        assert "failed_edit_capped" not in a.stats, rid
        seen["capped calls"] += len(capped)
        seen["solved tries with a refused edit"] += bool(b.solved and ed.failed)
        seen["tries"] += 1
    assert seen["capped calls"] and seen["solved tries with a refused edit"], dict(seen)
