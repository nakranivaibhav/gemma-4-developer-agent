"""The failed-edit mask (ext.reward.mask_failed_edits, rows.py doc) on run 9's step 14, the slice
test_agent_loop_replay.py uses: with the rule on, no token of a reply whose edit_file call the tool refused is
trained, every other call trains exactly the tokens it trained before, and a try without a refused edit gives the
same rows. Each call gets a policy version of its own here, so a row's trained tokens name their call."""
from __future__ import annotations

import copy
import dataclasses
from collections import Counter

import pytest
import yaml

from training.rl import reward
from training.verl_ext import rows as rows_mod
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_agent_loop_replay import step14  # noqa: F401  (the fixture)

RUN_FILE = ROOT / "training/verl_ext/config/e4b_async_v1.yaml"
OWN = ("off_context_masked", "incomplete_masked", "not_in_s_masked")      # the masks the row builder had already


def numbered(calls: list[dict]) -> list[dict]:
    """A copy with policy version 1000 + k on every token of call k."""
    calls = copy.deepcopy(calls)
    for k, c in enumerate(calls):
        c["versions"] = [[1000 + k, len(c["completion_ids"])]]
    return calls


def per_call(t: rows_mod.Try) -> Counter:
    """Trained tokens of a try by call index."""
    return Counter(v - 1000 for r in t.rows for v, m in zip(r.versions, r.response_mask) if m)


def tries(d: dict):
    """(ledger row, calls, the try with the rule off, with it on, its edits) for every try of the slice."""
    on = dataclasses.replace(d["rules"], mask_failed_edits=True)
    for row in d["rows"]:
        calls = numbered(d["cap"].get(f"{row['run_id']}/{row['id']}", []))
        a, b = rows_mod.build(row, calls, d["rules"]), rows_mod.build(row, calls, on)
        ed = None
        if calls and not any("error" in c for c in calls):
            ed = reward.edits(calls, on.tool_call_id, on.tool_response_id, on.decode)
        yield row, calls, a, b, ed


def test_the_rule_is_off_unless_the_run_file_turns_it_on():
    assert rows_mod.Rules.__dataclass_fields__["mask_failed_edits"].default is False
    assert yaml.safe_load(RUN_FILE.read_text())["ext"]["reward"]["mask_failed_edits"] is True


def test_from_verl_config_reads_the_run_files_key():
    from transformers import AutoTokenizer

    from training.verl_ext.tests.test_compose import compose
    cfg = compose()
    model = ROOT / cfg.actor_rollout_ref.model.path
    if not model.exists():
        pytest.skip(f"{model} is not on this machine")
    tok = AutoTokenizer.from_pretrained(model)
    r = rows_mod.Rules.from_verl_config(cfg, tok, ROOT)
    assert r.mask_failed_edits and tok.convert_ids_to_tokens(r.tool_response_id) == "<|tool_response>"
    assert not rows_mod.Rules.from_verl_config(compose(["ext.reward.mask_failed_edits=false"]), tok, ROOT).mask_failed_edits
    from omegaconf import OmegaConf, open_dict
    cfg = compose()
    with open_dict(cfg):
        del cfg.ext.reward["mask_failed_edits"]             # a run file from before 2026-11-18
    assert not rows_mod.Rules.from_verl_config(cfg, tok, ROOT).mask_failed_edits
    # which tries: all (the run file's value, and a run file without the key) or solved; anything else is refused
    assert r.mask_failed_edits_tries == "all" == rows_mod.Rules.from_verl_config(cfg, tok, ROOT).mask_failed_edits_tries
    solved = rows_mod.Rules.from_verl_config(compose(["ext.reward.mask_failed_edits_tries=solved"]), tok, ROOT)
    assert solved.mask_failed_edits and solved.mask_failed_edits_tries == "solved"
    with pytest.raises(ValueError, match="all or solved"):
        rows_mod.Rules.from_verl_config(compose(["ext.reward.mask_failed_edits_tries=failed"]), tok, ROOT)


def test_only_the_refused_edits_tokens_leave_the_loss(step14):
    seen = Counter()
    for row, calls, a, b, ed in tries(step14):
        rid = f"{row['run_id']}/{row['id']}"
        if ed is None:
            assert a.exclude and b.exclude == a.exclude, rid
            continue
        want = dict(edit_calls=len(ed.calls), failed_edit_calls=len(ed.failed), edit_replies_unread=len(ed.unread),
                    first_edit_call=ed.calls[0] + 1 if ed.calls else 0,
                    first_applied_edit_call=ed.applied[0] + 1 if ed.applied else 0)
        for t in (a, b):                                    # counted with the rule off and for a try left out
            assert {k: t.stats[k] for k in want} == want, rid
        assert set(ed.failed) | set(ed.applied) | set(ed.unread) <= set(ed.calls)
        assert not set(ed.failed) & set(ed.applied) and not set(ed.failed) & set(ed.unread)
        if a.exclude:                                       # left out before the masks: the rule changes nothing
            assert b.exclude == a.exclude and not b.rows, rid
            continue
        assert "failed_edit_masked" not in a.stats
        pa, pb = per_call(a), per_call(b)
        failed = set(ed.failed)
        assert not failed & set(pb), f"{rid}: a refused edit's reply is trained"
        assert {k: n for k, n in pa.items() if k not in failed} == dict(pb), f"{rid}: another call's tokens changed"
        # what the rule masked = the refused replies' tokens the row builder had not masked itself
        own = sum(a.stats[k] - b.stats[k] for k in OWN)
        assert own >= 0 and sum(pa[k] for k in failed) == b.stats["failed_edit_masked"] - own, rid
        assert b.stats["failed_edit_masked"] <= sum(len(calls[k]["completion_ids"]) for k in failed)
        if not failed:
            assert b.stats["failed_edit_masked"] == 0 and b.exclude is None and len(a.rows) == len(b.rows), rid
            for x, y in zip(a.rows, b.rows):
                assert x.ids == y.ids and x.response_mask == y.response_mask and x.back == y.back, rid
                assert x.response_logprobs == y.response_logprobs and x.versions == y.versions, rid
                assert str(x.floor) == str(y.floor), rid
            seen["tries_without"] += 1
        else:
            assert b.exclude in (None, "nothing_to_train"), rid
            assert b.reward == a.reward and b.solved == a.solved            # the reward is the outcome, untouched
            seen["tries_with"] += 1
            seen["solved_with"] += a.solved
            seen["masked"] += b.stats["failed_edit_masked"]
        seen["trained_off"] += sum(pa.values())
    assert seen["tries_with"] and seen["tries_without"] and seen["masked"], seen
    print(dict(seen))


def test_a_try_left_out_still_counts_its_edits(step14):
    """too_long_for_training is decided after the edits are counted; the counts reach rows.json through stats."""
    d = step14
    short = dataclasses.replace(d["rules"], mask_failed_edits=True, max_train_tokens=64)
    n = 0
    for row in d["rows"]:
        calls = d["cap"].get(f"{row['run_id']}/{row['id']}", [])
        if not calls or any("error" in c for c in calls):
            continue
        t = rows_mod.build(row, calls, short)
        if t.exclude == "too_long_for_training":
            ed = reward.edits(calls, short.tool_call_id, short.tool_response_id, short.decode)
            assert t.stats["edit_calls"] == len(ed.calls) and t.stats["failed_edit_calls"] == len(ed.failed)
            n += bool(ed.calls)
    assert n


def test_a_try_of_refused_edits_only_sends_its_reward_row(step14):
    """Every call of a try counted as a refused edit: nothing is left to train, the try keeps its reward row."""
    d = step14
    on = dataclasses.replace(d["rules"], mask_failed_edits=True)
    row = next(r for r in d["rows"] if not rows_mod.build(r, d["cap"][f"{r['run_id']}/{r['id']}"], d["rules"]).exclude)
    calls = d["cap"][f"{row['run_id']}/{row['id']}"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(reward, "edits", lambda calls, *a: reward.Edits(calls=tuple(range(len(calls))),
                                                                    failed=tuple(range(len(calls)))))
        t = rows_mod.build(row, calls, on)
    assert t.exclude == "nothing_to_train" and t.exclude in rows_mod.COUNTED and not t.rows
    assert t.stats["failed_edit_masked"] > 0 and t.reward == rows_mod.build(row, calls, d["rules"]).reward


def test_solved_only_masks_a_solved_try_and_leaves_a_failed_one(step14):
    """mask_failed_edits_tries solved: a solved try gives the rows of the rule on, a failed try the rows of the rule
    off (its refused edits train, with the try's advantage)."""
    d, seen = step14, Counter()
    only = dataclasses.replace(d["rules"], mask_failed_edits=True, mask_failed_edits_tries="solved")
    for row, calls, a, b, ed in tries(d):
        c = rows_mod.build(row, calls, only)
        want = b if c.solved else a
        assert c.exclude == want.exclude and c.reward == a.reward == b.reward, row["id"]
        assert per_call(c) == per_call(want), row["id"]
        assert [(r.prompt_ids, r.response_ids, r.response_mask) for r in c.rows] == \
               [(r.prompt_ids, r.response_ids, r.response_mask) for r in want.rows], row["id"]
        assert c.stats.get("failed_edit_masked", 0) == (b.stats.get("failed_edit_masked", 0) if c.solved else 0), row["id"]
        if ed is not None and ed.failed and not a.exclude:
            seen["solved, refused edit" if c.solved else "failed, refused edit"] += 1
            if not c.solved:                                  # the refused replies are trained again
                assert all(per_call(c)[k] == per_call(a)[k] for k in ed.failed), row["id"]
    assert seen["solved, refused edit"] and seen["failed, refused edit"], seen       # the slice shows both sides

