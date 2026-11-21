"""The repeated-call floor (ext.reward.repeat_call_penalty, rows.py doc; the rule itself: reward.repeat_calls,
training/rl/tests/test_repeat_calls.py) on run 9's step 14, the slice test_failed_edit_retry.py uses, under
e4b_rubric1b's rules (mask in solved tries, blind-retry penalty, zero cap). With the floor on: a first repeat's
trained tokens carry min(their floor, 0), a later repeat's min(their floor, -penalty); no other token's training or
floor changes; the try's reward and outcome are untouched. A second pass declares every blind retry a first repeat
and every other refused edit a later one, so the floor meets the two rules that already floor a whole reply.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_repeat_call_floor.py -q
"""
from __future__ import annotations

import dataclasses
from collections import Counter

import pytest
import yaml

from training.rl import reward
from training.verl_ext import rows as rows_mod
from training.verl_ext.tests.conftest import CONFIG
from training.verl_ext.tests.test_agent_loop_replay import step14  # noqa: F401  (the fixture)
from training.verl_ext.tests.test_failed_edit_mask import per_call
from training.verl_ext.tests.test_failed_edit_retry import MASKS, P, floors_per_call, slice_tries

Q = 0.25                             # not the blind-retry penalty, so a floor names its rule


def declare_repeats(mp):
    real = reward.repeat_calls

    def fake(calls, tool_call_id, tool_response_id, decode):
        first, more = (set(x) for x in real(calls, tool_call_id, tool_response_id, decode))
        retries = set(reward.blind_retries(calls, tool_call_id, tool_response_id, decode))
        failed = set(reward.edits(calls, tool_call_id, tool_response_id, decode).failed)
        first |= retries - more
        more |= failed - first
        return tuple(sorted(first)), tuple(sorted(more))
    mp.setattr(reward, "repeat_calls", fake)


def test_off_unless_a_run_file_turns_it_on():
    assert rows_mod.Rules.__dataclass_fields__["repeat_call_penalty"].default == 0.0
    assert yaml.safe_load((CONFIG / "e4b_async_v2.yaml").read_text())["ext"]["reward"]["repeat_call_penalty"] == 0.0


def test_a_bad_penalty_is_refused():
    for bad in (-0.5, "x", float("nan")):
        with pytest.raises(ValueError, match="repeat_call_penalty"):
            rows_mod.Rules.build(None, ".", 65, joins=None, nudge_penalty=0.5, nudge_mode="turn", think={},
                                 sampling={}, max_train_tokens=1, repeat_call_penalty=bad)


@pytest.mark.parametrize("declared", [False, True])
def test_only_the_repeated_calls_change(step14, declared):
    d, seen = step14, Counter()
    base = dataclasses.replace(d["rules"], **MASKS["solved"], failed_edit_retry_penalty=P, failed_edit_zero_cap=True)
    on = dataclasses.replace(base, repeat_call_penalty=Q)
    with pytest.MonkeyPatch.context() as mp:
        if declared:
            declare_repeats(mp)
        for row, calls, _, _ in slice_tries(d):
            rid = f"{row['run_id']}/{row['id']}"
            first, more = reward.repeat_calls(calls, on.tool_call_id, on.tool_response_id, on.decode)
            assert not set(first) & set(more), rid
            a, b = rows_mod.build(row, calls, base), rows_mod.build(row, calls, on)
            assert (a.reward, a.solved, a.exclude) == (b.reward, b.solved, b.exclude), rid
            for t in (a, b):                                     # counted with the floor off too
                assert (t.stats["repeat_first_calls"], t.stats["repeat_more_calls"]) == (len(first), len(more)), rid
            pa, pb, fa, fb = per_call(a), per_call(b), floors_per_call(a), floors_per_call(b)
            assert pa == pb, f"{rid}: the floor changed what trains"
            changed = Counter()
            for k in range(len(calls)):
                v = 0.0 if k in first else -Q if k in more else None
                if v is None or not pb.get(k):
                    assert fb.get(k) == fa.get(k), f"{rid} call {k}: another call's floors changed"
                    continue
                want = Counter()
                for f, n in fa[k].items():                       # f: the floor the other rules gave, None = none
                    lower = f is None or v < f
                    want[v if lower else f] += n
                    changed[v] += n * lower
                    seen["tokens whose lower floor held"] += n * (f is not None and f < v)
                assert fb[k] == want, f"{rid} call {k}: a repeated call's floors"
                seen["first repeats that train" if v == 0.0 else "later repeats that train"] += 1
            assert (b.stats.get("repeat_capped", 0), b.stats.get("repeat_floored", 0)) == (changed[0.0], changed[-Q]), rid
            assert "repeat_capped" not in a.stats and "repeat_floored" not in a.stats, rid
            seen["tries"] += 1
    assert seen["tries"], dict(seen)
    if declared:
        assert seen["first repeats that train"] and seen["later repeats that train"] and \
            seen["tokens whose lower floor held"], dict(seen)
    print(f"declared={declared}: {dict(seen)}")
