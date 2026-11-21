"""Phase 5, block F (docs/async_rl.md section 9, T10): verl's replay buffer keeps only groups mixed by outcome.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_filter_groups.py -q

The recipe filters groups on `solved` (algorithm.filter_groups in recipe/sc_tis.yaml), which every row of ours
carries in reward_extra_info (agent_loop.outputs; test_agent_loop_replay). verl's v1 ReplayBuffer reads it from
TransferQueue when it samples a batch, as run 9's sampler kept only mixed groups (training/rl/loop.py dynamic
sampling). Here a fake TransferQueue (kv_list, kv_batch_get, kv_clear) holds prompts and rows keyed as verl's agent
loop keys them ({uid}_{session}_{row}, agent_loop_tq.py:198; one try has one or more rows), and the buffer is built
by verl's own trainer code from the composed config (PPOTrainer._build_replay_buffer). The buffer takes a row's group
as its key up to the first underscore; verl names training prompts with uuid4 (trainer_base.py:1477), which holds
none (a task name as the uid would merge groups).
- All-solved and all-failed groups never reach the batch; mixed groups do, every row of every try.
- An evicted group asks refill_fn for 2 prompts in sync mode and 1 in async (verl's matrix, replay_buffer.py:104).
- verl counts rows, not tries: a group whose only rows come from one try is evicted when it has more than one row
  (T7 would give it no advantage either: fewer tries than MIN_GROUP_SIZE).
"""
from __future__ import annotations

import types
import uuid
from collections import defaultdict

import pytest
from omegaconf import open_dict

from training.verl_ext.tests.test_compose import compose


class FakeTQ:
    """The three TransferQueue calls verl's replay buffer makes, over a dict: partition -> key -> (tag, fields)."""

    def __init__(self):
        self.parts = defaultdict(dict)

    def kv_list(self):
        return {p: {k: dict(tag) for k, (tag, _) in items.items()} for p, items in self.parts.items()}

    def kv_batch_get(self, keys, partition_id, select_fields):
        return {f: [self.parts[partition_id][k][1][f] for k in keys] for f in select_fields}

    def kv_clear(self, partition_id, keys):
        for k in keys:
            self.parts[partition_id].pop(k, None)

    def group(self, solved: list[bool], rows: int = 2, step: int = 1, status: str = "finished") -> str:
        """A finished prompt and its tries' rows, as our agent loop writes them. -> the prompt's uid."""
        uid = str(uuid.uuid4())
        part = self.parts["train"]
        part[uid] = ({"is_prompt": True, "global_steps": step, "status": status}, {})
        for s, won in enumerate(solved):
            info = {"reward": float(won), "solved": float(won), "rows": rows}
            for i in range(rows):
                part[f"{uid}_{s}_{i}"] = ({"min_global_steps": step, "max_global_steps": step},
                                          {"extra_fields": {"reward_extra_info": dict(info)}})
        return uid


def buffer(monkeypatch, mode: str, batch: int, inflight: int = 1, metric: str | None = None):
    """verl's replay buffer as PPOTrainer._build_replay_buffer makes it from the recipe, TransferQueue faked.
    -> (buffer, the fake, the refill_fn calls)."""
    from verl.trainer.ppo.v1 import replay_buffer, trainer_base

    cfg = compose()
    with open_dict(cfg):
        cfg.data.train_batch_size = batch
        cfg.algorithm.filter_groups.max_inflight_gen_batches = inflight
        if metric:
            cfg.algorithm.filter_groups.metric = metric
    fake, asked = FakeTQ(), []
    monkeypatch.setattr(replay_buffer, "tq", fake)
    stub = types.SimpleNamespace(config=cfg, trainer_mode=mode, _add_prompts_to_generate=asked.append)
    stub._resolve_filter_groups_metric = types.MethodType(trainer_base.PPOTrainer._resolve_filter_groups_metric, stub)
    return trainer_base.PPOTrainer._build_replay_buffer(stub), fake, asked


def uids_of(meta) -> set[str]:
    return {k.split("_")[0] for k in meta.keys}


def test_recipe_filters_on_solved():
    cfg = compose()
    assert cfg.algorithm.filter_groups.enable and cfg.algorithm.filter_groups.metric == "solved"


def test_sync_batch_holds_mixed_groups_only(monkeypatch):
    rb, tq, asked = buffer(monkeypatch, "sync", batch=2)
    assert rb.filter_groups_metric == "solved" and rb.gen_batch_size == 1
    won = tq.group([True] * 8)
    lost = tq.group([False] * 8, rows=3)
    mixed = [tq.group([True, False] * 4), tq.group([False] * 7 + [True], rows=1)]
    meta, metrics = rb.sample(global_steps=1, partition_id="train", batch_size=2)
    assert uids_of(meta) == set(mixed) and asked == []
    assert sorted(meta.keys) == sorted(k for k in tq.kv_list().get("train", {}) if k.split("_")[0] in mixed)
    assert len(meta.keys) == 8 * 2 + 8 * 1                                # every row of both groups
    assert metrics["training/filter_groups/evicted_samples"] == 2
    assert won not in tq.parts["train"] and lost not in tq.parts["train"]
    assert not any(k.split("_")[0] in (won, lost) for k in tq.parts["train"])


def test_sync_refills_two_prompts_per_evicted_group(monkeypatch):
    rb, tq, asked = buffer(monkeypatch, "sync", batch=2, inflight=4)
    tq.group([True] * 8)
    tq.group([False] * 8)
    keep = tq.group([True, False] * 4)
    fresh = []

    def refill(n):                       # the trainer queues n prompts; here they finish at once, mixed
        asked.append(n)
        fresh.extend(tq.group([False, True] * 4) for _ in range(n))
    rb.refill_fn = refill
    meta, _ = rb.sample(global_steps=1, partition_id="train", batch_size=2)
    assert asked == [4]                                                   # 2 evicted groups x 2
    assert len(uids_of(meta)) == 2 and uids_of(meta) <= {keep, *fresh}
    assert all(k.split("_")[0] not in fresh or k.split("_")[0] in uids_of(meta) for k in tq.parts["train"])


def test_async_refills_one_prompt_per_evicted_group(monkeypatch):
    rb, tq, asked = buffer(monkeypatch, "colocate_async", batch=1)
    assert type(rb).__name__ == "ReplayBufferAsync"
    tq.group([True] * 8)
    tq.group([False] * 8)
    tq.group([False] * 8)
    keep = tq.group([True] + [False] * 7)
    meta, _ = rb.sample(global_steps=1, partition_id="train", batch_size=1)
    assert asked == [3] and uids_of(meta) == {keep}


@pytest.mark.parametrize("rows, evicted", [(1, False), (3, True)])
def test_one_try_counts_rows(monkeypatch, rows, evicted):
    """verl's filter needs more than one value: one try of one row stays, one try of three rows goes."""
    rb, tq, asked = buffer(monkeypatch, "colocate_async", batch=1)
    lone = tq.group([True], rows=rows)
    if evicted:
        keep = tq.group([True, False])
        meta, _ = rb.sample(global_steps=1, partition_id="train", batch_size=1)
        assert uids_of(meta) == {keep} and asked == [1] and lone not in tq.parts["train"]
    else:
        meta, _ = rb.sample(global_steps=1, partition_id="train", batch_size=1)
        assert uids_of(meta) == {lone} and asked == []


@pytest.mark.parametrize("mode, refills", [("colocate_async", [1]),
                                           ("sync", [])])   # sync: the mixed group fills the batch first
def test_a_group_with_no_rows_is_dropped(monkeypatch, mode, refills):
    """T21: every try of a group left out (its prompt finished, no rows) is evicted and refilled like an all-fail
    group; verl alone raises "Finished groups are missing DAPO metric" (blockf_async3d, 2026-11-10)."""
    from verl.trainer.ppo.v1 import replay_buffer

    from training.verl_ext.patches.registry import marks
    assert "T21" in marks(replay_buffer.ReplayBuffer._dapo_filtered_keys)
    rb, tq, asked = buffer(monkeypatch, mode, batch=1, inflight=4)
    empty = tq.group([])
    keep = tq.group([True, False] * 4)
    fresh = []

    def refill(n):                       # sync asks through refill_fn; the fresh prompt finishes mixed
        asked.append(n)
        fresh.extend(tq.group([False, True] * 4) for _ in range(n))
    rb.refill_fn = refill
    meta, metrics = rb.sample(global_steps=1, partition_id="train", batch_size=1)
    assert asked == refills and len(uids_of(meta)) == 1 and uids_of(meta) <= {keep, *fresh}
    assert empty not in tq.parts["train"]
    assert metrics["training/filter_groups/evicted_samples"] == 1


def storm(tq, script):
    """refill_fn that queues, for each prompt asked, the next group of `script` ("failed", "empty", "rows" = all
    failed with rows, "mixed"); the script repeats its last entry."""
    made = {"failed": lambda: tq.group([], status="failure"), "empty": lambda: tq.group([]),
            "rows": lambda: tq.group([False] * 8), "mixed": lambda: tq.group([True, False] * 4)}
    left = list(script)

    def refill(n):
        for _ in range(n):
            made[left.pop(0) if len(left) > 1 else left[0]]()
    return refill


@pytest.mark.parametrize("kind", ["failed", "empty"])
def test_a_storm_of_bad_groups_stops_the_run(monkeypatch, kind):
    """T22: a dead engine or Docker host fails every group, and verl refills each for ever; 32 in a row stop it."""
    from training.verl_ext.patches.trainer import BAD_GROUPS_IN_A_ROW
    rb, tq, asked = buffer(monkeypatch, "colocate_async", batch=1, inflight=4)
    rb.poll_interval = 0.001
    for _ in range(4):
        storm(tq, [kind])(1)
    rb.refill_fn = storm(tq, [kind])
    with pytest.raises(RuntimeError, match="T22"):
        rb.sample(global_steps=1, partition_id="train", batch_size=1)
    assert BAD_GROUPS_IN_A_ROW == 64


def test_bad_groups_with_rows_between_them_go_on(monkeypatch):
    """120 bad groups, never 64 in a row: a group with rows (all failed: the harness ran) resets the count."""
    rb, tq, asked = buffer(monkeypatch, "colocate_async", batch=1, inflight=4)
    rb.poll_interval = 0.001
    script = (["failed"] * 40 + ["rows"] + ["empty"] * 40 + ["rows"] + ["failed"] * 40 + ["mixed"])
    rb.refill_fn = storm(tq, script)
    storm(tq, ["failed"])(1)
    meta, _ = rb.sample(global_steps=1, partition_id="train", batch_size=1)
    assert len(uids_of(meta)) == 1


def test_bad_groups_seen_with_a_group_with_rows_still_count(monkeypatch):
    """T22: bad groups that pile up while the trainer trains are seen in one poll with a group with rows; the bad
    ones stay counted (block F review). Evicted uids leave the seen set."""
    from training.verl_ext.patches import trainer
    monkeypatch.setattr(trainer, "BAD_GROUPS_IN_A_ROW", 8)
    rb, tq, asked = buffer(monkeypatch, "colocate_async", batch=1, inflight=4)
    rb.poll_interval = 0.001
    for kind in ["rows"] + ["failed"] * 5:                # one poll: 1 with rows, 5 bad -> 5
        storm(tq, [kind])(1)
    rb.refill_fn = storm(tq, ["failed"])
    with pytest.raises(RuntimeError, match="T22"):
        rb.sample(global_steps=1, partition_id="train", batch_size=1)
    assert len(rb._verl_ext_groups[0]) <= 8 + 4            # only uids the buffer still holds


def rubric_group(tq, tries: list[tuple], rows: int = 2) -> str:
    """A finished group whose tries carry the rubric fields as agent_loop.rubric_info writes them: (solved, score or
    None when the judge failed, diff id). -> the prompt's uid."""
    uid = str(uuid.uuid4())
    part = tq.parts["train"]
    part[uid] = ({"is_prompt": True, "global_steps": 1, "status": "finished"}, {})
    for s, (won, score, diff) in enumerate(tries):
        info = {"reward": float(won), "solved": float(won), "rows": rows, "diff_id": diff,
                "rubric": 0.0 if won or score is None else score, "rubric_ok": float(won or score is not None),
                "signal": 1.0 if won else 0.5 * (score or 0.0)}
        for i in range(rows):
            part[f"{uid}_{s}_{i}"] = ({"min_global_steps": 1, "max_global_steps": 1},
                                      {"extra_fields": {"reward_extra_info": dict(info)}})
    return uid


def test_rubric_groups_without_signal_never_take_a_slot(monkeypatch):
    """Filter metric `signal`: a no-pass group with an unscored try, or whose scores end equal once same-diff tries
    share their best, has signal values that differ, yet the trainer would give it no rubric (rubric_group): T21
    evicts it. A group the rubric ranks, and a group with a pass, stay (2026-11-21 review, item 1)."""
    from training.verl_ext.patches.trainer import RUBRIC_NO_SIGNAL
    rb, tq, asked = buffer(monkeypatch, "colocate_async", batch=2, metric="signal")
    assert rb.filter_groups_metric == "signal"
    unscored = rubric_group(tq, [(False, 0.3, 1.0), (False, None, 2.0), (False, 0.6, 3.0), (False, 0.1, 4.0)])
    flaky = rubric_group(tq, [(False, 0.4, 7.0), (False, 0.6, 7.0), (False, 0.6, 8.0)])
    ranked = rubric_group(tq, [(False, 0.4, 1.0), (False, 0.6, 2.0), (False, 0.4, 3.0)])
    mixed = rubric_group(tq, [(True, None, 0.0), (False, None, 5.0), (False, 0.2, 6.0)])
    meta, _ = rb.sample(global_steps=1, partition_id="train", batch_size=2)
    assert uids_of(meta) == {ranked, mixed} and asked == [2]
    assert unscored not in tq.parts["train"] and flaky not in tq.parts["train"]


def test_rubric_filter_leaves_groups_without_rubric_fields(monkeypatch):
    """Rows without rubric fields (rubric off) are verl's to classify, as before."""
    rb, tq, asked = buffer(monkeypatch, "colocate_async", batch=1, metric="solved")
    keep = tq.group([True] + [False] * 7)
    tq.group([False] * 8)
    meta, _ = rb.sample(global_steps=1, partition_id="train", batch_size=1)
    assert uids_of(meta) == {keep} and asked == [1]
