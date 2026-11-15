"""T24: groups verl's filter rejects are dropped and replaced while the actor update runs (docs/fast_step.md).

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_refill.py -q
"""
from __future__ import annotations

import time
import types

import pytest

from training.verl_ext.tests.test_filter_groups import buffer


def wait_for(cond, seconds: float = 5.0) -> None:
    end = time.time() + seconds
    while not cond() and time.time() < end:
        time.sleep(0.01)
    assert cond()


def test_update_actor_carries_t24_outside_t8():
    from verl.trainer.ppo.v1 import trainer_base

    from training.verl_ext.patches.registry import marks
    assert marks(trainer_base.PPOTrainer._update_actor) == ["T24", "T8"]


def test_the_wrap_starts_and_ends_the_thread_around_the_update(monkeypatch):
    from verl.trainer.ppo.v1 import trainer_base

    from training.verl_ext.patches import trainer as ours
    rb, tq, asked = buffer(monkeypatch, "separate_async", batch=1)
    monkeypatch.setattr(ours, "REFILL_EVERY_S", 0.01)
    t24 = trainer_base.PPOTrainer._update_actor

    def t8(self, batch, metrics):                 # stands in for the update: an all-fail group finishes during it
        tq.group([False] * 8)
        wait_for(lambda: asked == [1])
        return batch
    monkeypatch.setattr(t24, "__wrapped__", t8)
    cell = next(c for c in t24.__closure__ if getattr(c.cell_contents, "verl_ext_patch", None) == "T8")
    monkeypatch.setattr(cell, "cell_contents", t8)
    fake = types.SimpleNamespace(replay_buffer=rb, global_steps=2, trainer_mode="separate_async")
    metrics = {}
    assert t24(fake, "batch", metrics) == "batch" and metrics["verl_ext/refill/groups_in_update"] == 1
    fake.trainer_mode = "sync"
    monkeypatch.setattr(cell, "cell_contents", lambda self, batch, metrics: batch)
    tq.group([False] * 8)
    assert t24(fake, "batch", {}) == "batch" and asked == [1]         # sync: no thread


def test_groups_finishing_during_the_update_are_replaced(monkeypatch):
    from training.verl_ext.patches.trainer import refilling

    rb, tq, asked = buffer(monkeypatch, "separate_async", batch=1)
    trainer = types.SimpleNamespace(replay_buffer=rb, global_steps=3)
    metrics = {"training/filter_groups/evicted_samples": 2}          # what the wait before this update dropped
    with refilling(trainer, metrics, every_s=0.01):
        lost = [tq.group([False] * 8, step=3), tq.group([False] * 8, step=3)]
        wait_for(lambda: sum(asked) == 2)
        mixed = tq.group([True] + [False] * 7, step=3)
        running = tq.group([False] * 8, step=3, status="running")
        won = tq.group([True] * 8, step=3)
        wait_for(lambda: sum(asked) == 3)
    assert not any(k.split("_")[0] in (*lost, won) for k in tq.parts["train"])
    assert mixed in tq.parts["train"] and running in tq.parts["train"]    # kept: the next batch, and a group not done
    assert metrics["training/filter_groups/evicted_samples"] == 5 and metrics["verl_ext/refill/groups_in_update"] == 3
    before = list(asked)
    tq.group([False] * 8, step=3)
    time.sleep(0.1)
    assert asked == before                                            # the thread ended with the block


def test_a_stop_in_the_thread_is_raised_in_the_trainer(monkeypatch):
    from training.verl_ext.patches.trainer import refilling

    rb, tq, _ = buffer(monkeypatch, "separate_async", batch=1)

    def refill(n):
        raise RuntimeError("no more prompts")
    rb.refill_fn = refill
    trainer = types.SimpleNamespace(replay_buffer=rb, global_steps=1)
    with pytest.raises(RuntimeError, match="no more prompts"):
        with refilling(trainer, {}, every_s=0.01):
            tq.group([False] * 8)
            time.sleep(0.2)


def test_nothing_to_drop_leaves_the_metrics_alone(monkeypatch):
    from training.verl_ext.patches.trainer import refilling

    rb, tq, asked = buffer(monkeypatch, "separate_async", batch=1)
    tq.group([True, False] * 4)
    metrics = {"a": 1}
    with refilling(types.SimpleNamespace(replay_buffer=rb, global_steps=1), metrics, every_s=0.01):
        time.sleep(0.05)
    assert metrics == {"a": 1} and asked == []
