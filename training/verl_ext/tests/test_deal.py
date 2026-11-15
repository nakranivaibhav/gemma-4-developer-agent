"""T25: prompts go to the agent-loop workers in turn, across calls (docs/fast_step.md).

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_deal.py -q
"""
from __future__ import annotations

import types

import torch
from tensordict import TensorDict


def manager(monkeypatch, workers: int):
    """A stand-in manager with `workers` workers -> (manager, the prompts each worker got, in order)."""
    from verl.trainer.ppo.v1 import agent_loop_tq

    got = [[] for _ in range(workers)]
    monkeypatch.setattr(agent_loop_tq.ray, "get", lambda refs: refs)

    def worker(i):
        return types.SimpleNamespace(generate_sequences=types.SimpleNamespace(
            remote=lambda chunk: got[i].extend(chunk["id"].tolist())))
    return types.SimpleNamespace(agent_loop_workers=[worker(i) for i in range(workers)]), got


def prompts(first: int, n: int) -> TensorDict:
    return TensorDict({"id": torch.arange(first, first + n)}, batch_size=[n])


def test_generate_sequences_carries_t25():
    from verl.trainer.ppo.v1 import agent_loop_tq

    from training.verl_ext.patches.registry import marks
    assert marks(agent_loop_tq.AgentLoopManagerTQ.generate_sequences) == ["T25"]


def test_single_prompts_go_round_the_workers(monkeypatch):
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ

    m, got = manager(monkeypatch, 8)
    for i in range(20):                             # verl alone: all 20 to worker 0
        AgentLoopManagerTQ.generate_sequences(m, prompts(i, 1))
    assert [len(g) for g in got] == [3, 3, 3, 3, 2, 2, 2, 2]
    assert got[0] == [0, 8, 16] and got[7] == [7, 15]


def test_a_full_batch_is_dealt_as_verl_deals_it(monkeypatch):
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ

    m, got = manager(monkeypatch, 8)
    AgentLoopManagerTQ.generate_sequences(m, prompts(0, 80))
    assert got == [list(range(10 * i, 10 * i + 10)) for i in range(8)]     # 8 chunks of 10, chunk i to worker i


def test_small_batches_after_a_full_one_stay_even(monkeypatch):
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ

    m, got = manager(monkeypatch, 8)
    AgentLoopManagerTQ.generate_sequences(m, prompts(0, 80))
    n = 80
    for size in [3, 1, 5, 2, 13, 1, 4, 9, 2]:       # the sizes run fs3's refills came in
        AgentLoopManagerTQ.generate_sequences(m, prompts(n, size))
        n += size
    counts = [len(g) for g in got]
    assert sum(counts) == n and max(counts) - min(counts) <= 2
