"""T23: each trainer GPU runs its rows longest first, so the GPUs' i-th rows are alike (docs/fast_step.md).

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_row_order.py -q
"""
from __future__ import annotations

import random

import torch


def wait_cost(lengths, parts) -> int:
    """Tokens the GPUs take together when each forward lasts as long as its longest row."""
    return sum(max(lengths[part[i]] for part in parts) for i in range(len(parts[0])))


def test_every_rank_runs_its_rows_longest_first():
    from verl.trainer.ppo.v1 import trainer_base
    from verl.utils.seqlen_balancing import calculate_workload

    from training.verl_ext.patches.registry import marks
    patched = trainer_base.get_seqlen_balanced_partitions
    assert marks(patched) == ["T23"]
    rng = random.Random(0)
    lengths = [rng.randint(2_000, 28_672) for _ in range(176)]
    load = calculate_workload(torch.tensor(lengths))
    for ranks in (2, 4, 8):
        verl = patched.__wrapped__(load, k_partitions=ranks, equal_size=True)
        ours = patched(load, k_partitions=ranks, equal_size=True)
        assert [sorted(p) for p in ours] == [sorted(p) for p in verl]       # the same rows on the same GPU
        for part in ours:
            assert [lengths[j] for j in part] == sorted((lengths[j] for j in part), reverse=True)
        own = sum(lengths) / ranks
        assert wait_cost(lengths, ours) < 1.05 * own < 1.2 * own < wait_cost(lengths, verl)


def test_equal_lengths_keep_index_order():
    from verl.trainer.ppo.v1 import trainer_base

    parts = trainer_base.get_seqlen_balanced_partitions([5.0] * 8, k_partitions=2, equal_size=True)
    assert all(part == sorted(part) for part in parts)
