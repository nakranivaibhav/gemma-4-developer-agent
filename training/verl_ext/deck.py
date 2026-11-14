"""The task deck as verl's dataset (patch D1, docs/async_rl.md 6; config group tasks/).

verl takes a step's tasks from its dataset through a random or sequential sampler only (trainer/ppo/utils.py:140).
The deck is a dataset whose order is our sampler's (training/rl/sampler.py, order "shuffle"): the pool file's tasks
shuffled once with random.Random(0), the seed run 9's sampler used (sampler.py:463 passes none; ext.tasks.sort_seed
orders the "sorted" mode only), dealt in that order, so no task repeats until all were dealt. `data.shuffle: false`
gives verl's sequential sampler, and its dataloader state resumes the deal. Order "blocks" (2026-11-14) is for a set
that grows: each pool file is shuffled on its own and the files are dealt one after the other.

One item per task: `task_id` (the agent loop's task), `raw_prompt` (verl counts a batch by it; the harness builds the
real prompt), `data_source`, `agent_name` and `index`. Each item's fields reach SweAgentLoop.run as keywords.
At load the pool passes the sync loop's train-only checks again (no outside test task, test repo, holdout-like repo or
Kaggle test task; tests/test_tasks.py).

Phase 3 builds the order; retire, lanes and image prefetch (ext.tasks.retire_*, ext.sandbox.prefetch) come with
async mode in phase 5, and until then a config asking for them, for Kaggle tasks or for another order is refused.
"""
from __future__ import annotations

import random
from pathlib import Path

from torch.utils.data import Dataset

from training.rl import sampler
from training.verl_ext.main import ROOT


def read_pool(files) -> list[str]:
    """The pool files' ids, refused if one is listed twice or may not train."""
    ids = [t for f in files for t in sampler.read_ids(ROOT / f)]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{files}: {len(ids) - len(set(ids))} task id(s) listed twice")
    sampler.check_outside_train_only(ids)
    kaggle = set(ids) & sampler.kaggle_test_ids()
    if kaggle:
        raise ValueError(f"{files}: {len(kaggle)} Kaggle test task(s), e.g. {sorted(kaggle)[:3]}")
    return ids


def deal_order(ids: list[str], seed: int = 0) -> list[str]:
    """training/rl/sampler.py State.outside_order's first order: the list shuffled once."""
    order = list(ids)
    random.Random(seed).shuffle(order)
    return order


def deck_order(files, order: str = "shuffle") -> list[str]:
    """The deal order of the pool files. "shuffle": all files as one list, shuffled once. "blocks": each file
    shuffled on its own and dealt in file order, so a file added later leaves the deal of the first as it was."""
    ids = read_pool(files)                                   # every check, over all the files
    if order == "blocks":
        return [t for f in files for t in deal_order(sampler.read_ids(ROOT / f))]
    return deal_order(ids)


class TaskDeck(Dataset):
    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        files = [data_files] if isinstance(data_files, str | Path) else list(data_files)
        deck = config.get("deck") if config is not None else None     # data.deck: ${ext.tasks} (tasks/*.yaml)
        if deck is None:
            raise ValueError("data.deck is not set: the tasks group sets it to ${ext.tasks}")
        order = deck.order
        retire_outside = deck.get("retire_window") and "outside" in (deck.get("retire_lanes") or [])
        if order not in ("shuffle", "blocks") or float(deck.kaggle_frac) or retire_outside:
            raise NotImplementedError(f"until phase 5 the deck deals outside tasks in shuffled order, without retire: "
                                      f"order {order}, kaggle_frac {deck.kaggle_frac}, retire_lanes "
                                      f"{deck.get('retire_lanes')}")
        self.tasks = deck_order(files, order)
        if max_samples is not None and max_samples > 0:
            self.tasks = self.tasks[:max_samples]

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, i: int) -> dict:
        t = self.tasks[i]
        return {"task_id": t, "raw_prompt": t, "data_source": "swe_outside", "agent_name": "swe_agent", "index": i}
