"""No test task can reach training: the pool every tasks config names passes the sync loop's own train-only checks
(training/rl/sampler.py), which the deck (phase 3) calls again at load time.

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_tasks.py
"""
import pytest

from training.rl import sampler as S
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_compose import OPTIONS, compose


@pytest.mark.parametrize("name", OPTIONS["tasks"])
def test_pool_is_train_only(name):
    cfg = compose([f"tasks={name}"])
    ids = S.read_ids(ROOT / cfg.data.train_files)
    assert len(ids) == len(set(ids)) > 0
    S.check_outside_train_only(ids)               # no outside test task, no test repo, no holdout-like repo
    assert not set(ids) & S.kaggle_test_ids()     # no Kaggle test task
    assert cfg.ext.tasks.kaggle_frac == 0         # every Kaggle task is test since test_v4 (2026-11-06)


def pool() -> list[str]:
    return S.read_ids(ROOT / compose().data.train_files)


def task_from_a_test_repo() -> str:
    """A task id that is not a test task but comes from a test task's repo."""
    repo = sorted(S.outside_test_ids())[0].rsplit("-", 1)[0]
    bad = f"{repo}-999999"
    assert bad not in S.outside_test_ids()
    return bad


BAD = {   # case: (an id that must never train, the start of the error check_outside_train_only raises)
    "outside test task": (lambda: sorted(S.outside_test_ids() - S.kaggle_test_ids())[0],
                          "outside train candidates include 1 test task"),
    "test repo": (task_from_a_test_repo, r"outside train candidates include 1 task\(s\) from a test repo"),
    "holdout-like repo": (lambda: "someorg__httpx-1", "outside train candidates include 1 holdout-like"),
}


@pytest.mark.parametrize("case", BAD)
def test_outside_guard_bites(case):
    """Each of check_outside_train_only's rules fails a pool with one such task added, with its own error."""
    make, match = BAD[case]
    ids, bad = pool(), make()
    assert bad not in ids
    S.check_outside_train_only(ids)
    with pytest.raises(ValueError, match=match):
        S.check_outside_train_only(ids + [bad])


def test_kaggle_guard_bites():
    """The Kaggle check on its own. Every Kaggle test id is also an outside test id (data/outside/test_v*/*.ids
    includes the *_kaggle.ids files), so check_outside_train_only catches them too; this check does not rely on it."""
    ids, bad = pool(), sorted(S.kaggle_test_ids())[0]
    assert bad not in ids and not set(ids) & S.kaggle_test_ids()
    assert set(ids + [bad]) & S.kaggle_test_ids() == {bad}


# ---------------------------------------------------------------------------------------------------- the deck (D1)
def deck(overrides=(), files=None):
    from training.verl_ext.deck import TaskDeck

    cfg = compose(list(overrides))
    return TaskDeck(files or cfg.data.train_files, config=cfg.data), cfg


def test_deck_deals_the_samplers_order(tmp_path):
    """The deck's order is run 9's sampler's first outside order for the same pool, and verl builds it as the
    dataset with its sequential sampler."""
    from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
    from verl.utils.dataset.rl_dataset import collate_fn

    from training.verl_ext.deck import TaskDeck
    from training.verl_ext.main import absolute_paths

    d, cfg = deck()
    assert d.tasks == S.State(tmp_path / "state.json").outside_order(pool())
    assert sorted(d.tasks) == sorted(pool()) and d.tasks != pool()
    absolute_paths(cfg)             # verl builds the dataset in a Ray worker, whose working directory may differ
    assert cfg.data.custom_cls.path == str(ROOT / "training/verl_ext/deck.py")
    assert cfg.trainer.default_local_dir == str(ROOT / "runs/rl/e4b_async_v1")
    ds = create_rl_dataset(cfg.data.train_files, cfg.data, None, None)
    assert type(ds).__name__ == TaskDeck.__name__ and ds.tasks == d.tasks
    assert type(create_rl_sampler(cfg.data, ds)).__name__ == "SequentialSampler"
    batch = collate_fn([ds[0], ds[1]])
    assert list(batch["task_id"]) == d.tasks[:2] and list(batch["raw_prompt"]) == d.tasks[:2]
    assert set(batch) == {"task_id", "raw_prompt", "data_source", "agent_name", "index"}
    assert set(batch["agent_name"]) == {cfg.actor_rollout_ref.rollout.agent.default_agent_loop}


@pytest.mark.parametrize("override", ["ext.tasks.order=sorted", "ext.tasks.kaggle_frac=0.25",
                                      "ext.tasks.retire_lanes=[kaggle,outside]"])
def test_deck_refuses_phase5_settings(override):
    with pytest.raises(NotImplementedError, match="until phase 5"):
        deck([override])


@pytest.mark.parametrize("case", BAD)
def test_deck_refuses_a_test_task(case, tmp_path):
    """The deck runs the train-only checks at load: a pool file with one test task added does not load."""
    make, match = BAD[case]
    f = tmp_path / "pool.txt"
    f.write_text("\n".join(pool() + [make()]) + "\n")
    with pytest.raises(ValueError, match=match):
        deck(files=str(f))


def test_deck_refuses_a_kaggle_test_task(tmp_path, monkeypatch):
    """The deck's own Kaggle check, with check_outside_train_only stubbed out (it catches Kaggle ids too)."""
    monkeypatch.setattr(S, "check_outside_train_only", lambda ids: None)
    f = tmp_path / "pool.txt"
    f.write_text("\n".join(pool() + [sorted(S.kaggle_test_ids())[0]]) + "\n")
    with pytest.raises(ValueError, match="1 Kaggle test task"):
        deck(files=str(f))


def test_deck_refuses_a_task_listed_twice(tmp_path):
    f = tmp_path / "pool.txt"
    f.write_text("\n".join(pool() + pool()[:1]) + "\n")
    with pytest.raises(ValueError, match="1 task id\\(s\\) listed twice"):
        deck(files=str(f))


# ------------------------------------------------------------------- the Kaggle-shaped set (docs/train_set_relevant.md)
RELEVANT = "tasks=relevant_pr_1000"


def test_relevant_pool_is_the_documented_set():
    """1,000 PR-text rows without a note: difficulty 300 / 550 / 150, 55 difficulty-2 fixes of 201-1k tokens and no
    other fix above 200 tokens, at most 5 tasks a repo, each with a task row and an image in the run's jsonl."""
    import collections
    import csv
    import json

    cfg = compose([RELEVANT])
    ids = S.read_ids(ROOT / cfg.data.train_files)
    meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/train_v3.csv"))}
    rows = [meta[t] for t in ids]
    assert len(ids) == len({r["base_id"] for r in rows}) == 1000
    assert {r["text_form"] for r in rows} == {"pr"} and {r["note"] for r in rows} == {"none"}
    assert collections.Counter(r["difficulty"] for r in rows) == {"1": 300, "2": 550, "3": 150}
    mid = [r for r in rows if r["size_bin"] not in ("<=50", "51-200")]
    assert len(mid) == 55 and {(r["difficulty"], r["size_bin"]) for r in mid} == {("2", "201-1k")}
    assert max(collections.Counter(r["repo"] for r in rows).values()) == 5
    with open(ROOT / cfg.ext.tasks.outside_jsonl) as fh:
        image = {r["instance_id"]: r.get("docker_image") for r in map(json.loads, fh)}
    assert all(image.get(t) for t in ids)


def test_a_run_longer_than_the_list_starts_again_from_its_beginning(tmp_path):
    """verl's own fetch (v1 trainer_base._fetch_one_gen_batch) over the deck, built as the trainer builds it: past the
    last task it deals the first again, same order, every task; and a resumed dataloader goes on where it was."""
    from torchdata.stateful_dataloader import StatefulDataLoader
    from verl.trainer.ppo.utils import create_rl_sampler
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.utils.dataset.rl_dataset import collate_fn

    f = tmp_path / "pool.txt"
    f.write_text("\n".join(S.read_ids(ROOT / compose([RELEVANT]).data.train_files)[:5]) + "\n")
    d, cfg = deck([RELEVANT], files=str(f))

    class Trainer:                                    # the two attributes the fetch reads
        def __init__(self):
            self.train_dataloader = StatefulDataLoader(dataset=d, batch_size=1, num_workers=0, drop_last=True,
                                                       collate_fn=collate_fn, sampler=create_rl_sampler(cfg.data, d))
            self.train_dataloader_it = None

    def deal(t, n):
        return [str(PPOTrainer._fetch_one_gen_batch(t)["task_id"][0]) for _ in range(n)]

    t = Trainer()
    assert deal(t, 12) == d.tasks + d.tasks + d.tasks[:2]
    state = t.train_dataloader.state_dict()           # what a checkpoint saves (trainer_base.py: data.pt)
    again = Trainer()
    again.train_dataloader.load_state_dict(state)
    assert deal(again, 4) == d.tasks[2:] + d.tasks[:1]


def test_the_epoch_guard_does_not_end_a_60_step_run():
    """verl stops at total_epochs, counted as steps // (tasks // train_batch_size): 8 groups a step over 1,000 tasks
    is 125 steps an epoch, so 60 steps stay in epoch 0 however often the list is dealt."""
    cfg = compose([RELEVANT, "data.train_batch_size=8"])
    steps_per_epoch = len(S.read_ids(ROOT / cfg.data.train_files)) // cfg.data.train_batch_size
    assert steps_per_epoch * cfg.trainer.total_epochs >= cfg.trainer.total_training_steps == 60
