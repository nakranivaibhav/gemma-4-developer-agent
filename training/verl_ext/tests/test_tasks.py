"""No test task can reach training: the pool every tasks config names passes the sync loop's own train-only checks
(training/rl/sampler.py), which the deck (phase 3) calls again at load time.

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_tasks.py
"""
import pytest

from training.rl import sampler as S
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_compose import OPTIONS, compose


def pool_files(cfg) -> list[str]:
    """data.train_files as a list: one pool file, or several dealt as blocks."""
    files = cfg.data.train_files
    return [files] if isinstance(files, str) else list(files)


@pytest.mark.parametrize("name", OPTIONS["tasks"])
def test_pool_is_train_only(name):
    cfg = compose([f"tasks={name}"])
    ids = [t for f in pool_files(cfg) for t in S.read_ids(ROOT / f)]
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


def test_blocks_order_deals_each_pool_file_in_turn(tmp_path):
    """Order "blocks": the first file is dealt exactly as a run on that file alone, then the second file, each
    shuffled on its own. The default order shuffles the two files as one list."""
    from training.verl_ext.deck import deal_order

    ids = pool()
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("\n".join(ids[:40]) + "\n")
    b.write_text("\n".join(ids[40:70]) + "\n")
    alone, _ = deck(files=str(a))
    both, _ = deck(["ext.tasks.order=blocks"], files=[str(a), str(b)])
    assert both.tasks[:40] == alone.tasks == deal_order(ids[:40])
    assert both.tasks[40:] == deal_order(ids[40:70]) and both.tasks[40:] != ids[40:70]
    mixed, _ = deck(files=[str(a), str(b)])
    assert sorted(mixed.tasks) == sorted(both.tasks) and set(mixed.tasks[:40]) != set(ids[:40])
    with pytest.raises(ValueError, match="listed twice"):
        deck(["ext.tasks.order=blocks"], files=[str(a), str(a)])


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


# ------------------------------------------------------ the set in blocks (docs/train_set_relevant.md section 11)
BLOCKS, BLOCKS_HARD = "tasks=relevant_blocks", "tasks=relevant_blocks_hard"


def test_block_pools_are_the_judged_set():
    """The three pool files against the judge's table (results/second_block_judge.csv). Block 1 is the first 1,000
    minus its unfair tasks, in the same order. The similar part is fair and the same kind of change as a Kaggle task;
    the hard part is fair, and difficulty 3 with a fix over 200 tokens or difficulty 4-5. A new task is a PR-text row
    without a note, is no task of block 1, has a task row with an image, and its repo gives at most 5 tasks to the
    new block. Fair: the judge says so, or a teacher model solved the task from the same text."""
    import collections
    import csv
    import json

    cfg = compose([BLOCKS_HARD])
    first = S.read_ids(ROOT / compose([RELEVANT]).data.train_files)
    block1, similar, hard = (S.read_ids(ROOT / f) for f in pool_files(cfg))
    assert pool_files(compose([BLOCKS])) == pool_files(cfg)[:2]             # the E4B set: the same without the hard file
    meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/train_v3.csv"))}
    judged = {(r["set"], r["id"]): r for r in csv.DictReader(open(ROOT / "results/second_block_judge.csv"))}

    def fair(part, task):
        return judged[part, task]["fair"] == "yes" or judged[part, task]["teacher_solved"] == "yes"

    def is_hard(r):
        return r["difficulty"] in "45" or (r["difficulty"] == "3" and r["size_bin"] not in ("<=50", "51-200"))

    assert block1 == [t for t in first if fair("current", t)]
    assert (len(block1), len(similar), len(hard)) == (978, 285, 402)
    assert all(fair("similar", t) and judged["similar", t]["same_kind_as"] for t in similar)
    assert all(fair("hard", t) for t in hard)
    for part, ids in (("block1", block1), ("similar", similar), ("hard", hard)):
        assert {r["id"] for r in judged.values() if r["kept"] == part} == set(ids)
    new = [meta[t] for t in similar + hard]
    assert {r["text_form"] for r in new} == {"pr"} and {r["note"] for r in new} == {"none"}
    assert not any(is_hard(meta[t]) for t in similar) and all(is_hard(meta[t]) for t in hard)
    tasks = [meta[t]["base_id"] for t in block1 + similar + hard]
    assert len(tasks) == len(set(tasks))                                    # one row a task over the three files
    assert max(collections.Counter(r["repo"] for r in new).values()) == 5
    with open(ROOT / cfg.ext.tasks.outside_jsonl) as fh:
        image = {r["instance_id"]: r.get("docker_image") for r in map(json.loads, fh)}
    assert all(image.get(t) for t in similar + hard)


def test_blocks_config_deals_block_1_first_and_as_alone():
    """The blocks config through the deck: block 1 first, dealt exactly as a run on block 1 alone, then the similar
    part, then the hard part; the config without the hard file deals the same tasks up to there."""
    with_hard, cfg = deck([BLOCKS_HARD])
    files = pool_files(cfg)
    block1, similar, hard = (S.read_ids(ROOT / f) for f in files)
    alone, _ = deck([BLOCKS], files=files[0])
    e4b, _ = deck([BLOCKS])
    n1, n2 = len(block1), len(block1) + len(similar)
    assert with_hard.tasks[:n1] == alone.tasks and set(alone.tasks) == set(block1)
    assert set(with_hard.tasks[n1:n2]) == set(similar) and set(with_hard.tasks[n2:]) == set(hard)
    assert e4b.tasks == with_hard.tasks[:n2]
