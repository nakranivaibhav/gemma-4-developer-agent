"""No test task can reach training: the pool every tasks config names passes the sync loop's own train-only checks
(training/rl/sampler.py), which the deck (phase 3) calls again at load time.

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_tasks.py
"""
import pytest

from training.rl import sampler as S
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_compose import OPTIONS, compose


def pool_files(cfg) -> list[str]:
    """data.train_files as a list: one pool file, or several."""
    files = cfg.data.train_files
    return [files] if isinstance(files, str) else list(files)


CURRENT = ["train_v4", "train_small_v4"]                       # the train sets (docs/splits.md, frozen 2026-11-16)
CUTS = ["train_v4_rest"]                                       # lists cut from them (2026-11-21)
BLOCKS = ["train_v4_blocks"]                                   # block-ordered deals over CURRENT / CUTS
OLD = sorted(set(OPTIONS["tasks"]) - set(CURRENT) - set(CUTS) - set(BLOCKS))  # sets of earlier runs: tasks from test_v5's repos


@pytest.mark.parametrize("name", CURRENT + CUTS + BLOCKS)
def test_pool_is_train_only(name):
    cfg = compose([f"tasks={name}"])
    ids = [t for f in pool_files(cfg) for t in S.read_ids(ROOT / f)]
    assert len(ids) == len(set(ids)) > 0
    S.check_outside_train_only(ids)               # no outside test task, no test repo, no holdout-like repo
    assert not set(ids) & S.kaggle_test_ids()     # no Kaggle test task
    assert cfg.ext.tasks.kaggle_frac == 0         # every Kaggle task is test since test_v4 (2026-11-06)


@pytest.mark.parametrize("name", OLD)
def test_an_old_set_does_not_load(name):
    """Every tasks file from before test_v5 holds tasks of a test_v5 repo (some are test tasks themselves): the
    check refuses its list, and so does the deck a run builds from it."""
    cfg = compose([f"tasks={name}"])
    with pytest.raises(ValueError, match="outside train candidates include"):
        S.check_outside_train_only([t for f in pool_files(cfg) for t in S.read_ids(ROOT / f)])
    with pytest.raises(ValueError, match="outside train candidates include"):
        deck([f"tasks={name}"])


def test_the_default_set_is_train_v4():
    assert compose().data.train_files == "tasks/test_v5_lists/train_v4.ids"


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
    f.write_text("\n".join(pool()[:5]) + "\n")
    d, cfg = deck(files=str(f))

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


@pytest.mark.parametrize("tasks", ["tasks=train_v4", "tasks=train_small_v4"])
def test_the_epoch_guard_does_not_end_a_60_step_run(tasks):
    """verl stops at total_epochs, counted as steps // (tasks // train_batch_size): 8 groups a step over 1,100 tasks
    is 137 steps an epoch, so 60 steps stay in epoch 0 however often the list is dealt."""
    cfg = compose([tasks, "data.train_batch_size=8"])
    n = sum(len(S.read_ids(ROOT / f)) for f in pool_files(cfg))
    assert n // cfg.data.train_batch_size * cfg.trainer.total_epochs >= cfg.trainer.total_training_steps == 60


# ------------------------------------------- the judged set (docs/train_set_relevant.md sections 11 to 13)
JUDGED = "tasks=relevant_judged"


def written_texts() -> dict:
    """The written PR texts by row id (results/written_pr_texts.jsonl): {id, base_id, part, text}."""
    import json

    return {w["id"]: w for w in map(json.loads, open(ROOT / "results/written_pr_texts.jsonl"))}


def folded_texts() -> dict:
    """The PR texts with the note worked in, by row id (results/folded_pr_texts.jsonl): {id, base_id, set, text}."""
    import json

    return {w["id"]: w for w in map(json.loads, open(ROOT / "results/folded_pr_texts.jsonl"))}


def test_judged_pools_are_the_judged_set():
    """The three pool files against the judge's table (results/second_block_judge.csv). Block 1 is the first 1,000
    minus its unfair tasks, in the same order. The similar part is fair and the same kind of change as a Kaggle task;
    the hard part is fair, and difficulty 3 with a fix over 200 tokens or difficulty 4-5. A new task has a PR text
    without a "Requirements:" list: a PR row of train_v3 without a note, a PR row whose note was worked into its text
    (it was judged with the note), or a written text for a task that has an issue row only. It is no task of block 1,
    and its repo gives at most 5 tasks to the new block. Fair: the judge says so, or a teacher model solved the task
    from the same text."""
    import collections
    import csv

    cfg = compose([JUDGED])
    first = S.read_ids(ROOT / compose([RELEVANT]).data.train_files)
    block1, similar, hard = (S.read_ids(ROOT / f) for f in pool_files(cfg))
    meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/train_v3.csv"))}
    written, folded = written_texts(), folded_texts()
    judged = list(csv.DictReader(open(ROOT / "results/second_block_judge.csv")))
    kept = {r["id"]: r for r in judged if r["kept"]}

    def fair(r):
        return r["fair"] == "yes" or r["teacher_solved"] == "yes"

    def row(t):                # a written text's task: its issue row's difficulty, repo and fix size
        return meta[t] if t in meta else {**meta[written[t]["base_id"]], "text_form": "pr", "note": "none"}

    def is_hard(r):
        return r["difficulty"] in "45" or (r["difficulty"] == "3" and r["size_bin"] not in ("<=50", "51-200"))

    assert len(kept) == sum(bool(r["kept"]) for r in judged)                 # a task is kept once
    assert block1 == [t for t in first if fair(kept.get(t) or {"fair": "no", "teacher_solved": ""})]
    assert (len(block1), len(similar), len(hard)) == (978, 690, 889)
    for part, ids in (("block1", block1), ("similar", similar), ("hard", hard)):
        assert {t for t, r in kept.items() if r["kept"] == part} == set(ids)
    assert all(fair(kept[t]) for t in similar + hard) and all(kept[t]["same_kind_as"] for t in similar)
    new = [row(t) for t in similar + hard]
    assert {r["text_form"] for r in new} == {"pr"}
    noted = [t for t in similar + hard if row(t)["note"] != "none"]         # the rows that had a note: 761, all folded
    assert len(noted) == 761 and set(noted) <= set(folded)
    assert {t for t in similar + hard if kept[t]["set"] in ("noted", "noted_hard")} == set(noted)
    assert not any(row(t)["note"] != "none" for t in block1)
    assert not any(is_hard(row(t)) for t in similar) and all(is_hard(row(t)) for t in hard)
    tasks = [row(t)["base_id"] for t in block1 + similar + hard]
    assert len(tasks) == len(set(tasks)) == 2557                             # one row a task over the three files
    assert max(collections.Counter(r["repo"] for r in new).values()) == 5
    # the written texts: 57, all in the new block, each for a task whose only row in train_v3 is its issue row
    assert set(written) <= set(similar + hard) and len(written) == 57
    for t, w in written.items():
        assert t == w["base_id"] + "_pr" and t not in meta and kept[t]["kept"] == w["part"]
        assert meta[w["base_id"]]["text_form"] == "issue" and kept[t]["set"] == "written"


def test_judged_rows_file_holds_every_task():
    """The set's task file (analysis/task_sampler/relevant_rows.py): one row a task in the pool files' order, each
    with an image. A train_v3 row without a note is the same row; a row with a note is the same row with the text that
    has the note worked in, and note folded; a written text's row is its task's issue row with the new id, the written
    text, text_form pr and note written. No changed text has a line that is a "Requirements" heading."""
    import json
    import re

    from training.verl_ext import sandbox

    cfg = compose([JUDGED])
    ids = [t for f in pool_files(cfg) for t in S.read_ids(ROOT / f)]
    path = ROOT / cfg.ext.tasks.outside_jsonl
    rows = {r["instance_id"]: r for r in map(json.loads, open(path))}
    assert list(rows) == ids and all(r["docker_image"] for r in rows.values())
    written, folded = written_texts(), folded_texts()
    need = set(ids) | {w["base_id"] for w in written.values()}
    with open(ROOT / "data/outside/train_v3/train_v3.jsonl") as fh:
        big = {r["instance_id"]: r for r in map(json.loads, fh) if r["instance_id"] in need}
    for t, r in rows.items():
        if t not in written and big[t]["note"] == "none":
            assert r == big[t]
            continue
        if t not in written:
            assert "\nRequirements:" in big[t]["problem_statement"]
            assert r == {**big[t], "problem_statement": folded[t]["text"], "note": "folded"}
            assert not re.search(r"^[\s#*_>-]*requirements?[\s:*_]*$", r["problem_statement"], re.I | re.M)
            continue
        changed = {"instance_id": t, "problem_statement": written[t]["text"], "text_form": "pr", "note": "written",
                   "repaired": True}
        assert r == {**big[written[t]["base_id"]], **changed} and "Requirements:" not in r["problem_statement"]
    assert sum(r["note"] == "written" for r in rows.values()) == len(written)
    assert sum(r["note"] == "folded" for r in rows.values()) == 761
    assert not any(r["note"] in ("note", "full_note") for r in rows.values())
    tr = sandbox.TaskRows(path)                       # what a try's harness is handed: the one row, by its id
    assert all(json.loads(tr.line(t)) == rows[t] for t in list(written)[:5] + ids[:5])


# ------------------------------------------------------------------- the current train sets (docs/splits.md)
def sha256(path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("name, n", [("train_v4", 2935), ("train_small_v4", 1100)])
def test_a_train_set_is_the_frozen_one(name, n):
    """The list a run deals (tracked in git) and its task file (local) are the frozen files: the hashes of
    data/outside/<set>/FROZEN.json. One row a task, in the list's order, each with an image, and a try's harness is
    handed that row by its id."""
    import json

    from training.verl_ext import sandbox

    cfg = compose([f"tasks={name}"])
    assert cfg.data.train_files == f"tasks/test_v5_lists/{name}.ids"
    ids = S.read_ids(ROOT / cfg.data.train_files)
    frozen = json.loads((ROOT / f"data/outside/{name}/FROZEN.json").read_text())
    assert frozen["name"] == name and frozen["tasks"] == len(ids) == len(set(ids)) == n
    assert sha256(ROOT / cfg.data.train_files) == frozen["files"][f"{name}.ids"]
    path = ROOT / cfg.ext.tasks.outside_jsonl
    assert sha256(path) == frozen["files"][f"{name}.jsonl"]
    rows = {r["instance_id"]: r for r in map(json.loads, open(path))}
    assert list(rows) == ids and all(r["docker_image"] for r in rows.values())
    assert len({r["docker_image"] for r in rows.values()}) == n                 # one image a task
    tr = sandbox.TaskRows(path)
    assert all(json.loads(tr.line(t)) == rows[t] for t in ids[:5] + ids[-5:])
    d, _ = deck([f"tasks={name}"])
    assert sorted(d.tasks) == sorted(ids) and d.tasks != ids


def test_the_rest_is_the_big_set_minus_the_small_one():
    """train_v4_rest is train_v4 without train_small_v4's tasks, in train_v4's order (the tasks the small set's runs
    never saw)."""
    big, small, rest = (S.read_ids(ROOT / f"tasks/test_v5_lists/{n}.ids") for n in CURRENT + CUTS)
    assert rest == [t for t in big if t not in set(small)] and len(rest) == 1835


def test_the_small_set_is_cut_from_the_big_one():
    """Every task of train_small_v4 is a task of train_v4, with the same row. Neither holds a test_v5 task, a task
    of a test_v5 repo (tasks/test_v5_lists/train_drop_repos.txt) or a Kaggle reserve task."""
    import json

    big, small = (S.read_ids(ROOT / f"tasks/test_v5_lists/{n}.ids") for n in CURRENT)
    assert set(small) < set(big)
    rows = [{r["instance_id"]: r for r in map(json.loads, open(ROOT / f"data/outside/{n}/{n}.jsonl"))} for n in CURRENT]
    assert all(rows[1][t] == rows[0][t] for t in small)
    test_repos = set(S.read_ids(ROOT / "tasks/test_v5_lists/train_drop_repos.txt"))
    assert len(test_repos) == 121 and not {r["repo"] for r in rows[0].values()} & test_repos
    test = set(S.read_ids(ROOT / "data/outside/test_v5/test_v5_outside.ids"))
    base = {t.removesuffix("_pr") for t in test}
    assert len(test) == 130 and not {t for t in big if t.removesuffix("_pr") in base}
    assert not set(big) & set(S.read_ids(ROOT / "tasks/test_v5_lists/kaggle_to_train.ids"))


@pytest.mark.parametrize("name", CURRENT)
def test_the_image_list_is_the_runs_own_deal(name):
    """env/prepull.sh's list (python -m training.verl_ext.images <tasks file>) names the images in the order the
    run's deck deals their tasks, for a tasks file of its own and for one built on another (train_small_v4)."""
    import json
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-m", "training.verl_ext.images", f"training/verl_ext/config/tasks/{name}.yaml"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    d, cfg = deck([f"tasks={name}"])
    image = {r["instance_id"]: r["docker_image"] for r in map(json.loads, open(ROOT / cfg.ext.tasks.outside_jsonl))}
    assert out == [image[t] for t in d.tasks]
