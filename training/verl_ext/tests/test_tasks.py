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


def test_repo_id() -> str:
    """A task id that is not a test task but comes from a test task's repo."""
    repo = sorted(S.outside_test_ids())[0].rsplit("-", 1)[0]
    bad = f"{repo}-999999"
    assert bad not in S.outside_test_ids()
    return bad


BAD = {   # case: (an id that must never train, the start of the error check_outside_train_only raises)
    "outside test task": (lambda: sorted(S.outside_test_ids() - S.kaggle_test_ids())[0],
                          "outside train candidates include 1 test task"),
    "test repo": (test_repo_id, r"outside train candidates include 1 task\(s\) from a test repo"),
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
