"""training/sft_takeover.py held_out(): the test_v5 split rule the packer applies with or without --drop-ids."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import sft_takeover  # noqa: E402


def make_root(tmp_path):
    d = tmp_path / "data/outside/test_v5"
    d.mkdir(parents=True)
    (d / "train_drop_repos.txt").write_text("Own/Repo\n")
    (d / "sft_drop.ids").write_text("listed__thing-7_pr\n")
    (d / "kaggle_to_train.ids").write_text("fastapi_100\n")
    return tmp_path


def test_another_task_of_a_test_repo_is_held_out(tmp_path):
    root = make_root(tmp_path)
    tasks = {"own__repo-12", "own__repo-13_pr", "Own__Repo-14_interface", "listed__thing-7", "fastapi_100",
             "free__repo-1", "own__repository-3", "fastapi_101"}
    assert sft_takeover.held_out(tasks, root) == {"own__repo-12", "own__repo-13_pr", "Own__Repo-14_interface",
                                                  "listed__thing-7", "fastapi_100"}


def test_no_split_folder_holds_nothing_out(tmp_path):
    assert sft_takeover.held_out({"own__repo-12"}, tmp_path) == set()
