"""main.py's launch steps that touch the run folder, on the CPU (block E review, 2026-11-10).

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_main.py -q
"""
from __future__ import annotations

from omegaconf import OmegaConf, open_dict

from training.verl_ext import main
from training.verl_ext.tests.test_compose import compose


def run_config(tmp_path, keep=3):
    cfg = compose()
    with open_dict(cfg):
        cfg.trainer.default_local_dir = str(tmp_path / "run")
        cfg.trainer.max_actor_ckpt_to_keep = keep
        cfg.ray_kwargs.ray_init.runtime_env = {"env_vars": {}}
    return cfg


def test_launch_files_are_the_launchs_own(tmp_path, monkeypatch):
    """The metrics file and the composed config are named by the launch's UTC start; a logger path already set in the
    shell is not reused (verl's file logger opens it with "wb" and would erase that file)."""
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(tmp_path / "old.jsonl"))
    cfg = run_config(tmp_path)
    path = main.launch_files(cfg, "20261110T060000Z")
    run = tmp_path / "run"
    assert path == run / "metrics_20261110T060000Z.jsonl"
    assert main.os.environ["VERL_FILE_LOGGER_PATH"] == str(path)
    assert cfg.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH == str(path)
    saved = OmegaConf.load(run / "config_20261110T060000Z.yaml")
    assert saved.trainer.default_local_dir == str(run) and saved.algorithm.adv_estimator == "try_rloo"


def test_prune_keeps_the_newest_and_the_tracked_step(tmp_path):
    """Old launches' checkpoints past max_actor_ckpt_to_keep go at launch; the step the tracker names (what resume
    loads) stays even when it is not among the newest, as after a crash during a later save."""
    run = tmp_path / "run"
    for step in range(1, 7):
        (run / f"global_step_{step}" / "actor").mkdir(parents=True)
    (run / "global_step_x").mkdir()                     # not a step folder: left alone
    (run / "latest_checkpointed_iteration.txt").write_text("2\n")
    gone = main.prune_checkpoints(run_config(tmp_path))
    assert sorted(p.name for p in gone) == ["global_step_1", "global_step_3"]
    assert sorted(p.name for p in run.iterdir() if p.is_dir()) == [
        "global_step_2", "global_step_4", "global_step_5", "global_step_6", "global_step_x"]
    assert main.prune_checkpoints(run_config(tmp_path, keep=None)) == []
    assert main.prune_checkpoints(run_config(tmp_path / "none")) == []          # no run folder yet


def test_hydra_writes_in_the_run_folder():
    """Hydra's own files go to <run>/hydra, not ./outputs/<date>/<time> in the repo root."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from training.verl_ext.tests.conftest import CONFIG

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        cfg = hydra_compose(config_name="e4b_async_v1", overrides=["trainer.default_local_dir=runs/rl/x"],
                            return_hydra_config=True)
    assert OmegaConf.select(cfg, "hydra.run.dir") == "runs/rl/x/hydra"
