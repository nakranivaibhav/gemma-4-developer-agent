"""Launch a run on verl's v1 trainer with our configs (docs/async_rl.md section 5).

    envs/verl/bin/python -m training.verl_ext.main --config-name e4b_async_v1 topology=sync_2gpu sandbox=local

Same steps as verl's own entry point (verl/trainer/main_ppo.py main): device check, verl's config validation, then
run_ppo with the v1 task runner. Every process must import our patches: verl imports the packages named in
VERL_USE_EXTERNAL_MODULES at the end of its own __init__, and the repo root must be on the path. This process is
patched already (`-m training.verl_ext.main` imports the package first) and also gets both variables in os.environ;
every Ray worker gets them through the job's runtime_env, which Ray applies on any cluster. A worker inheriting the
driver's environment is not enough: when ray.init() joins a cluster started elsewhere (RAY_ADDRESS, or a `ray start`
left running), the workers carry that shell's environment and would run without our patches (review 2026-11-09).
"""
import os
from pathlib import Path

import hydra

ROOT = Path(__file__).resolve().parents[2]
EXT = "training.verl_ext"


def worker_env() -> dict[str, str]:
    """The two variables every process needs, merged with what this process already has."""
    path = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    mods = [m for m in os.environ.get("VERL_USE_EXTERNAL_MODULES", "").split(",") if m]
    return {"PYTHONPATH": os.pathsep.join(dict.fromkeys([str(ROOT), *path])),
            "VERL_USE_EXTERNAL_MODULES": ",".join(dict.fromkeys([*mods, EXT]))}


def set_worker_env(config) -> None:
    """This process (before it imports verl) and the Ray job's runtime_env (read by verl's run_ppo at ray.init)."""
    from omegaconf import open_dict

    env = worker_env()
    os.environ.update(env)
    with open_dict(config):
        ray_init = config.ray_kwargs.ray_init
        if ray_init.get("runtime_env") is None:
            ray_init.runtime_env = {}
        if ray_init.runtime_env.get("env_vars") is None:
            ray_init.runtime_env.env_vars = {}
        ray_init.runtime_env.env_vars.update(env)


@hydra.main(config_path="config", config_name="e4b_async_v1", version_base=None)
def main(config) -> None:
    set_worker_env(config)
    from verl.trainer.main_ppo import TaskRunnerV1, need_critic, need_reference_policy, run_ppo
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device

    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    assert config.trainer.use_v1, "our runs use verl's v1 trainer"
    run_ppo(config, task_runner_class=TaskRunnerV1)


if __name__ == "__main__":
    main()
