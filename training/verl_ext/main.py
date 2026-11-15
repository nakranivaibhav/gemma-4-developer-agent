"""Launch a run on verl's v1 trainer with our configs (docs/async_rl.md section 5).

    envs/verl/bin/python -m training.verl_ext.main --config-name e4b_async_v1 topology=sync_2gpu sandbox=revideo

Same steps as verl's own entry point (verl/trainer/main_ppo.py main): device check, verl's config validation, then
run_ppo with the v1 task runner. Every process must import our patches: verl imports the packages named in
VERL_USE_EXTERNAL_MODULES at the end of its own __init__, and the repo root must be on the path. This process is
patched already (`-m training.verl_ext.main` imports the package first) and also gets both variables in os.environ;
every Ray worker gets them through the job's runtime_env, which Ray applies on any cluster. A worker inheriting the
driver's environment is not enough: when ray.init() joins a cluster started elsewhere (RAY_ADDRESS, or a `ray start`
left running), the workers carry that shell's environment and would run without our patches (review 2026-11-09).
"""
import os
import shutil
import threading
import time
from pathlib import Path

import hydra

ROOT = Path(__file__).resolve().parents[2]
EXT = "training.verl_ext"


def worker_env() -> dict[str, str]:
    """The variables every process needs, merged with what this process already has. verl's defaults turn on vLLM's
    runtime LoRA routes (VLLM_ALLOW_RUNTIME_LORA_UPDATING in constants_ppo.py), through which any HTTP client could
    unload or swap the served LoRA; run 9's server had them off. Ours win over verl's defaults (ray_runtime_env)."""
    path = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    mods = [m for m in os.environ.get("VERL_USE_EXTERNAL_MODULES", "").split(",") if m]
    return {"PYTHONPATH": os.pathsep.join(dict.fromkeys([str(ROOT), *path])),
            "VERL_USE_EXTERNAL_MODULES": ",".join(dict.fromkeys([*mods, EXT])),
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "0"}


def ray_runtime_env(config) -> dict:
    """The runtime_env verl's run_ppo starts Ray with (main_ppo.py:63-75): verl's defaults, then the platform's, then
    the run's own (set_worker_env), the last winning. Tests that start Ray themselves use it to run as training does."""
    from omegaconf import OmegaConf
    from verl.plugin.platform import get_platform
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

    default = get_ppo_ray_runtime_env(config)
    if config.transfer_queue.enable:
        default.setdefault("env_vars", {})["TRANSFER_QUEUE_ENABLE"] = "1"
    platform = get_platform().get_ray_init_kwargs().get("runtime_env", {})
    return OmegaConf.to_container(OmegaConf.merge(default, platform, config.ray_kwargs.ray_init.runtime_env))


def absolute_paths(config) -> None:
    """The run's repo-relative paths, made absolute: Ray workers do not start in the repo root (the run folder too:
    verl writes its checkpoints under trainer.default_local_dir as given)."""
    from omegaconf import open_dict

    with open_dict(config):
        config.trainer.default_local_dir = str(ROOT / config.trainer.default_local_dir)
        model, agent = config.actor_rollout_ref.model, config.actor_rollout_ref.rollout.agent
        model.path = str(ROOT / model.path)
        if model.get("lora_adapter_path"):
            model.lora_adapter_path = str(ROOT / model.lora_adapter_path)
        if agent.get("agent_loop_config_path"):
            agent.agent_loop_config_path = str(ROOT / agent.agent_loop_config_path)
        custom = config.data.get("custom_cls")
        if custom and custom.get("path"):
            custom.path = str(ROOT / custom.path)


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


def launch_files(config, stamp: str) -> Path:
    """Each launch's own files in the run folder, named by its UTC start: metrics_<stamp>.jsonl and config_<stamp>.yaml
    (the composed config as launched: paths absolute, the workers' env vars set). verl's file logger (trainer.logger "file") would write
    ./<project>/<experiment>.jsonl in the trainer's working directory, which under Ray is not the repo root, and
    truncates it at start; a path already set in the shell is not reused, as it would truncate an earlier launch's
    file. After set_worker_env, which makes the runtime_env's env_vars. -> the metrics file."""
    from omegaconf import OmegaConf, open_dict

    run = Path(config.trainer.default_local_dir)
    run.mkdir(parents=True, exist_ok=True)
    (run / f"config_{stamp}.yaml").write_text(OmegaConf.to_yaml(config))
    path = run / f"metrics_{stamp}.jsonl"
    os.environ["VERL_FILE_LOGGER_PATH"] = str(path)
    with open_dict(config):
        config.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH = str(path)
    return path


def prune_checkpoints(config) -> list[Path]:
    """verl deletes old checkpoints past trainer.max_actor_ckpt_to_keep counting only the current launch's saves (the
    list lives in the checkpoint manager's memory), so a resumed run never deletes the earlier launches' (about 1.7 GB
    each: the LoRA and its Adam moments). At launch, the global_step_* folders past the newest max_actor_ckpt_to_keep
    go, never the one latest_checkpointed_iteration.txt names (what resume_mode auto loads). -> the folders removed."""
    keep = config.trainer.get("max_actor_ckpt_to_keep")
    run = Path(config.trainer.default_local_dir)
    if not keep or not run.is_dir():
        return []
    steps = sorted((int(p.name.removeprefix("global_step_")), p) for p in run.glob("global_step_*")
                   if p.is_dir() and p.name.removeprefix("global_step_").isdigit())
    tracker = run / "latest_checkpointed_iteration.txt"
    latest = int(tracker.read_text().strip()) if tracker.exists() else None
    gone = [p for step, p in steps[:-keep] if step != latest]
    for p in gone:
        print(f"verl_ext: removing old checkpoint {p} (keeping the newest {keep} and step {latest})", flush=True)
        shutil.rmtree(p)
    return gone


@hydra.main(config_path="config", config_name="e4b_async_v1", version_base=None)
def main(config) -> None:
    from training.verl_ext.patches.trainer import TRY_RLOO, check_try_rloo

    if config.algorithm.adv_estimator == TRY_RLOO:
        check_try_rloo(config)                  # before any rollout: T7 checks again every step
    if not config.ext.sandbox.get("host") and os.environ.get("VERL_LOCAL_DOCKER") != "1":
        raise SystemExit("sandbox has no remote host: task containers run on a remote Docker host, not this "
                         "machine's Docker (the user's rule of 2026-11-10; VERL_LOCAL_DOCKER=1 overrides)")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    absolute_paths(config)
    set_worker_env(config)
    launch_files(config, stamp)
    prune_checkpoints(config)
    from verl.trainer.main_ppo import TaskRunnerV1, need_critic, need_reference_policy, run_ppo
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device

    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    assert config.trainer.use_v1, "our runs use verl's v1 trainer"
    clear(config, "at launch")
    stop = threading.Event()
    threading.Thread(target=watch_actors, args=(stop,), daemon=True).start()
    try:
        run_ppo(config, task_runner_class=TaskRunnerV1)
    finally:
        stop.set()
        try:                                    # stop the agent-loop workers first: tries they still let in after
            import ray                          # the clear would leave containers behind (block F review)
            if ray.is_initialized():
                ray.shutdown()
        except BaseException as e:              # also a late KeyboardInterrupt: the clear still runs
            print(f"verl_ext: ray.shutdown: {e!r}", flush=True)
        try:                                    # a failed clear must not hide why the run ended
            clear(config, "at the end")
        except BaseException as e:
            print(f"verl_ext: at the end: clear failed: {e!r}", flush=True)


NORMAL_ENDS = ("OUT_OF_SCOPE", "REF_DELETED",   # Ray's death reasons for an actor whose handles were all dropped,
               "RAY_KILL")                      # and one a process killed on purpose: verl's transfer_queue.close()
                                                # kills its own actors at the end of every run (block F review)


def died_badly(actor) -> bool:
    """An actor of the job that crashed (a segfault, Ray's memory monitor, a lost node), not one that ended because
    nothing referred to it any more or that a process ended with ray.kill (Ray lists those as DEAD too: block F
    review, 2026-11-10)."""
    if actor.state == "RESTARTING":
        return True
    if actor.state != "DEAD":
        return False
    reason = ((actor.death_cause or {}).get("actor_died_error_context") or {}).get("reason")
    return reason not in NORMAL_ENDS


def watch_actors(stop: threading.Event, every_s: float = 30.0) -> None:
    """Stop the run when one of its Ray actors dies. verl waits on a dead worker for ever: Ray's memory monitor killed
    both agent-loop workers when 128 tries started at once (block F, 2026-11-10), and the run then logged
    "running: 16" once a minute for an hour, which kept the watchdog's log heartbeat fresh. run_ppo shuts nothing down,
    so no actor of this job dies while it runs. The run's own job only: another session may run Ray on this machine."""
    import _thread

    import ray
    from ray.util.state import list_actors

    while not stop.wait(every_s):
        if not ray.is_initialized():
            continue
        try:
            ctx = ray.get_runtime_context()           # this run's cluster: with two on the machine, "auto" refuses
            dead = [a for a in list_actors(address=ctx.gcs_address, filters=[("job_id", "=", ctx.get_job_id())],
                                           detail=True, limit=10000)
                    if died_badly(a)]
        except Exception as e:                  # the state API can be briefly unreachable; try again next round
            print(f"verl_ext: actor watch: {e!r}", flush=True)
            continue
        if dead and not stop.is_set():
            for a in dead:
                print(f"verl_ext: Ray actor {a.class_name} (pid {a.pid}) is {a.state}: {a.death_cause}", flush=True)
            _thread.interrupt_main()            # run_ppo's ray.get raises KeyboardInterrupt; main's finally clears
            return


def clear(config, when: str) -> None:
    """The run's leftover harnesses and containers (sandbox.clear_run): a killed launch leaves its tries going, and an
    async run ends its last step with the next batch's tries still running (verl's TaskRunner only closes its queue)."""
    from training.verl_ext.sandbox import clear_run

    killed, removed = clear_run(config)
    print(f"verl_ext: {when}: {killed} harness(es) killed, {removed} container(s) removed", flush=True)
    if when == "at the end" and config.ext.sandbox.get("remove_pulled_images"):
        from training.verl_ext.images import remove_pulled

        gone, kept = remove_pulled(ROOT / config.trainer.default_local_dir / "images.json", config.ext.sandbox.host)
        print(f"verl_ext: {when}: {gone} pulled image(s) removed, {kept} still in use", flush=True)


if __name__ == "__main__":
    main()
