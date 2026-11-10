"""The two servers phase 2 compares (docs/async_rl.md section 9), each on one GPU:
- hybrid_replica: verl's actor and its vLLM replica, started as verl's v1 sync trainer starts them;
- harness_server: run 9's rollout server, started as run 9's sampler started it.
For the serving tests and measurements (phase 2) and the live agent-loop test (phase 3); a training run uses main.py.

hybrid_replica takes TrainerBase._setup's steps for the actor-rollout role only (verl/trainer/ppo/v1/trainer_base.py:
the worker group, init_model, LLMServerManager.create, a naive CheckpointEngineManager, sleep_replicas). No
dataloader, reward or agent loop. The replica comes back asleep with no LoRA: model "main_lora" answers 503 (patch
H1) until the caller's first push, which PPOTrainerSync.on_init_end makes in a run.

    with hybrid_replica(config) as server:
        server.url          # http://host:port/v1, vLLM's OpenAI server; model "main_lora" is the pushed LoRA (H1)
        server.push(step)   # wake the replica and push the actor's LoRA, as on_init_end (step 0) and on_step_end do
        server.sleep()      # free the GPU for training, as on_sample_end does
        server.run_on_actor(zero_lora_b)    # a function run in the actor's worker process, the worker its argument

    with harness_server(adapter, log) as server:
        server.url          # model "main_lora" is `adapter`, read from disk at startup
        server.cmd          # the command line the server logged
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "data/external/models/gemma-4-e4b-it-qat-w4a16-ct"
REF = ROOT / "runs/rl/ref/e4b_v9_s0014_g4"          # run 9's step 14, frozen (ref/freeze.py)


@dataclass
class Replica:
    url: str
    actor: object       # verl's RayWorkerGroup of ActorRolloutRefWorker
    manager: object     # verl's LLMServerManager
    weights: object     # verl's CheckpointEngineManager, naive backend
    role: str           # the actor's name in its colocated worker class

    def push(self, step: int) -> None:
        self.weights.update_weights(step)

    def sleep(self) -> None:
        self.weights.sleep_replicas()

    def run_on_actor(self, fn) -> list:
        """fn(worker) in each actor worker process, `worker` being verl's ActorRolloutRefWorker (its
        execute_with_func_generator); the results, one per worker. Ray pickles `fn` by name: a module's function."""
        return self.actor.execute_all_sync(f"{self.role}_execute_with_func_generator", fn)


def zero_lora_b(worker) -> int:
    """For Replica.run_on_actor: every lora_B weight of the actor set to 0, so its LoRA adds nothing. The count."""
    import torch

    with torch.no_grad():
        b = [p for name, p in worker.actor.engine.module.named_parameters() if "lora_B" in name]
        for p in b:
            p.zero_()
    return len(b)


@contextmanager
def hybrid_replica(config):
    """`config`: a composed run config (its repo-relative paths are made absolute, main.absolute_paths). Ray runs
    locally for the duration."""
    import ray

    from training.verl_ext.main import absolute_paths, ray_runtime_env, set_worker_env

    absolute_paths(config)
    set_worker_env(config)
    ray.init(address="local", include_dashboard=False, runtime_env=ray_runtime_env(config))
    try:
        from verl.checkpoint_engine import CheckpointEngineManager
        from verl.single_controller.ray import (RayClassWithInitArgs, RayWorkerGroup, ResourcePoolManager,
                                                create_colocated_worker_cls)
        from verl.trainer.ppo.utils import Role
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.engine_workers import ActorRolloutRefWorker
        from verl.workers.rollout.llm_server import LLMServerManager

        role = str(Role.ActorRollout)
        pools = ResourcePoolManager(
            resource_pool_spec={"global_pool": [config.trainer.n_gpus_per_node] * config.trainer.nnodes},
            mapping={Role.ActorRollout: "global_pool"})
        pools.create_resource_pool()
        pool = pools.get_resource_pool(Role.ActorRollout)
        worker = RayClassWithInitArgs(cls=ray.remote(ActorRolloutRefWorker), config=config.actor_rollout_ref,
                                      distillation_config=config.get("distillation"), role=role)
        group = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=create_colocated_worker_cls({role: worker}),
                               device_name=config.trainer.device)
        actor = group.spawn(prefix_set={role})[role]
        actor.init_model()
        manager = LLMServerManager.create(config=config, worker_group=actor, rollout_resource_pool=pool)
        backend = omega_conf_to_dataclass(config.actor_rollout_ref.rollout.checkpoint_engine)
        backend.backend = "naive"                       # as TrainerBase._setup sets it for the colocated replicas
        weights = CheckpointEngineManager(config=backend, actor_wg=actor, replicas=manager.get_replicas())
        weights.sleep_replicas()
        yield Replica(url=f"http://{manager.get_addresses()[0]}/v1", actor=actor, manager=manager, weights=weights,
                      role=role)
    finally:
        ray.shutdown()


@dataclass
class Harness:
    url: str
    cmd: str            # the command line the server logged ("CMD ...")


@contextmanager
def harness_server(adapter: Path, log: Path, model_extra: str = "", env: dict | None = None):
    """Run 9's rollout server: kits/swe-agent/serve/serve_fast.sh from envs/harness with the settings run 9's sampler
    gave it (training/rl/rollout.py: SPEC empty, so no speculative decoding; MODEL_EXTRA --logprobs-mode
    processed_logprobs; MAX_NUM_SEQS 200), the rest at the script's defaults, on a free port. It serves `adapter` as
    model main_lora from an agent folder of its own next to `log`, removed after: hard links, or copies on another
    disk (run 9's adapter discovery refuses a symlink out of the folder). `model_extra`: more server flags; `env`:
    more environment."""
    agent = log.with_suffix(".agent")
    lora = agent / "adapters/main_lora"
    shutil.rmtree(agent, ignore_errors=True)
    lora.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        try:
            os.link(adapter / name, lora / name)
        except OSError:
            shutil.copy2(adapter / name, lora / name)
    port = free_port()
    server_env = {k: v for k, v in os.environ.items()
                  if k not in ("GPU_UTIL", "VLLM_EXTRA", "VLLM_PY", "TOOL_PARSER", "REASONING_PARSER", "ENABLE_LORA")}
    server_env.update(env or {})
    server_env.update(SERVE_PORT=str(port), MAX_NUM_SEQS="200", SPEC="", MODEL_DIR=str(MODEL),
                      MODEL_EXTRA=f"--logprobs-mode processed_logprobs {model_extra}".strip())
    with open(log, "w") as f:
        proc = subprocess.Popen(["bash", "kits/swe-agent/serve/serve_fast.sh", str(agent)], cwd=ROOT, env=server_env,
                                stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        url = f"http://127.0.0.1:{port}/v1"
        wait_up(url, proc, log)
        cmd = next(line for line in log.read_text().splitlines() if line.startswith("CMD "))
        yield Harness(url=url, cmd=cmd)
    finally:
        stop(proc)
        shutil.rmtree(agent, ignore_errors=True)


def pinned_adapter(group: str, ref: Path = REF) -> Path:
    """An adapter a frozen slice pins, checked against the sha256 it pins: group adapter_in (the policy that rolled
    out the step) or adapter_out_full_step (the step's output)."""
    pins = json.loads((ref / "manifest.json").read_text())[group]
    weights = next(p for p in pins if p.endswith("adapter_model.safetensors"))
    assert hashlib.sha256((ROOT / weights).read_bytes()).hexdigest() == pins[weights], weights
    return (ROOT / weights).parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(url: str, proc: subprocess.Popen, log: Path, minutes: int = 20) -> None:
    """Until the server lists its models; raises when it exits first."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(minutes * 12):
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited ({proc.returncode}), see {log}")
        try:
            with opener.open(url + "/models", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError(f"the server did not come up in {minutes} min, see {log}")


def stop(proc: subprocess.Popen) -> None:
    """SIGTERM to the server's process group (its API server and engine core), SIGKILL after 60 s."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        for _ in range(60):
            proc.poll()                         # reap the leader, or its zombie keeps the group alive
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(1)
        else:
            continue
        break
    proc.wait()
