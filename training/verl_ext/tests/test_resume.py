"""Phase 7, block F (docs/async_rl.md section 9): a run restarted from a checkpoint goes on where it was.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_resume.py -q      # the deck
    VERL_GPU_TESTS=1 VERL_GPU_TESTS_MB=30000 envs/verl/bin/python -m pytest -s \
        training/verl_ext/tests/test_resume.py -k live                                                  # ~40 min

verl's v1 trainer builds its train dataloader in _init_dataloader: our deck (deck.py, D1) through verl's sequential
sampler (`data.shuffle: false`), one prompt per fetch (verl sets gen_batch_size 1 in the async modes and with
filter_groups, which the recipe turns on, so in sync too), no worker processes. A checkpoint saves the dataloader's
state as data.pt (_save_checkpoint); a restart builds a new dataloader and loads it (_load_checkpoint). In the async
modes, prompts fetched before the checkpoint and not yet trained are in the TransferQueue's checkpoint: fit() queues
the pending and running ones again under the new step with the same uid (_reissue_inflight_prompts), and finished
ones are sampled as they are. So the deck goes on after the last prompt fetched, not after the last one trained.
A group trained at step k cannot be trained again after a restart from checkpoint k: verl clears a group's prompt key
when it samples it (replay_buffer._materialize_batch), and only prompt keys are sampled; its trajectories are still
in the queue when the checkpoint is written (fit clears them after) and come back without a prompt key.

The live test runs that on this GPU, with the task containers on a remote Docker host (sandbox config
VERL_LIVE_SANDBOX, default revideo: no task container runs on this machine): colocate_async, 1 group of 8 tries per step, 2 steps; it kills the
whole run (systemd unit: trainer, Ray, harnesses) a few seconds after checkpoint 1, removes the run's containers,
starts it again with the recipe's resume_mode auto and checks the run's files.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import types
from pathlib import Path

import pytest
import torch

from training.verl_ext.tests.conftest import ROOT, gpu_free_mb
from training.verl_ext.tests.test_compose import compose


def dataloader(mode: str):
    """verl's own _init_dataloader on a stand-in trainer: the run file (its pool) with `mode`'s topology."""
    from verl.trainer.ppo.v1 import trainer_base

    topology = {"sync": "sync_1gpu", "colocate_async": "colocate_2gpu"}[mode]
    cfg = compose([f"topology={topology}", "trainer.n_gpus_per_node=1", "data.train_batch_size=8",
                   "actor_rollout_ref.actor.ppo_mini_batch_size=8"])
    assert cfg.trainer.v1.trainer_mode == mode
    fake = types.SimpleNamespace(config=cfg, tokenizer=None, processor=None, trainer_mode=mode,
                                 parameter_sync_step=1)            # set in verl's __init__ (trainer_base.py:131)
    trainer_base.PPOTrainer._init_dataloader(fake)
    return fake.train_dataloader


@pytest.mark.parametrize("mode", ["colocate_async", "sync"])
def test_deck_goes_on_after_a_restart(mode, tmp_path):
    """Fetch 11 prompts, save the state as a checkpoint does, build a new dataloader and load it as a restart does:
    the next fetch is the deck's next task, and the rest of the deal is the deck's order without a repeat."""
    first = dataloader(mode)
    deck = first.dataset.tasks
    assert first.batch_size == 1 and first.num_workers == 0 and type(first.sampler).__name__ == "SequentialSampler"
    it = iter(first)
    seen = [next(it)["task_id"][0] for _ in range(11)]
    assert seen == deck[:11]
    torch.save(first.state_dict(), tmp_path / "data.pt")

    again = dataloader(mode)
    assert again.dataset.tasks == deck                     # the same deal: the pool shuffled with seed 0
    again.load_state_dict(torch.load(tmp_path / "data.pt", weights_only=False))
    assert [b["task_id"][0] for b in again] == deck[11:]


# --- live -----------------------------------------------------------------------------------------------------------

POOL = ["python__mypy_extensions-47", "peterbe__premailer-258", "jamescooke__flake8-aaa-14", "globocom__m3u8-125",
        "cwacek__python-jsonschema-objects-176", "timvink__mkdocs-table-reader-plugin-18", "encode__starlette-1648",
        "tlsfuzzer__python-ecdsa-281",          # block E's 3-step run (blocke_sync3): 7-8 of 8 groups mixed per step
        "elastic__rally-507", "tobymao__sqlglot-4239", "vitalik__django-ninja-1427", "joke2k__faker-1193",
        "coderedcorp__wagtail-cache-62", "Cambridge-ICCS__TCTrack-118", "lightstep__lightstep-tracer-python-106",
        "seek-oss__aec-376"]                    # the recipe deck's first others: 16, so filter_groups' refills never
                                                # reach the epoch's end, where verl would deal the deck again
SANDBOX = os.environ.get("VERL_LIVE_SANDBOX", "revideo")   # a config in config/sandbox/ with a remote host
KILL_AFTER_S = 20                               # after checkpoint 1: step 2 is under way, checkpoint 2 minutes off
WAIT_S = 3600


def launch(unit: str, run: Path, log: Path) -> None:
    """The run as a systemd user unit, so a kill of the unit takes every process of it (the harnesses start their
    own sessions, and Ray its own processes). The exit code goes to <log>.exit when the trainer ends by itself."""
    cmd = [str(ROOT / "envs/verl/bin/python"), "-m", "training.verl_ext.main", "--config-name", "e4b_async_v1",
           "topology=colocate_2gpu", f"sandbox={SANDBOX}", "trainer.n_gpus_per_node=1",
           "actor_rollout_ref.rollout.agent.num_workers=2", f"data.train_files={run / 'pool.txt'}",
           "data.train_batch_size=1", "actor_rollout_ref.actor.ppo_mini_batch_size=1",
           "ext.harness.wall_guard_minutes=60", "ext.sandbox.wait_max_s=7200", "trainer.total_training_steps=2",
           f"trainer.experiment_name={run.name}", f"trainer.default_local_dir={run}"]
    shell = f"{shlex.join(cmd)} >> {shlex.quote(str(log))} 2>&1; echo $? > {shlex.quote(str(log))}.exit"
    env = [f"--setenv={k}={os.environ[k]}" for k in ("PATH", "HOME", "CUDA_VISIBLE_DEVICES", "SSH_AUTH_SOCK")
           if k in os.environ]                  # ssh to the Docker host may need the agent
    subprocess.run(["systemd-run", "--user", f"--unit={unit}", "--collect", f"--working-directory={ROOT}", *env,
                    "bash", "-c", shell], check=True)


def until(what: str, ok, timeout_s: float = WAIT_S, every_s: float = 2.0) -> None:
    end, said = time.monotonic() + timeout_s, time.monotonic()
    while not ok():
        assert time.monotonic() < end, f"no {what} after {timeout_s:.0f} s"
        if time.monotonic() - said > 300:
            print(f"waiting for {what}", flush=True)
            said = time.monotonic()
        time.sleep(every_s)


def unit_active(unit: str) -> bool:
    out = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True).stdout.strip()
    return out in ("active", "activating", "deactivating")


def docker_env() -> dict[str, str]:
    """The environment for the docker CLI on the sandbox's remote host (over ssh, as sandbox.clear_run reaches it)."""
    host = compose([f"sandbox={SANDBOX}"]).ext.sandbox.host
    assert host, f"sandbox={SANDBOX} has no remote host: task containers do not run on this machine"
    return {**os.environ, "DOCKER_HOST": f"ssh://{host}"}


def containers(prefix: str) -> list[str]:
    out = subprocess.run(["docker", "ps", "-a", "--filter", "label=swegemma_run", "--format",
                          '{{.ID}} {{.Label "swegemma_run"}}'], capture_output=True, text=True, check=True,
                         env=docker_env()).stdout
    return [p[0] for p in (line.split(maxsplit=1) for line in out.splitlines()) if len(p) == 2 and p[1].startswith(prefix)]


def processes_naming(path: Path) -> list[int]:
    got = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if str(path).encode() in (p / "cmdline").read_bytes():
                got.append(int(p.name))
        except OSError:
            pass
    return got


def metric_steps(run: Path) -> list[list[dict]]:
    """Per launch (metrics_<stamp>.jsonl, one per launch), its logged steps' data."""
    return [[{"step": r["step"], **r["data"]} for r in map(json.loads, f.read_text().splitlines())]
            for f in sorted(run.glob("metrics_*.jsonl"))]


def adam_steps(ckpt: Path) -> set[float]:
    state = torch.load(ckpt / "actor/optim_world_size_1_rank_0.pt", weights_only=False, map_location="cpu")["state"]
    return {float(v["step"]) for v in state.values()}


def tries(run: Path) -> dict[str, dict]:
    """{uid prefix: {"task", "steps": queue steps, "running": a try without rows.json}} over the try folders
    (<exp>_s<step>_<uid[:8]>_p<k>[_a<n>]) that have their task file; a uid with two tasks raises."""
    got = {}
    for d in (run / "tries").glob("step_*/*"):
        if not (d / "task.ids").exists():
            continue
        m = re.fullmatch(rf"{re.escape(run.name)}_s(\d{{4}})_([0-9a-f]{{8}})_p\d+(_a\d+)?", d.name)
        g = got.setdefault(m.group(2), {"task": (d / "task.ids").read_text().strip(), "steps": set(), "running": False})
        assert g["task"] == (d / "task.ids").read_text().strip(), f"uid {m.group(2)}: two tasks"
        g["steps"].add(int(m.group(1)))
        g["running"] |= not (d / "rows.json").exists()
    return got


@pytest.mark.gpu(mb=30000)
def test_live_kill_mid_step_and_resume():
    from training.verl_ext.deck import deal_order

    run = ROOT / "runs/rl" / time.strftime("resume_live_%Y%m%dT%H%M%SZ", time.gmtime())
    run.mkdir(parents=True)
    (run / "pool.txt").write_text("\n".join(POOL) + "\n")
    tracker, trained = run / "latest_checkpointed_iteration.txt", run / "trained.jsonl"
    unit = run.name.replace("_", "-")

    launch(f"{unit}-1", run, run / "launch1.log")
    until("checkpoint 1", lambda: tracker.exists() and tracker.read_text().strip() == "1")
    time.sleep(KILL_AFTER_S)
    subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", f"{unit}-1"], check=True)
    until("the killed unit to stop", lambda: not unit_active(f"{unit}-1"), 120, 1)
    assert not (run / "launch1.log.exit").exists() and not (run / "global_step_2").exists(), "killed too late"
    print(f"killed {unit}-1 {KILL_AFTER_S} s after checkpoint 1; {len(containers(run.name + '_'))} containers left",
          flush=True)
    assert not processes_naming(run), "a process of the killed run is still alive"
    left = containers(run.name + "_")
    if left:
        subprocess.run(["docker", "rm", "-f", *left], capture_output=True, check=True, env=docker_env())
    until("the GPU to be free", lambda: gpu_free_mb() >= 30000, 300, 5)
    lines_before = len(trained.read_text().splitlines())
    before = tries(run)
    dealt = torch.load(run / "global_step_1/data.pt", weights_only=False)["_sampler_iter_state"]["samples_yielded"]

    launch(f"{unit}-2", run, run / "launch2.log")
    until("the resumed run to end", lambda: (run / "launch2.log.exit").exists())
    assert (run / "launch2.log.exit").read_text().strip() == "0", "the resumed run failed: see launch2.log"
    log2 = (run / "launch2.log").read_text(errors="replace")
    assert f"Resuming from {run}/global_step_1" in log2
    restored = re.search(r"Restored (\d+) training prompt groups from TransferQueue", log2)
    assert restored and int(restored.group(1)) >= 1, "nothing restored from the queue's checkpoint"

    # The step counter: launch 1 logged step 1 only, launch 2 step 2 only; both steps updated the weights.
    m = metric_steps(run)
    assert [[r["step"] for r in launch_] for launch_ in m] == [[1], [2]]
    assert all(r["verl_ext/skipped_no_signal"] == 0 for launch_ in m for r in launch_)
    # The optimizer: restored at step 1, so Adam has taken 2 steps by checkpoint 2 (a fresh one would show 1).
    assert adam_steps(run / "global_step_1") == {1.0} and adam_steps(run / "global_step_2") == {2.0}
    # No group trained twice: step 1's group (launch 1) and step 2's (launch 2) differ; a step-2 line from launch 1
    # (killed before its update) may repeat launch 2's group, which is right: that step never finished.
    lines = [json.loads(x) for x in trained.read_text().splitlines()]
    first, second = lines[:lines_before], lines[lines_before:]
    assert [x["step"] for x in first][:1] == [1] and [x["step"] for x in second] == [2]
    assert set(first[0]["groups"]).isdisjoint(second[0]["groups"]) and len(first[0]["groups"]) == 1
    # The deck: checkpoint 1 had dealt deck[:dealt]; launch 1 dealt those and the prompts fetched after it (queued
    # at step 2, lost with the kill); launch 2's new uids deal on from deck[dealt], each task once.
    deck = deal_order(POOL)
    seen = tries(run)
    new = {u: g for u, g in seen.items() if u not in before}
    tasks1 = [g["task"] for g in before.values()]
    assert len(set(tasks1)) == len(tasks1) and set(tasks1) <= set(deck[:dealt + len(tasks1)])
    assert sorted(g["task"] for g in new.values()) == sorted(deck[dealt:dealt + len(new)])
    assert {1} <= set().union(*(g["steps"] for g in before.values())) and all(2 in g["steps"] for g in new.values())
    # The queue's restore: a group of launch 1 queued at step 1, not trained at step 1 and still running at the kill
    # was running at checkpoint 1, so launch 2 queues it again under step 2 with the same uid.
    step1 = first[0]["groups"][0][:8]
    for u, g in before.items():
        if g["steps"] == {1} and u != step1 and g["running"]:
            assert 2 in seen[u]["steps"], f"group {u} ({g['task']}) was in flight at checkpoint 1 and not queued again"
    assert {x[:8] for x in (first[0], second[0]) for x in x["groups"]} <= set(seen)
    assert not containers(run.name + "_"), "the resumed run left containers"
    print(f"RESUME ok: step 1 trained {seen[step1]['task']}, step 2 {seen[second[0]['groups'][0][:8]]['task']}; "
          f"{restored.group(1)} group(s) restored; checkpoint 1 had dealt {dealt}; launch 1 {len(before)} tasks, "
          f"launch 2 {len(new)} new", flush=True)
