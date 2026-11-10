"""Phase 3, live (docs/async_rl.md section 9): one task x 8 tries through SweAgentLoop, a verl replica on this GPU
and the task's container on revideo (default, sandbox/revideo.yaml) or with LIVE_SANDBOX=ec2 on the EC2 host
(sandbox/ec2.yaml, after `bash kits/swe-agent/outside/ec2_host.sh up`), reached through the sandbox's ssh tunnel. No
task container runs on this machine's Docker since 2026-11-10 (the user's rule).

    VERL_GPU_TESTS=1 envs/verl/bin/python -m pytest -s training/verl_ext/tests/test_agent_loop_live.py
    LIVE_SANDBOX=ec2 VERL_GPU_TESTS=1 envs/verl/bin/python -m pytest -s training/verl_ext/tests/test_agent_loop_live.py

The replica is started as verl's sync trainer starts it (serve.hybrid_replica, topology sync_2gpu on one GPU) and
serves the base agent's adapter, pushed once (step 0). The agent loop is called directly, as verl's agent-loop worker
calls it, with a stand-in for verl's server client that hands out the replica's address; the trainer path is phase 4.
Task: mapbox__mapbox-sdk-py-192 (run 9 solved 4 of 8 at step 14; its image must be pulled on the Docker host first).
Checked per try: the harness ran to its end, the ledger row and the capture are on disk, the proxy captured every
model call, rows were built (or the try was left out for a reason rows.build gives), each row passes the loop's
asserts and verl's as_dict, and no container of the try is left on the Docker host.
Files: runs/logs/agent_loop_live[_ec2]/tries/step_0000/<run id>/.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
import uuid

import pytest

from training.verl_ext.tests.conftest import ROOT

TASK = "mapbox__mapbox-sdk-py-192"
IMAGE = "swerebench/sweb.eval.x86_64.mapbox_1776_mapbox-sdk-py-192:latest"
TRIES = 8
SANDBOX = os.environ.get("LIVE_SANDBOX", "revideo")   # never this machine's Docker (the user's rule of 2026-11-10);
                                                      # LIVE_SANDBOX=local still names the old setup
OUT = "runs/logs/agent_loop_live" + ("" if SANDBOX == "local" else f"_{SANDBOX}")

pytestmark = pytest.mark.gpu(mb=20000)


class Client:
    """verl's LLMServerClient as the agent loop uses it: a replica address per try."""

    def __init__(self, address: str):
        self.address, self.acquired, self.released = address, [], []

    async def _acquire_server(self, request_id: str, **extra):
        self.acquired.append(request_id)
        return self.address, None

    def _release_server(self, server_id: str, request_id: str | None = None) -> None:
        self.released.append(request_id)


async def tries(loop, kwargs_list, out):
    """All tries at once, as verl's worker runs a task's group; a heartbeat line a minute for the watchdog."""
    jobs = [asyncio.ensure_future(loop.run({}, **kw)) for kw in kwargs_list]
    t0 = time.time()
    while not all(j.done() for j in jobs):
        await asyncio.wait(jobs, timeout=60)
        size = sum(p.stat().st_size for p in out.glob("tries/step_0000/*/requests.jsonl.gz"))
        print(f"LIVE heartbeat {time.time() - t0:.0f} s: {sum(j.done() for j in jobs)}/{len(jobs)} tries done, "
              f"captures {size >> 10} KiB", flush=True)
    return await asyncio.gather(*jobs, return_exceptions=True)


@pytest.fixture(scope="module")
def live():
    from omegaconf import open_dict
    from transformers import AutoTokenizer
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap

    from training.verl_ext.agent_loop import SweAgentLoop
    from training.verl_ext.deck import TaskDeck
    from training.verl_ext.serve import hybrid_replica
    from training.verl_ext.tests.test_compose import compose

    cfg = compose(["topology=sync_2gpu", f"sandbox={SANDBOX}", "trainer.n_gpus_per_node=1",
                   "trainer.experiment_name=live", f"trainer.default_local_dir={OUT}",
                   # vLLM and the actor live in this process: no trainer to keep room for
                   *(["ext.sandbox.ram_free_gb=16"] if SANDBOX == "local" else [])])
    host = cfg.ext.sandbox.host
    if subprocess.run([*(["ssh", "-o", "BatchMode=yes", host] if host else []), "docker", "image", "inspect", IMAGE],
                      capture_output=True).returncode != 0:
        pytest.skip(f"docker pull {IMAGE} on {host or 'this machine'} first")
    shutil.rmtree(ROOT / OUT, ignore_errors=True)
    with open_dict(cfg):
        h = cfg.ext.harness
        cfg.actor_rollout_ref.model.lora_adapter_path = f"{h.base_agent}/adapters/main_lora"
    tok = AutoTokenizer.from_pretrained(ROOT / cfg.actor_rollout_ref.model.path)
    env = dict(os.environ)
    try:
        with hybrid_replica(cfg) as server:
            server.push(0)
            client = Client(server.url.removeprefix("http://").removesuffix("/v1"))
            loop = SweAgentLoop(trainer_config=DictConfigWrap(cfg), server_manager=client, tokenizer=tok,
                                processor=None, dataset_cls=TaskDeck, data_config=DictConfigWrap(cfg.data))
            uid = uuid.uuid4().hex
            t0 = time.time()
            results = asyncio.run(tries(loop, [{"task_id": TASK, "uid": uid, "session_id": i, "global_steps": 0}
                                               for i in range(TRIES)], ROOT / OUT))
            seconds = time.time() - t0
    finally:
        os.environ.clear()
        os.environ.update(env)
    return dict(cfg=cfg, results=results, client=client, seconds=seconds,
                dirs=sorted(p for p in (ROOT / OUT / "tries/step_0000").glob("*") if p.is_dir()))


def summaries(live) -> list[dict]:
    return [json.loads((d / "rows.json").read_text()) for d in live["dirs"]]


def test_every_try_ran(live):
    errors = [r for r in live["results"] if isinstance(r, BaseException)]
    assert not errors, errors
    assert len(live["dirs"]) == TRIES and sorted(live["client"].acquired) == sorted(live["client"].released)
    for d, s in zip(live["dirs"], summaries(live)):
        print(f"\nLIVE {d.name}: {json.dumps(s, default=str)[:700]}")
        assert s["harness_exit"] == 0, (d, s)
        assert (d / "ledger.jsonl").exists() and (d / "requests.jsonl.gz").exists()
        cap = s["capture"]          # the capture also holds calls rows never train: compaction summaries, dropped 4xx
        left_out = cap["summary"] + cap["untagged"] + cap.get("client_error_dropped", 0)
        assert s["calls"] >= 1 and s["proxy_calls"] == cap["calls"] == s["calls"] + left_out, (d, s)
        # the harness's own count of model calls (kaggle_clock.py): each went through the proxy, once
        led = json.loads((d / "ledger.jsonl").read_text().splitlines()[0])
        assert (led["kaggle_llm_calls"] + led["kaggle_summary_calls"]
                == s["calls"] + cap["summary"] + cap["untagged"]), (d, s, led)
    print(f"LIVE {TRIES} tries in {live['seconds']:.0f} s")


def test_no_container_left(live):
    """Each try's containers are gone from the Docker host (the harness removes them; remove_leftovers catches a
    killed one), asked through the same Docker host the tries used."""
    from training.verl_ext import sandbox
    from training.verl_ext.agent_loop import _SHARED

    if _SHARED["slots"].tunnel:
        _SHARED["slots"].tunnel.ensure()
    env = {**os.environ, **sandbox.harness_env(live["cfg"])}
    left = {d.name: subprocess.run(["docker", "ps", "-aq", "--filter", f"label=swegemma_run={d.name}"], env=env,
                                   capture_output=True, text=True, check=True).stdout.split() for d in live["dirs"]}
    assert not any(left.values()), left


def test_rows_on_disk_and_valid(live):
    """The proxy's heads agree with the sampled tokens (each sampled token is in its kept set once, with the log-prob
    vLLM reported for it), every row passes verl's as_dict (patch T9: `back` lifted, the turn count restored), and at
    least half the tries train."""
    sums = summaries(live)
    for d, s in zip(live["dirs"], sums):
        if not s["exclude"]:
            assert s["stats"].get("head_logprob_differs", 0) == 0 and s["stats"].get("not_in_s_masked", 0) == 0, (d, s)
    outs = [o for r in live["results"] for o in r]
    assert len(outs) == sum(s["stats"]["rows"] for s in sums if not s["exclude"])
    for o in outs:
        d = o.as_dict()
        P, R = d["prompts"].size(0), d["responses"].size(0)
        assert d["response_mask"].sum() > 0 and d["back"].shape == (P + R,) and d["num_turns"] > 2
    kept = sum(1 for s in sums if not s["exclude"])
    print(f"\nLIVE rewards {[s.get('reward') for s in sums]}, excluded {[s['exclude'] for s in sums if s['exclude']]}, "
          f"{kept} tries with rows, {len(outs)} rows")
    assert kept >= TRIES // 2
