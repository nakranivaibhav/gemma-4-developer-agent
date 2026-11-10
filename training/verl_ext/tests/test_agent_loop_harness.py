"""How the agent loop runs the harness (training/verl_ext/agent_loop.py run_harness), with a stand-in harness, on
the CPU: the task goes in a file of ids, and the harness's process group is killed when the engine dies or the
try's timeout passes. Then SweAgentLoop.run around it, with a fake vLLM replica (training/verl_ext/tests/test_proxy.py
Fake): a dead engine raises, a try with no ledger row is left out, and either way the replica is given back, the
container slot freed and the try's containers removed.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_agent_loop_harness.py -q
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import types

import pytest

from training.verl_ext import agent_loop

TASK = "mapbox__mapbox-sdk-py-192"
# The stand-in: prints its arguments and the task file, then exits or hangs (with a child, as the harness has its
# Docker and tool processes; killing the group must take the child too).
FAKE = """
import json, os, subprocess, sys, time, pathlib, urllib.request
agent, out, tasks = sys.argv[1:4]
print("ARGS", agent, out, pathlib.Path(tasks).read_text().strip(), flush=True)
if os.environ["FAKE_MODE"] == "call":           # one model call through the proxy, as the harness makes them
    row = json.loads(pathlib.Path(os.environ["TASKS_JSONL"]).read_text())
    print("TASKROW", row["instance_id"], flush=True)
    req = urllib.request.Request(f"http://127.0.0.1:{os.environ['MODEL_PORT']}/v1/chat/completions",
                                 data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                 headers={"Content-Type": "application/json",
                                          "X-Rollout-Id": os.environ["RUN_ID"] + "/" + row["instance_id"]})
    try:
        urllib.request.urlopen(req, timeout=30).read()
    except Exception as e:
        print("CALL", repr(e)[:100], flush=True)
    time.sleep(600)
if os.environ["FAKE_MODE"] == "hang":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    pathlib.Path(out, "child.pid").write_text(str(child.pid))
    time.sleep(600)
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_harness.py"
    script.write_text(FAKE)
    monkeypatch.setattr(agent_loop, "HARNESS", [sys.executable, "-I", str(script)])
    out = tmp_path / "try"
    out.mkdir()
    return out


def run(out, mode: str, timeout_s: float = 60, dead_after: float | None = None) -> tuple[int, float]:
    async def go():
        dead = asyncio.Event()
        if dead_after is not None:
            asyncio.get_running_loop().call_later(dead_after, dead.set)
        t0 = time.monotonic()
        rc = await agent_loop.run_harness({**os.environ, "FAKE_MODE": mode}, out, TASK, "agents/x", timeout_s, dead)
        return rc, time.monotonic() - t0

    return asyncio.run(go())


def alive(pid: int) -> bool:
    """Running, not a zombie (a killed process still answers os.kill(pid, 0) until it is reaped)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state not in ("Z", "X")


def test_task_goes_in_a_file(fake):
    rc, _ = run(fake, "exit")
    assert rc == 0 and (fake / "task.ids").read_text() == TASK + "\n"
    args = (fake / "run.log").read_text().split()
    assert args[:4] == ["ARGS", str(agent_loop.ROOT / "agents/x"), str(fake), TASK]


@pytest.mark.parametrize("why", ["engine_dead", "timeout"])
def test_hung_harness_is_killed_with_its_children(fake, why):
    rc, seconds = run(fake, "hang", **({"dead_after": 1.0} if why == "engine_dead" else {"timeout_s": 1.0}))
    assert rc == -9 and seconds < 10
    pid = int((fake / "child.pid").read_text())
    for _ in range(50):                          # the child is reaped by init once the group is gone
        if not alive(pid):
            break
        time.sleep(0.1)
    assert not alive(pid)


class Replicas:
    """verl's server manager as SweAgentLoop.run uses it: one replica, every acquire and release recorded."""

    def __init__(self, address: str):
        self.address, self.acquired, self.released = address, [], []

    async def _acquire_server(self, request_id):
        self.acquired.append(request_id)
        return self.address, None

    def _release_server(self, address, request_id):
        self.released.append((address, request_id))


class OneRow:
    def write(self, task, dest):
        dest.write_text(json.dumps({"instance_id": task, "docker_image": "x"}) + "\n")
        return dest


class Images:
    """images.Images as the loop calls it: the task's image ready (or `err`), the deck's next tasks noted."""

    def __init__(self, err=None):
        self.err, self.asked, self.ahead_of = err, [], []

    async def ready(self, task):
        self.asked.append(task)
        return self.err

    def ahead(self, index):
        self.ahead_of.append(index)


def run_loop(tmp_path, monkeypatch, mode: str, script=(), images=None):
    """SweAgentLoop.run on TASK with the stand-in harness in `mode` and a fake replica answering `script` first.
    -> (outputs or the exception, replicas, removed run ids, slots, the try's folder)."""
    from omegaconf import open_dict

    from training.verl_ext import sandbox
    from training.verl_ext.tests.test_compose import compose
    from training.verl_ext.tests.test_proxy import Fake

    cfg = compose(["sandbox=local"])
    with open_dict(cfg):
        cfg.trainer.default_local_dir = str(tmp_path / "run")
    slots = sandbox.Slots(2, 0, 0, host=None, check_s=0.01)
    monkeypatch.setattr(agent_loop, "_SHARED", {"rules": types.SimpleNamespace(k=65), "slots": slots,
                                               "tasks": OneRow(), "images": images or Images()})
    removed = []
    monkeypatch.setattr(agent_loop.sandbox, "remove_leftovers", lambda run_id, env: removed.append(run_id) or 0)
    monkeypatch.setenv("FAKE_MODE", mode)

    async def go():
        async with Fake(script=script) as up:
            loop = object.__new__(agent_loop.SweAgentLoop)
            loop.config, loop.tokenizer = cfg, None
            loop.server_manager = Replicas(up.url.removeprefix("http://"))
            try:
                got = await loop.run({}, task_id=TASK, uid="abcdef123456", session_id=0, global_steps=3, index=5)
            except Exception as e:
                got = e
            return got, loop.server_manager

    got, replicas = asyncio.run(go())
    run_id = f"{cfg.trainer.experiment_name}_s0003_abcdef12_p1"
    return got, replicas, removed, slots, tmp_path / "run" / "tries" / "step_0003" / run_id, run_id


def test_dead_engine_stops_the_try(fake, tmp_path, monkeypatch):
    """The replica answers EngineDeadError: the harness is killed at once (not after its 45 min), run raises, and the
    replica, the slot and the try's containers are all given back."""
    t0 = time.monotonic()
    got, replicas, removed, slots, out, run_id = run_loop(tmp_path, monkeypatch, "call", script=[500])
    assert isinstance(got, RuntimeError) and "EngineDeadError" in str(got) and time.monotonic() - t0 < 30
    assert replicas.acquired == [run_id] and replicas.released == [(replicas.address, run_id)]
    assert removed == [run_id] and slots.sem._value == 2
    log = (out / "run.log").read_text()
    assert f"TASKROW {TASK}" in log and json.loads((out / "server.json").read_text())["queued_at_step"] == 3
    note = json.loads((out / "rows.json").read_text())
    assert note["exclude"] == "error" and "EngineDeadError" in note["error"] and note["proxy_calls"] == 1


def test_build_error_is_noted_before_the_raise(fake, tmp_path, monkeypatch):
    """Building the rows raises (here H4's check of a call part with no version): rows.json names the error before
    run raises, and all is given back."""
    def broken(*args):
        raise ValueError("a call part of 3 tokens with policy version None")

    monkeypatch.setattr(agent_loop, "build_try", broken)
    got, replicas, removed, slots, out, run_id = run_loop(tmp_path, monkeypatch, "exit")
    note = json.loads((out / "rows.json").read_text())
    assert isinstance(got, ValueError) and note["exclude"] == "error" and "policy version None" in note["error"]
    assert "harness_exit" in note and replicas.released == [(replicas.address, run_id)] and removed == [run_id]
    assert slots.sem._value == 2


def test_a_repeated_prompt_gets_a_fresh_folder(tmp_path):
    """A second attempt of the same prompt and step (a run resumed twice from one checkpoint) gets name_a2, a third
    name_a3: never the folder, ledger and capture of the attempt before."""
    parent, name = tmp_path / "tries" / "step_0003", "x_s0003_abcdef12_p1"
    got = [agent_loop.new_try_folder(parent, name) for _ in range(3)]
    assert [r for r, _ in got] == [name, f"{name}_a2", f"{name}_a3"]
    assert all(d == parent / r and d.is_dir() for r, d in got)


def test_try_without_a_ledger_row_is_left_out(fake, tmp_path, monkeypatch):
    """The harness exits without writing its ledger row: no outputs, the reason in rows.json, all given back."""
    got, replicas, removed, slots, out, run_id = run_loop(tmp_path, monkeypatch, "exit")
    assert got == [] and json.loads((out / "rows.json").read_text())["exclude"] == "ledger_rows_0"
    assert replicas.released == [(replicas.address, run_id)] and removed == [run_id] and slots.sem._value == 2


def test_a_try_whose_image_cannot_be_had_is_left_out(fake, tmp_path, monkeypatch):
    """images.ready gives an error (a failed pull, no disk): no harness, no replica, no slot; the reason in rows.json.
    The deck's next tasks are asked for either way."""
    im = Images(err="pull of x failed: TLS handshake timeout")
    got, replicas, removed, slots, out, run_id = run_loop(tmp_path, monkeypatch, "exit", images=im)
    note = json.loads((out / "rows.json").read_text())
    assert got == [] and note == {"exclude": "image", "error": im.err}
    assert im.asked == [TASK] and im.ahead_of == [5]
    assert replicas.released == [] and removed == [] and slots.sem._value == 2 and not (out / "run.log").exists()


class DroppedTunnel:
    """The worker's ssh tunnel, dead by the time the harness ends (sandbox.Tunnel: opens, alive)."""
    opens = 1

    def ensure(self):                   # at the slot's entry the connection answers
        pass

    def alive(self):
        return False


def test_a_try_across_a_tunnel_drop_is_left_out(fake, tmp_path, monkeypatch):
    """The Docker connection dropped during the try: its tool outputs and verdict may be the connection's; no rows,
    the reason in rows.json, replica and slot given back, its containers asked for removal."""
    from training.verl_ext import sandbox

    real = sandbox.Slots.__init__

    def with_tunnel(self, *a, **k):
        real(self, *a, **k)
        self.tunnel = DroppedTunnel()
    monkeypatch.setattr(sandbox.Slots, "__init__", with_tunnel)
    got, replicas, removed, slots, out, run_id = run_loop(tmp_path, monkeypatch, "exit")
    assert got == [] and json.loads((out / "rows.json").read_text())["exclude"] == "infra_tunnel"
    assert replicas.released == [(replicas.address, run_id)] and removed == [run_id] and slots.sem._value == 2
