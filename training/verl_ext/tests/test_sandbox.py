"""Where a try's container runs and how many start at once (training/verl_ext/sandbox.py), on the CPU.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_sandbox.py -q
"""
from __future__ import annotations

import asyncio
import os
import socket
import threading
import time

import pytest
from omegaconf import open_dict

from training.verl_ext import sandbox
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_compose import compose


def test_harness_env_is_the_samplers():
    """Run 9's sampler's outside-lane env (training/rl/sampler.py:486-491): the task file, the Docker host, the cap.
    A remote host is reached through this process's tunnel socket: docker-py takes no ssh:// host here."""
    local = sandbox.harness_env(compose(["sandbox=local"]))
    assert local == {"TASKS_JSONL": str(ROOT / "data/outside/train_v4/train_v4.jsonl"), "OUTSIDE_THREAD_CAP": "1"}
    remote = sandbox.harness_env(compose(["sandbox=ec2"]))
    sock = sandbox.socket_path("gm-aws")
    assert remote == {**local, "DOCKER_HOST": f"unix://{sock}", "OUTSIDE_REMOTE": "gm-aws"} and len(sock) < 108


@pytest.mark.parametrize("name", ["local", "ec2", "revideo"])
def test_slots_from_config(name):
    cfg = compose([f"sandbox={name}"])
    s, sb = sandbox.Slots.from_config(cfg), cfg.ext.sandbox
    workers = cfg.actor_rollout_ref.rollout.agent.num_workers
    assert s.sem._value == sb.slots // workers and (s.ram, s.disk, s.try_ram) == (sb.ram_free_gb, sb.disk_free_gb,
                                                                                sb.try_ram_gb)
    assert s.wait_max_s == sb.wait_max_s
    assert s.host == sb.host and (s.tunnel.host if s.tunnel else None) == sb.host
    assert (s.local is not None) == bool(sb.host)          # a remote host: this machine's RAM is checked too
    if sb.host:
        assert (s.local_ram, s.harness_ram) == (sb.local_ram_free_gb, sb.harness_ram_gb)


def test_slot_waits_for_the_floors(monkeypatch):
    """A try waits while the host is under a floor (RAM, then disk) and starts once both hold."""
    readings = iter([(4.0, 500.0), (64.0, 10.0), (64.0, 500.0)])
    seen = []
    monkeypatch.setattr(sandbox, "host_free_gb", lambda host: seen.append(host) or next(readings))
    slots = sandbox.Slots(1, ram_free_gb=40, disk_free_gb=50, host="gm-aws", check_s=0.01)

    async def go():
        async with slots:
            return True

    assert asyncio.run(go()) and seen == ["gm-aws"] * 3 and slots.sem._value == 1


def test_a_try_that_cannot_start_says_why_then_raises(monkeypatch, caplog):
    """A floor no reading meets: one log line a minute per worker (not one per try), then the try raises after
    wait_max_s, so the run stops instead of hanging with nothing in its log (the smoke run of 2026-11-10)."""
    monkeypatch.setattr(sandbox, "host_free_gb", lambda host: (32.4, 300.0))
    slots = sandbox.Slots(4, ram_free_gb=40, disk_free_gb=50, host=None, check_s=0.01, wait_max_s=0.2,
                          log_every_s=60)

    async def go():
        async with slots:
            return True

    async def three():
        return await asyncio.gather(*(go() for _ in range(3)), return_exceptions=True)

    with caplog.at_level("WARNING", logger=sandbox.log.name):
        got = asyncio.run(three())
    assert all(isinstance(e, RuntimeError) and "no room for a try in 0.2 s" in str(e) for e in got)
    assert "free RAM 32.4 GB (floor 40)" in str(got[0]) and slots.sem._value == 4
    waits = [r.getMessage() for r in caplog.records if "tries wait for room" in r.getMessage()]
    assert waits == ["verl_ext sandbox: tries wait for room on this machine: free RAM 32.4 GB (floor 40), "
                     "free disk 300 GB (floor 50)"]


def test_local_ram_floor_with_a_remote_host(monkeypatch):
    """With a remote Docker host the harness still runs here: this machine's free RAM floor holds tries back too."""
    monkeypatch.setattr(sandbox, "host_free_gb", lambda host: (64.0, 500.0))
    local = iter([(10.0, 900.0), (50.0, 900.0)])
    monkeypatch.setattr(sandbox, "free_ram_gb", lambda: next(local)[0])
    monkeypatch.setattr(sandbox, "free_disk_gb", lambda path="/": 900.0)
    slots = sandbox.Slots(1, 8, 100, host="gm-aws", check_s=0.01, local_ram_free_gb=32)

    async def go():
        async with slots:
            return True

    assert asyncio.run(go()) and next(local, "used up") == "used up"


def test_a_burst_shares_one_reading_and_takes_its_ram(monkeypatch):
    """Ten tries at once: one read of the host (not ten), and each try let in takes try_ram_gb off that reading, so
    45 GB free over a 40 GB floor lets in 4 tries at 1.5 GB each, not 10; the rest wait for the next reading."""
    reads = []

    def read(host):
        reads.append(host)
        time.sleep(0.05)                                    # an ssh call takes a while: the others wait on the lock
        return 45.0, 500.0

    monkeypatch.setattr(sandbox, "host_free_gb", read)
    slots = sandbox.Slots(10, 40, 50, host=None, check_s=60, try_ram_gb=1.5)
    entered = []

    async def one(i):
        async with slots:
            entered.append(i)
            await asyncio.sleep(1)

    async def go():
        jobs = [asyncio.ensure_future(one(i)) for i in range(10)]
        await asyncio.sleep(0.5)
        n = len(entered)
        for j in jobs:
            j.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        return n

    assert asyncio.run(go()) == 4 and reads == [None]
    assert slots.room.free == (45.0 - 4 * 1.5, 500.0)


def test_remote_read(monkeypatch):
    """ssh's two numbers (kB of MemAvailable, bytes free on Docker's disk) in GB; a timeout, a failed ssh (exit 255, nothing on
    stdout), a failed command (numbers but a non-zero exit) or output that is not two numbers is a failed read (None),
    never an exception."""
    out = {"stdout": "16384000\n107374182400\n", "code": 0}

    def run(argv, **kw):
        assert argv[:3] == ["ssh", "-o", "BatchMode=yes"] and argv[3] == "gm-aws" and kw["timeout"] == 60
        if out.get("timeout"):
            raise sandbox.subprocess.TimeoutExpired("ssh", 60)
        return sandbox.subprocess.CompletedProcess(argv, out["code"], out["stdout"], "")

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    assert sandbox.host_free_gb("gm-aws") == (16384000 / 2**20, 100.0)
    for bad in ({"stdout": "", "code": 255}, {"stdout": "16384000\n107374182400\n", "code": 1},
                {"stdout": "16384000\n", "code": 0}, {"stdout": "x y", "code": 0}, {"timeout": True}):
        out = {"stdout": "", "code": 0, **bad}
        assert sandbox.host_free_gb("gm-aws") is None, bad


def test_failed_reads_keep_the_last_reading_then_none(monkeypatch):
    """A failed read keeps the last good reading for stale_s, then counts as no room until a read works again."""
    readings = iter([(64.0, 500.0), None, None, (32.0, 400.0)])
    room = sandbox.Room(lambda: next(readings), check_s=0, stale_s=0.2)

    async def go():
        got = []
        for pause in (0, 0, 0.3, 0):
            await asyncio.sleep(pause)
            await room.refresh()
            got.append(room.free)
        return got

    assert asyncio.run(go()) == [(64.0, 500.0), (64.0, 500.0), (0.0, 0.0), (32.0, 400.0)]


def test_local_read_is_this_machine():
    ram, disk = sandbox.host_free_gb(None)
    assert ram > 0 and disk > 0 and abs(disk - sandbox.free_disk_gb()) < 1         # Docker's disk, read twice


def test_free_disk_is_dockers_disk(monkeypatch, tmp_path):
    """The reading is the fuller file system of Docker's folders, not `/`: with images on a data disk and a small root
    volume, `/` says nothing about room for images (fs6, 2026-11-16). A machine with neither folder reads `/`."""
    free = {str(tmp_path / "docker"): 500 * 2**30, str(tmp_path / "containerd"): 300 * 2**30, "/": 7 * 2**30}
    monkeypatch.setattr(sandbox.shutil, "disk_usage", lambda p: type("U", (), {"free": free[p]}))
    paths = tuple(p for p in free if p != "/")
    assert sandbox.free_disk_gb(paths) == 7.0                                      # neither folder exists yet
    (tmp_path / "docker").mkdir()
    assert sandbox.free_disk_gb(paths) == 500.0
    (tmp_path / "containerd").mkdir()
    assert sandbox.free_disk_gb(paths) == 300.0


def test_remote_read_line_reads_dockers_folders(tmp_path):
    """The shell line itself, run here: the smallest free-bytes figure of the folders that exist, a missing folder
    skipped; no folder at all gives one number only, which host_free_gb takes as a failed read."""
    def run(paths):
        r = sandbox.subprocess.run(["bash", "-c", sandbox.remote_read(paths)], capture_output=True, text=True)
        return [float(x) for x in r.stdout.split()]

    assert sandbox.REMOTE_READ == sandbox.remote_read(("/var/lib/docker", "/var/lib/containerd"))
    gone = str(tmp_path / "gone")
    ram, disk = run((str(tmp_path), gone))
    assert ram > 0 and abs(disk - sandbox.shutil.disk_usage(tmp_path).free) < 2**30
    two = ("/", "/dev/shm")
    assert abs(run(two)[1] - min(sandbox.shutil.disk_usage(p).free for p in two)) < 2**30
    assert len(run((gone,))) == 1


class FakeSsh:
    """subprocess.Popen as the tunnel uses it; `exit_code` set = an ssh that exits at once."""
    started: list = []
    exit_code = None

    def __init__(self, argv, **kw):
        self.argv, self.code, self.pid = argv, type(self).exit_code, 4242
        FakeSsh.started.append(self)

    def poll(self):
        return self.code

    def terminate(self):
        self.code = -15

    def wait(self, timeout=None):
        return self.code

    def kill(self):
        self.code = -9


def fake_socket_path(host, pid=None):
    return f"/tmp/verl_ext_test_{host}_{pid or os.getpid()}.sock"


@pytest.fixture
def fake_ssh(monkeypatch):
    """A fake ssh, and tunnel sockets under test names (a tunnel removes stale sockets of its host when it starts)."""
    FakeSsh.started, FakeSsh.exit_code = [], None
    monkeypatch.setattr(sandbox.subprocess, "Popen", FakeSsh)
    monkeypatch.setattr(sandbox, "socket_path", fake_socket_path)
    monkeypatch.setattr(sandbox.Tunnel, "keep", lambda self, every_s=10: None)   # its own test below: a keeper
    return FakeSsh                                       # outliving the test would run the real ssh


def test_the_keeper_reopens_a_dead_ssh_until_close(monkeypatch):
    """Tunnel.keep: an ssh that exited is reopened (ensure) while the tunnel is wanted; close ends the loop."""
    t = sandbox.Tunnel.__new__(sandbox.Tunnel)
    t.wanted, t.proc, t.host = True, None, "h"
    calls = []

    def ensure():
        calls.append(1)
        if len(calls) == 2:
            t.wanted = False                             # close() at exit
    t.ensure = ensure
    sandbox.Tunnel.keep(t, every_s=0.01)                # returns once wanted is False
    assert len(calls) == 2


def test_tunnel_opens_keeps_and_reopens(monkeypatch, fake_ssh):
    """The first check opens the tunnel (pass_pipeline.sh's ssh arguments); a check within check_s is skipped; one
    slow answer with the ssh alive keeps the connection; a check of `retries` failed pings keeps it too until Docker
    has not answered for stale_s, then it is reopened; an ssh that exited is reopened without pinging."""
    answers = iter([True,                    # open: up
                    False, True,             # a slow answer, then up: kept
                    False, False, False,     # a failed check: kept (not stale yet)
                    False, False, False,     # failed again, stale_s after the first: reopened
                    True,                    # up once reopened
                    True])                   # up once reopened after the ssh exited
    monkeypatch.setattr(sandbox.Tunnel, "answers", lambda self: next(answers))
    t = sandbox.Tunnel("gm-aws", check_s=0.2, wait_s=5, retries=3, retry_s=0.01, stale_s=0.2)
    t.ensure()
    sock = sandbox.socket_path("gm-aws")
    assert [s.argv for s in fake_ssh.started] == [[
        "ssh", "-N", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4", "-o", "StreamLocalBindUnlink=yes", "-L", f"{sock}:/var/run/docker.sock",
        "gm-aws"]]
    t.ensure()                                           # within check_s: no check
    time.sleep(0.25)
    t.ensure()
    assert len(fake_ssh.started) == 1                    # kept
    time.sleep(0.25)
    t.ensure()
    assert len(fake_ssh.started) == 1 and t.bad_since is not None   # failed pings, ssh alive: kept
    time.sleep(0.25)
    t.ensure()
    assert len(fake_ssh.started) == 2 and fake_ssh.started[0].code == -15 and t.proc is fake_ssh.started[1]
    assert t.bad_since is None
    fake_ssh.started[1].code = 255                       # the ssh exits
    time.sleep(0.25)
    t.ensure()
    assert len(fake_ssh.started) == 3 and t.proc is fake_ssh.started[2]
    assert next(answers, "used up") == "used up"


def test_close_stops_ssh_and_removes_the_socket(fake_ssh):
    t = sandbox.Tunnel("close-test")
    t.proc = FakeSsh(["ssh"])
    open(t.sock, "w").close()
    t.close()
    assert fake_ssh.started[0].code == -15 and t.proc is None and not os.path.exists(t.sock)


def test_stale_sockets_are_removed(monkeypatch):
    """A socket file of a process that is gone is removed when a tunnel to that host starts; a live one stays."""
    import subprocess

    monkeypatch.setattr(sandbox, "socket_path", fake_socket_path)
    gone = subprocess.Popen(["true"])
    gone.wait()
    dead, live = fake_socket_path("stale", gone.pid), fake_socket_path("stale")
    for p in (dead, live):
        open(p, "w").close()
    try:
        assert sandbox.remove_stale_sockets("stale") == [dead] and os.path.exists(live) and not os.path.exists(dead)
    finally:
        for p in (dead, live):
            if os.path.exists(p):
                os.unlink(p)


def test_docker_ping(tmp_path):
    """/_ping through a unix socket: 200 answers, any other status or no listener does not."""
    import socket
    import threading

    def serve(path, status):
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(path))
        srv.listen(1)

        def one():
            conn, _ = srv.accept()
            conn.recv(1024)
            conn.sendall(f"HTTP/1.1 {status} X\r\nContent-Length: 2\r\n\r\nOK".encode())
            conn.close()
            srv.close()

        threading.Thread(target=one, daemon=True).start()

    serve(tmp_path / "ok.sock", 200)
    serve(tmp_path / "bad.sock", 500)
    assert sandbox.docker_ping(str(tmp_path / "ok.sock"), timeout=2)
    assert not sandbox.docker_ping(str(tmp_path / "bad.sock"), timeout=2)
    assert not sandbox.docker_ping(str(tmp_path / "none.sock"), timeout=2)


def test_slot_given_back_when_the_tunnel_fails(monkeypatch, fake_ssh):
    """An ssh that exits at once (a refused key, a host that is gone): the try raises at once, not after wait_s (no
    Docker host is a stop, not a left-out try), and its slot is given back."""
    fake_ssh.exit_code = 255
    monkeypatch.setattr(sandbox, "host_free_gb", lambda host: (64.0, 500.0))
    monkeypatch.setattr(sandbox.Tunnel, "answers", lambda self: False)
    slots = sandbox.Slots(1, 40, 50, host="gm-aws", tunnel=sandbox.Tunnel("gm-aws", wait_s=30), check_s=0.01)

    async def go():
        async with slots:
            pass

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="no Docker on gm-aws"):
        asyncio.run(go())
    assert time.monotonic() - t0 < 5 and slots.sem._value == 1 and len(fake_ssh.started) == 1


def test_task_rows(tmp_path):
    """Each try's one-row task file holds its pool row byte for byte; the real pool file indexes every task of the
    pool once."""
    import json

    src = tmp_path / "tasks.jsonl"
    rows = [{"instance_id": f"o__r-{i}", "docker_image": f"img{i}", "text": "x" * i} for i in range(5)]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tr = sandbox.TaskRows(src)
    out = tr.write("o__r-3", tmp_path / "one.jsonl")
    assert out.read_text() == json.dumps(rows[3]) + "\n" and len(tr.span) == 5
    cfg = compose()
    big = sandbox.TaskRows(ROOT / cfg.ext.tasks.outside_jsonl)
    pool = (ROOT / cfg.data.train_files).read_text().split()
    assert set(pool) == set(big.span) and len(pool) == 2935          # train_v4: the task file holds the list, no more


def test_task_file_folder_changes_nothing():
    """swegemma looks next to the task file for sandbox/setup.py, setup.py, wheels, sandbox/wheels, and up its folders
    for secret/: none exist for the pool file or a try's one-row file, so both fall back to data/ (snapshots_dir's
    parent), as before."""
    cfg = compose()
    for f in (ROOT / cfg.ext.tasks.outside_jsonl, ROOT / cfg.trainer.default_local_dir / "tries/step_0000/x/task.jsonl"):
        assert not [c for c in ("sandbox/setup.py", "setup.py", "wheels", "sandbox/wheels") if (f.parent / c).exists()]
        assert not [a for a in f.parents if (a / "secret").exists()], f


@pytest.mark.parametrize("host", [None, "gm-aws"])
def test_clear_run_kills_its_harnesses_and_removes_its_containers(tmp_path, monkeypatch, host):
    """clear_run kills the process group of a harness that names one of the run's try folders (and leaves another
    run's), and removes only the containers labelled with the run's try ids, on the sandbox host's Docker: whole ids,
    not a run whose name starts with this one's, nor the sync loop's <name>_s0001_p1, and an empty label is skipped."""
    import subprocess

    from omegaconf import OmegaConf

    mine, other = tmp_path / "exp/tries/step_0001/exp_s0001_ab_p1", tmp_path / "exp2/tries/step_0001/exp2_s0001_ab_p1"
    procs = [subprocess.Popen(["bash", "-c", "sleep 300; :", str(d)], start_new_session=True) for d in (mine, other)]
    seen = []

    def run(cmd, env=None, **kw):
        seen.append((cmd, env.get("DOCKER_HOST")))
        out = ("c1 exp_s0001_abcdef12_p1\nc2 exp2_s0001_abcdef12_p1\nc3 exp_s0002_0123abcd_p8_a2\n"
               "c4 export_s0001_abcdef12_p1\nc5 exp_s0001_p1\nc6 \nc7 exp_sync3_s0001_abcdef12_p1\n"
               "c8 exp_s12345_abcdef12_p3\n")
        return subprocess.CompletedProcess(cmd, 0, out if cmd[1] == "ps" else "", "")

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    cfg = OmegaConf.create({"trainer": {"default_local_dir": str(tmp_path / "exp"), "experiment_name": "exp"},
                            "ext": {"sandbox": {"host": host}}})
    try:
        assert sandbox.clear_run(cfg) == (1, 3)
        assert procs[0].wait(timeout=10) == -9 and procs[1].poll() is None
        assert seen[-1] == (["docker", "rm", "-f", "c1", "c3", "c8"], f"ssh://{host}" if host else os.environ.get("DOCKER_HOST"))
    finally:
        for p in procs:
            p.kill()
            p.wait()


def fake_docker(path, seen, tag):
    """A unix socket at `path` that answers each connection as Docker's /_ping does, noting `tag` in `seen`."""
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(16)

    def serve():
        while True:
            try:
                c, _ = srv.accept()
            except OSError:
                return
            with c:
                c.recv(1024)
                seen.append(tag)
                c.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nOK")
    threading.Thread(target=serve, daemon=True).start()
    return srv


def test_links_spread_connections_and_skip_a_refusing_link(monkeypatch, fake_ssh):
    """Links: n tunnels, each its own ssh and socket; a Docker call through the one socket reaches a link, calls go
    round the links, a link whose socket refuses is skipped, opens counts every link, close removes the sockets."""
    monkeypatch.setattr(sandbox.Tunnel, "answers", lambda self: True)
    links = sandbox.Links("links-test", 3)
    try:
        links.ensure()
        assert len(fake_ssh.started) == 3 and links.opens == 3 and links.alive()
        assert [s.argv[-2] for s in fake_ssh.started] == [f"{t.sock}:/var/run/docker.sock" for t in links.links]
        seen = []
        servers = [fake_docker(t.sock, seen, i) for i, t in enumerate(links.links)]
        for _ in range(6):
            assert sandbox.docker_ping(links.sock)
        assert sorted(seen) == [0, 0, 1, 1, 2, 2]
        servers[1].close()
        os.unlink(links.links[1].sock)
        seen.clear()
        for _ in range(4):
            assert sandbox.docker_ping(links.sock)
        assert sorted(set(seen)) == [0, 2] and len(seen) == 4
        for s in servers:
            s.close()
    finally:
        links.close()
    assert not os.path.exists(links.sock) and not any(os.path.exists(t.sock) for t in links.links)


def test_make_tunnel():
    assert sandbox.make_tunnel(None, 4) is None
    assert type(sandbox.make_tunnel("mk-test", 1)) is sandbox.Tunnel
    t = sandbox.make_tunnel("mk-test", 2)
    assert type(t) is sandbox.Links and len(t.links) == 2
    t.close()
