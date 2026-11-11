"""Where a try's task container runs, and how many at once (docs/async_rl.md 4.2; config group sandbox/).

- `harness_env(config)`: the environment the harness (kits/swe-agent/run/run_tasks.py) gets for the task containers,
  as run 9's sampler set it for outside tasks (training/rl/sampler.py): their task file, the Docker host, and the
  2-thread cap. Docker host: null = this machine's docker.sock; an ssh alias = DOCKER_HOST=unix://<this process's
  tunnel socket>, the alias named in OUTSIDE_REMOTE as the sampler named it.
- `Tunnel`: that socket, forwarded over one ssh connection to the host's /var/run/docker.sock, as
  kits/swe-agent/outside/pass_pipeline.sh opens it. docker-py, which the harness uses, refuses an ssh:// host without
  paramiko, which envs/harness does not have ("Install paramiko package to enable ssh:// support").
- `Slots`: at most ext.sandbox.slots containers at once over all agent-loop workers (each worker gets its share), and
  no try starts while the Docker host's free RAM or free disk is under the config's floor: this machine's, or the
  remote host's over ssh (MemAvailable and `df /`, as run 9's sampler read it), nor, with a remote host, while this
  machine's free RAM is under local_ram_free_gb (the harness runs here), nor before Docker answers through the tunnel.
  Each try let in takes try_ram_gb (and harness_ram_gb here) off the readings until the next one (`Room`). The
  floors are free RAM once the trainer and vLLM have loaded, so they hold headroom only (the smoke run of 2026-11-10
  waited 33 minutes at a floor of 40 GB with 32 GB free and logged nothing). While a try waits, one log line a minute
  says why; a try that waits wait_max_s raises, so a floor no reading can meet stops the run instead of hanging it.
  The harness's own gates run in its stream mode only (kits/swe-agent/outside/outside.py:625), which training does
  not use, as run 9's sampler did not.
- `TaskRows`: each try's harness gets a one-row task file (TASKS_JSONL), not the 206 MB pool file.
- `remove_leftovers(run_id, env)`: after a try, the containers still labelled with its run id (a killed harness).
- `clear_run(config)`: at a launch and at the end, the run's harnesses and containers still around (a killed run,
  or the tries an async run leaves going when its last step ends).
Images on the Docker host (ext.sandbox.prefetch, pull_par, remove_pulled_images): training/verl_ext/images.py.
"""
from __future__ import annotations

import asyncio
import atexit
import glob
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

from training.rl.rollout import remove_leftover_sandboxes
from training.verl_ext.main import ROOT

log = logging.getLogger(__name__)

def socket_path(host: str) -> str:
    """This process's tunnel socket to `host` (a unix socket path must stay under 108 bytes)."""
    return f"/tmp/verl_ext_docker_{host}_{os.getpid()}.sock"


def harness_env(config) -> dict[str, str]:
    sb, tasks = config.ext.sandbox, config.ext.tasks
    env = {"TASKS_JSONL": str(ROOT / tasks.outside_jsonl)}
    if sb.get("host"):
        env.update(DOCKER_HOST=f"unix://{socket_path(sb.host)}", OUTSIDE_REMOTE=str(sb.host))
    if sb.get("thread_cap"):
        env["OUTSIDE_THREAD_CAP"] = "1"
    return env


def free_ram_gb() -> float:
    with open("/proc/meminfo") as f:
        info = {line.split(":")[0]: int(line.split()[1]) for line in f}
    return info["MemAvailable"] / 2**20


def free_disk_gb(path: str = "/") -> float:
    """Free disk on `path`: `/`, where Docker keeps its images, as run 9's sampler read it (df /)."""
    return shutil.disk_usage(path).free / 2**30


REMOTE_READ = "awk '/MemAvailable/ {print $2}' /proc/meminfo; df --output=avail -B1 / | tail -1"


def host_free_gb(host: str | None) -> tuple[float, float] | None:
    """(free RAM, free disk) in GB on the Docker host: this machine, or `host` over ssh; None when the read fails."""
    if not host:
        return free_ram_gb(), free_disk_gb()
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, REMOTE_READ], capture_output=True, text=True,
                           timeout=60)
        if r.returncode != 0:
            raise ValueError(f"ssh exit {r.returncode}: {r.stderr.strip()[-200:]}")
        ram_kb, disk_b = (float(x) for x in r.stdout.split()[:2])
    except (subprocess.SubprocessError, OSError, ValueError) as e:
        log.warning("verl_ext sandbox: cannot read free RAM and disk on %s: %r", host, e)
        return None
    return ram_kb / 2**20, disk_b / 2**30


class Room:
    """A machine's free (RAM, disk) in GB as this worker's tries see it: one reading shared for check_s seconds, taken
    by one try at a time (a burst of tries makes one ssh call, not one each); each try let in takes its RAM off the
    reading until the next one, so a burst cannot all pass on one reading; a failed read keeps the last good reading
    for stale_s seconds, then counts as no room."""

    def __init__(self, read, check_s: float, stale_s: float = 300):
        self.read, self.check_s, self.stale_s = read, check_s, stale_s
        self.lock = asyncio.Lock()
        self.read_at = self.good_at = -float("inf")
        self.free = (0.0, 0.0)

    async def refresh(self) -> None:
        async with self.lock:
            if time.monotonic() - self.read_at < self.check_s:
                return
            got = await asyncio.to_thread(self.read)
            self.read_at = time.monotonic()
            if got is not None:
                self.free, self.good_at = got, self.read_at
            elif self.read_at - self.good_at > self.stale_s:
                self.free = (0.0, 0.0)

    def take(self, ram_gb: float) -> None:
        self.free = (self.free[0] - ram_gb, self.free[1])


def docker_ping(sock: str, timeout: float = 5) -> bool:
    """Docker's /_ping through a unix socket: one small HTTP request, no docker CLI process."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(sock)
            s.sendall(b"GET /_ping HTTP/1.0\r\nHost: docker\r\n\r\n")
            head = b""
            while b"\r\n" not in head and len(head) < 1024:
                got = s.recv(1024)
                if not got:
                    break
                head += got
    except OSError:
        return False
    return head.split(b" ")[1:2] == [b"200"]


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def remove_stale_sockets(host: str) -> list[str]:
    """Tunnel socket files to `host` whose process is gone (a killed worker leaves its file behind)."""
    gone = []
    for path in glob.glob(socket_path(host).rsplit("_", 1)[0] + "_*.sock"):
        pid = path.removesuffix(".sock").rsplit("_", 1)[1]
        if pid.isdigit() and not pid_alive(int(pid)):
            try:
                os.unlink(path)
                gone.append(path)
            except FileNotFoundError:
                pass
    return gone


class Tunnel:
    """This process's ssh tunnel to a remote Docker host: one connection for all of this worker's containers.
    `ensure()` checks (at most every check_s seconds) that Docker answers through it and (re)opens it when the ssh has
    exited, or when Docker has not answered `retries` pings `retry_s` apart: one slow answer does not drop a working
    connection that every running try of this worker uses (block D review)."""

    def __init__(self, host: str, check_s: float = 10, wait_s: float = 60, retries: int = 3, retry_s: float = 5):
        self.host, self.sock, self.check_s, self.wait_s = host, socket_path(host), check_s, wait_s
        self.retries, self.retry_s = retries, retry_s
        self.proc: subprocess.Popen | None = None
        self.ok_at = -float("inf")
        self.opens = 0                          # tunnels opened: a try that saw it change ran across a drop
        self.wanted = False                     # opened once and not closed at exit: keep reopens it
        self.lock = threading.Lock()
        for path in remove_stale_sockets(host):
            log.warning("verl_ext sandbox: removed %s, left by a process that is gone", path)
        atexit.register(self.close)

    def keep(self, every_s: float = 10) -> None:
        """Reopen an ssh that has exited, also while no try enters a slot (ensure runs at a slot's entry only), so a
        drop costs the tries running through it, not every try after them (block F review). From the first open
        until close."""
        while self.wanted:
            time.sleep(every_s)
            if self.wanted and not self.alive():
                try:
                    self.ensure()
                except Exception as e:
                    log.warning("verl_ext sandbox: cannot reopen the tunnel to %s: %r", self.host, e)

    def answers(self) -> bool:
        return docker_ping(self.sock)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def answers_soon(self) -> bool:
        for i in range(self.retries):
            if self.answers():
                return True
            if not self.alive():
                return False
            if i < self.retries - 1:
                time.sleep(self.retry_s)
        return False

    def ensure(self) -> None:
        with self.lock:
            if time.monotonic() - self.ok_at < self.check_s:
                return
            if not (self.alive() and self.answers_soon()):
                self.open()
            self.ok_at = time.monotonic()

    def open(self) -> None:
        self.stop_ssh()
        if not self.wanted:
            self.wanted = True
            threading.Thread(target=self.keep, daemon=True).start()
        self.opens += 1
        self.proc = subprocess.Popen(
            ["ssh", "-N", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ExitOnForwardFailure=yes",
             "-o", "ServerAliveInterval=30",
             "-o", "ServerAliveCountMax=4", "-o", "StreamLocalBindUnlink=yes",
             "-L", f"{self.sock}:/var/run/docker.sock", self.host],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.wait_s and self.proc.poll() is None:
            if self.answers():
                log.warning("verl_ext sandbox: ssh tunnel to %s's Docker open (ssh pid %d, %s)", self.host,
                            self.proc.pid, self.sock)
                return
            time.sleep(1)
        self.stop_ssh()
        raise RuntimeError(f"no Docker on {self.host} through an ssh tunnel at {self.sock}")

    def close(self) -> None:
        """At exit: stop the ssh for good (keep no longer reopens it)."""
        with self.lock:
            self.wanted = False
            self.stop_ssh()

    def stop_ssh(self) -> None:
        """Stop the ssh and remove its socket file (an ssh stopped with SIGTERM leaves it). Under the lock."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if os.path.exists(self.sock):
            os.unlink(self.sock)


class Slots:
    """async with slots: one container slot, once the Docker host has its free RAM and disk floors (and, with a
    remote host, this machine its free RAM floor: the harness runs here), and Docker answers through the tunnel.
    try_ram_gb: what one try takes on the Docker host (its container; and its harness, when that host is this
    machine); harness_ram_gb: what its harness takes here when the host is remote."""

    def __init__(self, n: int, ram_free_gb: float, disk_free_gb: float, host: str | None = None,
                 tunnel: Tunnel | None = None, check_s: float = 10, try_ram_gb: float = 0.0,
                 local_ram_free_gb: float = 0.0, harness_ram_gb: float = 0.0, wait_max_s: float = 1800,
                 log_every_s: float = 60):
        self.sem = asyncio.Semaphore(max(1, n))
        self.ram, self.disk, self.host, self.tunnel, self.check_s = ram_free_gb, disk_free_gb, host, tunnel, check_s
        self.try_ram, self.local_ram, self.harness_ram = try_ram_gb, local_ram_free_gb, harness_ram_gb
        self.wait_max_s, self.log_every_s, self.logged_at = wait_max_s, log_every_s, -float("inf")
        self.room = Room(lambda: host_free_gb(host), check_s)
        self.local = Room(lambda: (free_ram_gb(), free_disk_gb()), check_s) if host else None

    @classmethod
    def from_config(cls, config) -> "Slots":
        sb = config.ext.sandbox
        workers = max(1, int(config.actor_rollout_ref.rollout.agent.num_workers))
        host = sb.get("host")
        return cls(int(sb.slots) // workers, float(sb.ram_free_gb), float(sb.disk_free_gb), host,
                   Tunnel(host) if host else None, try_ram_gb=float(sb.try_ram_gb),
                   local_ram_free_gb=float(sb.get("local_ram_free_gb", 0)),
                   harness_ram_gb=float(sb.get("harness_ram_gb", 0)), wait_max_s=float(sb.wait_max_s))

    async def fits(self) -> bool:
        """Both readings fresh enough, then checked and taken with no await in between (what other tries took while
        this one waited for a reading counts)."""
        await self.room.refresh()
        if self.local is not None:
            await self.local.refresh()
        ram, disk = self.room.free
        if ram < self.ram or disk < self.disk or (self.local is not None and self.local.free[0] < self.local_ram):
            return False
        self.room.take(self.try_ram)
        if self.local is not None:
            self.local.take(self.harness_ram)
        return True

    def reading(self) -> str:
        ram, disk = self.room.free
        out = (f"{self.host or 'this machine'}: free RAM {ram:.1f} GB (floor {self.ram:g}), free disk {disk:.0f} GB "
               f"(floor {self.disk:g})")
        if self.local is not None:
            out += f"; this machine: free RAM {self.local.free[0]:.1f} GB (floor {self.local_ram:g})"
        return out

    async def __aenter__(self) -> None:
        await self.sem.acquire()
        try:
            since = time.monotonic()
            while not await self.fits():
                if time.monotonic() - since >= self.wait_max_s:
                    raise RuntimeError(f"verl_ext sandbox: no room for a try in {self.wait_max_s:g} s: "
                                       f"{self.reading()}")
                if time.monotonic() - self.logged_at >= self.log_every_s:      # one line a minute per worker
                    self.logged_at = time.monotonic()
                    log.warning("verl_ext sandbox: tries wait for room on %s", self.reading())
                await asyncio.sleep(self.check_s)
            if self.tunnel is not None:
                await asyncio.to_thread(self.tunnel.ensure)
        except BaseException:
            self.sem.release()
            raise

    async def __aexit__(self, *exc) -> None:
        self.sem.release()


class TaskRows:
    """The task file's rows by instance id, as byte spans: the file (206 MB, 14,171 rows) is indexed once per worker,
    and each try's harness gets a one-row copy (write), so it does not parse the whole file (run_tasks.py _all_outside,
    load_tasks, outside.load_specs, swegemma's Evaluator.run). Measured 2026-11-10: that loading added 546 MB to a
    harness's 342 MB after imports with the pool file, 0 MB with one row (block D review).
    The harness also looks next to its task file for a setup script and wheels, and up its folders for `secret/`
    (swegemma container_setup.py, evaluate.py): none exist next to the pool file or under a run's tries folder, so
    both fall back to data/ (snapshots_dir's parent), as before (test_sandbox.py test_task_file_folder_changes_nothing)."""

    def __init__(self, path):
        self.path, self.span = Path(path), {}
        with open(self.path, "rb") as f:
            at = 0
            for line in f:
                if line.strip():
                    self.span[json.loads(line)["instance_id"]] = (at, len(line))
                at += len(line)

    def line(self, task: str) -> bytes:
        at, n = self.span[task]
        with open(self.path, "rb") as f:
            f.seek(at)
            return f.read(n)

    def write(self, task: str, dest: Path) -> Path:
        line = self.line(task)
        dest.write_bytes(line if line.endswith(b"\n") else line + b"\n")
        return dest

    def image(self, task: str) -> str:
        """The task's Docker image (its row's docker_image)."""
        return json.loads(self.line(task))["docker_image"]


def remove_leftovers(run_id: str, env: dict[str, str]) -> int:
    return remove_leftover_sandboxes([run_id], {**os.environ, **env})


def harness_groups(tries: Path) -> set[int]:
    """Process groups of the harnesses still running for the try folders under `tries` (each starts its own session,
    agent_loop.run_harness, and names its folder on its command line)."""
    groups = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if f"{tries}/".encode() in (proc / "cmdline").read_bytes():
                groups.add(os.getpgid(int(proc.name)))
        except (OSError, ProcessLookupError):
            pass
    return groups - {os.getpgrp()}


def try_label(experiment: str) -> re.Pattern:
    """The swegemma_run labels of this run's tries (agent_loop.new_try_folder: <exp>_sNNNN_<uid8>_pN[_aN]), whole:
    a prefix match would take a run named `blocke`'s containers for `blocke_sync3`'s, or a sync loop run's
    (<name>_s0001_p1, training/rl/loop.py) for a verl run of the same name (block F review)."""
    return re.compile(rf"{re.escape(experiment)}_s\d{{4,}}_[0-9a-f]{{8}}_p\d+(_a\d+)?")


def clear_run(config) -> tuple[int, int]:
    """Kill the harnesses of this run (its default_local_dir) and remove the containers labelled with its try ids
    (<experiment_name>_s<step>_...), on this machine's Docker or the sandbox host's (the docker CLI over ssh).
    -> (harness groups killed, containers removed)."""
    groups = harness_groups(Path(config.trainer.default_local_dir) / "tries")
    for g in groups:
        try:
            os.killpg(g, signal.SIGKILL)
        except ProcessLookupError:
            pass
    host = config.ext.sandbox.get("host")
    env = {**os.environ, **({"DOCKER_HOST": f"ssh://{host}"} if host else {})}
    out = subprocess.run(["docker", "ps", "-a", "--filter", "label=swegemma_run", "--format",
                          '{{.ID}} {{.Label "swegemma_run"}}'], env=env, capture_output=True, text=True, check=True)
    ours = try_label(config.trainer.experiment_name)
    ids = [p[0] for p in (line.split(maxsplit=1) for line in out.stdout.splitlines())
           if len(p) == 2 and ours.fullmatch(p[1])]
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], env=env, capture_output=True, check=True)
    return len(groups), len(ids)
