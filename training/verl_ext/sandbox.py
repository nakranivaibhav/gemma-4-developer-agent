"""Where a try's task container runs, and how many at once (docs/async_rl.md 4.2; config group sandbox/).

- `harness_env(config)`: the environment the harness (kits/swe-agent/run/run_tasks.py) gets for the task containers,
  as run 9's sampler set it for outside tasks (training/rl/sampler.py): their task file, the Docker host, and the
  2-thread cap. Docker host: null = this machine's docker.sock; an ssh alias = DOCKER_HOST=unix://<this process's
  tunnel socket>, the alias named in OUTSIDE_REMOTE as the sampler named it.
- `Tunnel`: that socket, forwarded over one ssh connection to the host's /var/run/docker.sock, as
  kits/swe-agent/outside/pass_pipeline.sh opens it. `Links` (ext.sandbox.tunnel_links > 1): several such tunnels
  behind that one socket, each new Docker connection to the least busy one. docker-py, which the harness uses, refuses an ssh:// host without
  paramiko, which envs/harness does not have ("Install paramiko package to enable ssh:// support").
- `Slots`: at most ext.sandbox.slots containers at once over all agent-loop workers (each worker gets its share), and
  no try starts while the Docker host's free RAM or free disk is under the config's floor: this machine's, or the
  remote host's over ssh (MemAvailable, and the free disk of Docker's own folders, DOCKER_DIRS), nor, with a remote host, while this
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


# Where Docker keeps images and containers: its own folder (the overlay2 image store) and containerd's (the containerd
# image store, Docker 29's default). 2026-11-16 (fs6): the Docker host had both on its local NVMe disks (5.2 TB) and a
# 200 GB root volume; the reading was `df /`, so the run saw 173 GB free whatever the images took.
DOCKER_DIRS = ("/var/lib/docker", "/var/lib/containerd")


def free_disk_gb(paths: tuple[str, ...] = DOCKER_DIRS) -> float:
    """Free disk where Docker keeps its images and containers: the fuller file system of its folders (the same one
    when they share a disk), or `/` on a machine that has neither folder."""
    have = [p for p in paths if os.path.exists(p)] or ["/"]
    return min(shutil.disk_usage(p).free for p in have) / 2**30


def remote_read(paths: tuple[str, ...] = DOCKER_DIRS) -> str:
    """The shell line for a remote host: MemAvailable in kB, then the smallest free-bytes figure of `paths`. df skips
    a folder the host does not have; with none of them it prints no number and the read fails (host_free_gb)."""
    return ("awk '/MemAvailable/ {print $2}' /proc/meminfo; "
            f"df --output=avail -B1 {' '.join(paths)} 2>/dev/null | grep -v Avail | sort -n | head -1")


REMOTE_READ = remote_read()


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
        pid = path.rsplit("_", 1)[1].split(".")[0]      # <base>_<pid>.sock, or a link's <base>_<pid>.l<i>.sock
        if pid.isdigit() and not pid_alive(int(pid)):
            try:
                os.unlink(path)
                gone.append(path)
            except FileNotFoundError:
                pass
    return gone


class Tunnel:
    """This process's ssh tunnel to a remote Docker host: one connection for all of this worker's containers.
    `ensure()` checks (at most every check_s seconds) that Docker answers through it. It reopens the tunnel when the ssh
    has exited, or when Docker has not answered for `stale_s` seconds although the ssh is alive (each check: `retries`
    pings `retry_s` apart). A reopen kills every Docker call in flight through the tunnel and leaves out every try
    of this worker that is running (agent_loop: opens changed), so slow pings alone never reopen it.
    2026-11-15 (e4b_m2, a ~300 ms link, ~130-700 KB/s per connection): with the reopen at the first check of 3 failed
    pings, two of four workers reopened every 2-6 min (a busy ssh connection queues the small ping behind the data)
    and 125 of 250 tries were left out. ssh itself exits after ServerAliveInterval x ServerAliveCountMax = 120 s
    without an answer, which `keep` then reopens."""

    def __init__(self, host: str, check_s: float = 10, wait_s: float = 60, retries: int = 3, retry_s: float = 5,
                 stale_s: float = 120, sock: str | None = None):
        self.host, self.sock, self.check_s, self.wait_s = host, sock or socket_path(host), check_s, wait_s
        self.retries, self.retry_s, self.stale_s = retries, retry_s, stale_s
        self.bad_since: float | None = None     # first failed check while the ssh is alive, since the last good one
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
            if not self.alive():
                self.open("no ssh yet" if self.proc is None else f"the ssh exited ({self.proc.poll()})")
            elif self.answers_soon():
                self.bad_since = None
            else:
                now = time.monotonic()
                self.bad_since = self.bad_since or now
                if now - self.bad_since >= self.stale_s:
                    self.open(f"Docker has not answered for {now - self.bad_since:.0f} s")
                else:
                    log.warning("verl_ext sandbox: Docker on %s slow to answer through the tunnel for %.0f s; kept",
                                self.host, now - self.bad_since)
            self.ok_at = time.monotonic()

    def open(self, reason: str = "") -> None:
        if self.opens:
            log.warning("verl_ext sandbox: reopening the tunnel to %s: %s", self.host, reason)
        self.bad_since = None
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


class Links:
    """`n` ssh tunnels (`Tunnel`, each its own socket and TCP connection) behind this process's one socket: each new
    Docker connection goes to the link with the fewest open connections (ties: the next in turn), or to the next one if
    it refuses (a link reopening). Bytes are piped both ways untouched, half-closes included (`docker run` half-closes
    once its request is sent, then reads the output), by an asyncio loop in a daemon thread.
    Why: on a link with a long round trip and some loss, one TCP connection is held to a small congestion window, and
    every try of a worker waits behind the others' output on it. 2026-11-15, box -> Docker VM at ~290 ms: one
    connection ~130 KB/s, 4 together ~470 KB/s, 8 together ~1.3 MB/s.
    Same face as `Tunnel` for Slots, images and the agent loop: sock, ensure, opens (any link reopened: a try that saw
    it change is left out, as with one tunnel), alive (the balancer and at least one link up), close."""

    def __init__(self, host: str, n: int, **kw):
        self.host, self.sock = host, socket_path(host)
        base = self.sock.removesuffix(".sock")
        self.links = [Tunnel(host, sock=f"{base}.l{i}.sock", **kw) for i in range(n)]
        self.conns = [0] * n
        self.turn = 0
        self.loop: asyncio.AbstractEventLoop | None = None
        self.server = None
        self.thread: threading.Thread | None = None
        self.live: set = set()     # strong references to running handlers (tcp_balance.py: GC'd mid-copy otherwise)
        self.lock = threading.Lock()
        atexit.register(self.close)

    @property
    def opens(self) -> int:
        return sum(t.opens for t in self.links)

    def alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive() and any(t.alive() for t in self.links)

    def ensure(self) -> None:
        """Each link checked and (re)opened as `Tunnel.ensure` does, then the balancer started if it is not up. Raises
        only if no link opens: a link that cannot open now is retried by its own keeper."""
        errors = []
        for t in self.links:
            try:
                t.ensure()
            except Exception as e:
                errors.append(e)
        if len(errors) == len(self.links):
            raise errors[0]
        for e in errors:
            log.warning("verl_ext sandbox: one tunnel link to %s did not open: %r", self.host, e)
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.start()

    def start(self) -> None:
        ready = threading.Event()

        def run():
            self.loop = asyncio.new_event_loop()
            if os.path.exists(self.sock):
                os.unlink(self.sock)
            self.server = self.loop.run_until_complete(asyncio.start_unix_server(self.handle, path=self.sock))
            ready.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=run, daemon=True, name=f"links-{self.host}")
        self.thread.start()
        if not ready.wait(30):
            raise RuntimeError(f"the tunnel balancer for {self.host} did not start at {self.sock}")
        log.warning("verl_ext sandbox: %d ssh tunnels to %s's Docker behind %s", len(self.links), self.host, self.sock)

    def ranked(self) -> list[int]:
        n = len(self.links)
        order = [(self.turn + i) % n for i in range(n)]
        self.turn = (self.turn + 1) % n
        return sorted(order, key=lambda i: self.conns[i])     # stable: ties keep the turn order

    async def handle(self, cr, cw) -> None:
        me = asyncio.current_task()
        self.live.add(me)
        try:
            await self.connect(cr, cw)
        finally:
            self.live.discard(me)

    async def connect(self, cr, cw) -> None:
        for i in self.ranked():
            try:
                br, bw = await asyncio.open_unix_connection(self.links[i].sock)
                break
            except OSError:
                continue
        else:
            cw.close()
            return
        self.conns[i] += 1
        try:
            await asyncio.gather(pipe(cr, bw, cw), pipe(br, cw, bw))
        finally:
            for w in (bw, cw):
                w.close()
            self.conns[i] -= 1

    def close(self) -> None:
        """At exit: stop the balancer and every link, remove the socket."""
        if self.loop is not None and self.loop.is_running():
            def stop():
                for task in list(self.live):
                    task.cancel()
                self.loop.call_later(0.1, self.loop.stop)
            self.loop.call_soon_threadsafe(stop)
            self.thread.join(5)
        for t in self.links:
            t.close()
        if os.path.exists(self.sock):
            os.unlink(self.sock)


async def pipe(reader, writer, other) -> None:
    """Copy until EOF, then pass the EOF on as a half-close (the other direction stays open). An error (a reset, a
    link gone) closes both directions, so the other one cannot wait forever. As kits/swe-agent/remote/tcp_balance.py."""
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except Exception:
        writer.close()
        other.close()


def make_tunnel(host: str | None, links: int = 1):
    """No host: None (this machine's Docker). One link: a `Tunnel` at this process's socket. More: `Links`."""
    if not host:
        return None
    return Tunnel(host) if links <= 1 else Links(host, links)


class Slots:
    """async with slots: one container slot, once the Docker host has its free RAM and disk floors (and, with a
    remote host, this machine its free RAM floor: the harness runs here), and Docker answers through the tunnel.
    try_ram_gb: what one try takes on the Docker host (its container; and its harness, when that host is this
    machine); harness_ram_gb: what its harness takes here when the host is remote."""

    def __init__(self, n: int, ram_free_gb: float, disk_free_gb: float, host: str | None = None,
                 tunnel: Tunnel | Links | None = None, check_s: float = 10, try_ram_gb: float = 0.0,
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
                   make_tunnel(host, int(sb.get("tunnel_links", 1))), try_ram_gb=float(sb.try_ram_gb),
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
        # no check: a container another process removes meanwhile (the previous launch's own cleanup) fails the call
        # with "No such container" and stopped a launch (2026-11-15); the error is printed instead
        rm = subprocess.run(["docker", "rm", "-f", *ids], env=env, capture_output=True, text=True)
        if rm.returncode:
            print(f"verl_ext: docker rm -f exit {rm.returncode}: {rm.stderr.strip()[-300:]}", flush=True)
    return len(groups), len(ids)
