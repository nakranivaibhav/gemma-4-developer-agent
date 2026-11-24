"""Task images on the Docker host: pulled before a try needs them, removed when disk runs low (D1's prefetch,
docs/async_rl.md 6).

The harness does not pull: a missing image ends the try at once ("image ... is not local; pull it first",
kits/swe-agent/outside/outside.py image_info). blockf_async3d stopped on that at its first step on revideo, which held
none of the pool's images (2026-11-10). Run 9's sampler kept the next tasks' images pulled (training/rl/sampler.py
Prefetch); this is the same job in an agent-loop worker:
- `ready(task)`: before a try takes its container slot, its image is on the host, pulled if missing (one pull per
  image however many tries ask; 3 attempts 0, 60 and 180 s apart, as run 9's, the waits outside the pull slots). A
  pull that fails, or a failed inspect, returns the error and the try is left out; a failed image is not tried again
  for fail_ttl_s (run 9 kept its failures).
- `ahead(index)`: the next `window` tasks of the deck after deck item `index` (verl passes each try its item's
  index; the deck order is fixed, deck.deal_order) get the same pulls in the background.
- Disk: a pull needs the host's free disk above floor + pull_gb x the run's parallel pulls (run 9's PULL_GB, an
  unpacked image + headroom, reserved for every pull that may be in flight), so pulls cannot take the host under the
  floor Slots holds for tries. Below that, images this run pulled are removed oldest-used first, except an image a
  container on the host uses (running or stopped) or one used in the last keep_s seconds; each removal is claimed in
  the record first, so a try that has just used the image keeps it. Images the host had when the worker started
  (its first listing) are never recorded, so never removed (revideo is shared).
- `remove_pulled(...)`: at the end of a run, the images it pulled, where the sandbox config asks for it (revideo).
- `deck_images(...)` and `python -m training.verl_ext.images <config/tasks/X.yaml>`: the deck's images in deal
  order, one a line, for pulling them onto a new Docker host before the run (env/prepull.sh). The pool files, their
  order in the list and the deal order come from the run's own tasks file: the shuffle is over the files as one list,
  so the same files in another order are another deal.
The run's pulls are recorded in <default_local_dir>/images.json ({image: last use, epoch s}), shared by the run's
workers under a file lock: a worker trusts its own "seen on the host" note for an image of the record only while the
record still holds it (the other worker may have removed it).
Docker calls go through the worker's ssh tunnel (sandbox.Tunnel), one connection, and disk readings are the slots'
shared reading (sandbox.Room), so a burst of tries opens no burst of ssh connections.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import subprocess
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

log = logging.getLogger(__name__)
PULL_GB = 15.0                  # training/rl/sampler.py PULL_GB
RETRY_WAITS_S = (0, 60, 180)    # run 9's Prefetch._pull
MISSING = "No such image"       # docker's answer for an image the host does not have (any other failure is not "missing")


def docker_cli(host: str | None = None, sock: str | None = None) -> Callable[..., subprocess.CompletedProcess]:
    """The docker CLI on this machine, through a tunnel socket, or on `host` over ssh. A timeout or a failed start
    comes back as exit 124 with the reason, never as an exception."""
    env = dict(os.environ)
    if sock:
        env["DOCKER_HOST"] = f"unix://{sock}"
    elif host:
        env["DOCKER_HOST"] = f"ssh://{host}"

    def run(*args: str, timeout: float = 1800) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(["docker", *args], env=env, capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError) as e:
            return subprocess.CompletedProcess(args, 124, "", f"{type(e).__name__}: {e}")
    return run


def name(image: str) -> str:
    return image.removesuffix(":latest")


class Record:
    """<run>/images.json: the images this run pulled and their last use, under an exclusive file lock."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def update(self, fn: Callable[[dict], object] | None = None):
        """fn(d) under the lock, d written back after; -> fn's result (a copy of d when fn is None)."""
        if fn is None and not self.path.exists():
            return {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            text = f.read()
            d = json.loads(text) if text.strip() else {}
            if fn is None:
                return dict(d)
            out = fn(d)
            f.seek(0)
            f.truncate()
            f.write(json.dumps(d, indent=0, sort_keys=True))
            return out

    def touch(self, image: str, add: bool = False) -> None:
        if not add and not self.path.exists():      # nothing pulled yet: nothing to note
            return

        def go(d):
            if add or image in d:
                d[image] = time.time()
        self.update(go)

    def claim(self, image: str, keep_s: float) -> float | None:
        """Take `image` out of the record if its last use is keep_s old -> that last use (None: kept)."""
        def go(d):
            at = d.get(image)
            if at is None or time.time() - at < keep_s:
                return None
            return d.pop(image)
        return self.update(go)

    def put_back(self, image: str, at: float) -> None:
        self.update(lambda d: d.setdefault(image, at))


class Images:
    """free_disk(fresh) -> the host's free disk in GB, or None; ensure() -> the Docker connection is up (the tunnel)."""

    def __init__(self, image_of: Callable[[str], str], order: list[str], docker,
                 free_disk: Callable[[bool], Awaitable[float | None]], record: Path, window: int, par: int,
                 floor_gb: float, reserve_pulls: int, keep_s: float = 7200, pull_gb: float = PULL_GB,
                 retry_waits_s=RETRY_WAITS_S, fail_ttl_s: float = 1800, ensure: Callable[[], None] | None = None):
        self.image_of, self.order, self.docker, self.free_disk = image_of, order, docker, free_disk
        self.record, self.window, self.keep_s, self.pull_gb = Record(record), window, keep_s, pull_gb
        self.need_gb = floor_gb + pull_gb * max(1, reserve_pulls)
        self.retry_waits_s, self.fail_ttl_s, self.ensure = retry_waits_s, fail_ttl_s, ensure
        self.sem = asyncio.Semaphore(max(1, par))
        self.locks: dict[str, asyncio.Lock] = {}
        self.names: dict[str, str] = {}             # task -> image
        self.before: set[str] | None = None         # the host's images at this worker's first listing
        self.listing = asyncio.Lock()
        self.here: set[str] = set()                 # images this worker saw on the host
        self.failed: dict[str, tuple[float, str]] = {}
        self.pending: dict[str, asyncio.Task] = {}  # background pulls (ahead)
        self.stats = {"pulls": 0, "pull_s": 0.0, "failed": 0, "removed": 0}

    @classmethod
    def from_config(cls, config, image_of: Callable[[str], str], order: list[str], slots) -> "Images":
        """With the worker's slots: their tunnel for docker and their shared reading for the host's free disk."""
        from training.verl_ext.main import ROOT

        sb, data = config.ext.sandbox, config.data
        if data.get("shuffle", False):
            raise ValueError("image prefetch follows the deck's order: data.shuffle must be false")
        if (data.get("max_samples") or -1) > 0:
            order = order[:int(data.max_samples)]                       # as TaskDeck cuts it
        workers = max(1, int(config.actor_rollout_ref.rollout.agent.num_workers))
        tunnel = slots.tunnel

        async def free_disk(fresh: bool = False) -> float | None:
            if fresh:
                slots.room.read_at = -float("inf")
            await slots.room.refresh()
            disk = slots.room.free[1]
            return disk if disk > 0 else None                           # Room's "no good reading"
        return cls(image_of, order, docker_cli(sock=tunnel.sock if tunnel else None), free_disk,
                   ROOT / config.trainer.default_local_dir / "images.json", int(sb.prefetch),
                   int(sb.pull_par) // workers, float(sb.disk_free_gb), int(sb.pull_par),
                   keep_s=float(sb.get("image_keep_s", 7200)), ensure=tunnel.ensure if tunnel else None)

    def image(self, task: str) -> str:
        if task not in self.names:
            self.names[task] = name(self.image_of(task))
        return self.names[task]

    async def call(self, *args: str, timeout: float = 1800) -> subprocess.CompletedProcess:
        if self.ensure is not None:
            try:
                await asyncio.to_thread(self.ensure)
            except Exception as e:                                       # the tunnel did not open
                return subprocess.CompletedProcess(args, 124, "", repr(e))
        return await asyncio.to_thread(self.docker, *args, timeout=timeout)

    async def listed(self) -> str | None:
        """The host's images at this worker's first listing (never recorded, never removed); None, or why not."""
        async with self.listing:
            if self.before is None:
                r = await self.call("images", "--format", "{{.Repository}}:{{.Tag}}", timeout=300)
                if r.returncode != 0:
                    return f"cannot list the host's images: {(r.stderr or r.stdout).strip()[-200:]}"
                ours = await asyncio.to_thread(self.record.update)     # the other worker's pulls are not the host's
                self.before = {name(x) for x in r.stdout.split()} - set(ours)
        return None

    async def present(self, img: str) -> tuple[bool, str | None]:
        if img in self.here and (img in self.before or img in self.record.update()):
            return True, None
        self.here.discard(img)
        r = await self.call("image", "inspect", img, "--format", "{{.Id}}", timeout=120)
        if r.returncode == 0:
            self.here.add(img)
            return True, None
        if MISSING in r.stderr:
            return False, None
        return False, f"cannot inspect {img}: {(r.stderr or r.stdout).strip()[-200:]}"

    def failure(self, img: str) -> str | None:
        if img in self.failed and time.time() - self.failed[img][0] < self.fail_ttl_s:
            return self.failed[img][1]
        return None

    async def ready(self, task: str) -> str | None:
        """None once the task's image is on the host; else why not (the try is left out)."""
        img = self.image(task)
        err = self.failure(img) or await self.listed()
        if err:
            return err
        async with self.locks.setdefault(img, asyncio.Lock()):
            err = self.failure(img)                     # the try that held the lock failed it: not again
            if err:
                return err
            here, err = await self.present(img)
            if err:
                return err
            if not here:
                err = await self.pull(img)
                if err:
                    self.failed[img] = (time.time(), err)
                    return err
        await asyncio.to_thread(self.record.touch, img)
        return None

    def ahead(self, index: int) -> None:
        """Background pulls for the `window` deck tasks after item `index` (the deck deals again after its end)."""
        n = len(self.order)
        for k in range(1, min(self.window, n - 1) + 1):
            task = self.order[(index + k) % n]
            img = self.image(task)
            if img in self.here or img in self.pending or self.failure(img):     # a failure older than fail_ttl_s
                continue                                                         # is tried again
            job = asyncio.create_task(self.ready(task))
            self.pending[img] = job
            job.add_done_callback(lambda _j, img=img: self.pending.pop(img, None))

    async def pull(self, img: str) -> str | None:
        t0, err = time.monotonic(), ""
        for wait in self.retry_waits_s:
            await asyncio.sleep(wait)                                   # outside the pull slots
            async with self.sem:
                free = await self.free_disk(False)
                if free is None or free < self.need_gb:
                    free = await self.evict(self.need_gb)
                if free is None or free < self.need_gb:
                    self.stats["failed"] += 1
                    return f"no disk to pull {img}: {free} GB free on the Docker host, {self.need_gb:g} GB needed"
                r = await self.call("pull", "-q", img)
            if r.returncode == 0:
                if img not in self.before:
                    await asyncio.to_thread(self.record.touch, img, True)
                self.here.add(img)
                self.stats["pulls"] += 1
                self.stats["pull_s"] += time.monotonic() - t0
                return None
            err = (r.stderr or r.stdout).strip()[-200:]
        self.stats["failed"] += 1
        log.warning("verl_ext images: pull of %s failed: %s", img, err)
        return f"pull of {img} failed: {err}"

    async def in_use(self) -> set[str] | None:
        """Images of the host's containers, running or stopped; None on a failed read."""
        r = await self.call("ps", "-a", "--format", "{{.Image}}", timeout=120)
        return None if r.returncode != 0 else {name(x) for x in r.stdout.split()}

    async def evict(self, need_gb: float) -> float | None:
        """Remove this run's images, oldest use first, until the host has need_gb free. -> the last free reading."""
        # an unread container list (a slow or dropped tunnel) evicts anyway: `docker rmi` without -f refuses an image
        # that any container still has. 2026-11-15 (e4b_m2): the list failed during a link outage, no image was removed,
        # every pull failed for disk and the run stopped (T22)
        used = await self.in_use() or set()
        pulled = await asyncio.to_thread(self.record.update)
        free = await self.free_disk(True)
        for img in sorted(pulled, key=pulled.get):
            if free is None or free >= need_gb:
                return free
            if img in used:
                continue
            at = await asyncio.to_thread(self.record.claim, img, self.keep_s)
            if at is None:                                              # used since: kept
                continue
            if (await self.call("rmi", img, timeout=600)).returncode == 0:
                self.here.discard(img)
                self.stats["removed"] += 1
                log.warning("verl_ext images: removed %s (last used %.0f min ago) for disk", img,
                            (time.time() - at) / 60)
                free = await self.free_disk(True)
            else:
                await asyncio.to_thread(self.record.put_back, img, at)
        return free


def deck_images(files: list[str], order: str, rows: str) -> list[str]:
    """The images of the deck's tasks in deal order, each once, as `docker pull` takes them (the rows' own names)."""
    from training.verl_ext import sandbox
    from training.verl_ext.deck import deck_order

    tasks = sandbox.TaskRows(rows)
    return list(dict.fromkeys(tasks.image(t) for t in deck_order(files, order)))


def remove_pulled(record: Path, host: str | None) -> tuple[int, int]:
    """The run's pulled images (its record), except those a container on the host still has. -> (removed, kept).
    Another session on a shared host that took up one of them since and has no container of it now loses it; its
    harness then reports the image missing (revideo's screen pulls its own images ahead)."""
    rec = Record(record)
    if not rec.path.exists():
        return 0, 0
    docker = docker_cli(host)
    r = docker("ps", "-a", "--format", "{{.Image}}", timeout=120)
    if r.returncode != 0:
        return 0, len(rec.update())
    used = {name(x) for x in r.stdout.split()}
    removed = 0
    for img in rec.update():
        if img not in used and docker("rmi", img, timeout=600).returncode == 0:
            rec.update(lambda d, img=img: d.pop(img, None))
            removed += 1
    return removed, len(rec.update())


if __name__ == "__main__":
    import sys

    from omegaconf import OmegaConf

    from training.verl_ext.deck import ROOT

    if len(sys.argv) != 2:
        sys.exit("usage: python -m training.verl_ext.images training/verl_ext/config/tasks/<tasks>.yaml")
    path = Path(sys.argv[1])
    cfg = OmegaConf.load(path)
    for base in cfg.pop("defaults", []):                       # a tasks file built on another one (train_small_v4)
        cfg = OmegaConf.merge(OmegaConf.load(path.with_name(f"{base}.yaml")), cfg)
    files = cfg.data.train_files
    files = [files] if isinstance(files, str) else list(files)
    print("\n".join(deck_images(files, cfg.ext.tasks.order, ROOT / cfg.ext.tasks.outside_jsonl)))
