"""Task images on the Docker host (training/verl_ext/images.py), on the CPU with a fake docker CLI.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_images.py -q
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time

import pytest

from training.verl_ext import images
from training.verl_ext.tests.test_compose import compose


class FakeDocker:
    """`docker images / image inspect / pull / ps -a / rmi` over a set of images; each pull takes `gb` of disk."""

    def __init__(self, have=(), disk_gb=500.0, gb=10.0, fail=(), pull_s=0.0):
        self.have, self.disk, self.gb, self.fail = set(have), disk_gb, gb, dict(fail)   # fail: image -> failures left
        self.used: set[str] = set()                                                    # images of containers
        self.calls: list[tuple] = []
        self.inspect_err = None                                                        # e.g. an ssh failure
        self.pull_s = pull_s

    def __call__(self, *args, timeout=0):
        self.calls.append(args)
        ok = lambda out="": subprocess.CompletedProcess(args, 0, out, "")              # noqa: E731
        bad = lambda err, rc=1: subprocess.CompletedProcess(args, rc, "", err)          # noqa: E731
        if args[0] == "images":
            return ok("\n".join(f"{i}:latest" for i in self.have))
        if args[:2] == ("image", "inspect"):
            if self.inspect_err:
                return bad(self.inspect_err, 255)
            return ok("sha") if args[2] in self.have else bad(f"Error: No such image: {args[2]}")
        if args[0] == "pull":
            img = args[-1]
            if self.fail.get(img, 0) > 0:
                self.fail[img] -= 1
                return bad("TLS handshake timeout")
            time.sleep(self.pull_s)
            if img not in self.have:
                self.have.add(img)
                self.disk -= self.gb
            return ok(img)
        if args[:2] == ("ps", "-a"):
            return ok("\n".join(f"{i}:latest" for i in self.used))
        if args[0] == "rmi":
            if args[1] in self.used or args[1] not in self.have:
                return bad("conflict")
            self.have.discard(args[1])
            self.disk += self.gb
            return ok()
        raise AssertionError(args)

    def pulls(self) -> list[str]:
        return [a[-1] for a in self.calls if a[0] == "pull"]


def make(tmp_path, docker, order=("a", "b", "c", "d"), window=2, par=2, floor=100.0, reserve=1, keep_s=7200.0,
         record="images.json"):
    async def free_disk(fresh=False):
        return docker.disk
    return images.Images(lambda t: f"img/{t}", list(order), docker, free_disk, tmp_path / record, window, par, floor,
                         reserve, keep_s=keep_s, pull_gb=15.0, retry_waits_s=(0, 0, 0))


def recorded(tmp_path) -> set[str]:
    return set(json.loads((tmp_path / "images.json").read_text()))


def test_ready_pulls_a_missing_image_once_for_a_group(tmp_path):
    d = FakeDocker(have={"img/b"})
    im = make(tmp_path, d)

    async def go():
        return await asyncio.gather(*(im.ready("a") for _ in range(8)), im.ready("b"))
    assert asyncio.run(go()) == [None] * 9
    assert d.pulls() == ["img/a"]                                  # 8 tries of one group: one pull
    assert recorded(tmp_path) == {"img/a"}                         # img/b was on the host before


def test_a_pull_retries_then_gives_the_error_and_is_not_tried_again(tmp_path):
    d = FakeDocker(fail={"img/a": 2, "img/b": 9})
    im = make(tmp_path, d)
    assert asyncio.run(im.ready("a")) is None and d.pulls() == ["img/a"] * 3

    async def go():
        return await asyncio.gather(*(im.ready("b") for _ in range(8)))
    errs = asyncio.run(go())
    assert all("TLS handshake timeout" in e for e in errs)
    assert d.pulls().count("img/b") == 3                           # one try's 3 attempts, not 8 x 3


def test_a_failed_inspect_is_not_a_missing_image(tmp_path):
    """An ssh or daemon failure on inspect leaves the try out; it never pulls (and records) an image the host has."""
    d = FakeDocker(have={"img/a"})
    im = make(tmp_path, d)
    asyncio.run(im.listed())
    d.inspect_err = "ssh: connect to host revideo port 22: Connection refused"
    err = asyncio.run(im.ready("a"))
    assert err.startswith("cannot inspect img/a") and d.pulls() == [] and not (tmp_path / "images.json").exists()


def test_an_image_on_the_host_at_the_first_listing_is_never_recorded(tmp_path):
    d = FakeDocker(have={"img/a"})
    im = make(tmp_path, d)
    asyncio.run(im.listed())
    d.have.discard("img/a")                                        # someone removed it meanwhile
    assert asyncio.run(im.ready("a")) is None and d.pulls() == ["img/a"]
    assert not (tmp_path / "images.json").exists()                 # theirs: never ours to remove


def test_a_timeout_comes_back_as_a_failed_call(monkeypatch):
    def slow(*a, **k):
        raise subprocess.TimeoutExpired(a[0], 1)
    monkeypatch.setattr(images.subprocess, "run", slow)
    r = images.docker_cli("revideo")("pull", "-q", "x", timeout=1)
    assert r.returncode == 124 and "TimeoutExpired" in r.stderr


def test_parallel_pulls_cannot_take_the_host_under_the_floor(tmp_path):
    """Every pull that may be in flight is reserved: 3 at once on 166 GB, floor 150, 10 GB each."""
    d = FakeDocker(disk_gb=166.0, pull_s=0.05)
    im = make(tmp_path, d, par=3, floor=150.0, reserve=3)          # needs 150 + 3 x 15 = 195

    async def go():
        return await asyncio.gather(im.ready("a"), im.ready("b"), im.ready("c"))
    errs = asyncio.run(go())
    assert all(e and e.startswith("no disk") for e in errs) and d.disk >= 150


def test_ahead_pulls_the_next_deck_tasks_and_wraps(tmp_path):
    d = FakeDocker()
    im = make(tmp_path, d, window=2)

    async def go():
        im.ahead(3)                                                # after d: the deck deals again from a
        await asyncio.gather(*list(im.pending.values()))
    asyncio.run(go())
    assert sorted(d.pulls()) == ["img/a", "img/b"] and not im.pending


def test_low_disk_removes_this_runs_oldest_unused_images_only(tmp_path):
    d = FakeDocker(have={"img/theirs"}, disk_gb=110.0)
    im = make(tmp_path, d, keep_s=60)
    asyncio.run(im.listed())                                       # img/theirs: on the host before
    old = time.time() - 3600
    images.Record(tmp_path / "images.json").update(lambda r: r.update({"img/a": old - 10, "img/b": old,
                                                                       "img/c": time.time()}))
    d.have |= {"img/a", "img/b", "img/c"}
    d.used = {"img/a"}                                             # a container has it
    assert asyncio.run(im.ready("d")) is None                      # 110 < floor 100 + 15; b goes: 120, then d's pull
    assert "img/b" not in d.have and {"img/a", "img/c", "img/theirs", "img/d"} <= d.have
    assert recorded(tmp_path) == {"img/a", "img/c", "img/d"}


def test_an_image_used_after_the_snapshot_is_kept(tmp_path):
    """Eviction claims each image in the record: a try that touched it since keeps it."""
    rec = images.Record(tmp_path / "images.json")
    rec.update(lambda r: r.update({"img/a": time.time() - 3600}))
    rec.touch("img/a")
    assert rec.claim("img/a", 60) is None and recorded(tmp_path) == {"img/a"}
    rec.update(lambda r: r.update({"img/a": time.time() - 3600}))
    assert rec.claim("img/a", 60) is not None and recorded(tmp_path) == set()


def test_an_image_the_other_worker_removed_is_checked_again(tmp_path):
    d = FakeDocker()
    a, b = make(tmp_path, d), make(tmp_path, d)                    # two workers, one record
    assert asyncio.run(a.ready("x")) is None and asyncio.run(b.ready("x")) is None and "img/x" in b.here
    images.Record(tmp_path / "images.json").update(lambda r: r.update({"img/x": 0.0}))
    a.keep_s = 60
    asyncio.run(a.evict(1e9))                                      # worker a removes it
    assert "img/x" not in d.have
    assert asyncio.run(b.ready("x")) is None and d.pulls() == ["img/x", "img/x"]


def test_remove_pulled_keeps_images_in_use(tmp_path, monkeypatch):
    d = FakeDocker(have={"img/a", "img/b", "img/theirs"})
    d.used = {"img/b"}
    monkeypatch.setattr(images, "docker_cli", lambda host: d)
    images.Record(tmp_path / "images.json").update(lambda r: r.update({"img/a": 1.0, "img/b": 2.0}))
    assert images.remove_pulled(tmp_path / "images.json", "revideo") == (1, 1)
    assert d.have == {"img/b", "img/theirs"}


@pytest.mark.parametrize("name, remove", [("revideo", True), ("ec2", None), ("local", None)])
def test_config(name, remove):
    sb = compose([f"sandbox={name}"]).ext.sandbox
    assert sb.prefetch >= 1 and sb.pull_par >= 2 and sb.get("remove_pulled_images") == remove
