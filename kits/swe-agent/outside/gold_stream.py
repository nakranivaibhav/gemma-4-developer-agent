"""Gold / empty check as one continuous queue (2026-11-03, V2 intake on revideo): the same check as gold_check.py, but
no batches. A fixed number of check slots stays full: a new check starts the moment one ends. Images are pulled ahead
of use (at most --ahead tasks pulled and not yet finished, pulls paused while free disk < --min-free-gb) and each
task's image is removed as soon as its last check ends (images present before the run are never removed).

usage: DOCKER_HOST=... envs/harness/bin/python -I -u kits/swe-agent/outside/gold_stream.py <tasks.jsonl> <out_dir>
         [--par 20] [--pull-par 8] [--ahead 30] [--runs 2] [--skip-done 'runs/outside/gold_x/*/gold.jsonl']
         [--before images_before.txt] [--disk-host revideo] [--min-free-gb 150]
<out_dir>/par, <out_dir>/pull_par: if present, re-read every 30 s (tune a live run).
--skip-done: tasks whose full set of checks (runs x gold + 1 empty) is in any matching gold.jsonl are not rerun.
Writes <out_dir>/gold.jsonl (one line per check, same fields as gold_check.py) and <out_dir>/logs/<id>.<kind><n>.log;
prints one line per check, a TASK line per task (-> SOUND / CHECK), a PROGRESS line every 25 tasks, GOLD_DONE at the end.
"""
import argparse
import asyncio
import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from swegemma.models import load_tasks
from swegemma.sandbox import ContainerConfig, ContainerManager

sys.path.insert(0, str(Path(__file__).resolve().parent))
import outside  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tasks"); ap.add_argument("out")
ap.add_argument("--par", type=int, default=20); ap.add_argument("--pull-par", type=int, default=8)
ap.add_argument("--ahead", type=int, default=30); ap.add_argument("--runs", type=int, default=2)
ap.add_argument("--skip-done", default=""); ap.add_argument("--before", default="")
ap.add_argument("--disk-host", default=""); ap.add_argument("--min-free-gb", type=int, default=150)
a = ap.parse_args()

tasks_path, out_dir = Path(a.tasks).resolve(), Path(a.out).resolve()
specs = outside.load_specs(tasks_path)
tasks = {t.instance_id: t for t in load_tasks(tasks_path) if t.instance_id in specs}
(out_dir / "logs").mkdir(parents=True, exist_ok=True)
OUT = out_dir / "gold.jsonl"


def complete_ids(pattern):
    done = set()
    for f in glob.glob(pattern) if pattern else []:
        seen = defaultdict(set)
        for l in open(f):
            r = json.loads(l)
            seen[r["id"]].add((r["kind"], r["run"]))
        want = {("gold", n) for n in range(1, a.runs + 1)} | {("empty", 1)}
        done |= {i for i, s in seen.items() if want <= s}
    return done


skip = complete_ids(a.skip_done)
ids = [i for i in tasks if i not in skip]
before = set(open(a.before).read().split()) if a.before else set()
print(f"{len(tasks)} tasks, {len(skip & set(tasks))} already complete, {len(ids)} to check; par {a.par}, "
      f"pull_par {a.pull_par}, ahead {a.ahead}", flush=True)

outside.install(specs)
docker = ContainerManager(ContainerConfig(image=os.environ.get("IMAGE", "swebench-sandbox-local:latest"),
                                          network_mode=os.environ.get("NETWORK", "gemma-tarpit")))


class Slots:
    """A counting limit whose size can change while the run is live."""
    def __init__(self, n):
        self.n, self.used, self.cv = n, 0, asyncio.Condition()

    async def acquire(self):
        async with self.cv:
            await self.cv.wait_for(lambda: self.used < self.n)
            self.used += 1

    async def release(self):
        async with self.cv:
            self.used -= 1
            self.cv.notify_all()

    async def resize(self, n):
        async with self.cv:
            self.n = n
            self.cv.notify_all()


async def sh(*cmd, timeout=None):
    p = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(p.communicate(), timeout)
    except asyncio.TimeoutError:
        p.kill(); await p.wait()
        return 124, b""
    return p.returncode, out


_free = [0.0, 10 ** 9]


async def free_gb():
    if time.time() - _free[0] > 60:
        cmd = (["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", a.disk_host, "df -BG --output=avail / | tail -1"]
               if a.disk_host else ["df", "-BG", "--output=avail", "/home/vaibhav/data"])
        rc, out = await sh(*cmd, timeout=60)
        digits = "".join(c for c in out.decode().splitlines()[-1] if c.isdigit()) if rc == 0 and out else ""
        _free[:] = [time.time(), int(digits) if digits else _free[1]]
    return _free[1]


async def pull(img):
    for wait in (0, 120, 300):
        await asyncio.sleep(wait)
        rc, _ = await sh("docker", "pull", "-q", img, timeout=900)
        if rc == 0:
            return True
    return False


async def one_check(tid, kind, n):
    task, row = tasks[tid], specs[tid]
    t0 = time.time()
    v = await outside.verify_outside(docker, task, row, task.patch if kind == "gold" else "")
    (out_dir / "logs" / f"{tid}.{kind}{n}.log").write_text((v.get("test_cmd") or "") + "\n" + (v.get("test_output") or ""))
    rec = {"id": tid, "kind": kind, "run": n, "resolved": v["resolved"], "strict": v["strict"],
           "exit": v["test_exit_code"], "f2p": f"{v.get('f2p_pass')}/{v.get('f2p_total')}",
           "p2p": f"{v.get('p2p_pass')}/{v.get('p2p_total')}", "counts": v.get("counts"),
           "not_passed": v.get("not_passed"), "head_ok": v.get("head_ok"), "links": v.get("links"),
           "patch_stripped": v.get("patch_stripped"), "error": v.get("error"),
           "seconds": round(time.time() - t0, 1), "image": row["docker_image"]}
    with open(OUT, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"{tid:40s} {kind}{n} {'PASS' if rec['resolved'] else 'FAIL'} strict={rec['strict']!s:5s} f2p={rec['f2p']} "
          f"p2p={rec['p2p']} {rec['seconds']}s {(rec['error'] or '')[:100]}", flush=True)
    return rec


STATS = {"done": 0, "sound": 0, "pull_fail": 0, "t0": time.time()}


async def one_task(tid, ahead, pulls, checks):
    img = specs[tid]["docker_image"]
    await ahead.acquire()                      # bounds images pulled and not yet finished
    try:
        while await free_gb() < a.min_free_gb:
            print(f"DISK_WAIT {_free[1]} GB free < {a.min_free_gb}", flush=True)
            await asyncio.sleep(120); _free[0] = 0
        await pulls.acquire()
        try:
            ok = await pull(img)
        finally:
            await pulls.release()
        if not ok:
            STATS["pull_fail"] += 1
            print(f"PULL FAIL {img}", flush=True)
            return
        async def guarded(kind, n):
            await checks.acquire()
            try:
                return await one_check(tid, kind, n)
            except Exception as e:  # one broken check must not stop the queue
                print(f"{tid:40s} {kind}{n} ERROR {type(e).__name__}: {str(e)[:100]}", flush=True)
                return {"id": tid, "kind": kind, "resolved": kind == "empty", "strict": False}
            finally:
                await checks.release()
        rows = await asyncio.gather(*([guarded("gold", n) for n in range(1, a.runs + 1)] + [guarded("empty", 1)]))
        g, e = [r for r in rows if r["kind"] == "gold"], [r for r in rows if r["kind"] == "empty"]
        sound = all(r["resolved"] for r in g) and not any(r["resolved"] for r in e)
        STATS["done"] += 1; STATS["sound"] += sound
        print(f"TASK {tid} gold={sum(r['resolved'] for r in g)}/{len(g)} empty={'FAIL' if not any(r['resolved'] for r in e) else 'PASS'}"
              f" strict_gold={sum(r['strict'] for r in g)}/{len(g)} -> {'SOUND' if sound else 'CHECK'}", flush=True)
        if STATS["done"] % 25 == 0:
            h = (time.time() - STATS["t0"]) / 3600
            print(f"PROGRESS {STATS['done']}/{len(ids)} tasks, {STATS['sound']} sound, {STATS['done'] / h:.0f} tasks/h, "
                  f"slots {checks.used}/{checks.n}", flush=True)
    finally:
        if img not in before:
            await sh("docker", "rmi", "-f", img, timeout=300)
        await ahead.release()


async def tune(checks, pulls):
    while True:
        await asyncio.sleep(30)
        for f, s in (("par", checks), ("pull_par", pulls)):
            p = out_dir / f
            try:
                n = int(p.read_text().strip()) if p.exists() else s.n
            except ValueError:
                continue
            if n != s.n and n > 0:
                print(f"TUNE {f} {s.n} -> {n}", flush=True)
                await s.resize(n)


async def main():
    checks, pulls, ahead = Slots(a.par), Slots(a.pull_par), Slots(a.ahead)
    tuner = asyncio.create_task(tune(checks, pulls))
    # tasks start in file order: ahead.acquire is FIFO among waiters, so pulls and checks follow the list
    await asyncio.gather(*(one_task(t, ahead, pulls, checks) for t in ids))
    tuner.cancel()
    print(f"GOLD_DONE sound={STATS['sound']}/{STATS['done']} pull_fail={STATS['pull_fail']}", flush=True)
    docker.cleanup_all()


asyncio.run(main())
