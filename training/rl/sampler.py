"""Dynamic sampling (DAPO) for the RL rollout phase: launch task groups (rollout.tries tries of one task) until
sampling.groups MIXED groups (1..n-1 of a group's n valid tries solved in the Kaggle clock) are done, then train on
exactly that many. All-pass and all-fail groups have advantage 0 (they teach nothing) and are dropped.

Two lanes share one model server and one capture proxy:
  kaggle   the RL pool (<run>/pool.txt), on rollout.docker_host (None = local Docker)
  outside  sampling.outside_tasks (SWE-rebench rows of sampling.outside_jsonl), on sampling.outside_docker_host; every
           task runs in its own image, pulled ahead of the launch point (prefetch) and removed again, oldest-used
           first, when the host's free disk runs short (only images this sampler pulled are ever removed)
Each lane runs `tries` run_tasks processes (one per try index, run ids <prefix>_k<j> / <prefix>_o<j>) in TASK_FEED
mode: they read task ids from the lane's feed file as the sampler appends them, so a group starts as soon as a slot
frees up and the GPU never waits for a batch tail.

Launch rule (every POLL_S): with M mixed groups done and the groups in flight expected to add sum(p_lane * inflight),
launch another group while M + expected < groups and the launch cap is not reached, keeping at most `slots` groups
in flight per lane (slots = lane concurrency / tries; each runner runs `slots` tries at once). The lane is the one furthest below its launch share
(kaggle_frac, while the pool has tasks not yet launched this step). p_lane = the lane's mixed rate so far in the run
(sampler_state.json), shrunk toward prior_mixed with weight PRIOR_N groups, updated as this step's groups finish.
Stop: once M >= groups the feeds are closed, the groups in flight finish, and the first `groups` mixed groups in
LAUNCH order are kept (finish order would favour fast tasks). Also closed: when the launch cap is hit or every queue
is used up and nothing is in flight, or when no lane can launch (images, RAM, empty queues) with nothing in flight for
STALL_S (a starved outside lane must not hold a step forever; the step then trains on what it has).
Order (sampling.order): "shuffle" reshuffles the Kaggle pool every step and deals the outside tasks from one shuffled
deck per run (no repeat until all were launched). "sorted" gives each lane one fixed list, sorted by the Opus difficulty
label (sampling.difficulty CSVs; 1 trivial .. 5 very hard), then known pool before sampling.outside_extra, then a
seeded hash; every step launches from its top, skipping retired tasks, so the easiest tasks come back every step until
they retire (run 7, 2026-11-04). The outside list is frozen in sampler_state.json at the first step.
Retire (sampling.retire_window, retire_lanes): a task whose last N done groups solved >= retire_frac of their valid
tries leaves its lane's queue; every retire_recheck_every steps it is offered one group and returns below
retire_keep_below. All-fail tasks never retire.
Cancel (sampling.cancel_unpickable): after the close, once every group still in flight has at least `groups` done
mixed groups launched before it, select() can never keep any of them: the runners are stopped and their sandboxes
removed instead of waiting (a hung try held run-4 step 10 for 47 min). The kept set is the one waiting would give.
Retire (sampling.retire_window, Kaggle pool only, per run): a task whose last N done groups solved >= retire_frac of
their valid tries leaves the queue; every retire_recheck_every steps it gets one group again and returns to the pool
if that group solves < retire_keep_below (ScaleRL's no-positive-resampling; all-fail tasks are never retired).

Order: the Kaggle pool is shuffled per step (seed = step; each task at most once per step); the outside candidates run
in one shuffled order across the whole run (sampler_state.json: the order + the ids launched in this cycle): no
outside task repeats until all have been launched once. Candidates added later (sampling.outside_promoted, written by
the local screen, kits/swe-agent/outside/screen_loop.py) go to the front of what is left; removed ones drop out; the
rest keeps its order. Resume: a killed rollout phase restarts with the same feeds, run ids and launch log
(<prefix>.launch.log, one "lane task" line per launch); run_tasks skips the tries already in the ledger and
rollouts.build excludes a try that was cut and re-run ("restarted"). Any error stops every runner (process group).

usage (the loop calls run(); this CLI is the between-steps image prefetch the loop starts detached):
  uv run python -m training.rl.sampler prefetch --config <run>/config.yaml --step K
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import reward, rollout
from .config import ROOT

POLL_S = 5
STALL_S = 600                   # no lane can launch and nothing in flight this long: close the step
PRIOR_N = 8                     # weight (in groups) of prior_mixed against the run's own history
PULL_GB = 15.0                  # free disk reserved per pull in flight (an unpacked task image + headroom)
THREAD_CAP = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
              "PYTEST_XDIST_AUTO_NUM_WORKERS": "2"}
SERVER, PROXY = 8000, 8001
PY = str(ROOT / "envs/harness/bin/python")


# ---------------------------------------------------------------------------------------------------------- groups
@dataclass
class Group:
    task: str
    lane: str
    order: int                                    # launch order across both lanes
    rows: list = field(default_factory=list)

    def counts(self) -> tuple[int, int]:
        """(valid tries, solved tries)."""
        oc = [reward.classify(r) for r in self.rows]
        ok = [o for o in oc if not o.excluded]
        return len(ok), sum(1 for o in ok if o.reward == 1.0)

    def mixed(self, min_group: int) -> bool:
        n, s = self.counts()
        return n >= min_group and 0 < s < n


@dataclass
class Lane:
    name: str
    tag: str
    env: dict                                     # extra hist_env vars for this lane's run_tasks processes
    concurrency: int
    queue: list[str]                              # this step's launch order (not yet launched first)
    candidates: Path                              # every task the lane may run (run_tasks loads their rows)
    feed: Path
    run_ids: list[str] = field(default_factory=list)
    procs: list = field(default_factory=list)
    launched: list[str] = field(default_factory=list)
    closed: bool = False                          # the feed already ends in END (a resume after the close)

    def slots(self, tries: int) -> int:
        return max(1, self.concurrency // tries)


def mixed_rate(hist: dict, lane: str, prior: float, done: int = 0, mixed: int = 0) -> float:
    d, m = hist.get(lane, (0, 0))
    return (PRIOR_N * prior + m + mixed) / (PRIOR_N + d + done)


def pick_lane(lanes: list[Lane], inflight: dict, tries: int, share: dict, can: dict) -> Lane | None:
    """The lane to launch from: has room (inflight < slots), a task ready, and is furthest below its launch share."""
    ok = [ln for ln in lanes if can[ln.name] and inflight[ln.name] < ln.slots(tries)]
    if not ok:
        return None
    total = sum(len(ln.launched) for ln in lanes) + 1
    return min(ok, key=lambda ln: (len(ln.launched) / total - share[ln.name], ln.name))


def select(groups: list[Group], want: int, min_group: int) -> list[Group]:
    """The first `want` mixed groups in launch order."""
    return [g for g in sorted(groups, key=lambda g: g.order) if g.mixed(min_group)][:want]


def unpickable(groups: list[Group], want: int, min_group: int, done) -> list[Group]:
    """In-flight groups select() can never keep: at least `want` DONE mixed groups were launched before each. Their
    outcome cannot change the selection, so cancelling them leaves the step exactly as if they had been waited for."""
    orders = sorted(g.order for g in groups if done(g) and g.mixed(min_group))
    if len(orders) < want:
        return []
    cut = orders[want - 1]
    return [g for g in groups if not done(g) and g.order > cut]


def retire_update(tasks: dict, step: int, results: dict, s) -> dict:
    """Task retirement (sampling.retire_*; lanes sampling.retire_lanes), applied once per committed step. tasks: state["tasks"],
    {task: {"apps": [[step, valid, solved], ...], "retired_at": int | None, "rechecked_at": int | None}};
    results: {task: (valid, solved)} of this step's DONE groups of those lanes. Returns what changed."""
    out = {"retired": [], "rechecked": [], "returned": []}
    for t, (n, k) in sorted(results.items()):
        d = tasks.setdefault(t, {"apps": [], "retired_at": None, "rechecked_at": None})
        if not n:
            continue
        if d["retired_at"] is not None:                   # a re-check of a retired task
            d["rechecked_at"] = step
            out["rechecked"].append(t)
            if k / n < s.retire_keep_below:
                d.update(retired_at=None, apps=[[step, n, k]])   # back in the pool; old history no longer applies
                out["returned"].append(t)
            continue
        d["apps"].append([step, n, k])
        last = d["apps"][-s.retire_window:]
        if len(last) == s.retire_window and sum(a[2] for a in last) >= s.retire_frac * sum(a[1] for a in last):
            d["retired_at"] = step
            out["retired"].append(t)
    return out


def difficulty_labels(files) -> dict[str, int]:
    """{task id: difficulty label} merged from CSVs with id + difficulty columns (empty labels skipped)."""
    out = {}
    for f in files:
        with open(ROOT / f, newline="") as fh:
            for r in csv.DictReader(fh):
                if (r.get("difficulty") or "").strip():
                    out[r["id"]] = int(r["difficulty"])
    return out


def _tie(seed: int, task: str) -> int:
    """A stable per-task tie-break: the same for a task whatever else is in the list."""
    return int(hashlib.sha256(f"{seed}:{task}".encode()).hexdigest()[:12], 16)


def sorted_order(ids, labels: dict, seed: int, extra=()) -> list[str]:
    """ids sorted by (difficulty label, in `extra`, seeded hash). Every id needs a label."""
    ids, extra = list(dict.fromkeys(ids)), set(extra)
    missing = [t for t in ids if t not in labels]
    if missing:
        raise ValueError(f"{len(missing)} task(s) have no difficulty label in sampling.difficulty, e.g. {missing[:3]}")
    return sorted(ids, key=lambda t: (labels[t], t in extra, _tie(seed, t)))


def retired_now(tasks: dict, step: int, s) -> set:
    """Retired tasks NOT due a re-check at this step (due: retire_recheck_every steps since retirement or the last
    re-check). These stay out of their lane's queue."""
    out = set()
    for t, d in tasks.items():
        if d.get("retired_at") is None:
            continue
        last = max(d["retired_at"], d.get("rechecked_at") or -1)
        if step - last < s.retire_recheck_every:
            out.add(t)
    return out


# ---------------------------------------------------------------------------------------------------------- state
class State:
    """<run>/sampler_state.json: the outside order + the ids launched in this cycle, images this sampler pulled (last
    use), mixed-rate history."""

    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        self.d = json.loads(path.read_text()) if path.exists() else {}
        self.d.setdefault("pulled", {})
        self.d.setdefault("history", {})
        self.d.setdefault("tasks", {})

    def touch(self, image: str):
        with self.lock:
            self.d["pulled"][image] = time.time()

    def drop(self, image: str):
        with self.lock:
            self.d["pulled"].pop(image, None)

    def outside_order(self, ids: list[str], seed: int = 0) -> list[str]:
        """This step's outside launch order: the run's shuffled order minus the ids already launched in this cycle
        (a new cycle starts when none is left). New ids (promotions) go first, in the order given; ids no longer
        candidates drop out; the rest keeps its order (editing the list never reshuffles it)."""
        if "outside_order" not in self.d:
            order = list(ids)
            random.Random(seed).shuffle(order)
            self.d.update(outside_order=order, outside_used=[])
        if "outside_cursor" in self.d:                     # state written before 2026-11-01: cursor -> used ids
            o, c = self.d["outside_order"], self.d.pop("outside_cursor")
            self.d["outside_used"] = o[:c % len(o)] if o else []
        known, cand = set(self.d["outside_order"]), set(ids)
        new = [t for t in dict.fromkeys(ids) if t not in known]
        order = [t for t in self.d["outside_order"] if t in cand]
        used = [t for t in self.d.get("outside_used", []) if t in cand]
        left = [t for t in order if t not in set(used)]
        if not left and not new:                           # every candidate launched once: a new cycle
            used, left = [], order
        self.d.update(outside_order=new + order, outside_used=used)
        return new + left

    def sorted_outside(self, s, labels: dict) -> list[str]:
        """order sorted: the run's outside list, frozen at the first call (later promotions do not reorder it): the
        known candidates (outside_tasks + outside_promoted) and outside_extra, sorted_order()."""
        if "sorted_outside" not in self.d:
            known = outside_candidates(s)
            extra = [t for t in read_ids(ROOT / s.outside_extra) if t not in set(known)] if s.outside_extra else []
            self.d["sorted_outside"] = sorted_order(known + extra, labels, s.sort_seed, extra)
            self.d["sorted_outside_known"] = len(known)
        return list(self.d["sorted_outside"])

    def mark_used(self, launched: list[str]):
        with self.lock:
            used = self.d.setdefault("outside_used", [])
            seen = set(used)
            used += [t for t in launched if t not in seen]

    def save(self):
        with self.lock:
            text = json.dumps(self.d, indent=1)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(self.path)


# ---------------------------------------------------------------------------------------------------------- docker host
class Host:
    """The outside lane's Docker host: images present, pulls, removals, free disk / RAM (one reading per 10 s)."""

    def __init__(self, env: dict, remote: str):
        self.env, self.remote = env, "" if remote in ("localhost", "127.0.0.1") else remote  # local: no ssh
        self._at, self._free, self._lock = 0.0, (0.0, 0.0), threading.Lock()

    def docker(self, *args, timeout=1800):
        return subprocess.run(["docker", *args], env=self.env, capture_output=True, text=True, timeout=timeout)

    def has(self, image: str) -> bool:
        return self.docker("image", "inspect", image, "--format", "{{.Id}}", timeout=120).returncode == 0

    def free(self, fresh=False) -> tuple[float, float]:
        """(disk GB free on /, RAM GB available)."""
        with self._lock:
            if fresh or time.time() - self._at > 10:
                cmd = "df --output=avail -B1 / | tail -1; awk '/MemAvailable/ {print $2*1024}' /proc/meminfo"
                argv = ["ssh", "-o", "BatchMode=yes", self.remote, cmd] if self.remote else ["bash", "-c", cmd]
                try:
                    out = subprocess.run(argv, capture_output=True, text=True, timeout=60).stdout.split()
                    self._free = (float(out[0]) / 1e9, float(out[1]) / 1e9)
                except (subprocess.TimeoutExpired, IndexError, ValueError):
                    pass                              # keep the last reading
                self._at = time.time()
            return self._free


class Prefetch(threading.Thread):
    """Keeps the images of the next `window` outside tasks of the lane's queue pulled; frees disk by removing images
    of training candidates (state "pulled") whose tasks are not in flight or in the window, oldest-used first."""

    def __init__(self, host: Host, image_of: dict, want, busy, state: State, window: int, par: int, floor: float,
                 log=print):
        super().__init__(daemon=True)
        self.host, self.image_of, self.want, self.busy, self.state = host, image_of, want, busy, state
        self.window, self.par, self.floor, self.log = window, par, floor, log
        self.ready, self.pulling, self.failed = set(), set(), {}
        self.stop, self.lock = threading.Event(), threading.Lock()
        self.stats = {"pulls": 0, "pull_seconds": 0.0, "removed": 0, "failed": 0}

    def is_ready(self, task: str) -> bool:
        return self.image_of[task] in self.ready

    def _pull(self, img: str):
        t0 = time.time()
        ok, r = False, None
        for wait in (0, 60, 180):
            if self.stop.wait(wait):
                break
            r = self.host.docker("pull", "-q", img)
            if r.returncode == 0:
                ok = True
                break
        with self.lock:
            self.pulling.discard(img)
            if ok:
                self.ready.add(img)
                self.state.touch(img)
                self.stats["pulls"] += 1
                self.stats["pull_seconds"] += time.time() - t0
            else:
                self.failed[img] = (r.stderr or r.stdout).strip()[-200:] if r else "stopped before the pull"
                self.stats["failed"] += 1
                self.log(f"PULL_FAILED {img}: {self.failed[img]}")
        self.host.free(fresh=True)

    def _evict(self, need_gb: float, keep: set) -> bool:
        with self.state.lock:
            pulled = dict(self.state.d["pulled"])
        for img in sorted(pulled, key=pulled.get):            # oldest use first
            if self.host.free()[0] >= need_gb:
                return True
            if img in keep:
                continue
            self.host.docker("rmi", "-f", img, timeout=600)
            self.state.drop(img)
            self.ready.discard(img)
            self.stats["removed"] += 1
            self.host.free(fresh=True)
        return self.host.free()[0] >= need_gb

    def step(self):
        want = [self.image_of[t] for t in self.want()[:self.window]]
        keep = set(want) | {self.image_of[t] for t in self.busy()}
        for img in want:
            with self.lock:
                if img in self.ready or img in self.pulling or img in self.failed:
                    continue
                if len(self.pulling) >= self.par:
                    return
            if self.host.has(img):                            # pulled earlier (a training candidate's image:
                self.ready.add(img)                           # never a test image, so it may be removed later)
                self.state.touch(img)
                continue
            need = self.floor + PULL_GB * (len(self.pulling) + 1)
            if self.host.free()[0] < need and not self._evict(need, keep):
                return                                        # disk full of images still needed: wait
            with self.lock:
                self.pulling.add(img)
            threading.Thread(target=self._pull, args=(img,), daemon=True).start()

    def run(self):
        while not self.stop.is_set():
            try:
                self.step()
            except Exception as exc:                          # a docker hiccup must not end the prefetch
                self.log(f"PREFETCH_ERROR {type(exc).__name__}: {exc}")
            self.stop.wait(POLL_S)


# ---------------------------------------------------------------------------------------------------------- lanes
def read_ids(path) -> list[str]:
    return [t for t in Path(path).read_text().split() if t]


def outside_rows(jsonl) -> dict:
    with open(ROOT / jsonl) as fh:
        return {r["instance_id"]: r for r in map(json.loads, fh) if r.get("docker_image")}


# docs/outside_data.md: outside repos matching the local holdout's libraries (forks included) stay out of training,
# or the local score stops being a fair test. Matched on the repo part of owner__repo-NUM.
HOLDOUT_LIKE = re.compile(r"fastapi|rich|requests|httpx", re.I)


def repo_key(task_id: str) -> str | None:
    """owner__repo-NUM -> 'owner__repo' (lower case); None for ids of another form (Kaggle ids such as rich_2725)."""
    return task_id.rsplit("-", 1)[0].lower() if "__" in task_id else None


def outside_test_ids() -> set[str]:
    files = sorted((ROOT / "data/outside").glob("test_v*/*.ids"))
    if not files:     # 2026-11-02: the Vast box had no test_v1 ids and this check passed on an empty set
        raise FileNotFoundError(f"no outside test ids in {ROOT / 'data/outside'}/test_v*/: cannot check train-only "
                                "(push_outside.py copies them to a remote box)")
    return {t for f in files for t in read_ids(f)}


def kaggle_test_ids() -> set[str]:
    """Kaggle task ids in any test set (data/outside/test_v*/*_kaggle.ids; since test_v4, 2026-11-06, every Kaggle
    task is test): rollout.check_train_only refuses them."""
    files = sorted((ROOT / "data/outside").glob("test_v*/*_kaggle.ids"))
    if not files:
        raise FileNotFoundError(f"no Kaggle test ids in {ROOT / 'data/outside'}/test_v*/*_kaggle.ids: cannot check "
                                "train-only (push_outside.py copies them to a remote box)")
    return {t for f in files for t in read_ids(f)}


def test_repo_ids(ids: list[str]) -> list[str]:
    """The ids whose repo has a task in any outside test set (test_v3: held-out + never-trained repos stay out of
    training whole, docs/test_v3.md)."""
    repos = {repo_key(t) for t in outside_test_ids()} - {None}
    return sorted(t for t in ids if repo_key(t) in repos)


def check_outside_train_only(ids: list[str]) -> None:
    """No outside test task (any data/outside/test_v*/ ids file: test_v1, v2, v3, ...), no task from a test task's repo
    and no holdout-like repo may be a training candidate."""
    test = outside_test_ids()
    bad = sorted(set(ids) & test)
    if bad:
        raise ValueError(f"outside train candidates include {len(bad)} test task(s), e.g. {bad[:3]}")
    same = test_repo_ids(ids)
    if same:
        raise ValueError(f"outside train candidates include {len(same)} task(s) from a test repo, e.g. {same[:3]}")
    like = sorted(t for t in ids if HOLDOUT_LIKE.search(t.split("__", 1)[-1].rsplit("-", 1)[0]))
    if like:
        raise ValueError(f"outside train candidates include {len(like)} holdout-like repo task(s) "
                         f"(docs/outside_data.md), e.g. {like[:3]}")


def outside_candidates(s) -> list[str]:
    """sampling.outside_tasks plus the screen's promotions (sampling.outside_promoted, may not exist yet)."""
    ids = read_ids(ROOT / s.outside_tasks)
    if s.outside_promoted and (ROOT / s.outside_promoted).exists():
        ids += read_ids(ROOT / s.outside_promoted)
    return list(dict.fromkeys(ids))


def lane_orders(cfg, pool: list[str], state: State, step: int) -> tuple[list[str], list[str]]:
    """This step's launch order per lane (kaggle, outside), retired tasks not due a re-check left out."""
    s = cfg.sampling
    if s.order == "sorted":
        labels = difficulty_labels(s.difficulty)
        kq = sorted_order(pool, labels, s.sort_seed)
        oq = state.sorted_outside(s, labels) if s.outside_tasks else []
    else:
        kq = list(pool)
        random.Random(step).shuffle(kq)
        oq = state.outside_order(outside_candidates(s)) if s.outside_tasks else []
    if s.retire_window:
        out_now = retired_now(state.d["tasks"], step, s)
        if "kaggle" in s.retire_lanes:
            kq = [t for t in kq if t not in out_now]
        if "outside" in s.retire_lanes:
            oq = [t for t in oq if t not in out_now]
    return kq, oq


def make_lanes(cfg, sd: Path, prefix: str, pool: list[str], state: State, step: int) -> list[Lane]:
    s, r = cfg.sampling, cfg.rollout
    plan_f = sd / "sampler_plan.json"
    if plan_f.exists():                                   # resume: the same order as the first start
        plan = json.loads(plan_f.read_text())
    else:
        kq, oq = lane_orders(cfg, pool, state, step)
        plan = {"kaggle": kq, "outside": oq}
        plan_f.write_text(json.dumps(plan))
    out_conc = s.outside_concurrency if s.outside_tasks else 0
    kag_file = sd / f"{prefix}.kaggle.tasks"
    kag_file.write_text("\n".join(pool) + "\n")
    lanes = [Lane("kaggle", "k", {}, r.concurrency - out_conc, plan["kaggle"], kag_file, sd / f"{prefix}.kaggle.feed")]
    if s.outside_tasks:
        env = {"TASKS_JSONL": str(ROOT / s.outside_jsonl), "OUTSIDE_REMOTE": s.outside_remote}
        if s.outside_docker_host:
            env["DOCKER_HOST"] = s.outside_docker_host
        if s.thread_cap:
            env["OUTSIDE_THREAD_CAP"] = "1"
        out_file = sd / f"{prefix}.outside.tasks"         # this step's candidates (base + promoted), for run_tasks
        out_file.write_text("\n".join(plan["outside"]) + "\n")
        lanes.append(Lane("outside", "o", env, out_conc, plan["outside"], out_file, sd / f"{prefix}.outside.feed"))
    for ln in lanes:
        ln.run_ids = [f"{prefix}_{ln.tag}{j}" for j in range(1, r.tries + 1)]
        if ln.feed.exists():
            ids = read_ids(ln.feed)
            ln.launched, ln.closed = [t for t in ids if t != "END"], "END" in ids
    return lanes


def launch_log(sd: Path, prefix: str) -> list[tuple[str, str]]:
    """(lane, task) in launch order across both lanes (resume keeps the order select() uses)."""
    f = sd / f"{prefix}.launch.log"
    return [tuple(line.split()) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []


def stop_runners(lanes: list[Lane]):
    """Every runner and its children (each runs in its own session)."""
    for ln in lanes:
        for pr in ln.procs:
            if pr.poll() is not None:
                continue
            try:
                os.killpg(pr.pid, 15)
            except (AttributeError, ProcessLookupError, PermissionError):
                pr.terminate()


# ---------------------------------------------------------------------------------------------------------- server
def _up(port: int) -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3)
        return True
    except OSError:
        return False


def _vllm_pids() -> list[int]:
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    return [int(line.split()[0]) for line in out.splitlines() if "vllm.entrypoints" in line]


def stop_server():
    pids = _vllm_pids()
    for p in pids:
        try:
            os.kill(p, 2)                                 # SIGINT, as hist.sh does
        except ProcessLookupError:
            pass
    for _ in range(60):
        if not _vllm_pids():
            return
        time.sleep(2)


def start_server(cfg, agent_dir: Path, prefix: str, total: int, env: dict, log) -> subprocess.Popen:
    stop_server()                                         # a stranded server would hijack the port
    slog = open(ROOT / "runs/logs" / f"serve_{prefix}.log", "a")
    p = subprocess.Popen(["bash", "kits/swe-agent/serve/serve_fast.sh", str(agent_dir)], cwd=ROOT,
                         env={**env, "MAX_NUM_SEQS": str(total)}, stdout=slog, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(240):
        if _up(SERVER):
            log(f"SAMPLER server up {time.strftime('%H:%MZ', time.gmtime())}")
            return p
        if p.poll() is not None:
            raise RuntimeError(f"vLLM server died, see runs/logs/serve_{prefix}.log")
        time.sleep(5)
    raise RuntimeError("vLLM server did not come up in 20 min")


def start_proxy(out0: Path, env: dict) -> subprocess.Popen:
    """env: the run's hist_env (it carries LOG_PROXY_TITO=1: without it the capture has no token ids and every try is
    excluded as tito_missing, as in rl_e2b_v4t step 0)."""
    if env.get("LOG_PROXY_TITO") != "1":
        raise ValueError("capture proxy without LOG_PROXY_TITO=1: the batch would have no token ids")
    p = subprocess.Popen([PY, "-I", "kits/swe-agent/experiments/log_proxy.py", str(out0 / "proxy_settings.jsonl"),
                          str(PROXY), str(SERVER)], cwd=ROOT,
                         env={**env, "LOG_PROXY_FULL": str(out0 / "requests.jsonl.gz")},
                         stdout=open(out0 / "proxy.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(20):
        if _up(PROXY):
            return p
        time.sleep(1)
    raise RuntimeError(f"capture proxy did not come up, see {out0 / 'proxy.log'}")


def start_lane(cfg, agent_dir: Path, ln: Lane, ledger: Path, label: str, prefix: str):
    for j, rid in enumerate(ln.run_ids, 1):
        out = ROOT / "runs" / rid
        out.mkdir(parents=True, exist_ok=True)
        link = out / "requests.jsonl.gz"                  # the runner's heartbeat watches its run dir's capture
        if not link.is_symlink():
            link.symlink_to(f"../{prefix}/requests.jsonl.gz")
        env = rollout.hist_env(cfg, agent_dir, ledger, label, ln.env)
        env.update(MODEL_PORT=str(PROXY), RUN_ID=rid, CONCURRENCY=str(ln.slots(len(ln.run_ids))), TASK_FEED=str(ln.feed),
                   EVAL_TIER="hist", EVAL_NOTE=f"{label}; {ln.name} lane try {j} of {len(ln.run_ids)}, dynamic sampling")
        ln.procs.append(subprocess.Popen(
            [PY, "-I", "kits/swe-agent/run/run_tasks.py", str(agent_dir), str(out), str(ln.candidates)], cwd=ROOT,
            env=env, stdout=open(out / "run.log", "a"), stderr=subprocess.STDOUT, start_new_session=True))
        time.sleep(3)                                     # stagger the starts


# ---------------------------------------------------------------------------------------------------------- run
def capture_has_tito(path: Path) -> bool | None:
    """True / False once the capture holds a complete row of a successful call (status 200: log_proxy writes "tito"
    only for those); None before that."""
    import gzip
    try:
        with gzip.open(path, "rt") as fh:
            for line in fh:
                if not line.endswith("\n"):
                    return None
                row = json.loads(line)
                if row.get("status", 200) == 200:
                    return "tito" in row
    except (OSError, EOFError, ValueError):
        return None
    return None


class LedgerTail:
    def __init__(self, path: Path, run_ids: set):
        self.path, self.run_ids, self.pos = path, run_ids, 0

    def new(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path) as fh:
            fh.seek(self.pos)
            chunk = fh.read()
        end = chunk.rfind("\n") + 1                       # only whole lines
        self.pos += len(chunk[:end].encode())
        return [r for r in map(json.loads, chunk[:end].splitlines()) if r.get("run_id") in self.run_ids]


def run(cfg, agent_dir: Path, prefix: str, sd: Path, ledger: Path, label: str, pool: list[str], step: int,
        log=print) -> dict:
    s, r, a = cfg.sampling, cfg.rollout, cfg.algo
    state = State(cfg.run_dir / "sampler_state.json")
    lanes = make_lanes(cfg, sd, prefix, pool, state, step)
    by = {ln.name: ln for ln in lanes}
    rows_of = outside_rows(s.outside_jsonl) if s.outside_tasks else {}
    promoted = set(read_ids(ROOT / s.outside_promoted)) if s.outside_promoted and (ROOT / s.outside_promoted).exists() \
        else set()
    if s.outside_tasks:
        check_outside_train_only(by["outside"].queue)
        missing = [t for t in by["outside"].queue if t not in rows_of]
        if missing:
            raise ValueError(f"{len(missing)} outside candidates have no row in {s.outside_jsonl}, e.g. {missing[:3]}")
    share = {"kaggle": s.kaggle_frac if s.outside_tasks else 1.0, "outside": 1.0 - s.kaggle_frac}
    prior = dict(zip(("kaggle", "outside"), s.prior_mixed))
    run_ids = [rid for ln in lanes for rid in ln.run_ids]
    tail = LedgerTail(ledger, set(run_ids))
    groups: dict[tuple, Group] = {}
    order = 0
    logged = launch_log(sd, prefix)                       # resume: groups launched before the restart, in order
    for lane, t in logged + [(ln.name, t) for ln in lanes for t in ln.launched]:
        if (lane, t) not in groups and t in by[lane].launched:
            groups[(lane, t)] = Group(t, lane, order)
            order += 1
    logf = open(sd / f"{prefix}.launch.log", "a")
    lane_of_run = {rid: ln.name for ln in lanes for rid in ln.run_ids}

    def g_done(g: Group) -> bool:
        return len(g.rows) >= r.tries

    kill_prefetch(cfg)                                    # the between-steps prefetch: this phase takes over
    host = pre = None
    if s.outside_tasks:
        oenv = {**os.environ, **({"DOCKER_HOST": s.outside_docker_host} if s.outside_docker_host else {})}
        host = Host(oenv, s.outside_remote)
        image_of = {t: rows_of[t]["docker_image"] for t in by["outside"].queue}
        ol = by["outside"]
        pre = Prefetch(host, image_of, lambda: (lambda L: [t for t in ol.queue if t not in L])(set(ol.launched)),
                       lambda: [g.task for g in groups.values() if g.lane == "outside" and not g_done(g)],
                       state, s.prefetch, s.pull_par, s.disk_floor_gb, log)
        pre.start()

    out0 = ROOT / "runs" / prefix
    out0.mkdir(parents=True, exist_ok=True)
    total = r.concurrency
    senv = rollout.hist_env(cfg, agent_dir, ledger, label, train_rollout=True)   # the server whose log-probs train
    t0 = time.time()
    slog = ROOT / "runs/logs" / f"serve_{prefix}.log"     # appended to: only this start's lines tell what was served
    offset = slog.stat().st_size if slog.exists() else 0
    server = start_server(cfg, agent_dir, prefix, total, senv, log)
    rec = rollout.write_server_record(sd, slog, offset)   # sd/rollout_server.json: the batch's logprobs_mode stamp
    if rec["logprobs_mode"] is None:
        log(f"SAMPLER no CMD line from this server start in {slog}; the batch stamp falls back to the config")
    proxy = start_proxy(out0, senv)
    starved = {"outside_image": 0.0, "outside_ram": 0.0}
    idle_since = None
    cancelled: list[str] = []
    try:
        for ln in lanes:                                  # a killed attempt's sandboxes, then the runners
            rollout.remove_leftover_sandboxes(ln.run_ids, rollout.hist_env(cfg, agent_dir, ledger, label, ln.env))
            start_lane(cfg, agent_dir, ln, ledger, label, prefix)
        closed, last_say, tito_ok = all(ln.closed for ln in lanes), 0.0, False
        last_tick = time.time()
        while True:
            tick, last_tick = time.time() - last_tick, time.time()
            if not tito_ok:
                ok = capture_has_tito(out0 / "requests.jsonl.gz")
                if ok is False:
                    raise RuntimeError("capture rows carry no token ids (tito): the step would train on nothing")
                tito_ok = bool(ok)
            for row in tail.new():
                key = (lane_of_run[row["run_id"]], row["id"])
                if key in groups:
                    groups[key].rows.append(row)
            done = [g for g in groups.values() if g_done(g)]
            mixed = [g for g in done if g.mixed(a.min_group_size)]
            inflight = {ln.name: sum(1 for g in groups.values() if g.lane == ln.name and not g_done(g)) for ln in lanes}
            p = {ln.name: mixed_rate(state.d["history"], ln.name, prior[ln.name],
                                     sum(1 for g in done if g.lane == ln.name),
                                     sum(1 for g in mixed if g.lane == ln.name)) for ln in lanes}
            if not closed:
                for ln in lanes:
                    dead = [pr.args[-2] for pr in ln.procs if pr.poll() is not None]
                    if dead and not ln.closed:
                        raise RuntimeError(f"{ln.name} lane runner(s) exited before the feed closed: {dead[:2]}")
                expect = sum(p[n] * inflight[n] for n in inflight)
                blocked = False                               # no lane could launch at all (not just room-limited)
                starved_now = set()
                while len(mixed) + expect < s.groups and len(groups) < s.max_groups:
                    if pre and pre.failed:
                        bad = {t for t, img in pre.image_of.items() if img in pre.failed}
                        by["outside"].queue = [t for t in by["outside"].queue if t not in bad or t in by["outside"].launched]
                    can = {}
                    for ln in lanes:
                        used = set(ln.launched)
                        nxt = [t for t in ln.queue if t not in used]
                        ok = bool(nxt) and share[ln.name] > 0      # a lane with launch share 0 never launches
                        if ok and ln.name == "outside":
                            ready = [t for t in nxt[:s.prefetch] if pre.is_ready(t)]
                            if host.free()[1] < s.ram_gate_gb:
                                starved_now.add("outside_ram")
                                ok = False
                            elif not ready:
                                starved_now.add("outside_image")
                                ok = False
                            nxt = ready
                        can[ln.name] = nxt[0] if ok else None
                    ln = pick_lane(lanes, inflight, r.tries, share, can)
                    if ln is None:
                        blocked = not any(can.values())
                        break
                    t = can[ln.name]
                    ln.launched.append(t)
                    logf.write(f"{ln.name} {t}\n")
                    logf.flush()
                    with open(ln.feed, "a") as fh:
                        fh.write(t + "\n")
                    groups[(ln.name, t)] = Group(t, ln.name, order)
                    order += 1
                    inflight[ln.name] += 1
                    expect += p[ln.name]
                    if ln.name == "outside":
                        state.touch(pre.image_of[t])
                for k in starved_now:                         # once per loop pass, by the time it really took
                    starved[k] += tick
                exhausted = all(set(ln.queue) <= set(ln.launched) for ln in lanes)
                idle = blocked and not any(inflight.values())
                idle_since = (idle_since or time.time()) if idle else None
                stalled = idle_since is not None and time.time() - idle_since >= STALL_S
                if stalled:
                    log(f"SAMPLER stalled: no lane could launch for {STALL_S}s with nothing in flight "
                        f"(starved {starved_now or 'queues empty'}); closing with {len(mixed)} mixed")
                if len(mixed) >= s.groups or stalled or \
                        (len(groups) >= s.max_groups or exhausted) and not any(inflight.values()):
                    for ln in lanes:
                        with open(ln.feed, "a") as fh:
                            fh.write("END\n")
                    closed = True
                    log(f"SAMPLER feeds closed: {len(mixed)} mixed of {len(done)} done, {sum(inflight.values())} in flight")
            if closed and not any(inflight.values()):
                break
            if closed and s.cancel_unpickable:
                dead = unpickable(list(groups.values()), s.groups, a.min_group_size, g_done)
                if dead and len(dead) == sum(inflight.values()):
                    cancelled = [g.task for g in dead]
                    log(f"SAMPLER cancelled {len(dead)} in-flight group(s) that can no longer be kept: {cancelled[:6]}")
                    stop_runners(lanes)
                    for ln in lanes:
                        rollout.remove_leftover_sandboxes(ln.run_ids,
                                                          rollout.hist_env(cfg, agent_dir, ledger, label, ln.env))
                    break
            if closed and all(pr.poll() is not None for ln in lanes for pr in ln.procs):
                break                                     # runners all ended: whatever is still missing never comes
            if time.time() - last_say > 60:
                log(f"SAMPLER {int(time.time() - t0)}s launched {len(groups)} done {len(done)} mixed {len(mixed)} "
                    f"inflight {inflight} p {{{', '.join(f'{k}: {v:.2f}' for k, v in p.items())}}}"
                    + (f" images ready {len(pre.ready)} pulling {len(pre.pulling)} disk {host.free()[0]:.0f}GB "
                       f"ram {host.free()[1]:.1f}GB" if pre else ""))
                last_say = time.time()
            time.sleep(POLL_S)
        for ln in lanes:
            for pr in ln.procs:
                try:
                    pr.wait(timeout=0 if cancelled else 600)
                except subprocess.TimeoutExpired:
                    pr.kill()
    finally:
        logf.close()
        stop_runners(lanes)                               # no-op after a clean end; after an error none may linger
        if pre:
            pre.stop.set()
        proxy.terminate()
        stop_server()
        if server.poll() is None:
            server.terminate()
    for row in tail.new():                                # rows written while the runners shut down
        key = (lane_of_run[row["run_id"]], row["id"])
        if key in groups:
            groups[key].rows.append(row)

    done = [g for g in groups.values() if g_done(g)]
    kept = select(done, s.groups, a.min_group_size)
    lane_stats = {}
    for ln in lanes:
        d = [g for g in done if g.lane == ln.name]
        m = [g for g in d if g.mixed(a.min_group_size)]
        lane_stats[ln.name] = {"launched": len(ln.launched), "done": len(d), "mixed": len(m),
                               "all_fail": sum(1 for g in d if g.counts()[1] == 0),
                               "all_pass": sum(1 for g in d if g.counts()[0] and g.counts()[1] == g.counts()[0]),
                               "kept": sum(1 for g in kept if g.lane == ln.name)}
    commit = state.d.get("committed_step") != step        # a resumed phase must not count a step twice
    retire = None
    if commit:
        for n, st in lane_stats.items():
            hd, hm = state.d["history"].get(n, (0, 0))
            state.d["history"][n] = (hd + st["done"], hm + st["mixed"])
        if s.outside_tasks and s.order == "shuffle":
            state.mark_used(by["outside"].launched)
        if s.retire_window:
            res = {g.task: g.counts() for g in done if g.lane in s.retire_lanes}
            retire = retire_update(state.d["tasks"], step, res, s)
            log(f"SAMPLER retire: {retire}")
        state.d["committed_step"] = step
    state.save()
    out = {"groups_wanted": s.groups, "kept": [g.task for g in kept], "kept_lanes": [g.lane for g in kept],
           "promoted_in_queue": sum(1 for t in by["outside"].queue if t in promoted) if s.outside_tasks else 0,
           "lanes": lane_stats, "tries": sum(len(g.rows) for g in groups.values()),
           "starved_seconds": starved, "prefetch": pre.stats if pre else None,
           "cancelled": cancelled, "retire": retire,
           "retired_out": sorted(t for t in pool if t not in set(by["kaggle"].queue)),
           "retired_total": sum(1 for d in state.d["tasks"].values() if d.get("retired_at") is not None),
           "order": s.order, "depth": depth(lanes, state, pool, s),
           "groups": [[g.lane, g.task, *g.counts(), len(g.rows)] for g in sorted(groups.values(), key=lambda g: g.order)],
           "seconds": round(time.time() - t0, 1)}
    (sd / "sampled.json").write_text(json.dumps(out, indent=1))
    from .rollout import RolloutRun
    rr = RolloutRun(prefix, run_ids, out0 / "requests.jsonl.gz", ledger, sum(len(ln.launched) for ln in lanes) * r.tries)
    return {"rr": rr, **out}


def depth(lanes: list[Lane], state: State, pool: list[str], s) -> dict | None:
    """order sorted: per lane, how far down the run's full sorted list (retired tasks included) this step launched
    (1-based position of the deepest launched task) and how many it launched."""
    if s.order != "sorted":
        return None
    full = {"kaggle": sorted_order(pool, difficulty_labels(s.difficulty), s.sort_seed),
            "outside": state.d.get("sorted_outside", [])}
    out = {}
    for ln in lanes:
        pos = {t: i + 1 for i, t in enumerate(full[ln.name])}
        out[ln.name] = {"deepest": max((pos.get(t, 0) for t in ln.launched), default=0), "launched": len(ln.launched),
                        "list": len(full[ln.name])}
    return out


def start_next_prefetch(cfg, step: int, log=print):
    """Detached: pull the next step's first outside images while the trainer has the GPU."""
    if not (cfg.sampling.groups and cfg.sampling.outside_tasks):
        return
    logf = open(ROOT / "runs/logs" / f"prefetch_{cfg.name}_s{step:04d}.log", "a")
    p = subprocess.Popen([sys.executable, "-m", "training.rl.sampler", "prefetch", "--config",
                          str(cfg.run_dir / "config.yaml"), "--step", str(step)], cwd=ROOT, stdout=logf,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    (cfg.run_dir / "prefetch.pid").write_text(str(p.pid))
    log(f"SAMPLER next-step prefetch started (step {step}, pid {p.pid})")


def kill_prefetch(cfg):
    f = cfg.run_dir / "prefetch.pid"
    if f.exists():
        try:
            os.killpg(int(f.read_text()), 15)            # its own session: the pulls it started go too
        except (ProcessLookupError, ValueError, PermissionError):
            pass
        f.unlink(missing_ok=True)


def prefetch_main(cfg, step: int):
    s = cfg.sampling
    state = State(cfg.run_dir / "sampler_state.json")
    pool = (cfg.run_dir / "pool.txt").read_text().split() if (cfg.run_dir / "pool.txt").exists() else []
    queue = lane_orders(cfg, pool, state, step)[1]          # the same outside order the step's make_lanes will use
    rows_of = outside_rows(s.outside_jsonl)
    host = Host({**os.environ, **({"DOCKER_HOST": s.outside_docker_host} if s.outside_docker_host else {})},
                s.outside_remote)
    pre = Prefetch(host, {t: rows_of[t]["docker_image"] for t in queue}, lambda: queue, lambda: [], state,
                   s.prefetch, s.pull_par, s.disk_floor_gb)
    t0 = time.time()                                      # writes no state: the next phase finds the images present
    while time.time() - t0 < 3600:
        pre.step()
        if all(pre.image_of[t] in pre.ready or pre.image_of[t] in pre.failed for t in queue[:s.prefetch]) \
                and not pre.pulling:
            break
        time.sleep(POLL_S)
    print(f"PREFETCH_DONE step {step}: {pre.stats} in {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    from . import config as C
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prefetch"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", type=int, required=True)
    a = ap.parse_args(argv)
    prefetch_main(C.load(a.config), a.step)


if __name__ == "__main__":
    main()
