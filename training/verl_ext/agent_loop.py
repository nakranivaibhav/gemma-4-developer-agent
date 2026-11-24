"""SweAgentLoop: one try of a task through our harness, as verl's agent loop (docs/async_rl.md 3.3, phase 3).

verl calls `run()` once per try (rollout.n per task, all at once). A try:
1. takes a replica from verl's load balancer, pinned for all its calls (keeps that replica's prefix cache warm);
2. has its task's image on the Docker host (images.Images: pulled if missing; the next deck tasks' images are pulled
   in the background) and waits for a container slot (sandbox.Slots: count, free RAM, free disk);
3. starts a capture proxy (proxy.py, H3) in front of that replica and the harness (kits/swe-agent/run/run_tasks.py,
   the base agent folder, one task, its own run id) pointed at the proxy, as run 9's sampler started it;
4. reads the harness's ledger row (reward, verifier) and the proxy's capture, and builds the rows (rows.py: run 9's
   segments, rewards and masks, plus the off-context, incomplete and not-in-S masks);
5. returns one AgentLoopOutput per row (verl's v1 path takes a list per try), each with the sampler's heads,
   `back` (T6), the turn floor (T20), the try's reward and outcome on every row (T7 reads them), and the policy
   versions of its trained tokens (H4): per token for M1, oldest and newest as verl's min/max_global_steps.
A try the sync loop leaves out (a harness or capture failure, rollouts.build's exclusions) returns no rows: the group
goes on with its other tries, as run 9's batch.make. A try run 9 counts but trains nothing of (rows.COUNTED) returns
one reward row (rows.reward_row), so its reward stays in the group's baseline and the loss's divisor. A dead engine
or a failed row check raises; verl's v1 path then marks the group failed and trains its other tries (block D
review: phase 5 decides whether such a raise stops the run).

Files per try, under <trainer.default_local_dir>/tries/step_NNNN/<run id>/ (NNNN: the step its prompt was queued
at; run id: <experiment>_sNNNN_<uid, 8 chars>_p<try>, with _a2, _a3, ... for a later attempt of the same prompt,
new_try_folder): run.log (the harness), ledger.jsonl, requests.jsonl.gz (the capture), traces (the harness's),
server.json (the replica and the queue step), rows.json (what the rows hold, counts and exclusion, or the error the
try raised with).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
from pathlib import Path

import yaml
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput

from training.rl import rollouts
from training.verl_ext import images as images_mod
from training.verl_ext import rows as rows_mod
from training.verl_ext import sandbox
from training.verl_ext.deck import deck_order
from training.verl_ext.main import ROOT
from training.verl_ext.proxy import Proxy

log = logging.getLogger(__name__)
HARNESS = [str(ROOT / "envs/harness/bin/python"), "-I", str(ROOT / "kits/swe-agent/run/run_tasks.py")]
_SHARED: dict = {}          # per agent-loop worker process: the rules, the container slots, the task rows, the images


def worker_logs() -> None:
    """Our modules' warnings to the worker's stderr, which Ray forwards to the run's log: without a handler of our
    own they were lost in the agent-loop workers (no "tries wait for room" or tunnel line reached blockf_async3e's
    log; block F review, 2026-11-10)."""
    pkg = logging.getLogger("training.verl_ext")
    if not pkg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(levelname)s %(asctime)s %(name)s: %(message)s"))
        pkg.addHandler(h)
        pkg.setLevel(logging.WARNING)
        pkg.propagate = False


def shared(config, tokenizer) -> tuple[rows_mod.Rules, sandbox.Slots, sandbox.TaskRows, images_mod.Images]:
    if not _SHARED:
        worker_logs()
        check_harness(config)
        _SHARED["rules"] = rows_mod.Rules.from_verl_config(config, tokenizer, ROOT)
        _SHARED["slots"] = sandbox.Slots.from_config(config)
        _SHARED["tasks"] = sandbox.TaskRows(ROOT / config.ext.tasks.outside_jsonl)
        files = config.data.train_files
        order = deck_order([files] if isinstance(files, str) else list(files), config.ext.tasks.order)   # the deck's
        _SHARED["images"] = images_mod.Images.from_config(config, _SHARED["tasks"].image, order,
                                                          _SHARED["slots"])
        _SHARED["judge"] = rubric_judge(config)
        _SHARED["solved_uids"] = set()
    return _SHARED["rules"], _SHARED["slots"], _SHARED["tasks"], _SHARED["images"]


def rubric_judge(config):
    """The failed-group rubric's judge (training/rl/rubric/live.py), or None with ext.reward.rubric_size 0. One
    call at start: a judge that cannot be reached must stop the launch, not leave every try unscored."""
    rw = config.ext.reward
    if float(rw.get("rubric_size", 0.0) or 0.0) <= 0:
        return None
    from training.rl.rubric import live
    mode = str(rw.get("rubric_mode", "legacy"))
    max_calls = rw.get("rubric_max_calls", None)
    max_calls = int(max_calls) if max_calls is not None else None
    judge = live.Judge(ROOT / rw.rubric_lists, ROOT / rw.rubric_judge, mode=mode, max_calls=max_calls)
    judge.ping()
    log.info("verl_ext: rubric on (mode=%s, max_calls=%s), size %s, %d to-do lists (%d unreadable)",
             mode, max_calls, rw.rubric_size, len(judge.lists), len(judge.unread))
    return judge


async def rubric_info(judge, size: float, t: rows_mod.Try, out: Path,
                      uid: str | None = None, solved_uids: set[str] | None = None) -> dict:
    """What a try's rows carry for the rubric (ops/advantage.py rubric_rewards), all numbers: `rubric` its score,
    `rubric_ok` 0 when it has none, `diff_id` its diff's hash, and `signal`, the group filter's metric
    (algorithm.filter_groups.metric): 1 for a pass, else size x score. A group whose tries all have the same signal
    has nothing to train and is dropped and refilled, as an all-pass or all-fail group is today.
    When a sibling try of the same prompt `uid` already passed (in `solved_uids`), skip the LLM judge call: the
    trainer never applies the rubric to a group with a pass."""
    if t.solved:
        if uid is not None and solved_uids is not None:
            if len(solved_uids) >= 4096:
                solved_uids.clear()
            solved_uids.add(uid)
        return {"rubric": 0.0, "rubric_ok": 1.0, "diff_id": 0.0, "signal": 1.0}
    if uid is not None and solved_uids is not None and uid in solved_uids:
        return {"rubric": 0.0, "rubric_ok": 1.0, "diff_id": 0.0, "signal": 0.0}
    r = await asyncio.get_running_loop().run_in_executor(judge.pool, judge.score, out)
    score = float(r["score"] or 0.0) if r["ok"] else 0.0
    return {"rubric": score, "rubric_ok": float(r["ok"]), "diff_id": r["diff_id"], "signal": size * score}


class AgentYaml(yaml.SafeLoader):
    """agent.yaml's !include tags (prompts, sampling) kept as their paths, as kits/swe-agent/run/pin.py reads them."""


AgentYaml.add_constructor("!include", lambda loader, node: {"!include": loader.construct_scalar(node)})


def check_harness(config) -> None:
    """ext.harness settings the agent folder decides must agree with it."""
    h = config.ext.harness
    agent = yaml.load((ROOT / h.base_agent / "agent.yaml").read_text(), Loader=AgentYaml)
    has_search = "search_similar_code" in (agent.get("tools") or [])
    if has_search != bool(h.search_similar_code):
        raise ValueError(f"ext.harness.search_similar_code is {h.search_similar_code}, {h.base_agent} "
                         f"{'lists' if has_search else 'does not list'} the tool")
    hook = ROOT / "kits/swe-agent/sandbox/setup.py"   # run_tasks.py's HOOK: without it every try exits at once
    if not hook.exists():                           # (blockg_s4's first launch, 2026-11-10), and T22 needs 64 groups
        raise FileNotFoundError(f"{hook} not found: python -I kits/swe-agent/sandbox/build_hook.py")


def harness_env(config, run_id: str, port: int, out: Path, step: int, task_file: Path) -> dict[str, str]:
    """run 9's sampler's env (training/rl/rollout.py hist_env, through hist.sh) for one try, the server being the
    proxy, the task file the try's one row (sandbox.TaskRows) and the server note the try's own (server.json, which
    the ledger copies; the default note is serve_model.py's, of whatever model was served last)."""
    h = config.ext.harness
    env = dict(os.environ)
    env.update(sandbox.harness_env(config), TASKS_JSONL=str(task_file), SERVER_JSON=str(out / "server.json"))
    env.update(MODEL_DIR=str(ROOT / config.actor_rollout_ref.model.path), MODEL_PORT=str(port), RUN_ID=run_id,
               LEDGER=str(out / "ledger.jsonl"), ROLLOUT_TAG="1", CONCURRENCY="1",
               WALL_GUARD_MINUTES=str(h.wall_guard_minutes), KAGGLE_CLOCK_CAP_S=str(h.kaggle_clock_cut_s),
               KAGGLE_CALL_STOP="1" if h.get("call_budget_stop", False) else "0",   # kaggle_clock.py: end the try at the call budget
               EVAL_TIER="rl", EVAL_NOTE=f"verl {config.trainer.experiment_name} step {step}")
    return env


async def run_harness(env: dict, out: Path, task: str, base_agent: str, timeout_s: float, dead: asyncio.Event) -> int:
    """The harness on one task until it exits, the timeout passes or the engine dies (then its process group is
    killed). Returns its exit code (-9 when killed). The task goes in a file of ids, as run 9's sampler passed it:
    the harness takes a bare id only for tasks in tasks/manifest.csv, which outside tasks are not."""
    (out / "task.ids").write_text(task + "\n")
    with open(out / "run.log", "wb") as f:
        proc = await asyncio.create_subprocess_exec(*HARNESS, str(ROOT / base_agent), str(out), str(out / "task.ids"),
                                                    cwd=ROOT,
                                                    env=env, stdout=f, stderr=asyncio.subprocess.STDOUT,
                                                    stdin=asyncio.subprocess.DEVNULL, start_new_session=True)
    done, died = asyncio.create_task(proc.wait()), asyncio.create_task(dead.wait())
    try:
        await asyncio.wait({done, died}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
    finally:
        died.cancel()
        if not done.done():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await done
    return proc.returncode


def check_rows(t: rows_mod.Try, rules: rows_mod.Rules) -> None:
    """The loop's asserts (phase 3): every row trains a token (rows.build drops a row with none; a try with none left
    sends the reward row instead); T4 refuses an incomplete head; no row is over max_train_tokens."""
    for r in t.rows:
        m = r.response_mask
        assert any(m), "a row with no trained token"
        assert len(r.ids) <= rules.max_train_tokens, f"a row of {len(r.ids)} tokens"
        assert all(r.complete[i] for i, x in enumerate(m) if x), "a trained token with an incomplete head"


def outputs(t: rows_mod.Try, rules: rows_mod.Rules, extra: dict | None = None) -> list[AgentLoopOutput]:
    """One AgentLoopOutput per row, or the reward row for a COUNTED try; the try's reward and outcome on every row
    (`rows` = its trained rows, 0 on a reward row; `extra` = the rubric's numbers, rubric_info). verl's
    min/max_global_steps are the versions of the policies that sampled the row's trained tokens (rows.version_span),
    not the step the prompt was queued at: verl counts a row's staleness as (step - 1) - max_global_steps
    (trainer_base.py _compute_metrics), so the queue step gave -1 on every sync row."""
    info = {"reward": float(t.reward), "solved": float(t.solved), "rows": len(t.rows), **(extra or {})}
    turns = 2 * len(t.rollout.calls) + 1
    rows = t.rows if not t.exclude else [rows_mod.reward_row(rules.eos_id, rules.k)]
    assert rows and (not t.exclude or t.exclude in rows_mod.COUNTED), t.exclude
    out = []
    for r in rows:
        oldest, newest = rows_mod.version_span(t, r)
        versions = r.versions if r.versions is not None else [-1] * len(r.response_ids)
        heads = ({} if r.topk_ids is None else      # no head under Rules.full_vocab: verl's batch gets none
                 {"response_topk_ids": r.topk_ids, "response_topk_log_probs": r.topk_logprobs,
                  "response_support_complete": r.complete})
        out.append(AgentLoopOutput(
            prompt_ids=r.prompt_ids, response_ids=r.response_ids, response_mask=r.response_mask,
            response_logprobs=r.response_logprobs, reward_score=float(t.reward), num_turns=turns,
            metrics=AgentLoopMetrics(),
            extra_fields={**heads, "back": r.back, "turn_floor": r.floor,
                          "token_versions": versions, "reward_extra_info": dict(info),
                          "min_global_steps": oldest, "max_global_steps": newest}))
    return out


def new_try_folder(parent: Path, name: str) -> tuple[str, Path]:
    """(run id, folder) of a new try: `name`, or name_a2, name_a3, ... when an earlier attempt of the same prompt left
    its folder. A run resumed twice from one checkpoint queues its in-flight prompts again with the same uid and step
    (verl's _reissue_inflight_prompts), and in the old folder the harness would skip the task already in its ledger
    (run_tasks.py) and the rows would come from the old capture."""
    parent.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        run_id = name if n == 1 else f"{name}_a{n}"
        try:
            (parent / run_id).mkdir()
            return run_id, parent / run_id
        except FileExistsError:
            n += 1


def write_note(out: Path, summary: dict) -> None:
    (out / "rows.json").write_text(json.dumps(summary, default=str) + "\n")


def build_try(out: Path, run_id: str, rid: str, rules: rows_mod.Rules) -> tuple[rows_mod.Try | None, dict]:
    """The ledger row and the capture -> rows; (None, why) when the harness wrote no ledger row."""
    ledger = rollouts.read_ledger(out / "ledger.jsonl", {run_id}) if (out / "ledger.jsonl").exists() else []
    if len(ledger) != 1:
        return None, {"exclude": f"ledger_rows_{len(ledger)}"}
    cap = out / "requests.jsonl.gz"
    calls, stats = rollouts.read_capture(cap) if cap.exists() else ({}, {})
    t = rows_mod.build(ledger[0], calls.get(rid, []), rules, capture_stats=stats)
    return t, {"exclude": t.exclude, "reward": t.reward, "solved": t.solved, "stats": dict(t.stats),
               "capture": stats, "calls": len(calls.get(rid, []))}


class SweAgentLoop(AgentLoopBase):
    """Registered as `swe_agent` through training/verl_ext/agent_loops.yaml (rollout.agent.agent_loop_config_path)."""

    async def run(self, sampling_params: dict, **kwargs) -> list[AgentLoopOutput]:
        config = self.config
        rules, slots, task_rows, images = shared(config, self.tokenizer)
        task, step = str(kwargs["task_id"]), int(kwargs.get("global_steps", 0))
        run_id, out = new_try_folder(
            ROOT / config.trainer.default_local_dir / "tries" / f"step_{step:04d}",
            f"{config.trainer.experiment_name}_s{step:04d}_{str(kwargs['uid'])[:8]}_p{int(kwargs['session_id']) + 1}")
        rid = f"{run_id}/{task}"
        h = config.ext.harness
        if "index" in kwargs:                       # the deck item's index: pull the next tasks' images meanwhile
            images.ahead(int(kwargs["index"]))
        err = await images.ready(task)
        if err:
            write_note(out, {"exclude": "image", "error": err})
            log.warning("verl_ext: %s left out: %s", rid, err)
            return []
        address, _ = await self.server_manager._acquire_server(request_id=run_id)
        try:
            async with slots, Proxy(f"http://{address}", out / "requests.jsonl.gz", rules.k, rid) as proxy:
                task_file = await asyncio.to_thread(task_rows.write, task, out / "task.jsonl")
                (out / "server.json").write_text(json.dumps({"engine": "verl_ext", "replica": address,
                                                             "queued_at_step": step}) + "\n")
                env = harness_env(config, run_id, proxy.port, out, step, task_file)
                tunnel = slots.tunnel
                opens = tunnel.opens if tunnel else 0
                try:
                    rc = await run_harness(env, out, task, h.base_agent, 60 * (h.wall_guard_minutes + 15), proxy.dead)
                finally:
                    await asyncio.to_thread(sandbox.remove_leftovers, run_id, sandbox.harness_env(config))
                # The Docker connection dropped during the try: its tool outputs and its verdict (a test run cut by
                # the drop parses as failed tests) may be the connection's, not the policy's; left out.
                dropped = tunnel is not None and (tunnel.opens != opens or not tunnel.alive())
        finally:
            self.server_manager._release_server(address, run_id)
        seen = {"harness_exit": rc, "proxy_calls": proxy.calls, "foreign_calls": proxy.foreign, "replica": address}
        if dropped:
            write_note(out, {"exclude": "infra_tunnel", **seen})
            log.warning("verl_ext: %s left out: the ssh tunnel to the Docker host dropped during the try", rid)
            return []
        if proxy.fatal:
            write_note(out, {"exclude": "error", "error": proxy.fatal, **seen})
            raise RuntimeError(f"{rid}: {proxy.fatal}")
        try:                                        # verl fails the group on a raise; the try's note says why
            t, summary = await asyncio.to_thread(build_try, out, run_id, rid, rules)
            if t is None or (t.exclude and t.exclude not in rows_mod.COUNTED):
                write_note(out, {**summary, **seen})
                log.warning("verl_ext: %s left out: %s", rid, summary["exclude"])
                return []
            if t.exclude:
                log.info("verl_ext: %s trains nothing (%s): its reward row only", rid, t.exclude)
            check_rows(t, rules)
            judge, extra = _SHARED["judge"], None
            if judge is not None:
                extra = await rubric_info(judge, float(config.ext.reward.rubric_size), t, out,
                                          uid=str(kwargs["uid"]), solved_uids=_SHARED["solved_uids"])
                summary["rubric"] = extra
            got = outputs(t, rules, extra)
        except Exception as e:
            write_note(out, {"exclude": "error", "error": repr(e), **seen})
            raise
        write_note(out, {**summary, **seen})
        return got
