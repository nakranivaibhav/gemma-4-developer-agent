"""Rollout phase: N tries of every task with one agent folder, through hist.sh (the same server/runner/clock setup
as every other measurement), with the TITO proxy and rollout tags on, into the RL run's own ledger.

The sandboxes run wherever DOCKER_HOST points (rollout.docker_host; e.g. an SSH-tunnelled socket to a sandbox VM),
the model server and the trainer on this machine's GPU.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT

sys.path.insert(0, str(ROOT / "kits/swe-agent/run"))


@dataclass
class RolloutRun:
    prefix: str
    run_ids: list[str]
    capture: Path
    ledger: Path
    expected: int


def task_ids(selector: str) -> list[str]:
    import manifest
    return manifest.ids(selector)


def check_train_only(ids: list[str]) -> None:
    """Kaggle-lane training ids: manifest split tune, and in no Kaggle test set (data/outside/test_v*/*_kaggle.ids,
    sampler.kaggle_test_ids; since test_v4 every Kaggle task is test). An empty list passes."""
    if not ids:
        return
    import manifest
    from .sampler import kaggle_test_ids           # sampler imports this module: read at call time
    split = {r["id"]: r["split"] for r in manifest.rows()}
    bad = [t for t in ids if split.get(t) != "tune"]
    if bad:
        raise ValueError(f"RL trains on tune tasks only; not tune: {bad[:5]}")
    test = sorted(set(ids) & kaggle_test_ids())
    if test:
        raise ValueError(f"RL training ids include {len(test)} Kaggle test task(s) (data/outside/test_v*/"
                         f"*_kaggle.ids), e.g. {test[:5]}")


def ledger_count(ledger: Path, run_ids: list[str]) -> int:
    if not ledger.exists():
        return 0
    want, n = set(run_ids), 0
    for line in open(ledger):
        if json.loads(line).get("run_id") in want:
            n += 1
    return n


LOGPROBS_FLAG = "--logprobs-mode processed_logprobs"


def hist_env(cfg, agent_dir: Path, ledger: Path, label: str, extra: dict | None = None,
             train_rollout: bool = False) -> dict:
    """train_rollout: the env of the server whose log-probs train (the step's rollout). With model.score_support
    topk_topp it gets --logprobs-mode processed_logprobs (through serve_fast.sh's MODEL_EXTRA): vLLM then reports
    log pi_S(y) at the rollout temperature after top-k/top-p. On our sampler path (forward_native; FlashInfer sampling
    is opt-in via VLLM_USE_FLASHINFER_SAMPLER, never set) that changes what vLLM reports, not how it samples. Eval,
    scan and Kaggle/submission servers never get the flag."""
    env = dict(os.environ)
    env.update(MODEL_DIR=cfg.model.model_dir, LEDGER=str(ledger), LOG_PROXY_TITO="1", ROLLOUT_TAG="1",
               SAMPLE_TAG="p", SERVE_AGENT=str(agent_dir), RUN_LABEL=label)
    if cfg.rollout.spec == "ngram":
        env.pop("SPEC", None)                  # serve_fast.sh default: ngram speculative decoding
    else:
        env["SPEC"] = cfg.rollout.spec         # "" = plain decoding
    if cfg.rollout.docker_host:
        env["DOCKER_HOST"] = cfg.rollout.docker_host
    if cfg.rollout.wall_guard_minutes:
        env["WALL_GUARD_MINUTES"] = str(cfg.rollout.wall_guard_minutes)
    env.update(extra or {})                    # e.g. outside test tasks: their task file and the sandbox VM
    if train_rollout and cfg.logprobs_mode == "processed_logprobs":
        if env.get("VLLM_USE_FLASHINFER_SAMPLER") == "1":   # FlashInfer samples raw mode only: the modes would differ
            raise ValueError("score_support topk_topp with VLLM_USE_FLASHINFER_SAMPLER=1: vLLM would sample raw and "
                             "processed logprobs on different paths; unset it for the training rollout")
        env["MODEL_EXTRA"] = f"{env.get('MODEL_EXTRA', '')} {LOGPROBS_FLAG}".strip()
    return env


_MODE_RE = re.compile(r"--logprobs-mode(?:=|\s+)['\"]?([A-Za-z_]+)")


def cmd_logprobs_mode(cmd: str) -> str:
    """vLLM's --logprobs-mode in a server command line (both "--logprobs-mode X" and "--logprobs-mode=X");
    vLLM's default raw_logprobs when absent."""
    m = _MODE_RE.search(cmd)
    return m.group(1) if m else "raw_logprobs"


def server_cmds(serve_log: Path, offset: int = 0) -> list[str]:
    """The "CMD ..." lines serve_model.py printed into a serve log at or after byte `offset`, one per server start."""
    if not serve_log.exists():
        return []
    with open(serve_log, "rb") as fh:
        fh.seek(offset)
        text = fh.read().decode(errors="replace")
    return [line for line in text.splitlines() if line.startswith("CMD ")]


def served_logprobs_mode(serve_log: Path, offset: int = 0) -> str | None:
    """The --logprobs-mode of every server start in a serve log from byte `offset` on: None = no CMD line; raises when
    two starts disagree. The sampler's serve log is opened in append mode and keyed by run name and step only, so a
    whole-log read also sees older runs of the same name: sampler.run records its own start (write_server_record)."""
    modes = {cmd_logprobs_mode(line) for line in server_cmds(serve_log, offset)}
    if len(modes) > 1:
        raise RuntimeError(f"{serve_log}: servers with different --logprobs-mode in one rollout: {sorted(modes)}")
    return modes.pop() if modes else None


SERVER_RECORD = "rollout_server.json"


def write_server_record(sd: Path, serve_log: Path, offset: int) -> dict:
    """sd/rollout_server.json for the step's training-rollout server: the CMD line(s) it appended to its serve log
    after byte `offset` (the log's size before the start) and the --logprobs-mode they ran with (None: no CMD line)."""
    cmds = server_cmds(serve_log, offset)
    rec = {"logprobs_mode": served_logprobs_mode(serve_log, offset), "cmd": cmds[-1] if cmds else None,
           "serve_log": str(serve_log), "offset": offset, "started_utc": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}
    (sd / SERVER_RECORD).write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def outside_env(ev) -> dict:
    """hist.sh env for outside (SWE-rebench) tasks: their own task rows, sandboxes on the VM behind the tunnel."""
    return {"TASKS_JSONL": str(ROOT / ev.outside_jsonl), "DOCKER_HOST": ev.outside_docker_host,
            "OUTSIDE_REMOTE": ev.outside_remote or "", "OUTSIDE_RAM_GATE_GB": "8", "OUTSIDE_DISK_FLOOR_GB": "50"}


def remove_leftover_sandboxes(run_ids: list[str], env: dict, runner=subprocess.run) -> int:
    """Containers of these run ids still around (a killed attempt): remove them before a relaunch."""
    ids = []
    for rid in run_ids:
        out = runner(["docker", "ps", "-aq", "--filter", f"label=swegemma_run={rid}"], env=env, capture_output=True,
                     text=True, check=False).stdout or ""
        ids += out.split()
    if ids:
        runner(["docker", "rm", "-f", *ids], env=env, capture_output=True, check=False)
    return len(ids)


def run(cfg, agent_dir: Path, prefix: str, ids: list[str], tries: int, ledger: Path, task_file: Path,
        label: str, attempts: int = 2, runner=subprocess.run, extra_env: dict | None = None,
        train_rollout: bool = False) -> RolloutRun:
    task_file.write_text("\n".join(ids) + "\n")
    run_ids = [f"{prefix}_p{k}" for k in range(1, tries + 1)]
    expected = len(ids) * tries
    total = min(cfg.rollout.concurrency, expected)
    total -= total % tries
    total = max(total, tries)
    for attempt in range(attempts):            # a relaunch with the same run ids resumes (finished tasks are skipped)
        if ledger_count(ledger, run_ids) >= expected:
            break
        env = hist_env(cfg, agent_dir, ledger, label, extra_env, train_rollout=train_rollout)
        remove_leftover_sandboxes(run_ids, env, runner)
        runner(["bash", "kits/swe-agent/experiments/hist.sh", str(agent_dir), prefix, str(task_file), str(tries),
                str(total)], cwd=ROOT, env=env, check=False)
    return RolloutRun(prefix, run_ids, ROOT / "runs" / prefix / "requests.jsonl.gz", ledger, expected)
