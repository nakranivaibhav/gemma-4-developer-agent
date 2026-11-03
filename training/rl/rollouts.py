"""Join the TITO capture (one row per model call, tagged with its try) with the run ledger (one row per try).

A try is identified by rollout_id = "<run_id>/<task_id>": run_tasks.py sends it as the X-Rollout-Id header on
every model call when ROLLOUT_TAG=1, and the capture proxy records it. Calls of one try are sequential, so their
capture time orders them.

Strict on purpose: an untagged call, two ledger rows for one try, or a try served by another adapter than the one
the batch claims (the on-policy guard) raise instead of being skipped.
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import reward
from .config import SAMPLING_KEYS

ADAPTER_KEY = "adapters/main_lora/adapter_model.safetensors"   # run_tasks.py pins sha256[:16] of every agent file
# ADK's history-compaction call (google/adk/apps/llm_event_summarizer.py) sends none of the agent's sampling params:
# the server samples it at its defaults (temperature 1.0, top_k 64, top_p 0.95), not at the policy the trainer scores.
SUMMARY_PROMPT = "The following is a conversation history between a user and an AI"


@dataclass
class Rollout:
    rollout_id: str
    task: str
    run_id: str
    outcome: reward.Outcome
    calls: list[dict] = field(default_factory=list)   # tito records in call order
    exclude: str | None = None                          # why the try is not used; None = used
    nudges: int = 0                                     # continuation nudges in the trace (counted when penalised)
    nudge_penalty: float = 0.0                          # try mode: subtracted from the reward per nudge
    nudge_turns: list[int] = field(default_factory=list)  # turn mode: calls whose answer text drew a nudge
    turn_penalty: float = 0.0                           # turn mode: those answers get advantage -turn_penalty

    @property
    def reward(self) -> float | None:
        return None if self.exclude else self.outcome.reward - self.nudge_penalty * self.nudges


def is_summary_call(request: dict) -> bool:
    msgs = (request or {}).get("messages") or []
    return len(msgs) == 1 and str(msgs[0].get("content") or "").startswith(SUMMARY_PROMPT)


def read_capture(path: str | Path) -> tuple[dict[str, list[dict]], dict]:
    """rollout_id -> [{"utc", "status", "prompt_ids", ...} | {"error"}], plus counts.

    Compaction-summary calls are left out (counted in stats["summary"]): sampled off-policy, see SUMMARY_PROMPT. The
    call after one starts a new segment anyway (its prompt holds the summary, not the old history), where the
    summary text is context without loss."""
    by_id: dict[str, list[dict]] = defaultdict(list)
    stats = {"calls": 0, "untagged": 0, "summary": 0}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            row = json.loads(line)
            stats["calls"] += 1
            rid = row.get("rollout_id")
            if not rid:
                stats["untagged"] += 1
                continue
            if is_summary_call(row.get("request")):
                stats["summary"] += 1
                continue
            tito = row.get("tito") or {"error": f"no tito record (status {row.get('status')})"}
            req = row.get("request") or {}
            by_id[rid].append({"utc": row["utc"], "status": row.get("status"),
                               "params": {key: req.get(key) for key in SAMPLING_KEYS}, **tito})
    for calls in by_id.values():
        calls.sort(key=lambda c: c["utc"])
    return dict(by_id), stats


def read_ledger(path: str | Path, run_ids: set[str]) -> list[dict]:
    rows = []
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("run_id") in run_ids:
                rows.append(r)
    return rows


def adapter_sha(row: dict) -> str | None:
    return ((row.get("settings") or {}).get("file_sha") or {}).get(ADAPTER_KEY)


def params_match(got: dict | None, want: dict) -> bool:
    """A call's request sampling params (read_capture) equal the trainer's (config.sampling_params); None = not sent
    (the server's default) and only matches None. top_k may arrive as a float (64.0)."""
    got = got or {}
    for key in SAMPLING_KEYS:
        a, b = got.get(key), want.get(key)
        if (a is None) != (b is None) or (a is not None and abs(float(a) - float(b)) > 1e-6):
            return False
    return True


def build(ledger_rows: list[dict], capture: dict[str, list[dict]], policy_sha: str,
          allow_untagged: int = 0, capture_stats: dict | None = None, nudge_penalty: float = 0.0,
          root: Path = Path("."), nudge_mode: str = "try", tool_call_id: int | None = None,
          decode=None, sampling: dict | None = None, strict_sampling: bool = False) -> list[Rollout]:
    """nudge_mode "try": reward = outcome - nudge_penalty x nudges. "turn": reward = outcome; the calls found by
    reward.nudge_turns (needs tool_call_id + decode) are penalised in batch.make instead (see reward.py).
    sampling ({"temperature", "top_k", "top_p"}, config.sampling_params): every call of a used try must have been
    sampled with exactly these; a call that was not is dropped and counted in capture_stats["sampling_mismatch_
    dropped"] (the next call starts a new segment, as after a summary call), or, strict_sampling (score_support
    topk_topp, which rebuilds S from these params), raises naming the call."""
    if nudge_mode not in ("try", "turn"):
        raise ValueError(f"nudge_mode {nudge_mode!r} not in ['try', 'turn']")
    if nudge_mode == "turn" and nudge_penalty and (tool_call_id is None or decode is None):
        raise ValueError("turn-mode nudge penalty needs tool_call_id and decode")
    if capture_stats and capture_stats.get("untagged", 0) > allow_untagged:
        raise ValueError(f"{capture_stats['untagged']} captured calls carry no rollout id (ROLLOUT_TAG off?)")
    seen, out = set(), []
    for r in ledger_rows:
        rid = f"{r['run_id']}/{r['id']}"
        if rid in seen:
            raise ValueError(f"two ledger rows for {rid}")
        seen.add(rid)
        sha = adapter_sha(r)
        if sha != policy_sha:
            raise ValueError(f"on-policy guard: {rid} was served adapter {sha}, the batch policy is {policy_sha}")
        oc = reward.classify(r)
        ro = Rollout(rid, r["id"], r["run_id"], oc, capture.get(rid, []))
        if sampling is not None and not oc.excluded:
            bad = [i for i, c in enumerate(ro.calls) if not params_match(c.get("params"), sampling)]
            if bad and strict_sampling:
                raise ValueError(f"{rid} call {bad[0]} was sampled with {ro.calls[bad[0]].get('params')}, the trainer "
                                 f"scores with {sampling} (score_support topk_topp rebuilds S from them)")
            if bad:
                ro.calls = [c for i, c in enumerate(ro.calls) if i not in set(bad)]
                if capture_stats is not None:
                    capture_stats["sampling_mismatch_dropped"] = capture_stats.get("sampling_mismatch_dropped", 0) + len(bad)
        if oc.excluded:
            ro.exclude = oc.kind
        elif not ro.calls:
            ro.exclude = "no_calls"
        elif any("error" in c for c in ro.calls):
            ro.exclude = "tito_missing"
        elif any(c["prompt_ids"] == ro.calls[0]["prompt_ids"] for c in ro.calls[1:]):
            ro.exclude = "restarted"          # a resumed rollout re-ran this try: two attempts share the id
        if nudge_penalty and not ro.exclude:
            ro.nudges = reward.nudges(r, root)
            if nudge_mode == "try":
                ro.nudge_penalty = nudge_penalty
            else:
                ro.nudge_turns = reward.nudge_turns(ro.calls, tool_call_id, decode)
                ro.turn_penalty = nudge_penalty
        out.append(ro)
    orphans = set(capture) - seen
    if orphans:
        raise ValueError(f"captured calls for {len(orphans)} tries with no ledger row, e.g. {sorted(orphans)[:3]}")
    return out
