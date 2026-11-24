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

from . import reward, think_cap as think_cap_mod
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
    think_on: bool = False                              # think_cap active for this build (fields below filled)
    think_penalty: float = 0.0                          # off the reward: min(try_max, sum of p(L)), think_cap.py
    think_total: float = 0.0                            # the uncapped sum
    think_calls: int = 0                                # calls with p(L) > 0
    think_at_max: bool = False                          # the sum reached try_max (the penalty is the cap)
    think_prompt_open: int = 0                          # calls whose prompt ended inside a thought (think_cap.py)
    forced: list[tuple[int, int]] = field(default_factory=list)   # (call, completion index) of forced <channel|>
    mask_forced: bool = False                           # batch.make masks the forced closes out of the loss

    @property
    def reward(self) -> float | None:
        if self.exclude:
            return None
        r = self.outcome.reward - self.nudge_penalty * self.nudges
        return r - self.think_penalty if self.think_penalty else r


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
            st = row.get("status")
            if not row.get("tito") and isinstance(st, int) and 400 <= st < 500:
                # 2026-11-04 QA: a 4xx (vLLM's 400 for a prompt past max_model_len - max_tokens) produced no tokens; kept
                # as an error call it made build() exclude the whole try as tito_missing, although classify scored it
                # policy:context_overflow = 0, so a policy that overflowed the context escaped its fail. Drop only the
                # call; the try keeps its other calls and its reward. 5xx / no status stay tito_missing (machine).
                stats["client_error_dropped"] = stats.get("client_error_dropped", 0) + 1
                continue
            tito = row.get("tito") or {"error": f"no tito record (status {st})"}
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
          decode=None, sampling: dict | None = None, strict_sampling: bool = False,
          think_cap: think_cap_mod.ThinkCap | None = None, outcome: str = "strict") -> list[Rollout]:
    """nudge_mode "try": reward = outcome - nudge_penalty x nudges. "turn": reward = outcome; the calls found by
    reward.nudge_turns (needs tool_call_id + decode) are penalised in batch.make instead (see reward.py).
    sampling ({"temperature", "top_k", "top_p"}, config.sampling_params): every call of a used try must have been
    sampled with exactly these; a call that was not is dropped and counted in capture_stats["sampling_mismatch_
    dropped"] (the next call starts a new segment, as after a summary call), or, strict_sampling (score_support
    topk_topp, which rebuilds S from these params), raises naming the call.
    think_cap (think_cap.ThinkCap with open_id / close_id, active): every used try gets its thinking-cap penalty
    (reward = outcome - nudge term - penalty, solved and failed alike) and its forced closes (masked in batch.make
    when mask_forced); the outcome (reward.classify) is untouched."""
    if nudge_mode not in ("try", "turn"):
        raise ValueError(f"nudge_mode {nudge_mode!r} not in ['try', 'turn']")
    if nudge_mode == "turn" and nudge_penalty and (tool_call_id is None or decode is None):
        raise ValueError("turn-mode nudge penalty needs tool_call_id and decode")
    tc = think_cap if think_cap is not None and think_cap.active else None
    if tc is not None and (tc.open_id is None or tc.close_id is None):
        raise ValueError("think_cap needs open_id (<|channel>) and close_id (<channel|>)")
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
        oc = reward.classify(r, outcome)      # "strict" | "at_cut" (reward.py)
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
                ro.nudge_turns = reward.nudge_turns(ro.calls, tool_call_id, decode,
                                                    channel_end_id=tc.close_id if tc is not None else None)
                ro.turn_penalty = nudge_penalty
        if tc is not None and not oc.excluded:
            pinned = (r.get("settings") or {}).get("thinking_budget")
            if pinned != tc.budget:
                raise ValueError(f"{rid} ran with settings.thinking_budget {pinned!r} (ledger pin), the thinking cap "
                                 f"assumes rollout.think_cap_budget {tc.budget}: forced closes would be misread")
        if tc is not None and not ro.exclude:
            sc = think_cap_mod.scan(ro.calls, tc)
            ro.think_prompt_open = sc.prompt_open
            ro.think_on, ro.mask_forced = True, tc.mask_forced
            ro.think_penalty, ro.think_total, ro.think_calls, ro.forced = sc.penalty, sc.total, sc.calls, sc.forced
            ro.think_at_max = sc.total > 0 and sc.total >= tc.try_max
        out.append(ro)
    orphans = set(capture) - seen
    if orphans:
        raise ValueError(f"captured calls for {len(orphans)} tries with no ledger row, e.g. {sorted(orphans)[:3]}")
    return out
