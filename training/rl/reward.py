"""Ledger row -> reward, or excluded.

Reward is 1 only when the verifier resolves the task inside the Kaggle clock (`resolved_kaggle`, set by
kits/swe-agent/run/kaggle_clock.py: resolved and not cut). A fail, a cut, an empty patch, or an ending the policy
caused (no submit, tool-call / turn budget, context overflow) is 0.

A try that ended on an infrastructure problem (server error, request timeout, Docker error, a crash in the runner,
the 240-min hang guard) is EXCLUDED: scoring it 0 would punish the policy for a broken machine. An error text not
in either list is also excluded, and counted, so a new failure kind is seen instead of silently scored.

Nudge penalty (rollout.nudge_penalty, applied in rollouts.build): a text-only answer makes the harness send a
"continuation_nudge" and the try goes on. e2b_v2 (2026-10-31) learned to lean on it: by step 29, 29 of 54 solved
tries had been nudged, so the text answer that drew the nudge was rewarded with the solve. The training reward is the
outcome reward minus nudge_penalty per nudge in the try's trace; a no-submit ending (3 nudges) gets -3 x the penalty.
The outcome itself (solved or not, pool growth, eval rates) is unchanged.

Turn mode (rollout.nudge_mode = "turn", 2026-11-02, e2b_v4): the per-try penalty above is spread over every token of
the try, and failed tries make more model calls than solved ones (e2b_v4: 7-10 vs 5-7), so the try-level signal also
pushed the act of calling a tool down; e2b_v4's nudged tries rose from 1% to 44% of the batch by step 15 although
nudged tries got a negative advantage at every step. In turn mode the try's reward is the outcome alone and only the
reply that drew the nudge is penalised: the answer text (after the model's last thought) of every model call that
made no tool call before the try's first submit_patch call gets advantage -nudge_penalty (batch.make). A plain-text
reply AFTER submit_patch ("I have submitted the patch") is the normal ending and is left alone. On e2b_v4 steps
5/10/15 this rule matches the trace's nudge count on 98% of 1,480 tries (the rest: a 4th text reply that ended the
try after 3 nudges, or a nudge after a rejected tool call).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

NUDGE_EVENT = "continuation_nudge"     # swegemma agent_runner's event_type for the harness's "please continue" step

# endings the policy caused: reward 0, the try is kept
POLICY_ERRORS = {
    "no_submit": r"^Agent completed execution without calling submit_patch",
    "tool_budget": r"^Agent exceeded tool call budget",
    "turn_budget": r"^Agent exceeded turns budget",
    "context_overflow": r"ContextWindowExceededError",
    "pytest_exit": r"^Missing JUnit XML report",   # the agent's patch makes the test run exit early
    # outside (SWE-rebench) tasks: the verifier's own fail verdict (kits/swe-agent/outside/outside.py), a plain fail
    "tests_failed": r"^\d+ required test\(s\) not passed",
    "test_timeout": r"^test command timed out after",
}
# endings caused by the machine: the try is excluded
INFRA_ERRORS = {
    "server_error": r"InternalServerError|ServiceUnavailable|APIConnectionError|Connection refused",
    "request_timeout": r"litellm\.Timeout|APITimeoutError|Request timed out",
    "bad_request": r"^(?!.*ContextWindowExceededError).*BadRequestError",   # context overflow is the policy's
    "docker": r"UnixHTTPConnectionPool|docker\.errors|Evaluation error",
    "hang_guard": r"^Agent exceeded session timeout",
}


@dataclass(frozen=True)
class Outcome:
    reward: float | None              # None = excluded
    kind: str                         # solved | unsolved | cut | policy:<x> | infra:<x> | runner_crash | unknown_error

    @property
    def excluded(self) -> bool:
        return self.reward is None


def classify(row: dict) -> Outcome:
    if "error" in row and "resolved" not in row:        # run_tasks.py caught an exception: no result at all
        return Outcome(None, "runner_crash")
    err = row.get("harness_error")
    if err:
        for name, pat in INFRA_ERRORS.items():
            if re.search(pat, err):
                return Outcome(None, f"infra:{name}")
    rk = row.get("resolved_kaggle")
    if rk is None:
        raise ValueError(f"{row.get('run_id')}/{row.get('id')}: no resolved_kaggle; RL rollouts need the Kaggle clock on")
    if row.get("kaggle_cut"):                         # the clock stops the agent via the tool budget: that is a cut
        if rk:
            raise ValueError(f"{row.get('run_id')}/{row.get('id')}: kaggle_cut and resolved_kaggle both true")
        return Outcome(0.0, "cut")
    if err:
        for name, pat in POLICY_ERRORS.items():
            if re.search(pat, err):
                return Outcome(1.0 if rk else 0.0, f"policy:{name}")
        return Outcome(None, "unknown_error")
    return Outcome(1.0, "solved") if rk else Outcome(0.0, "unsolved")


def nudges(row: dict, root: Path) -> int:
    """Number of continuation nudges in this try's trace (root / row["trace"])."""
    if not row.get("trace"):
        raise ValueError(f"{row.get('run_id')}/{row.get('id')}: no trace; the nudge penalty needs one")
    steps = json.loads((root / row["trace"]).read_text()).get("steps", [])
    return sum(1 for s in steps if (s.get("extra") or {}).get("event_type") == NUDGE_EVENT)


def nudge_turns(calls: list[dict], tool_call_id: int, decode) -> list[int]:
    """Indices (into `calls`) of the model calls that answered with text and no tool call before the try's first
    submit_patch call: the replies the harness nudges (turn mode, see the module doc). decode(ids) -> str."""
    out, submitted = [], False
    for i, c in enumerate(calls):
        ids = c["completion_ids"]
        if tool_call_id not in ids:
            if not submitted:
                out.append(i)
        elif "submit_patch" in decode(ids[ids.index(tool_call_id):]):
            submitted = True
    return out


def answer_start(completion_ids: list[int], channel_end_id: int) -> int:
    """Index of the first answer token of a call: right after the model's last <channel|> (end of its thought), or 0
    when the call has no thought. Turn mode penalises completion_ids[answer_start:] of a nudged call."""
    last = -1
    for i, t in enumerate(completion_ids):
        if t == channel_end_id:
            last = i
    return last + 1
