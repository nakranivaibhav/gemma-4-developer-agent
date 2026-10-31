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
