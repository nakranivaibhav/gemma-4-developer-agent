import pytest

from training.rl import reward
from training.rl.tests.conftest import ledger_row


def oc(**kw):
    return reward.classify(ledger_row("r", "t", **kw))


def test_solved_inside_clock_is_one():
    assert oc(resolved_kaggle=True) == reward.Outcome(1.0, "solved")


def test_unsolved_is_zero():
    assert oc(resolved_kaggle=False) == reward.Outcome(0.0, "unsolved")


def test_cut_is_zero_even_if_tests_pass_on_the_cut_patch():
    # the clock stops the agent; the patch it had may still pass: resolved=True, resolved_kaggle=False
    o = reward.classify(ledger_row("r", "t", resolved_kaggle=False, cut=True, resolved=True,
                                   harness_error="Agent exceeded tool call budget (37 calls)"))
    assert o == reward.Outcome(0.0, "cut")


@pytest.mark.parametrize("outcome", reward.OUTCOMES)
def test_call_budget_stop_is_scored_on_its_patch_not_excluded(outcome):
    # 2026-11-17: KAGGLE_CALL_STOP ends the try through the session timeout, so the row carries the hang-guard text
    hang = "Agent exceeded session timeout (30.0 min)"
    passed = ledger_row("r", "t", resolved_kaggle=True, harness_error=hang, kaggle_call_stop=True)
    failed = ledger_row("r", "t", resolved_kaggle=False, harness_error=hang, kaggle_call_stop=True)
    assert reward.classify(passed, outcome) == reward.Outcome(1.0, "policy:tool_budget")
    assert reward.classify(failed, outcome) == reward.Outcome(0.0, "policy:tool_budget")
    # outside lane: the verifier's verdict is harness_error, the agent's ending sits in outside.agent_error
    outside = ledger_row("r", "t", resolved_kaggle=False, harness_error="3 required test(s) not passed",
                         kaggle_call_stop=True, outside={"agent_error": hang})
    assert reward.classify(outside, outcome) == reward.Outcome(0.0, "policy:tool_budget")
    # a server failure in a call-stopped try leaves it out: its outcome says nothing about the policy (2026-11-21)
    broken = ledger_row("r", "t", resolved_kaggle=False, harness_error="3 required test(s) not passed",
                        kaggle_call_stop=True, outside={"agent_error": "litellm.InternalServerError: boom"})
    assert reward.classify(broken, outcome) == reward.Outcome(None, "infra:server_error")
    # the same text with no call stop is still the hang guard; a stop that did not take (False) is not a call stop
    for flag in (None, False):
        o = reward.classify(ledger_row("r", "t", resolved_kaggle=False, harness_error=hang, kaggle_call_stop=flag), outcome)
        assert o.excluded and o.kind == "infra:hang_guard"


def test_clock_cut_through_the_session_timeout_is_zero_not_excluded():
    # 2026-11-04: the clock ends the agent by expiring the harness's asyncio session timeout, so a cut row carries the
    # hang-guard text; it was read as infra:hang_guard and excluded (rl_e2b_v6: up to 74 cut tries per step dropped).
    # Real row, rl_test_v3_e2b_v6s19: kaggle_s 373.7, wall 558 s, 34,023 output tokens.
    o = reward.classify(ledger_row("r", "t", resolved_kaggle=False, cut=True, resolved=False,
                                   harness_error="Agent exceeded session timeout (45.0 min)",
                                   kaggle_s=373.7, kaggle_cut_stopped=True, kaggle_out_tokens=34023))
    assert o == reward.Outcome(0.0, "cut")


def test_real_hang_without_a_cut_stays_excluded():
    o = oc(resolved_kaggle=False, cut=False, harness_error="Agent exceeded session timeout (240.0 min)")
    assert o.excluded and o.kind == "infra:hang_guard"


@pytest.mark.parametrize("err", [
    "Agent exceeded session timeout (45.0 min)",
    "Sandbox execution error: litellm.InternalServerError: InternalServerError: OpenAIException",
    "Evaluation error: UnixHTTPConnectionPool(host='localhost', port=None): Read timed out",
    "some new error text",
    None,
])
def test_a_cut_is_zero_whatever_the_error_text(err):
    # the clock fires only on the policy's own tokens + tool calls: a cut is the policy's, never the machine's
    assert oc(resolved_kaggle=False, cut=True, harness_error=err) == reward.Outcome(0.0, "cut")


def test_sampler_counts_a_cut_as_a_valid_unsolved_try():
    from training.rl.sampler import Group
    hang_text = "Agent exceeded session timeout (45.0 min)"
    g = Group("t", "outside", 0, [ledger_row("r", "t", resolved_kaggle=True) for _ in range(6)]
              + [ledger_row("r", "t", cut=True, harness_error=hang_text) for _ in range(2)])
    assert g.counts() == (8, 6)          # was (6, 6): the group looked all-pass and gave no signal
    assert g.mixed(2)


def test_a_broken_test_patch_is_not_the_policys():
    assert oc(harness_error="test_patch did not apply: error: x").excluded


def test_cut_and_resolved_kaggle_together_is_a_bug():
    with pytest.raises(ValueError):
        oc(resolved_kaggle=True, cut=True)


def test_clock_off_raises_instead_of_scoring_zero():
    with pytest.raises(ValueError, match="Kaggle clock"):
        oc(resolved_kaggle=None)


@pytest.mark.parametrize("err,kind", [
    ("Agent completed execution without calling submit_patch.", "policy:no_submit"),
    ("Agent exceeded tool call budget (100 calls)", "policy:tool_budget"),
    ("Agent exceeded turns budget (500 turns)", "policy:turn_budget"),
    ("Sandbox execution error: litellm.ContextWindowExceededError: litellm.BadRequestError: x", "policy:context_overflow"),
    ("Missing JUnit XML report (possible premature os._exit(1))", "policy:pytest_exit"),
    # 2026-11-04 QA: the Kaggle verifier's anti-cheat / fail verdicts and a non-applying agent patch were excluded
    ("Required test node did not pass", "policy:verifier_reject"),
    ("No passing tests recorded in JUnit XML (total=3, passed=0, skipped=3)", "policy:verifier_reject"),
    ("Test failures/errors recorded in JUnit XML (failures=1, errors=0)", "policy:verifier_reject"),
    ("Pytest stdout summary indicates zero or no passing tests", "policy:verifier_reject"),
    ("Malformed JUnit XML report: not well-formed (invalid token): line 1, column 0", "policy:verifier_reject"),
    ("No <testsuite> elements found in JUnit XML", "policy:verifier_reject"),
    ("Failed to apply agent patch: error: corrupt patch at line 12", "policy:patch_apply"),
    ("agent patch did not apply: error: patch failed: a.py:3", "policy:patch_apply"),
])
def test_policy_endings_score_zero(err, kind):
    assert oc(harness_error=err) == reward.Outcome(0.0, kind)


def test_policy_ending_keeps_a_real_solve():
    # no submit_patch, but the workspace diff still resolved inside the clock: the verifier decides
    assert oc(resolved_kaggle=True, harness_error="Agent completed execution without calling submit_patch.").reward == 1.0


@pytest.mark.parametrize("err,kind", [
    ("Sandbox execution error: litellm.InternalServerError: InternalServerError: OpenAIException", "infra:server_error"),
    ("Sandbox execution error: litellm.Timeout: APITimeoutError - Request timed out", "infra:request_timeout"),
    ("Sandbox execution error: litellm.BadRequestError: OpenAIException - No user query found", "infra:bad_request"),
    ("Evaluation error: UnixHTTPConnectionPool(host='localhost', port=None): Read timed out", "infra:docker"),
    ("Agent exceeded session timeout (240.0 min)", "infra:hang_guard"),
])
def test_infra_endings_are_excluded(err, kind):
    o = oc(harness_error=err)
    assert o.excluded and o.kind == kind


def test_outside_agent_error_behind_a_verdict_is_still_excluded():
    # 2026-11-04 QA: the outside verdict took harness_error, hiding the server error that cut the try short
    o = oc(harness_error="3 required test(s) not passed, e.g. a::b: FAILED",
           outside={"agent_error": "Sandbox execution error: litellm.InternalServerError: x"})
    assert o.excluded and o.kind == "infra:server_error"


def test_outside_agent_error_of_the_policys_own_stays_a_fail():
    for agent_err in ("Agent completed execution without calling submit_patch.",
                      "Sandbox execution error: litellm.ContextWindowExceededError: litellm.BadRequestError: x", None):
        o = oc(harness_error="3 required test(s) not passed, e.g. a::b: FAILED", outside={"agent_error": agent_err})
        assert o == reward.Outcome(0.0, "policy:tests_failed")


def test_infra_beats_resolved():
    # a server error mid-try makes the try unreliable even if it then resolved
    assert oc(resolved_kaggle=True, harness_error="litellm.InternalServerError: boom").excluded


def test_context_overflow_is_policy_not_bad_request():
    # ContextWindowExceededError text also contains BadRequestError: it must not be read as infra
    o = oc(harness_error="litellm.ContextWindowExceededError: litellm.BadRequestError: too long")
    assert o.kind == "policy:context_overflow" and o.reward == 0.0


def test_unknown_error_is_excluded_and_named():
    o = oc(harness_error="Something new went wrong")
    assert o.excluded and o.kind == "unknown_error"


def test_runner_crash_row_is_excluded():
    row = {"id": "t", "run_id": "r", "error": "AttributeError: 'NoneType' object has no attribute 'qsize'"}
    assert reward.classify(row).kind == "runner_crash"


@pytest.mark.parametrize("err,kind", [
    ("1 required test(s) not passed, e.g. a/test_x.py::test_y: FAILED", "policy:tests_failed"),
    ("test command timed out after 1800s", "policy:test_timeout"),
])
def test_outside_fail_verdicts_score_zero_not_excluded(err, kind):
    # smoke_v2 (2026-10-29): these were "unknown_error" and dropped, so the outside test rate counted only solves
    o = oc(harness_error=err)
    assert o == reward.Outcome(0.0, kind)


def _trace(tmp_path, n_nudges, name="t.json"):
    steps = [{"source": "agent", "extra": {}}]
    steps += [{"source": "system", "extra": {"event_type": "continuation_nudge"}} for _ in range(n_nudges)]
    (tmp_path / name).write_text(__import__("json").dumps({"steps": steps}))
    return name


def test_nudges_counts_the_harness_events(tmp_path):
    row = ledger_row("r", "t", trace=_trace(tmp_path, 3))
    assert reward.nudges(row, tmp_path) == 3
    assert reward.nudges(ledger_row("r", "t", trace=_trace(tmp_path, 0, "u.json")), tmp_path) == 0


def test_nudges_needs_a_trace(tmp_path):
    with pytest.raises(ValueError, match="no trace"):
        reward.nudges(ledger_row("r", "t"), tmp_path)


def test_nudge_penalty_shapes_the_training_reward_not_the_outcome(tmp_path):
    from training.rl import rollouts
    rows = [ledger_row("r", "a", resolved_kaggle=True, trace=_trace(tmp_path, 1, "a.json")),
            ledger_row("r", "b", resolved_kaggle=False, trace=_trace(tmp_path, 0, "b.json")),
            ledger_row("r", "c", resolved_kaggle=False, trace=_trace(tmp_path, 3, "c.json"),
                       harness_error="Agent completed execution without calling submit_patch.")]
    cap = {f"r/{t}": [{"utc": "0", "status": 200, "prompt_ids": [1, 2], "completion_ids": [3]}] for t in "abc"}
    ro = rollouts.build(rows, cap, "aaaa", nudge_penalty=0.2, root=tmp_path)
    assert [r.reward for r in ro] == pytest.approx([0.8, 0.0, -0.6])
    assert [r.outcome.reward for r in ro] == [1.0, 0.0, 0.0]
    assert [r.reward for r in rollouts.build(rows, cap, "aaaa")] == [1.0, 0.0, 0.0]   # off by default


# --- outcome "at_cut" (2026-11-13): a cut try is graded on the patch it had at the cut, as Kaggle's harness does ---

def cut_row(**kw):
    kw = {"resolved": True, "kaggle_cut_stopped": True, **kw}
    return ledger_row("r", "t", resolved_kaggle=False, cut=True, harness_error="Agent exceeded session timeout (45.0 min)", **kw)


def test_at_cut_a_cut_try_whose_patch_passes_is_one():
    assert reward.classify(cut_row(), "at_cut") == reward.Outcome(1.0, "cut_solved")
    assert reward.classify(cut_row()) == reward.Outcome(0.0, "cut")              # strict is the default and unchanged


def test_at_cut_a_cut_try_whose_patch_fails_stays_zero():
    assert reward.classify(cut_row(resolved=False), "at_cut") == reward.Outcome(0.0, "cut")


def test_at_cut_a_cut_that_did_not_stop_the_try_stays_zero():
    # only the tool-call cap was set: the try went on making model calls past Kaggle's cap; no credit (the careful
    # reading: the clock refuses its edits after the cut, so the patch may well be the one at the cut)
    assert reward.classify(cut_row(kaggle_cut_stopped=False), "at_cut") == reward.Outcome(0.0, "cut")
    assert reward.classify(cut_row(kaggle_cut_stopped=None), "at_cut") == reward.Outcome(0.0, "cut")


def test_at_cut_reads_the_rows_own_field_first():
    assert reward.classify(cut_row(resolved_at_cut=True, kaggle_cut_stopped=None), "at_cut").reward == 1.0
    assert reward.classify(cut_row(resolved_at_cut=False), "at_cut").reward == 0.0
    with pytest.raises(ValueError, match="resolved_at_cut true, resolved not"):
        reward.classify(cut_row(resolved_at_cut=True, resolved=False), "at_cut")


@pytest.mark.parametrize("kw", [
    dict(resolved_kaggle=True), dict(resolved_kaggle=False),
    dict(resolved_kaggle=False, harness_error="3 required test(s) not passed"),
    dict(resolved_kaggle=True, harness_error="Agent exceeded tool call budget (37 calls)"),
    dict(resolved_kaggle=False, harness_error="Agent exceeded session timeout (45.0 min)"),     # a real hang: excluded
    dict(resolved_kaggle=False, harness_error="litellm.Timeout: x"),
    dict(resolved_kaggle=False, harness_error="something new"),
])
def test_at_cut_changes_nothing_for_a_try_that_was_not_cut(kw):
    row = ledger_row("r", "t", **kw)
    assert reward.classify(row, "at_cut") == reward.classify(row)


def test_at_cut_runner_crash_stays_excluded():
    assert reward.classify({"id": "t", "error": "boom"}, "at_cut").excluded


def test_unknown_outcome_name_raises():
    with pytest.raises(ValueError, match="outcome"):
        reward.classify(ledger_row("r", "t"), "kaggle")


def test_build_passes_the_outcome_and_penalties_still_apply(tmp_path):
    from training.rl import rollouts
    rows = [cut_row(trace=_trace(tmp_path, 1, "a.json")), ]
    cap = {"r/t": [{"utc": "0", "status": 200, "prompt_ids": [1, 2], "completion_ids": [3]}]}
    assert [r.reward for r in rollouts.build(rows, cap, "aaaa", nudge_penalty=0.2, root=tmp_path)] == [-0.2]
    ro = rollouts.build(rows, cap, "aaaa", nudge_penalty=0.2, root=tmp_path, outcome="at_cut")
    assert [r.reward for r in ro] == pytest.approx([0.8]) and ro[0].outcome.kind == "cut_solved" and not ro[0].exclude


def test_tool_connection_error_excludes_the_try_even_when_cut_or_solved():
    # 2026-11-15 (e4b_m2 step 25): a link outage broke tool calls mid-try; such tries were scored 0 and trained on
    for kw in ({"resolved_kaggle": False}, {"resolved_kaggle": True}, {"resolved_kaggle": False, "cut": True}):
        r = ledger_row("r", "t", **kw)
        r["trace_stats"] = {"tool_errors": 3, "infra_tool_errors": 1}
        assert reward.classify(r, "at_cut") == reward.Outcome(None, "infra:tool_connection")


def test_tool_errors_of_the_policys_own_do_not_exclude():
    r = ledger_row("r", "t", resolved_kaggle=False)
    r["trace_stats"] = {"tool_errors": 5, "infra_tool_errors": 0}
    assert reward.classify(r) == reward.Outcome(0.0, "unsolved")


def test_trace_stats_infra_tool_error_shapes():
    import json, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kits" / "swe-agent" / "run"))
    from trace_stats import infra_tool_error

    def err(error_type, msg, **details):
        d = {"status": "error", "error_type": error_type, "error_message": msg}
        if details:
            d["details"] = details
        return json.dumps(d)
    # real shapes from e4b_m2 step 25
    assert infra_tool_error(json.dumps({"status": "error", "error_type": "ConnectionError", "error": ""}))
    assert infra_tool_error(err("FileReadError", "('Connection aborted.', FileNotFoundError(2, 'No such file or directory'))"))
    assert infra_tool_error(err("FileEditError", "('Connection aborted.', ConnectionRefusedError(111, 'Connection refused'))"))
    assert infra_tool_error(err("GitDiffError", "git diff failed with exit code -1: ('Connection aborted.', ConnectionResetError(104))"))
    assert infra_tool_error(err("CommandError", "('Connection aborted.', RemoteDisconnected('Remote end closed'))", exit_code=-1))
    # the agent's own: a test that prints a refused connection, an edit miss, a success that mentions connections
    assert not infra_tool_error(err("CommandError", "E requests ('Connection aborted.', ConnectionRefusedError(111))", exit_code=1))
    assert not infra_tool_error(err("FileEditError", "Failed to replace: old_string not found."))
    assert not infra_tool_error(json.dumps({"status": "ok", "stdout": "('Connection aborted.' in tests/test_connection.py"}))
