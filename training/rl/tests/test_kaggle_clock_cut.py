"""The Kaggle clock must END the agent loop at the cut, not only refuse tool calls (rl_smoke1, 2026-10-26: a cut try
ran on for 500 LLM calls). Drives kaggle_clock with a fake harness loop shaped like swegemma's agent_runner:
asyncio.timeout(hang guard) around an ADK-style inner loop that keeps calling the model."""
import asyncio
import dataclasses
import sys
import types

import pytest

from training.rl.tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "kits/swe-agent/run"))
import kaggle_clock  # noqa: E402

PROFILE = {"per_call_s": 0.0, "decode": [[1000, 100.0], [30000, 100.0]], "tool_s_per_call": 0.0}   # 100 tok/s flat


@dataclasses.dataclass(frozen=True)
class Budget:
    tool_calls: int | None = 100


class Ctx:
    def __init__(self):
        self.budget, self.tool_calls_used = Budget(), 0


def fake_runner_module():
    """A module object with its own `asyncio` attribute, like swegemma.harness.agent_runner."""
    return types.SimpleNamespace(asyncio=asyncio)


async def harness_loop(mod, clock, ctx, out_tokens, max_calls=500, guard_s=3600):
    """Each model call: report usage (as handle_adk_event does), then one tool call, then yield to the loop.
    Returns (model calls made, how it ended)."""
    calls = 0
    try:
        async with mod.asyncio.timeout(guard_s):
            while calls < max_calls:
                calls += 1
                clock.record_usage(input_tokens=1000, output_tokens=out_tokens)
                await asyncio.sleep(0)                       # the next await: an expired timeout fires here
                if ctx.tool_calls_used < ctx.budget.tool_calls:
                    ctx.tool_calls_used += 1
        return calls, "turn_limit"
    except TimeoutError:
        return calls, "timeout"


def run(mod, out_tokens, cap_s=330.0):
    ctx = Ctx()
    clock = kaggle_clock.KaggleClock(ctx, PROFILE, cap_s=cap_s)
    calls, how = asyncio.run(harness_loop(mod, clock, ctx, out_tokens))
    return clock, ctx, calls, how


def test_cut_ends_loop_on_the_crossing_call():
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    clock, ctx, calls, how = run(mod, out_tokens=3000)     # 30 s per call: call 11 crosses 330 s
    assert how == "timeout"
    assert calls == 11
    assert clock.cut and clock.cut_stopped is True
    assert clock.cut_at_tool_calls == 10                     # the crossing call's tool call never ran
    assert ctx.tool_calls_used == 10
    row = clock.row(resolved=True)
    assert row["kaggle_cut"] and row["kaggle_cut_stopped"] and row["resolved_kaggle"] is False


def test_exactly_at_cap_is_a_cut():
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    clock, _, calls, how = run(mod, out_tokens=3300)     # 33 s per call: 10 calls = 330.0 s exactly
    assert clock.cut and how == "timeout" and calls == 10


def test_under_cap_runs_to_the_end_without_cut():
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    clock, _, calls, how = run(mod, out_tokens=1, cap_s=1e9)
    assert not clock.cut and clock.cut_stopped is None
    assert how == "turn_limit" and calls == 500


def run_budget(mod, limit, call_stop, out_tokens=1, cap_s=1e9):
    ctx = Ctx()
    ctx.budget = Budget(tool_calls=limit)
    clock = kaggle_clock.KaggleClock(ctx, PROFILE, cap_s=cap_s, call_stop=call_stop)
    calls, how = asyncio.run(harness_loop(mod, clock, ctx, out_tokens))
    return clock, ctx, calls, how


def test_call_stop_ends_the_try_on_the_first_model_call_after_the_budget():
    # 2026-11-17 (e4b_small1): past the 50-call budget the harness refuses calls but the try runs on
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    clock, ctx, calls, how = run_budget(mod, limit=50, call_stop=True)
    assert how == "timeout"
    assert calls == 51 and ctx.tool_calls_used == 50          # model call 51 is made, its tool call never runs
    assert clock.call_stopped is True and not clock.cut and clock.cut_stopped is None
    row = clock.row(resolved=True)
    assert row["kaggle_call_stop"] is True and row["kaggle_cut"] is False
    assert row["resolved_kaggle"] is True and row["resolved_at_cut"] is True    # the patch on disk is the verdict


def test_call_stop_is_off_by_default_and_the_try_runs_on():
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    clock, ctx, calls, how = run_budget(mod, limit=50, call_stop=False)
    assert how == "turn_limit" and calls == 500 and ctx.tool_calls_used == 50
    assert clock.call_stopped is None and clock.row(resolved=False)["kaggle_call_stop"] is None


def test_a_clock_cut_is_not_read_as_a_call_stop():
    """The cut sets the tool-call budget to the calls used; that must stay a cut."""
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    clock, ctx, calls, how = run_budget(mod, limit=50, call_stop=True, out_tokens=3000, cap_s=330.0)
    assert how == "timeout" and calls == 11
    assert clock.cut and clock.cut_stopped is True and clock.call_stopped is None


def test_call_stop_without_the_hook_is_recorded_as_not_stopped():
    mod = fake_runner_module()                                # no install_cut_hook
    clock, _, calls, how = run_budget(mod, limit=50, call_stop=True)
    assert clock.call_stopped is False and how == "turn_limit" and calls == 500


def test_call_stop_setting_comes_from_the_env_and_is_pinned_only_when_on(monkeypatch):
    monkeypatch.setenv("KAGGLE_CLOCK", "l4x4_e4b_nolora")
    monkeypatch.delenv("KAGGLE_CALL_STOP", raising=False)
    kw, pin = kaggle_clock.settings()
    assert kw["call_stop"] is False and "call_stop" not in pin
    monkeypatch.setenv("KAGGLE_CALL_STOP", "1")
    kw, pin = kaggle_clock.settings()
    assert kw["call_stop"] is True and pin["call_stop"] is True


def test_without_hook_the_old_bug_shows():
    """Documents the bug the hook fixes: only the tool-call cap, so the loop runs to the turn limit."""
    mod = fake_runner_module()                                # no install_cut_hook
    clock, _, calls, how = run(mod, out_tokens=3000)
    assert clock.cut and clock.cut_stopped is False
    assert how == "turn_limit" and calls == 500


def test_hook_is_idempotent_and_passes_through():
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    shim = mod.asyncio
    kaggle_clock.install_cut_hook(mod)
    assert mod.asyncio is shim
    assert mod.asyncio.sleep is asyncio.sleep and mod.asyncio.Lock is asyncio.Lock


def test_concurrent_tasks_cut_independently():
    """Two tasks at once (CONCURRENCY > 1): only the one over its cap is stopped."""
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)

    async def both():
        a, b = Ctx(), Ctx()
        ca = kaggle_clock.KaggleClock(a, PROFILE, cap_s=330.0)
        cb = kaggle_clock.KaggleClock(b, PROFILE, cap_s=1e9)
        return await asyncio.gather(harness_loop(mod, ca, a, 3000), harness_loop(mod, cb, b, 3000)), ca, cb

    (ra, rb), ca, cb = asyncio.run(both())
    assert ra == (11, "timeout") and ca.cut
    assert rb == (500, "turn_limit") and not cb.cut


def test_record_usage_outside_event_loop_does_not_raise():
    ctx = Ctx()
    clock = kaggle_clock.KaggleClock(ctx, PROFILE, cap_s=1.0)
    clock.record_usage(input_tokens=1000, output_tokens=1000)
    assert clock.cut and clock.cut_stopped is False and ctx.budget.tool_calls == 0


@pytest.mark.skipif(not (ROOT / "envs/harness/bin/python").exists(), reason="envs/harness missing")
def test_real_agent_runner_uses_module_level_asyncio_timeout():
    """The hook relies on agent_runner calling `asyncio.timeout(...)` through its module attribute and catching
    TimeoutError. Guard against a harness upgrade silently changing that."""
    src = next((ROOT / "envs/harness/lib").glob("python3*/site-packages/swegemma/harness/agent_runner.py")).read_text()
    assert "import asyncio\n" in src
    assert "asyncio.timeout(timeout_sec)" in src
    assert "except (TimeoutError, LlmCallsLimitExceededError)" in src


def test_summary_call_is_charged_all_cold_and_leaves_the_policy_stream_alone():
    # 2026-11-04 QA: ADK's compaction summary call was never charged (run 6: ~22 s per try free by step 26)
    p = {"per_call_s": 0.0, "decode": [[1000, 100.0], [30000, 100.0]], "tool_s_per_call": 0.0, "prefill_tok_s": 1000.0}
    clock = kaggle_clock.KaggleClock(Ctx(), p, cap_s=330.0)
    clock.record_usage(input_tokens=10_000, output_tokens=500)        # 10 s prefill + 5 s decode
    prev = clock._prev
    clock.record_summary(14_000, 1_000)                                # 14 s prefill (all new) + 10 s decode
    assert clock.llm_s == pytest.approx(39.0) and clock.summary_s == pytest.approx(24.0)
    assert clock.summary_calls == 1 and clock.calls == 1 and clock.out_tokens == 500 and clock._prev == prev
    row = clock.row(resolved=True)
    assert row["kaggle_summary_calls"] == 1 and row["kaggle_summary_s"] == 24.0 and row["resolved_kaggle"]


def test_summary_call_can_cut():
    clock = kaggle_clock.KaggleClock(Ctx(), PROFILE, cap_s=330.0)
    clock.record_usage(input_tokens=1000, output_tokens=32_000)         # 320 s
    assert not clock.cut
    clock.record_summary(14_000, 1_500)                                 # +15 s -> 335 s
    assert clock.cut and not clock.row(resolved=True)["resolved_kaggle"]


HOOK_SCRIPT = """
import asyncio, dataclasses, sys
sys.path.insert(0, sys.argv[1])
import kaggle_clock
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events.event import Event
from google.adk.models.llm_response import LlmResponse
from google.genai import types as T

class FakeLlm:   # the real summariser, a fake model: it answers with a usage record like LiteLLM's
    model = "fake"
    async def generate_content_async(self, req, stream=False):
        yield LlmResponse(content=T.Content(role="model", parts=[T.Part(text="summary")]),
                          usage_metadata=T.GenerateContentResponseUsageMetadata(prompt_token_count=2000, candidates_token_count=300))

@dataclasses.dataclass(frozen=True)
class Budget:
    tool_calls: int = 100
class Ctx:
    budget, tool_calls_used = Budget(), 0
P = {"per_call_s": 0.0, "decode": [[1000, 100.0], [30000, 100.0]], "tool_s_per_call": 0.0}
clocks = {t: kaggle_clock.KaggleClock(Ctx(), P, 330.0) for t in "ab"}
kaggle_clock.install_summary_hook(clocks); kaggle_clock.install_summary_hook(clocks)   # idempotent
summ = LlmEventSummarizer(llm=FakeLlm())
ev = Event(author="user", content=T.Content(role="user", parts=[T.Part(text="hi")]))
async def one(t):
    kaggle_clock.TASK.set(t)
    return await summ.maybe_summarize_events(events=[ev])
async def main():
    return await asyncio.gather(one("a"), one("a"), one("b"))
out = asyncio.run(main())
assert all(e is not None and e.actions.compaction for e in out)
print(clocks["a"].summary_calls, clocks["b"].summary_calls, round(clocks["a"].summary_s, 3), clocks["a"].calls)
"""


@pytest.mark.skipif(not (ROOT / "envs/harness/bin/python").exists(), reason="envs/harness missing")
def test_summary_hook_charges_the_running_tries_clock():
    # the real ADK summariser (envs/harness) with a fake model: each try's clock gets its own summary calls
    import subprocess
    r = subprocess.run([str(ROOT / "envs/harness/bin/python"), "-c", HOOK_SCRIPT, str(ROOT / "kits/swe-agent/run")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["2", "1", "6.0", "0"]     # a: 2 calls x 300 tok / 100 tok/s; policy call count untouched


# --- resolved_at_cut (2026-11-13): Kaggle's verdict for a try its time cap stops ---

def test_row_grades_a_stopped_cut_on_its_patch():
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    clock, _, _, _ = run(mod, out_tokens=3000)
    assert clock.cut and clock.cut_stopped is True
    assert clock.row(resolved=True)["resolved_at_cut"] is True and clock.row(resolved=True)["resolved_kaggle"] is False
    assert clock.row(resolved=False)["resolved_at_cut"] is False


def test_row_does_not_credit_a_cut_that_ran_on():
    mod = fake_runner_module()                                # no hook: the try ran on to the turn limit
    clock, _, _, _ = run(mod, out_tokens=3000)
    assert clock.cut and clock.cut_stopped is False
    assert clock.row(resolved=True)["resolved_at_cut"] is False


def test_row_without_a_cut_is_the_plain_verdict():
    mod = fake_runner_module()
    kaggle_clock.install_cut_hook(mod)
    clock, _, _, _ = run(mod, out_tokens=1, cap_s=1e9)
    for v in (True, False):
        row = clock.row(resolved=v)
        assert row["resolved_at_cut"] is v and row["resolved_kaggle"] is v


def test_reward_derives_the_same_value_for_rows_from_before_the_field():
    from training.rl import reward
    for hook in (True, False):
        mod = fake_runner_module()
        if hook:
            kaggle_clock.install_cut_hook(mod)
        clock, _, _, _ = run(mod, out_tokens=3000)
        for v in (True, False):
            row = {"id": "t", "run_id": "r", "resolved": v, **clock.row(resolved=v)}
            old = {k: x for k, x in row.items() if k != "resolved_at_cut"}
            assert reward.resolved_at_cut(old) == row["resolved_at_cut"]
