"""Kaggle clock: a per-task budget in predicted Kaggle-seconds, so a local run is cut where the scorer's 4x L4 would cut it.

Local wall time means nothing (other GPU, several tasks at once, speculative decoding), so each model call is converted
into the seconds it would take on Kaggle, with the speed profile from kaggle_time_profiles.json and the same formula as
kaggle_time.py:

    call s  = per_call_s + output tokens / decode speed(context) + new prompt tokens / prefill speed
    task s  = sum of call s + tool_s_per_call * tool calls          (the ~30 s per-task setup is left out of the cap)

The running total only depends on token counts, so a run on any machine at any speed gives the same cut. When the total
passes the cap, the agent loop is ended at once: the clock expires the harness's own asyncio.timeout (the session-timeout
path a Kaggle wall kill takes), and caps the tool-call budget as a second stop. The patch so far is tested as usual, and the task is marked kaggle_cut: it counts as
unsolved in resolved_kaggle whatever the tests say, because on Kaggle that time would have been taken from other tasks.

STANDARD since 2026-10-23 (user: "we kill a run only if it exceeds the number given by our formula"): ON for every run.
The wall clock no longer ends a task; run_tasks.py sets the harness's max_time_minutes to a hang guard only
(WALL_GUARD_MINUTES, default 240). Env:
    KAGGLE_CLOCK         auto (default): profile from the agent's declared model, l4x4_<size>_nolora, or
                         l4x4_<size>_adapter for an agent with an adapter when that profile exists (31B, E2B); a profile name to count at another model's
                         speed (data runs of a teacher count at the STUDENT's speed, e.g. Qwen -> l4x4_e2b_nolora);
                         off = no clock (old behaviour: the eval_config wall limit ends tasks)
    KAGGLE_CLOCK_CAP_S   cap in Kaggle-seconds, default 330 (12 h / 120 tasks = 360 s, minus 30 s setup)
    KAGGLE_CLOCK_SPEED   speed factor; default 1.0, or 0.88 under auto for an E4B/12B agent with an adapter
                         (the 31B's LoRA penalty; a guess. E2B measured 2026-10-29 with the r64 SFT adapter on 4xL4:
                         0.65-0.73x of no-LoRA decode, so its 0.88 guess counted ~20% too little time)
    KAGGLE_CALL_STOP     1 = the tool-call budget also ends the try (default 0: the harness's own behaviour). swegemma
                         refuses every counted call past the budget but lets the try run on until the model submits or
                         answers with text; e4b_small1 (2026-11-17) learned to loop there: by step 16, 97% of tries
                         used all 50 calls, then made 14-20 refused calls and 3.5-11 empty submits each. With the stop
                         on, the first model call made after the budget is used up ends the try through the same
                         session-timeout path as a clock cut: that reply is not run (a counted call would be refused
                         anyway), and the patch so far (submitted, else the edits on disk) is tested as usual. The row
                         carries kaggle_call_stop true and training scores it as policy:tool_budget (reward.classify).
Fixed 2026-10-26: before, only the tool-call budget was capped. The harness checks that budget only after ADK's
run_async returns, and ADK keeps looping inside one run_async while every tool call comes back BudgetExceeded, so a
model that kept calling tools ran on to the 500-turn limit (rl_smoke1: 4,878 s wall, 500 LLM calls, kaggle_s 4,655).
install_cut_hook(agent_runner_module) must be called once by the runner for the timeout stop to work.
Known approximation: the new-prompt-token count treats all agents of a task as one stream, so with sub-agents the small
prefill term can be a few seconds off. Output tokens and tool calls, which carry the time, are exact.
"""
import asyncio
import contextvars
import dataclasses
import os
import threading
import weakref

from kaggle_time import decode_rate, load_profiles


SIZES = ("31b", "12b", "e4b", "e2b")
_TIMEOUTS = weakref.WeakKeyDictionary()   # asyncio task -> the asyncio.Timeout the harness opened in it


class _AsyncioShim:
    """Stands in for the asyncio module inside the harness's agent runner: same module, but asyncio.timeout(...) also
    records the Timeout under the task that opened it, so a clock cut can expire it."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def timeout(self, delay):
        tm = self._real.timeout(delay)
        task = self._real.current_task()
        if task is not None:
            _TIMEOUTS[task] = tm
        return tm


def install_cut_hook(module):
    """Give a module (swegemma.harness.agent_runner) the asyncio shim. Idempotent."""
    if not isinstance(module.asyncio, _AsyncioShim):
        module.asyncio = _AsyncioShim(module.asyncio)


TASK = contextvars.ContextVar("kaggle_clock_task", default=None)   # the task id of the running try (run_one sets it)


def install_summary_hook(clocks: dict):
    """Charge ADK's compaction summary call to the try's clock. The summariser (google/adk/apps/llm_event_summarizer.py)
    calls the model itself and appends its event straight to the session, so swegemma's usage hook never sees it.
    clocks: task id -> KaggleClock (run_tasks.CLOCKS); the try is found through TASK. Idempotent."""
    from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
    if getattr(LlmEventSummarizer.maybe_summarize_events, "_kaggle_clock", False):
        return
    original = LlmEventSummarizer.maybe_summarize_events

    async def charged(self, *a, **k):
        ev = await original(self, *a, **k)
        clock = clocks.get(TASK.get())
        usage = getattr(ev, "usage_metadata", None) if ev is not None else None
        if clock is not None and usage is not None:
            clock.record_summary(getattr(usage, "prompt_token_count", 0) or 0, getattr(usage, "candidates_token_count", 0) or 0)
        return ev

    charged._kaggle_clock = True
    LlmEventSummarizer.maybe_summarize_events = charged


def expire_current_timeout() -> bool:
    """Expire the asyncio.Timeout of the running task now: its block raises TimeoutError at the next await.
    False when there is no running task or it has no recorded timeout (no hook, or no wall guard set)."""
    try:
        task = asyncio.current_task()
    except RuntimeError:          # not inside an event loop (e.g. called from a worker thread)
        return False
    tm = _TIMEOUTS.get(task) if task is not None else None
    if tm is None or tm.expired():
        return False
    tm.reschedule(asyncio.get_running_loop().time())
    return True


def auto_profile(model_name, has_adapter):
    """(profile name, default speed factor) for an agent's declared model; None for a model with no Kaggle profile."""
    size = next((s for s in SIZES if s in (model_name or "").lower()), None)
    if size is None:
        return None
    if has_adapter and f"l4x4_{size}_adapter" in load_profiles():   # measured LoRA speed (31B; E2B since 2026-10-29)
        return f"l4x4_{size}_adapter", 1.0
    return f"l4x4_{size}_nolora", (0.88 if has_adapter else 1.0)


def settings(model_name=None, has_adapter=False):
    """Env + agent -> (KaggleClock kwargs, the dict pinned into the run ledger). None when the clock is off."""
    name = os.environ.get("KAGGLE_CLOCK", "auto")
    if name == "off":
        return None
    speed_default = 1.0
    if name == "auto":
        auto = auto_profile(model_name, has_adapter)
        if auto is None:
            raise SystemExit(f"KAGGLE_CLOCK=auto: no Kaggle speed profile for model {model_name!r}. Set KAGGLE_CLOCK to the "
                             f"profile of the model whose budget applies (a teacher run counts at the student's speed, "
                             f"e.g. l4x4_e2b_nolora), or KAGGLE_CLOCK=off")
        name, speed_default = auto
    profile = load_profiles()[name]
    cap_s = float(os.environ.get("KAGGLE_CLOCK_CAP_S", "330"))
    speed = float(os.environ.get("KAGGLE_CLOCK_SPEED", speed_default))
    call_stop = os.environ.get("KAGGLE_CALL_STOP", "0") == "1"
    pin = dict(profile=name, cap_s=cap_s, speed_factor=speed)
    if call_stop:           # pinned only when on, so the settings of runs without it read as before
        pin["call_stop"] = True
    return dict(profile=profile, cap_s=cap_s, speed=speed, call_stop=call_stop), pin


class KaggleClock:
    """Plugs into SwegemmaContext.token_budget: the harness calls record_usage after every model call."""

    max_budget_usd = None  # read by the harness; None = it keeps its own cost budget (unused here)

    def __init__(self, ctx, profile, cap_s, speed=1.0, call_stop=False):
        self.ctx, self.p, self.cap_s, self.speed = ctx, profile, cap_s, speed
        self.call_stop = call_stop   # KAGGLE_CALL_STOP: the tool-call budget ends the try
        self.call_stopped = None     # True: the budget stop expired the harness timeout; False: it could not
        self.llm_s = 0.0
        self.calls = self.out_tokens = 0
        self.cut = False
        self.cut_at_tool_calls = None
        self.cut_stopped = None   # True: the cut expired the harness timeout; False: only the tool-call cap was set
        self._prev = None  # (prompt tokens, output tokens) of the previous call, for the new-prompt-token count
        self.summary_calls = 0     # compaction summary calls charged (record_summary)
        self.summary_s = 0.0
        self._lock = threading.Lock()

    def _call_s(self, p, o, new):
        s = self.p["per_call_s"] + o / (decode_rate(self.p, p) * self.speed)
        if self.p.get("prefill_tok_s"):
            s += new / (self.p["prefill_tok_s"] * self.speed)
        return s

    def record_usage(self, input_tokens=0, output_tokens=0, **_):
        p, o = int(input_tokens or 0), int(output_tokens or 0)
        if p <= 0:  # no usage on this event
            return
        with self._lock:
            # new tokens since the previous call; a shrink means the history was compacted, so it is all cold again
            new = p if self._prev is None or p < self._prev[0] else max(0, p - self._prev[0] - self._prev[1])
            self._prev = (p, o)
            self.llm_s += self._call_s(p, o, new)
            self.calls += 1
            self.out_tokens += o
            self._maybe_cut()
            self._maybe_call_stop()

    def record_summary(self, input_tokens=0, output_tokens=0):
        """ADK's history-compaction (summary) call, charged like any model call (2026-11-04 QA: it was free, run 6 ~22 s
        per try by step 26). Its prompt is one fresh user message (the formatted history), so every prompt token is new;
        it leaves _prev alone (the policy's next prompt shrinks and counts as all cold anyway) and out_tokens (the
        policy's own output) untouched."""
        p, o = int(input_tokens or 0), int(output_tokens or 0)
        if p <= 0 and o <= 0:
            return
        with self._lock:
            s = self._call_s(p, o, p)
            self.llm_s += s
            self.summary_calls += 1
            self.summary_s += s
            self._maybe_cut()

    def _maybe_cut(self):
        if not self.cut and self.seconds >= self.cap_s:
            self.cut = True
            self.cut_at_tool_calls = self.ctx.tool_calls_used
            # end the loop after this turn through the harness's tool-call-budget stop (EvaluationBudget is frozen)
            self.ctx.budget = dataclasses.replace(self.ctx.budget, tool_calls=self.ctx.tool_calls_used)
            self.cut_stopped = expire_current_timeout()

    def _maybe_call_stop(self):
        """The model was called again with its tool-call budget used up: end the try (KAGGLE_CALL_STOP). A clock cut
        comes first (it sets the budget to the calls used, which must not read as a budget stop)."""
        limit = self.ctx.budget.tool_calls
        if self.call_stop and not self.cut and self.call_stopped is None and limit is not None \
                and self.ctx.tool_calls_used >= limit:
            self.call_stopped = expire_current_timeout()

    @property
    def seconds(self):
        return self.llm_s + self.p.get("tool_s_per_call", 0.0) * self.ctx.tool_calls_used

    def row(self, resolved):
        """Ledger fields for this task (added, never renamed: results/task_runs.jsonl rule)."""
        return {"kaggle_s": round(self.seconds, 1), "kaggle_cut": self.cut, "kaggle_cut_at_tool_calls": self.cut_at_tool_calls,
                "kaggle_cut_stopped": self.cut_stopped, "kaggle_llm_calls": self.calls, "kaggle_out_tokens": self.out_tokens,
                "resolved_kaggle": bool(resolved) and not self.cut,
                # Kaggle's own verdict for a try its time cap stops (2026-11-13): the harness tests the patch that is
                # there at the cut (the submitted one, else the edits on disk), so `resolved` is that verdict when the
                # cut did stop the try. resolved_kaggle (a cut is never solved) stays as it was for old comparisons.
                "resolved_at_cut": bool(resolved) and (not self.cut or self.cut_stopped is True),
                "kaggle_summary_calls": self.summary_calls, "kaggle_summary_s": round(self.summary_s, 1),
                "kaggle_call_stop": self.call_stopped}
