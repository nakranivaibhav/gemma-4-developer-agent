"""H2 and H4 (patches/rollout.py, ops/resume.py) on the CPU: a chat call that a pause cuts off is sent again from where
it stopped, its reply is the uncut call's, and the reply names the policy version of each part.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_abort_resend.py -q

The server is a stand-in for verl's vLLMHttpServer that carries verl's own abort_all_requests and resume_generation,
so the gate, the admission barrier and the pause are verl's code. The engine is a stand-in for vLLM's AsyncLLM whose
add_request H2 wraps (gate_engine_adds), as it wraps the real one: generate() adds the request, then samples one token
per loop turn as a function of the whole prefix, so a part sent again from the right prefix samples what the uncut
call sampled; pause_generation ends every request in flight with finish_reason "abort" and the tokens so far, and
holds the engine until resume_generation. `budget` stops the sampling after a set number of tokens, which puts a cut
at an exact token. Replies are vLLM's RequestOutput with either log-prob container.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import time
import types
from types import SimpleNamespace

import pytest

from training.verl_ext.ops import resume
from training.verl_ext.tests.conftest import ROOT

PROMPT = [2, 105, 2364, 9, 4]
STOP = 7
MODEL = ROOT / "data/external/models/gemma-4-e4b-it-qat-w4a16-ct"


def sampler(prefix: list[int]) -> int:
    """Token after `prefix`: the stop token at prefix length 52 (the 48th token after PROMPT), else a hash of the
    prefix."""
    return STOP if len(prefix) == 52 else (sum(prefix) * 31 + len(prefix)) % 900 + 10


def logprob_of(t: int) -> float:
    return -0.01 * (t % 17)


class Engine:
    """vLLM's AsyncLLM as far as H2 uses it (see the module docstring)."""

    def __init__(self, sample=sampler, tokenizer=None, flat=False, stop=STOP):
        self.sample, self.tokenizer, self.flat, self.stop = sample, tokenizer, flat, stop
        self.output_processor = SimpleNamespace(request_states={})
        self.running = True
        self.budget = float("inf")
        self.added, self.sampled = [], {}
        self.admit = None                   # an asyncio.Event: add_request waits for it (vLLM's awaits inside)

    async def add_request(self, request_id, prompt, params, **kwargs):
        if self.admit is not None:
            await self.admit.wait()
        state = SimpleNamespace(aborted=False)
        self.output_processor.request_states[request_id] = state
        self.added.append((request_id, list(prompt["prompt_token_ids"]), params))
        return state

    async def generate(self, prompt, params, request_id, **kwargs):
        state = await self.add_request(request_id, prompt, params, **kwargs)
        prefix, ids, finish = list(prompt["prompt_token_ids"]), [], None
        try:
            while not state.aborted:
                if len(ids) >= params.max_tokens:
                    finish = "length"
                    break
                if self.running and self.budget > 0:
                    t = self.sample(prefix + ids)
                    ids.append(t)
                    self.budget -= 1
                    self.sampled[request_id] = len(ids)
                    if t == self.stop and len(ids) > params.min_tokens:
                        finish = "stop"
                        break
                await asyncio.sleep(0)
            else:
                finish = "abort"
        finally:
            self.output_processor.request_states.pop(request_id, None)
        yield self.output(request_id, prefix, ids, finish, params)

    def output(self, rid, prefix, ids, finish, params):
        from vllm.logprobs import FlatLogprobs, Logprob
        from vllm.outputs import CompletionOutput, RequestOutput

        lps = FlatLogprobs() if self.flat else []
        for t in ids:
            lps.append({t: Logprob(logprob_of(t), rank=1, decoded_token=None)})
        if self.tokenizer is not None:              # the text as vLLM's output processor makes it for this request
            text = resume.detokenize(self.tokenizer, prefix, ids, params, finish == "stop")
        else:
            text = "".join(f"<{t}>" for t in ids)
        done = CompletionOutput(index=0, text=text, token_ids=list(ids), cumulative_logprob=sum(map(logprob_of, ids)),
                                logprobs=lps, finish_reason=finish, stop_reason=None)
        return RequestOutput(request_id=rid, prompt=None, prompt_token_ids=prefix, prompt_logprobs=None,
                             outputs=[done], finished=True)

    async def pause_generation(self, wait_for_inflight_requests=False, clear_cache=True):
        self.running = False
        for state in self.output_processor.request_states.values():
            state.aborted = True
        while self.output_processor.request_states:
            await asyncio.sleep(0)

    async def resume_generation(self):
        self.running = True

    def abort(self, request_id):
        """One request aborted, not a pause (a client gone, verl's abort_request)."""
        self.output_processor.request_states[request_id].aborted = True


from training.verl_ext.patches.rollout import gate_engine_adds  # noqa: E402

gate_engine_adds(SimpleNamespace(AsyncLLM=Engine))


def server(engine):
    """verl's vLLMHttpServer as far as the gate goes: its own abort_all_requests and resume_generation."""
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer as V

    class Server:
        abort_all_requests, resume_generation = V.abort_all_requests, V.resume_generation
        resume_engine_generation, open_submission_gate = V.resume_engine_generation, V.open_submission_gate

        def __init__(self):
            self.engine, self.node_rank, self.global_steps = engine, 0, 0
            self._submission_paused, self._admitting, self._rejecting = False, 0, False
            self._resume_event = asyncio.Event()
            self._resume_event.set()

    return Server()


@pytest.fixture
def setup(monkeypatch):
    """-> make(**engine kwargs) = (engine, server, H2's client); the server is resume.Server.obj."""
    monkeypatch.setattr(resume.Server, "parts", {})
    made = []

    def make(**kwargs):
        eng = Engine(**kwargs)
        srv = server(eng)
        monkeypatch.setattr(resume.Server, "obj", srv)
        made.append(srv)
        return eng, srv, resume.ResumingClient(eng)

    yield make
    assert resume.Server.parts == {} and all(s._admitting == 0 for s in made)


def chat_params(max_tokens=100, **kw):
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    return SamplingParams(max_tokens=max_tokens, temperature=0.7, top_k=64, top_p=0.95, logprobs=1,
                          output_kind=RequestOutputKind.FINAL_ONLY, extra_args={"kept": 1}, **kw)


def tokens(ids):
    from vllm.inputs import TokensPrompt
    return TokensPrompt(prompt_token_ids=list(ids))


async def last(agen):
    out = None
    async for out in agen:
        pass
    return out


async def until(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError("condition not met")
        await asyncio.sleep(0)


async def cut_call(eng, srv, client, at: int, params, rid="chatcmpl-c", prompt=PROMPT):
    """One call cut by verl's pause after `at` tokens, the push (version 1), verl's resume -> its reply."""
    eng.budget = at
    task = asyncio.create_task(last(client.generate(tokens(prompt), params, rid)))
    await until(lambda: eng.sampled.get(rid, 0) == at or task.done())
    await srv.abort_all_requests()
    await until(lambda: f"{rid}-part2" in resume.Server.parts or task.done())
    if not task.done():                             # parked at the gate, not in the engine
        assert resume.Server.parts[f"{rid}-part2"] is None
        assert f"{rid}-part2" not in eng.output_processor.request_states
        await asyncio.sleep(0.02)
        assert not task.done()
    eng.budget = float("inf")
    srv.global_steps = 1                            # vllm_rollout.update_weights -> set_global_steps
    await srv.resume_generation()
    return await task


def logprob_values(lps) -> list[float]:
    return [next(iter(p.values())).logprob for p in lps]


@pytest.mark.parametrize("flat", [False, True], ids=["list_logprobs", "flat_logprobs"])
def test_cut_call_is_sent_again_from_where_it_stopped(setup, monkeypatch, flat):
    """Cut after 20 of 48 tokens: the reply is the uncut call's (ids, log-probs, finish), its text made once from all
    the ids; part 2 is the prompt plus the 20 ids, with max_tokens 80 and the call's other params; versions
    [[0, 20], [1, 28]]."""
    made = []
    monkeypatch.setattr(resume, "detokenize", lambda tok, prompt, ids, params, stop: made.append(
        (list(prompt), list(ids), stop)) or "".join(f"<{t}>" for t in (ids[:-1] if stop else ids)))

    async def go():
        eng, srv, client = setup(flat=flat)
        params = chat_params()
        uncut = await last(client.generate(tokens(PROMPT), params, "chatcmpl-u"))
        return eng, uncut, await cut_call(eng, srv, client, 20, params), params

    eng, uncut, cut, params = asyncio.run(go())
    u, c = uncut.outputs[0], cut.outputs[0]
    assert len(u.token_ids) == 48 and u.finish_reason == "stop" and u.token_ids[-1] == STOP
    assert c.token_ids == u.token_ids and c.finish_reason == "stop" and cut.finished
    assert logprob_values(c.logprobs) == logprob_values(u.logprobs) and len(c.logprobs) == 48
    assert type(c.logprobs) is type(u.logprobs)
    assert c.cumulative_logprob == pytest.approx(u.cumulative_logprob)
    assert uncut.verl_ext_versions == [[0, 48]] and cut.verl_ext_versions == [[0, 20], [1, 28]]
    assert cut.prompt_token_ids == PROMPT and cut.request_id == "chatcmpl-c"
    rid, prompt2, p2 = eng.added[-1]
    assert rid == "chatcmpl-c-part2" and prompt2 == PROMPT + list(u.token_ids[:20])
    assert (p2.max_tokens, p2.min_tokens, p2.temperature, p2.top_k, p2.top_p, p2.logprobs, p2.extra_args) == (
        80, 0, 0.7, 64, 0.95, 1, {"kept": 1, resume.PART: True})
    assert params.max_tokens == 100                 # the call's own params unchanged
    assert made == [(PROMPT, list(u.token_ids), True)] and c.text == u.text[:-len(f"<{STOP}>")]


def test_cut_twice(setup, monkeypatch):
    """Two pauses in one call: three parts, versions [[0, 10], [1, 15], [2, 23]], the uncut call's tokens."""
    monkeypatch.setattr(resume, "detokenize", lambda *a: "")

    async def go():
        eng, srv, client = setup()
        params = chat_params()
        uncut = await last(client.generate(tokens(PROMPT), params, "chatcmpl-u"))
        eng.budget = 10
        task = asyncio.create_task(last(client.generate(tokens(PROMPT), params, "chatcmpl-c")))
        for version, more in ((1, 15), (2, None)):
            await until(lambda: sum(eng.sampled.get(r, 0) for r in eng.sampled if r.startswith("chatcmpl-c")) ==
                        10 + (15 if version == 2 else 0))
            await srv.abort_all_requests()
            await until(lambda: f"chatcmpl-c-part{version + 1}" in resume.Server.parts)
            eng.budget = float("inf") if more is None else more
            srv.global_steps = version
            await srv.resume_generation()
        return uncut, await task, eng

    uncut, cut, eng = asyncio.run(go())
    assert cut.outputs[0].token_ids == uncut.outputs[0].token_ids
    assert cut.verl_ext_versions == [[0, 10], [1, 15], [2, 23]]
    assert [(r, len(p), s.max_tokens) for r, p, s in eng.added[-2:]] == [
        ("chatcmpl-c-part2", 15, 90), ("chatcmpl-c-part3", 30, 75)]


def test_call_during_a_pause_waits_at_the_gate(setup):
    """A call that arrives while the gate is closed waits in add_request, out of the engine, and runs on the pushed
    policy: versions [[1, 48]]. verl's own requests (ids not in Server.parts) pass add_request as they did: verl's
    generate() has its own gate."""
    async def go():
        eng, srv, client = setup()
        await srv.abort_all_requests()
        task = asyncio.create_task(last(client.generate(tokens(PROMPT), chat_params(), "chatcmpl-p")))
        await until(lambda: "chatcmpl-p" in resume.Server.parts)
        await asyncio.sleep(0.02)
        assert not task.done() and resume.Server.parts["chatcmpl-p"] is None and not eng.added
        own = await asyncio.wait_for(eng.add_request("verl-own", tokens(PROMPT), chat_params()), 1)
        eng.output_processor.request_states.pop("verl-own")
        srv.global_steps = 1
        await srv.resume_generation()
        return await task, own

    out, own = asyncio.run(go())
    assert out.verl_ext_versions == [[1, 48]] and out.outputs[0].finish_reason == "stop" and not own.aborted


def test_barrier_waits_for_a_call_being_admitted(setup, monkeypatch):
    """A call inside add_request when the pause starts (vLLM awaits in there) counts in verl's _admitting: the pause
    waits for it, then aborts it, so it is sent again whole: versions [[0, 0], [1, 48]]."""
    monkeypatch.setattr(resume, "detokenize", lambda *a: "")

    async def go():
        eng, srv, client = setup()
        eng.admit, eng.budget = asyncio.Event(), 0      # the barrier polls every 10 ms: no sampling until the push
        task = asyncio.create_task(last(client.generate(tokens(PROMPT), chat_params(), "chatcmpl-b")))
        await until(lambda: srv._admitting == 1)
        pause = asyncio.create_task(srv.abort_all_requests())
        await asyncio.sleep(0.05)
        assert not pause.done() and srv._submission_paused
        eng.admit.set()
        await pause
        await until(lambda: "chatcmpl-b-part2" in resume.Server.parts)
        eng.budget = float("inf")
        srv.global_steps = 1
        await srv.resume_generation()
        return await task

    out = asyncio.run(go())
    assert out.verl_ext_versions == [[0, 0], [1, 48]] and len(out.outputs[0].token_ids) == 48


def test_abort_with_the_gate_open_is_returned(setup):
    """An abort that is not a pause (the gate open) goes back to the caller as vLLM sent it; rows.build leaves the try
    out ("aborted_call")."""
    async def go():
        eng, srv, client = setup()
        eng.budget = 12
        task = asyncio.create_task(last(client.generate(tokens(PROMPT), chat_params(), "chatcmpl-a")))
        await until(lambda: eng.sampled.get("chatcmpl-a", 0) == 12)
        eng.abort("chatcmpl-a")
        return await task, eng

    out, eng = asyncio.run(go())
    assert out.outputs[0].finish_reason == "abort" and len(out.outputs[0].token_ids) == 12
    assert out.verl_ext_versions == [[0, 12]] and len(eng.added) == 1


def test_calls_it_cannot_continue(setup):
    """A call with stop strings (any call resumable() refuses) passes the gate, reports its one part and is not sent
    again; without verl's server (resume.Server.obj None) the client is the engine."""
    async def go():
        eng, srv, client = setup()
        params = chat_params(stop=["</x>"])
        eng.budget = 9
        task = asyncio.create_task(last(client.generate(tokens(PROMPT), params, "chatcmpl-s")))
        await until(lambda: eng.sampled.get("chatcmpl-s", 0) == 9)
        await srv.abort_all_requests()
        out = await task
        srv.global_steps = 1
        await srv.resume_generation()
        resume.Server.obj = None
        eng.budget = float("inf")
        bare = await last(resume.ResumingClient(eng).generate(tokens(PROMPT), chat_params(), "chatcmpl-n"))
        return out, bare, eng

    out, bare, eng = asyncio.run(go())
    assert out.outputs[0].finish_reason == "abort" and out.verl_ext_versions == [[0, 9]]
    assert [r for r, _, _ in eng.added] == ["chatcmpl-s", "chatcmpl-n"] and not hasattr(bare, "verl_ext_versions")


def test_resumable():
    from vllm.sampling_params import RepetitionDetectionParams, RequestOutputKind, StructuredOutputsParams

    assert resume.resumable(chat_params(thinking_token_budget=4096))
    refused = [chat_params(n=2), chat_params(stop=["x"]), chat_params(bad_words=["y"]),
               chat_params(presence_penalty=0.5), chat_params(frequency_penalty=0.5),
               chat_params(structured_outputs=StructuredOutputsParams(json={"type": "object"})),
               chat_params(repetition_detection=RepetitionDetectionParams(max_pattern_size=4, min_count=3))]
    for kind in (RequestOutputKind.DELTA, RequestOutputKind.CUMULATIVE):
        p = chat_params()
        p.output_kind = kind
        refused.append(p)
    p = chat_params()
    p.max_tokens = None
    refused.append(p)
    assert not any(resume.resumable(p) for p in refused)


def test_continued():
    """max_tokens and min_tokens lose the sampled tokens; the rest of the params, the thinking budget included, are
    the call's; the call's params stay as they were."""
    p = chat_params(min_tokens=40, thinking_token_budget=4096)
    before = copy.deepcopy(p)
    q = resume.continued(p, 30)
    assert (q.max_tokens, q.min_tokens, q.thinking_token_budget) == (70, 10, 4096)
    assert resume.continued(p, 50).min_tokens == 0
    for k in ("temperature", "top_k", "top_p", "logprobs", "seed", "output_kind", "skip_special_tokens"):
        assert getattr(q, k) == getattr(before, k), k
    assert q.extra_args == {**(before.extra_args or {}), resume.PART: True}         # marks H2's part
    assert repr(p) == repr(before)


# ----------------------------------------------------- the thinking budget, on vLLM's processor as its runner drives it
START, END = 100, 101           # Gemma 4's <|channel>, <channel|>
BUDGET, S0 = 32, 2              # the thinking budget; the model opens thinking at output index S0


def processor():
    import torch
    from vllm.v1.sample.logits_processor.builtin import ThinkingTokenBudgetLogitsProcessor

    cfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4), reasoning_config=SimpleNamespace(
        reasoning_start_token_ids=[START], reasoning_end_token_ids=[END]))
    return ThinkingTokenBudgetLogitsProcessor(cfg, torch.device("cpu"), False)


def think(prefix: list[int]) -> int:
    """The model: <|channel> at the call's output index S0 (counted from PROMPT's end), never <channel|>, else a
    hash of the prefix."""
    return START if len(prefix) - len(PROMPT) == S0 else (sum(prefix) * 31 + len(prefix)) % 90 + 200


def drive(prompt: list[int], budget: int, n: int, prefill_steps: int, part: bool = False) -> list[int]:
    """n tokens of one request on vLLM's ThinkingTokenBudgetLogitsProcessor, driven as gpu_model_runner drives it
    with synchronous scheduling: update_state once per engine step the request is in the batch (refresh_metadata in
    _update_states), its prefill steps included; apply and a sample on the step that ends the prefill and on each
    decode step after it. part: the request is H2's part (resume.continued marks its params)."""
    import torch
    from vllm.v1.sample.logits_processor.interface import BatchUpdate

    params = SimpleNamespace(thinking_token_budget=budget, extra_args={resume.PART: True} if part else None)
    proc, out = processor(), []
    step = 0
    while len(out) < n:
        step += 1
        proc.update_state(BatchUpdate(batch_size=1, removed=[], added=[(0, params, list(prompt), out)], moved=[])
                          if step == 1 else None)
        if step < prefill_steps:
            continue
        logits = proc.apply(torch.zeros(1, 300))
        out.append(int(logits.argmax()) if logits.max() > 0 else think([*prompt, *out]))
    return out


@pytest.fixture(scope="module")
def uncut() -> list[int]:
    out = drive(PROMPT, BUDGET, 60, 1)
    assert out.index(START) == S0 and out.index(END) == S0 + BUDGET + 1 and out.count(END) == 1
    return out


@pytest.mark.parametrize("prefill_steps", [1, 5, 40])
def test_uncut_call_ends_thinking_at_its_budget(uncut, prefill_steps):
    """vLLM forces <channel|> after BUDGET thinking tokens whatever the prefill steps: each check counts again. H2's
    change leaves such a call alone (its prompt does not end inside thinking)."""
    assert drive(PROMPT, BUDGET, 60, prefill_steps) == uncut


@pytest.mark.parametrize("prefill_steps", [1, 2, 5, 11, 40])
@pytest.mark.parametrize("cut", [1, S0, S0 + 1, S0 + 2, S0 + 11, S0 + BUDGET, S0 + BUDGET + 1, S0 + BUDGET + 2],
                         ids=["before", "at_start", "just_opened", "1_in", "10_in", "1_before_end", "at_end",
                              "after_end"])
def test_part_ends_thinking_at_the_uncut_token(uncut, cut, prefill_steps):
    """A part sent again after `cut` tokens with the call's budget gives the uncut call's tokens, whatever its
    prefill steps (a long prompt takes several at max_num_batched_tokens 2048; 40 is more than the budget): cut before
    thinking, inside it (right after <|channel>, 1 and 10 tokens in, 1 token before the forced end, at it) and after."""
    assert uncut[:cut] + drive([*PROMPT, *uncut[:cut]], BUDGET, 60 - cut, prefill_steps, part=True) == uncut


def test_without_h2_a_part_ends_thinking_late_or_early(uncut, monkeypatch):
    """vLLM's own first check, for a part cut 10 tokens into thinking: with the call's budget it thinks 10 tokens past
    the uncut call; with the budget less those 10 (block F's first version) and 5 prefill steps it ends 4 early."""
    from vllm.v1.sample.logits_processor.builtin import ThinkingTokenBudgetLogitsProcessor as P

    monkeypatch.setattr(P, "_init_state_entry", P._init_state_entry.__wrapped__)
    cut, e = S0 + 11, uncut.index(END)
    late = uncut[:cut] + drive([*PROMPT, *uncut[:cut]], BUDGET, 60 - cut, 1, part=True)
    early = uncut[:cut] + drive([*PROMPT, *uncut[:cut]], BUDGET - 10, 60 - cut, 5, part=True)
    assert late.index(END) == e + 10 and early.index(END) == e - 4


def test_spent_budget_forces_one_end(uncut, monkeypatch):
    """A part whose prompt holds the whole budget of thinking: thinking_state forces <channel|> once, at once. vLLM's
    own entry does that only for a budget of 0, and leaves in_think set, so it forces a second one two tokens later."""
    from vllm.v1.sample.logits_processor.builtin import ThinkingTokenBudgetLogitsProcessor as P

    cut = S0 + BUDGET + 1
    ours = drive([*PROMPT, *uncut[:cut]], BUDGET, 6, 1, part=True)
    monkeypatch.setattr(P, "_init_state_entry", P._init_state_entry.__wrapped__)
    vllm0 = drive([*PROMPT, *uncut[:cut]], 0, 6, 1)
    assert ours == uncut[cut:cut + 6] and ours.count(END) == 1
    assert vllm0[0] == vllm0[2] == END and vllm0.count(END) == 2


def test_thinking_state():
    from vllm.v1.sample.logits_processor.builtin import ThinkingTokenBudgetLogitsProcessor as P

    from training.verl_ext.patches.registry import marks

    assert marks(P._init_state_entry) == marks(P.update_state) == ["H2"]
    entry, proc = P._init_state_entry.__wrapped__, processor()
    state = lambda ids, budget: resume.thinking_state(entry(proc, ids, budget))           # noqa: E731
    assert state([1, 4], 8) == entry(proc, [1, 4], 8)                            # not inside thinking: vLLM's
    assert state(None, 8) == entry(proc, None, 8)
    s = state([1, START, 5, 5, 5], 8)                                            # 3 thinking tokens of 8
    assert (s["in_think"], s["in_end"], s["think_count"], s["check_count_down"]) == (True, False, 3, 4)
    s = state([1, START] + [5] * 8, 8)                                           # all 8 spent
    assert (s["in_think"], s["in_end"], s["end_count"], s["check_count_down"]) == (False, True, 0, 8)


@pytest.mark.parametrize("tail", [3, 20, 43])
def test_a_normal_call_keeps_vllms_budget(monkeypatch, tail):
    """A normal call whose prompt ends inside a thinking section (a tool's output holding the marker's text, which
    Gemma's tokenizer reads as <|channel>, `tail` tokens before the prompt's end) gets vLLM's own state: H2 changes
    only its parts (block F close review)."""
    from vllm.v1.sample.logits_processor.builtin import ThinkingTokenBudgetLogitsProcessor as P

    prompt = [*PROMPT, START, *range(5, 5 + tail - 1)]
    ours = drive(prompt, BUDGET, 60, 3)
    monkeypatch.setattr(P, "_init_state_entry", P._init_state_entry.__wrapped__)
    monkeypatch.setattr(P, "update_state", P.update_state.__wrapped__)
    assert ours == drive(prompt, BUDGET, 60, 3)


def test_stitch_and_concat():
    """Log-probs join for either container (FlatLogprobs by its flat lists); one container on one part only raises;
    the finish is the last part's, the cumulative log-prob the sum (None if a part has none)."""
    from vllm.logprobs import FlatLogprobs, Logprob

    def flat(entries):
        f = FlatLogprobs()
        for e in entries:
            f.append({t: Logprob(lp, rank=r) for t, lp, r in e})
        return f

    a = flat([[(5, -0.1, 1), (6, -2.0, 2)], [(7, -0.3, 1)]])
    b = flat([[(8, -0.5, 1), (9, -1.5, 2), (3, -9.0, 3)]])
    whole = flat([[(5, -0.1, 1), (6, -2.0, 2)], [(7, -0.3, 1)], [(8, -0.5, 1), (9, -1.5, 2), (3, -9.0, 3)]])
    got = resume.concat_logprobs(a, b)
    assert [dict(p) for p in got] == [dict(p) for p in whole] and len(got) == 3
    lists = resume.concat_logprobs([{1: Logprob(-0.2)}], [{2: Logprob(-0.4)}])
    assert [list(p) for p in lists] == [[1], [2]]
    assert resume.concat_logprobs(None, None) is None
    with pytest.raises(ValueError, match="one part only"):
        resume.concat_logprobs([{1: Logprob(-0.2)}], None)

    eng = Engine()
    p = chat_params()
    x = eng.output("r", PROMPT, [11, 12], "abort", p)
    y = eng.output("r-part2", PROMPT + [11, 12], [13, STOP], "stop", p)
    y.outputs[0].stop_reason = 106
    s = resume.stitch(x, y)
    assert s is x and s.outputs[0].token_ids == [11, 12, 13, STOP] and s.outputs[0].finish_reason == "stop"
    assert s.outputs[0].stop_reason == 106 and s.prompt_token_ids == PROMPT and s.request_id == "r"
    assert s.outputs[0].cumulative_logprob == pytest.approx(sum(map(logprob_of, [11, 12, 13, STOP])))
    y2 = eng.output("r-part3", PROMPT, [1], "length", p)
    y2.outputs[0].cumulative_logprob = None
    assert resume.stitch(s, y2).outputs[0].cumulative_logprob is None


def test_detokenize_without_a_tokenizer():
    assert resume.detokenize(None, PROMPT, [5, 6], chat_params(), False) == ""
    p = chat_params()
    p.detokenize = False
    assert resume.detokenize(object(), PROMPT, [5, 6], p, False) == ""


@pytest.fixture(scope="module")
def gemma_tokenizer():
    if not (MODEL / "tokenizer.json").exists():
        pytest.skip(f"{MODEL} is not on this machine")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def test_text_of_a_cut_inside_a_character(setup, gemma_tokenizer):
    """With Gemma's tokenizer and vLLM's own detokenizer per request: at a cut inside a multi-byte character the
    parts' texts do not add up (the part primed with half a character starts with prompt text), and the reply's
    text, made again from all the ids, is the uncut call's at every cut."""
    tok = gemma_tokenizer
    prompt = tok.encode("<|turn>user\nhi<turn|>\n<|turn>model\n", add_special_tokens=False)
    script = tok.encode("def f():\n    return '✓ ok 🫠 𝔘𝔫𝔦 ꙮ'  # naïve café\n", add_special_tokens=False) + [106]
    eos = script[-1]
    inside = [i for i in range(1, len(script) - 1) if tok.decode(script[:i]).endswith("�")]
    assert len(inside) >= 5

    def sample(prefix):
        return script[len(prefix) - len(prompt)]

    params = chat_params(max_tokens=len(script) + 5)
    texts, parts_add_up = [], []

    async def go(at):
        eng, srv, client = setup(sample=sample, tokenizer=tok, stop=eos)
        uncut = await last(client.generate(tokens(prompt), params, "chatcmpl-u"))
        cut = await cut_call(eng, srv, client, at, params, prompt=prompt)
        a = resume.detokenize(tok, prompt, script[:at], params, False)
        b = resume.detokenize(tok, prompt + script[:at], script[at:], params, True)
        return uncut, cut, a + b

    for at in inside + [1, 4]:
        uncut, cut, joined = asyncio.run(go(at))
        assert cut.outputs[0].token_ids == script and cut.verl_ext_versions == [[0, at], [1, len(script) - at]]
        texts.append(cut.outputs[0].text == uncut.outputs[0].text)
        parts_add_up.append(joined == uncut.outputs[0].text)
    assert all(texts) and uncut.outputs[0].text == tok.decode(script[:-1], skip_special_tokens=True)
    assert not any(parts_add_up[:len(inside)]) and all(parts_add_up[len(inside):])


def test_h4_reply_carries_the_versions():
    """H4 on a stand-in for vLLM's OpenAIServingChat with its real ChatCompletionResponse: the versions of the call's
    last output go into the reply as `verl_ext` (vLLM's models allow extra fields; the router sends model_dump());
    no versions, or an error reply, leave it as vLLM made it."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionResponse
    from vllm.entrypoints.openai.engine.protocol import UsageInfo

    from training.verl_ext.patches.rollout import report_versions

    class Serving:
        async def chat_completion_full_generator(self, request, result_generator, request_id, model_name, *a, **k):
            async for _ in result_generator:
                pass
            return request

    report_versions(SimpleNamespace(OpenAIServingChat=Serving, ChatCompletionResponse=ChatCompletionResponse))

    async def outputs(versions):
        out = SimpleNamespace()
        if versions is not None:
            out.verl_ext_versions = versions
        yield out

    def call(reply, versions):
        return asyncio.run(Serving().chat_completion_full_generator(reply, outputs(versions), "id", "m", [], None))

    reply = call(ChatCompletionResponse(model="m", choices=[], usage=UsageInfo()), [[0, 3], [1, 2]])
    assert reply.model_dump()["verl_ext"] == {"versions": [[0, 3], [1, 2]]}
    assert "verl_ext" not in call(ChatCompletionResponse(model="m", choices=[], usage=UsageInfo()), None).model_dump()
    error = SimpleNamespace(error="bad")
    assert call(error, [[0, 1]]) is error and not hasattr(error, "verl_ext")


def test_h2_wraps_the_chat_engine_client():
    """H2, part 2, on a stand-in for vLLM's init_app_state, called both ways verl calls it: the chat endpoint's engine
    client becomes ResumingClient (no chat endpoint: nothing). The real one keeps vLLM's signature under H1 and H2
    (verl reads it, vllm_async_server.py)."""
    from verl.workers.rollout.vllm_rollout import vllm_async_server as vas
    from vllm.entrypoints.openai import api_server

    import training.verl_ext  # noqa: F401
    from training.verl_ext.patches.registry import marks
    from training.verl_ext.patches.rollout import resume_chat_calls

    assert inspect.signature(vas.init_app_state) == inspect.signature(api_server.init_app_state)
    assert marks(vas.init_app_state)[:2] == ["H2", "H1"]
    engine = object()

    async def init_app_state(engine_client, state, args, supported_tasks=None):
        state.openai_serving_chat = None if args == "no chat" else SimpleNamespace(engine_client=engine)

    mod = types.SimpleNamespace(init_app_state=init_app_state)
    resume_chat_calls(mod)
    for call in (lambda s: mod.init_app_state(None, s, None, ()), lambda s: mod.init_app_state(None, state=s, args=None)):
        state = SimpleNamespace()
        asyncio.run(call(state))
        assert isinstance(state.openai_serving_chat.engine_client, resume.ResumingClient)
        assert state.openai_serving_chat.engine_client._inner is engine
    state = SimpleNamespace()
    asyncio.run(mod.init_app_state(None, state, "no chat"))
    assert state.openai_serving_chat is None
