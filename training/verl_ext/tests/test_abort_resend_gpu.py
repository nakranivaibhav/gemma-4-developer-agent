"""H2 on vLLM's engine (GPU): a call that verl's pause cuts off is sent again and gives the uncut call's tokens and
text, with the end of thinking forced at the same token.

    VERL_GPU_TESTS=1 envs/verl/bin/python -m pytest training/verl_ext/tests/test_abort_resend_gpu.py -q -s    # ~4 min

vLLM's AsyncLLM runs in this process with the served model, its reasoning markers and its prefill chunk
(config/model/e4b_qat_lora64.yaml: max_num_batched_tokens 2048), so its thinking budget processor is on; eager, no
LoRA, no image or audio inputs. Its engine process is spawned and its worker loads verl's worker extension, as in
verl's replica (a Ray actor, where vLLM always spawns), so verl imports this package there (VERL_USE_EXTERNAL_MODULES)
and H2's change to the budget processor acts where the model runner runs it.
H2's gate wraps add_request in this process; a stand-in for verl's vLLMHttpServer carries verl's own
abort_all_requests (which clears the prefix cache) and resume_generation over the real engine
(test_abort_resend.server).

Greedy calls, each on an empty prefix cache, so the engine computes them the same way every time. The push changes
the version only, not the weights. Per cut, the call's tokens and log-probs are:
- before the cut, the uncut call's (the first part is that call until the abort);
- from the cut on, those of a fresh request of the prompt plus the tokens before the cut with the part's params
  (resume.continued), which is what H2 sends: same tokens, log-probs within SAME;
- against the uncut call, the same tokens, except where the prefill of the prefix and the uncut call's decode differ
  at a near tie (top-2 log-probs within TIE nats), allowed and printed. Their log-probs differ by the rounding of
  prefill against decode, printed only (up to 0.19 nats on the long prompt, 2026-11-10).
Cuts: inside thinking (the budget then forces the end), after thinking, after the first token. Two prompts: a short
question (a part's prefill takes one engine step) and the same question after ~5k tokens of context (three steps: the
case block F's review found, where vLLM's own first budget check would end thinking early, or late with the call's
budget; test_abort_resend.py has both on the CPU). A forced end at the uncut call's token on the long prompt shows
H2's processor change is live in the engine.
"""
from __future__ import annotations

import asyncio
import os
import time

import pytest

from training.verl_ext.ops import resume
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_abort_resend import last, server

pytestmark = pytest.mark.gpu(mb=17000)     # 0.50 of the GPU, as the sync topology's replica
MODEL = ROOT / "data/external/models/gemma-4-e4b-it-qat-w4a16-ct"
BUDGET, MAX_TOKENS, TIE, SAME = 32, 112, 0.1, 1e-3
START, END = 100, 101                     # <|channel>, <channel|>
CHUNK = 2048                              # max_num_batched_tokens, the served model's
EXTENSION = "verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension"   # verl's, vllm_async_server.py
QUESTION = ("A train leaves at 9:40 and arrives at 13:05. It stops twice for 12 minutes each. What is its average "
            "speed over the 214 km while moving? Think it through carefully before answering.")
CONTEXT = "".join(f"Station {i}: {i * 7 % 113} km from the depot, opened in {1900 + i % 120}, platform {i % 9}.\n"
                  for i in range(190))


@pytest.fixture(scope="module")
def rig():
    """(event loop, engine, {prompt name: prompt ids}): one loop for the module, as vLLM's output handler lives on the
    loop it started on."""
    if not (MODEL / "config.json").exists():
        pytest.skip(f"{MODEL} is not on this machine")
    path = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = {"PYTHONPATH": os.pathsep.join(dict.fromkeys([str(ROOT), *path])),
           "VERL_USE_EXTERNAL_MODULES": "training.verl_ext", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    import training.verl_ext  # noqa: F401  (H2's gate on AsyncLLM.add_request)
    from vllm.config.reasoning import ReasoningConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from training.verl_ext.patches.registry import marks

    assert marks(AsyncLLM.add_request) == ["H2"]
    loop = asyncio.new_event_loop()
    args = AsyncEngineArgs(model=str(MODEL), max_model_len=8192, gpu_memory_utilization=0.5, enforce_eager=True,
                           max_num_seqs=4, max_num_batched_tokens=CHUNK, seed=0, reasoning_parser="gemma4",
                           limit_mm_per_prompt={"image": 0, "audio": 0}, worker_extension_cls=EXTENSION,
                           reasoning_config=ReasoningConfig(reasoning_start_str="<|channel>",
                                                            reasoning_end_str="<channel|>"))

    async def start():
        return AsyncLLM.from_engine_args(args)

    engine = loop.run_until_complete(start())
    tok = engine.tokenizer

    def ids(text):
        return tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                                  enable_thinking=True, tokenize=False), add_special_tokens=False)

    prompts = {"short": ids(QUESTION), "long": ids(f"Context:\n{CONTEXT}\nQuestion: {QUESTION}")}
    assert len(prompts["short"]) < CHUNK < 2 * CHUNK < len(prompts["long"]) < 8192 - MAX_TOKENS
    yield loop, engine, prompts
    resume.Server.obj, resume.Server.parts = None, {}
    engine.shutdown()
    loop.run_until_complete(asyncio.sleep(0.1))       # lets the output handler see its cancel
    loop.close()
    for k, v in saved.items():
        os.environ.pop(k, None) if v is None else os.environ.update({k: v})


def params():
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    return SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, thinking_token_budget=BUDGET, logprobs=2,
                          output_kind=RequestOutputKind.FINAL_ONLY)


def sampled_so_far(engine, rid: str) -> int:
    """Output tokens of the request vLLM runs for external id `rid` (its own id adds a suffix), 0 if none."""
    for st in list(engine.output_processor.request_states.values()):
        if st.external_req_id == rid:
            return st.detokenizer.num_output_tokens()
    return 0


async def call(engine, prompt, rid, cut_at=None):
    """One greedy call through H2's client; cut_at: verl's pause once the engine has sampled that many tokens, then
    the push (version 1) and verl's resume. -> the reply."""
    from vllm.inputs import TokensPrompt

    await engine.reset_prefix_cache()
    srv = server(engine)
    resume.Server.obj, resume.Server.parts = srv, {}
    client = resume.ResumingClient(engine)
    task = asyncio.create_task(last(client.generate(TokensPrompt(prompt_token_ids=prompt), params(), rid)))
    if cut_at is not None:
        end = time.monotonic() + 120
        while sampled_so_far(engine, rid) < cut_at and not task.done():
            assert time.monotonic() < end, "no tokens"
            await asyncio.sleep(0.001)
        await srv.abort_all_requests()
        srv.global_steps = 1
        await srv.resume_generation()
    out = await task
    assert resume.Server.parts == {} and srv._admitting == 0
    return out


async def fresh(engine, prompt, prefix, rid):
    """A new request of prompt + prefix with the params of the part H2 sends after len(prefix) tokens."""
    from vllm.inputs import TokensPrompt

    await engine.reset_prefix_cache()
    return await last(engine.generate(TokensPrompt(prompt_token_ids=prompt + prefix),
                                      resume.continued(params(), len(prefix)), rid))


def gap(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def sampled_logprobs(out) -> list[float]:
    o = out.outputs[0]
    return [pos[t].logprob for pos, t in zip(o.logprobs, o.token_ids)]


def margins(out) -> list[float]:
    """Per sampled token, its log-prob minus the second best's (logprobs=2)."""
    got = []
    for pos in out.outputs[0].logprobs:
        lps = sorted((lp.logprob for lp in pos.values()), reverse=True)
        got.append(lps[0] - lps[1] if len(lps) > 1 else float("inf"))
    return got


def first_difference(a, b) -> int | None:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


@pytest.fixture(scope="module")
def uncut(rig):
    """{prompt name: the uncut call's reply}."""
    loop, engine, prompts = rig
    got = {}
    for name, prompt in prompts.items():
        out = loop.run_until_complete(call(engine, prompt, f"chatcmpl-uncut-{name}"))
        ids = list(out.outputs[0].token_ids)
        assert START in ids and END in ids, ids[:40]
        s, e = ids.index(START), ids.index(END)
        print(f"\nUNCUT {name}: prompt {len(prompt)} tokens, {len(ids)} sampled, <|channel> at {s}, <channel|> at {e}, "
              f"finish {out.outputs[0].finish_reason}")
        assert e == s + BUDGET + 1, "the uncut call must think past the budget, so the processor forces the end"
        got[name] = out
    return got


@pytest.mark.parametrize("name, where", [("short", "inside_thinking"), ("short", "after_thinking"),
                                         ("short", "first_token"), ("long", "inside_thinking"),
                                         ("long", "first_token")])
def test_cut_call_gives_the_uncut_tokens(rig, uncut, name, where):
    loop, engine, prompts = rig
    ref = uncut[name]
    u = ref.outputs[0]
    s, e = list(u.token_ids).index(START), list(u.token_ids).index(END)
    after = e + max(1, min(12, (len(u.token_ids) - e) // 2))
    at = {"inside_thinking": s + BUDGET // 3, "after_thinking": after, "first_token": 1}[where]
    out = loop.run_until_complete(call(engine, prompts[name], f"chatcmpl-{name}-{where}", cut_at=at))
    c = out.outputs[0]
    k = out.verl_ext_versions[0][1]
    assert out.verl_ext_versions == [[0, k], [1, len(c.token_ids) - k]] and k >= at
    ids, lps = list(c.token_ids), sampled_logprobs(out)
    ctl = loop.run_until_complete(fresh(engine, prompts[name], ids[:k], f"chatcmpl-{name}-{where}-fresh"))
    steps = -(-(len(prompts[name]) + k) // CHUNK)
    d = first_difference(ids, list(u.token_ids))
    n = len(ids) if d is None else d                  # the tokens the uncut call shares
    print(f"\n{name} {where}: cut at {k} (asked {at}), the part's prefill {steps} step(s), first difference from the "
          f"uncut call {d}, log-prob gap from the cut on: {gap(lps[k:], sampled_logprobs(ctl)):.2e} to the fresh "
          f"request, {gap(lps[k:n], sampled_logprobs(ref)[k:n]):.4f} to the uncut call (before {n})")
    assert ids[:k] == list(u.token_ids)[:k] and gap(lps[:k], sampled_logprobs(ref)[:k]) <= SAME
    assert ids[k:] == list(ctl.outputs[0].token_ids) and gap(lps[k:], sampled_logprobs(ctl)) <= SAME
    assert c.finish_reason == ctl.outputs[0].finish_reason
    if d is None:
        assert c.text == u.text and c.finish_reason == u.finish_reason
    else:
        assert d >= k and margins(ref)[d] < TIE, f"a difference at {d} that is not a near tie: H2 sent it wrong"
    if where == "inside_thinking" and (d is None or d > e):
        assert ids.index(END) == e    # the end of thinking forced at the uncut call's token
