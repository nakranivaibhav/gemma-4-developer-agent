"""A chat call that a weight push cut off, sent again from where it stopped (patch H2), and the policy version of each
part (H4). docs/async_rl.md 3.3 and phase 5.

In the async modes verl aborts every request in flight before a push (abort_all_requests, which also closes its
admission gate until resume_generation), and vLLM answers each aborted chat call with what it had sampled so far and
finish_reason "abort" (vllm/v1/engine/core.py pause_scheduler). The sync mode never cuts a call: its replay buffer
waits until no prompt is in flight before the step (replay_buffer.py ReplayBuffer.sample, can_select). verl's own
generate() path sends such a call again; our agents talk to vLLM's OpenAI server, which does not. Here the chat
endpoint's engine client does it: an aborted call is sent again once the gate opens (patches/rollout.py), with the
prompt ids plus the ids sampled so far as the new prompt, as exact token ids, and the parts are stitched into one
output before vLLM's chat code parses it. The reply the agent gets is the one an uninterrupted call with these tokens
would get; the capture stays token-exact.

Why the continuation samples what the uninterrupted call would have, given the prefix:
- the same SamplingParams (cloned): temperature, top-k, top-p, the kept-set flag, the log-prob count, the thinking
  budget; max_tokens and min_tokens lose the tokens already sampled;
- the end of thinking is forced at the same token: vLLM's ThinkingTokenBudgetLogitsProcessor
  (v1/sample/logits_processor/builtin.py) forces <channel|> once a call has `thinking_token_budget` thinking tokens,
  those in its prompt included. It looks at the output only at checks: after each one it counts down to where the
  budget would run out, one tick per engine step, prefill steps included, and counts again there. A new request's
  first check waits the whole budget (_init_state_entry), so a part sent again after k thinking tokens would think up
  to k tokens past the uncut call. A smaller budget for the part does not fix it: the prefill steps of a long prompt
  bring the first check forward, and that check then compares against the smaller budget and ends thinking early
  (block F review, 2026-11-10). So the part keeps the call's budget, and H2 sets the first check of a request whose
  prompt ends inside a thinking section where the budget runs out, as the processor does after a check
  (thinking_state); every check counts again, so the end lands on the uncut call's token whatever the prefill steps.
  Only parts marked by `continued` get this: a normal prompt can end inside thinking too (a tool's output holding the
  marker's text). The limit: under vLLM's asynchronous scheduling the newest token is a placeholder at a check, so a
  <channel|> the model writes itself on a check's token can be missed and forced again 2-3 tokens later, depending on
  the prefill steps; vLLM does that to fresh calls too (block F close review: 2 of 400 random cuts at budget 256, each
  with the model closing thinking in the budget's last ~3 tokens). Gemma 4's markers are single tokens, so a cut
  never splits one;
- the reply's text is made again from all the sampled ids, as vLLM's output processor makes it for a call (one
  incremental detokenizer primed with the prompt, the final stop token left out: detokenize). The parts' own texts do
  not add up: a part primed with a prompt that ends inside a multi-byte character starts its text with prompt text
  (tokenizers' DecodeStream; test_abort_resend.py has the case).
Calls this cannot continue exactly are left as they are: more than one sample, streaming, structured outputs (the
grammar state is not in the prompt), stop strings, bad words or repetition detection (checked on a request's own output
only), presence or frequency penalties (counted over its own output only). Our harness sends none of these (its calls:
messages, tools, temperature, top_p, top_k, max_completion_tokens, thinking_token_budget, chat_template_kwargs). Left
as is: a seeded call restarts its random stream. A call cut in the moment between the engine's abort and H2 reading it
after the gate opened again comes back with finish_reason "abort" and its try is left out (rows.py aborted_call); verl
spends seconds between the two.

Each part is sampled under one policy: every push first aborts the calls in flight (checkpoint_engine/base.py
update_weights; the async trainers' on_sample_end), and no call of the chat endpoint reaches the engine while the gate
is closed. A part's version is verl's step counter (vLLMHttpServer.global_steps, set after each push,
vllm_rollout.py update_weights) when the engine admits it. H4 reports the list [[version, tokens], ...] in the reply as
`verl_ext.versions` (one part for a call that cannot be sent again); the proxy records it.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

log = logging.getLogger(__name__)


class Server:
    """verl's vLLMHttpServer in this process (one per rollout replica actor), set when it is built; None elsewhere.
    `parts`: the chat endpoint's engine requests in flight, request id -> the policy version when the engine admitted
    it (None until then). Only these pass the gate in AsyncLLM.add_request: verl's own generate() has its own."""
    obj = None
    parts: dict = {}


def gate_closed(srv) -> bool:
    """verl's admission gate: closed from abort_all_requests to resume_generation."""
    return srv._submission_paused


async def wait_gate(srv) -> None:
    """Returns at once, without suspending, while the gate is open, so the caller's next statement runs before any
    pause can start (the same rule as verl's _park_until_admitted)."""
    while gate_closed(srv):
        await srv._resume_event.wait()


def resumable(params) -> bool:
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    return (isinstance(params, SamplingParams) and params.n == 1 and params.output_kind == RequestOutputKind.FINAL_ONLY
            and params.max_tokens is not None and params.structured_outputs is None and not params.stop
            and not params.bad_words and params.repetition_detection is None and params.presence_penalty == 0
            and params.frequency_penalty == 0)


def thinking_state(state: dict) -> dict:
    """vLLM's thinking budget state for a new request (_init_state_entry's dict), as H2 changes it: a prompt that ends
    inside a thinking section gets its first check where the budget runs out, counting the prompt's thinking tokens,
    as the processor sets its countdown after a check. With the budget spent, the end is forced at once: vLLM's own
    entry does that for a budget of 0 only and leaves in_think set, so it would force a second <channel|> two tokens
    later. Applied to H2's parts only (marked by `continued`): a normal prompt can end inside a thinking section too,
    when a tool's output holds the marker's text, which Gemma's tokenizer reads as the marker (block F close review),
    and there vLLM's own state stays, as on the Kaggle server."""
    if state["in_think"]:
        left = state["thinking_token_budget"] - state["think_count"]
        if left > 0:
            state.update(in_end=False, check_count_down=left - 1)
        else:
            state.update(in_think=False, in_end=True, end_count=0, check_count_down=state["thinking_token_budget"])
    return state


PART = "verl_ext_part"      # extra_args key: marks a part H2 sends, for the budget processor (thinking_state)


def continued(params, n: int):
    """The sampling params of the part that continues a call after its first n sampled tokens, marked as H2's part."""
    p = params.clone()
    p.max_tokens = params.max_tokens - n
    p.min_tokens = max(0, params.min_tokens - n)
    p.extra_args = {**(params.extra_args or {}), PART: True}
    return p


def concat_logprobs(a, b):
    """Two parts' per-token log-prob lists (a plain list or vLLM's FlatLogprobs) as one; `a` is extended in place."""
    from vllm.logprobs import FlatLogprobs

    if a is None and b is None:
        return None
    if a is None or b is None:
        raise ValueError("verl_ext H2: log-probs on one part only")
    if isinstance(a, FlatLogprobs) and isinstance(b, FlatLogprobs):    # its flat lists, offset by a's entries
        off = len(a.logprobs)
        a.start_indices += [i + off for i in b.start_indices]
        a.end_indices += [i + off for i in b.end_indices]
        for name in ("token_ids", "logprobs", "ranks", "decoded_tokens"):
            getattr(a, name).extend(getattr(b, name))
        return a
    for i in range(len(b)):
        a.append(b[i])
    return a


def detokenize(tokenizer, prompt: list[int], ids: list[int], params, stop_terminated: bool) -> str:
    """The text vLLM's output processor makes of a call's sampled ids (v1/engine/output_processor.py): one incremental
    detokenizer per request, primed with the prompt; a call that ended on a stop token leaves it out."""
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer

    if tokenizer is None or not params.detokenize:
        return ""
    request = SimpleNamespace(request_id="verl_ext-H2", prompt_token_ids=list(prompt), prompt_embeds=None,
                              sampling_params=params)
    d = IncrementalDetokenizer.from_new_request(tokenizer, request)
    d.update(list(ids), stop_terminated)
    return d.get_next_output_text(True, False)


def stitch(a, b):
    """RequestOutput `a` (the parts so far) extended by `b` (the next part); `a` keeps its prompt, ids, metrics and
    num_cached_tokens (the first part's; vLLM's chat code reads it only with enable_prompt_tokens_details, off here).
    The text is the parts' texts joined: the caller makes it again (detokenize)."""
    x, y = a.outputs[0], b.outputs[0]
    x.text += y.text
    x.token_ids = [*x.token_ids, *y.token_ids]
    x.logprobs = concat_logprobs(x.logprobs, y.logprobs)
    x.cumulative_logprob = (None if x.cumulative_logprob is None or y.cumulative_logprob is None
                            else x.cumulative_logprob + y.cumulative_logprob)
    x.finish_reason, x.stop_reason = y.finish_reason, y.stop_reason
    a.finished = b.finished
    return a


class ResumingClient:
    """The chat endpoint's engine client: everything is the engine's, except generate() sends each request through
    the gate, sends an aborted call again while the gate is closed (that is, when the abort came from a pause) and
    stitches the parts."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def _gated(self, prompt, params, rid, kwargs):
        """The engine's outputs of one request, which waits at the gate (Server.parts)."""
        Server.parts[rid] = None
        try:
            async for out in self._inner.generate(prompt, params, rid, **kwargs):
                yield out
        finally:
            Server.parts.pop(rid, None)

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        srv = Server.obj
        if srv is None:
            async for out in self._inner.generate(prompt, sampling_params, request_id, **kwargs):
                yield out
            return
        if not resumable(sampling_params):            # one part: its version, as H4 reports for every call
            async for out in self._gated(prompt, sampling_params, request_id, kwargs):
                out.verl_ext_versions = [[Server.parts.get(request_id), len(out.outputs[0].token_ids)]]
                yield out
            return
        from vllm.inputs import TokensPrompt

        merged, versions, params, rid = None, [], sampling_params, request_id
        while True:
            final, version = None, None
            async for out in self._gated(prompt, params, rid, kwargs):
                final, version = out, Server.parts.get(rid)
            if final is None:
                raise RuntimeError(f"verl_ext H2: {rid} ended without an output")
            versions.append([version, len(final.outputs[0].token_ids)])
            merged = final if merged is None else stitch(merged, final)
            done = merged.outputs[0]
            if done.finish_reason != "abort" or not gate_closed(srv):
                break
            n = len(done.token_ids)
            if n >= sampling_params.max_tokens:         # the engine ends such a call with "length" first
                done.finish_reason = "length"
                break
            log.info("verl_ext H2: %s cut off by a pause after %d tokens (part %d); sent again from there",
                     request_id, n, len(versions))
            prompt = TokensPrompt(prompt_token_ids=[*merged.prompt_token_ids, *done.token_ids])
            params = continued(sampling_params, n)
            rid = f"{request_id}-part{len(versions) + 1}"
        if len(versions) > 1:
            done.text = detokenize(self._inner.tokenizer, merged.prompt_token_ids, done.token_ids, sampling_params,
                                   done.finish_reason == "stop")
        merged.verl_ext_versions = versions
        yield merged
