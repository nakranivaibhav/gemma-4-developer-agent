"""Top log-probs that end at the first token outside the kept set S (patch V5, docs/async_rl.md 2.2).

A request for K top log-probs gets, per sampled position, the sampled token and then the K tokens of highest
log-prob, in order (torch.topk, vllm/v1/sample/sampler.py:235-246). With processed log-probs a token outside S has
log-prob -inf, so every entry after the first -inf is -inf too: tokens of probability 0, in no meaningful order. The
trainer needs S and that first -inf, which proves S is complete (2.2). vLLM's front end still decodes each of the
K + 1 tokens on its own and builds one JSON object for each (vllm/v1/engine/logprobs.py:96,
vllm/entrypoints/openai/chat_completion/serving.py:1655-1677). On run 9's server (phase 2, docs/async_rl.md 2.2) K = 65
cost 45.5-52.8% of the output tokens per second, server plus a Python client; with the cut, 2.7% at 32 requests in
flight, and at 200 a change within the run-to-run drift (0.4%, one repeat).

A request with `vllm_xargs: {FLAG: 1}` gets each position's list cut after its first -inf: |S| + 2 ids are decoded
(the sampled column, S, the first -inf) and |S| + 1 entries sent (the per-position dict holds the sampled id once);
mean |S| was 1.99 on run 9's step-14 calls (phase 2) and 1.865 in run 9's training metrics. Only the values 1 and true
turn the cut on (vllm_xargs also takes strings, and "0" would be truthy). A list with no -inf stays whole. That happens at a <channel|>
the thinking budget forced (logit 1e9) in a batch of 8 or more rows: vLLM's Triton top-k/top-p masks nothing there,
and the other tokens get finite log-probs near -1.4e9, probability 0, written as -9999 (13 of 232,522 positions in
phase 2). The entries before the cut are decoded as before: vLLM's repair of a partial UTF-8 token reads only the
entry before it and the previous position. Requests without the flag are untouched, and so is verl's own generate
path, which reads exactly K + 1 entries per position (verl/workers/rollout/utils.py:254).

No verl or repo imports: ref/vllm_v5.py loads this file into run 9's server, to measure it.
"""
from __future__ import annotations

import numpy as np

FLAG = "top_logprobs_stop_at_neg_inf"   # the request's vllm_xargs key; vLLM hands it on as SamplingParams.extra_args


def end(row: np.ndarray) -> int:
    """How many of one position's entries to keep: up to and including the first -inf after the sampled token, which
    is column 0."""
    off = np.flatnonzero(np.isneginf(row[1:]))
    return int(off[0]) + 2 if off.size else len(row)


def cut(lists):
    """vLLM's LogprobsLists with each position's ids and log-probs cut after the first -inf. The rows become 1-D arrays
    of their own lengths (views, nothing copied); vLLM's LogprobsProcessor reads them row by row."""
    ends = [end(row) for row in lists.logprobs]
    return lists._replace(logprob_token_ids=[r[:e] for r, e in zip(lists.logprob_token_ids, ends)],
                          logprobs=[r[:e] for r, e in zip(lists.logprobs, ends)])


def install(mod, mark=lambda new, old: new) -> None:
    """Cut the lists of flagged requests in vLLM's LogprobsProcessor. `mod` is vllm.v1.engine.logprobs; `mark(new,
    old)` tags each replacement (patch V5 passes the registry's mark)."""
    cls = mod.LogprobsProcessor
    new_request, update = cls.from_new_request.__func__, cls._update_sample_logprobs

    def from_new_request(cls, tokenizer, request):
        processor = new_request(cls, tokenizer, request)
        processor.stop_at_neg_inf = (request.sampling_params.extra_args or {}).get(FLAG) in (1, True)
        return processor

    def _update_sample_logprobs(self, logprobs_lists):
        return update(self, cut(logprobs_lists) if getattr(self, "stop_at_neg_inf", False) else logprobs_lists)

    cls.from_new_request = classmethod(mark(from_new_request, new_request))
    cls._update_sample_logprobs = mark(_update_sample_logprobs, update)
