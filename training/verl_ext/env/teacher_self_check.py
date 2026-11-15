"""Check 2 (docs/opd.md, 2026-11-15): the teacher scores its own samples through verl's teacher path.

The teacher continues real agent contexts from a finished OPD run (each recorded model request's prompt token ids,
tito.prompt_ids in the tries' requests.jsonl.gz), sampling at temperature 1 with its log-probs. The prompt plus the
teacher's own tokens then go through the path a training step uses:
  verl's teacher sampling params (_get_teacher_sampling_params) -> vLLM prompt log-probs -> verl's
  extract_prompt_logprobs (drops position 0, pads the last) -> verl's no_padding_2_padding (the response slice the
  k1 loss reads).
Both sides are log_softmax of the same logits, so they should agree up to kernel noise. A template, offset or
tokenization bug shows up as a gap; the same comparison shifted one token either way is the "wrong" reference.
Scored twice: all rows in one call (as patch O1 sends a try's rows) and each row alone.
Also: the student's and the teacher's tokenizers are compared (verl passes token ids, never retokenizes).

usage (box, repo root, one free GPU, envs/verl):
    CUDA_VISIBLE_DEVICES=0 envs/verl/bin/python -I training/verl_ext/env/teacher_self_check.py \
        --tries runs/rl/e4b_opd_v1/tries [--rows 24] [--new 256]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from training.verl_ext.env.teacher_check import EXTENSION, engine_args, run  # noqa: E402


def contexts(tries: str, n: int, max_len: int, seed: int = 0) -> list[list[int]]:
    """n recorded prompts (token ids) spread over lengths: sorted by length, every k-th, all below max_len."""
    files = sorted(glob.glob(f"{tries}/step_*/*/requests.jsonl.gz"))
    random.Random(seed).shuffle(files)
    ids = []
    for f in files[:40]:                                                 # 40 tries: ~2,800 requests
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            p = (r.get("tito") or {}).get("prompt_ids")
            if p and len(p) < max_len:
                ids.append(p)
    ids = sorted(ids, key=len)
    step = max(1, len(ids) // n)
    return [ids[i] for i in range(step // 2, len(ids), step)][:n]


def verl_teacher_logprobs(out, num_prompt_logprobs: int, prompt_len: int, resp_len: int) -> list[float]:
    """The teacher log-probs a training step reads for the response tokens, from one vLLM RequestOutput."""
    import torch
    from tensordict import TensorDict
    from verl.workers.rollout.vllm_rollout.utils import extract_prompt_logprobs
    from verl.workers.utils.padding import no_padding_2_padding

    got: dict = {}
    extract_prompt_logprobs(output=out, num_prompt_logprobs=num_prompt_logprobs, result_dict=got)
    values = torch.tensor(got["prompt_logprobs"])                      # (S, 1), as teacher_manager.py
    assert values.shape[0] == prompt_len + resp_len
    data = TensorDict({"prompts": torch.zeros(1, prompt_len, dtype=torch.long),
                       "responses": torch.zeros(1, resp_len, dtype=torch.long),
                       "attention_mask": torch.ones(1, prompt_len + resp_len, dtype=torch.long)}, batch_size=[1])
    return no_padding_2_padding(values, data)[0, :, 0].tolist()


def compare(sampled: list[float], scored: list[float]) -> dict:
    d = [abs(a - b) for a, b in zip(sampled, scored, strict=True)]
    return {"n": len(d), "max": max(d), "mean": sum(d) / len(d), "over_0.1": sum(x > 0.1 for x in d)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e4b_opd_v1")
    ap.add_argument("--tries", required=True)
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--new", type=int, default=256, help="tokens the teacher samples per context")
    ap.add_argument("--student", default="", help="student model dir, for the tokenizer comparison")
    args = ap.parse_args()

    from verl.experimental.teacher_loop.teacher_manager import _get_teacher_sampling_params
    from verl.utils.config import omega_conf_to_dataclass

    from training.verl_ext.tests.test_compose import compose

    cfg = compose([], config_name=args.run)
    dist = omega_conf_to_dataclass(cfg.distillation)
    (_, teacher), = dist.teacher_models.items()
    score_params = _get_teacher_sampling_params(teacher, dist.distillation_loss)
    print("TEACHER_SCORE_PARAMS", json.dumps(score_params), flush=True)
    kw = engine_args(args.run) | {"worker_extension_cls": EXTENSION}
    print("TEACHER_ENGINE", json.dumps(kw), flush=True)

    os.environ.setdefault("VERL_USE_EXTERNAL_MODULES", "training.verl_ext")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams, TokensPrompt

    ctx = contexts(args.tries, args.rows, kw["max_model_len"] - args.new - 8)
    lens = [len(c) for c in ctx]
    print(f"CONTEXTS {len(ctx)} recorded prompts, tokens min {min(lens)} median {statistics.median(lens):.0f} "
          f"max {max(lens)}", flush=True)

    t0 = time.time()
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    print(f"TEACHER_LOADED {time.time() - t0:.0f} s", flush=True)
    if args.student:
        from transformers import AutoTokenizer

        stok = AutoTokenizer.from_pretrained(args.student)
        same = stok.get_vocab() == tok.get_vocab()
        print(f"TOKENIZERS same vocab: {same} (student {len(stok.get_vocab())}, teacher {len(tok.get_vocab())})",
              flush=True)

    # the teacher samples its own continuations (temperature 1, no top-k/top-p: full-softmax log-probs)
    gen = llm.generate([TokensPrompt(prompt_token_ids=list(c)) for c in ctx],
                       SamplingParams(max_tokens=args.new, temperature=1.0, logprobs=0, seed=0))
    rows = []
    for c, g in zip(ctx, gen, strict=True):
        o = g.outputs[0]
        ids = list(o.token_ids)
        if len(ids) < 2:
            continue
        rows.append((c, ids, [o.logprobs[j][t].logprob for j, t in enumerate(ids)]))
    print(f"SAMPLED {len(rows)} continuations, {sum(len(r[1]) for r in rows)} tokens", flush=True)

    sp = SamplingParams(**score_params)
    npl = score_params["prompt_logprobs"]
    seqs = [TokensPrompt(prompt_token_ids=list(c) + ids) for c, ids, _ in rows]
    together = llm.generate(seqs, sp)                                   # one call, as O1 sends a try's rows
    alone = [llm.generate([s], sp)[0] for s in seqs]

    allc, alla, prev, nxt, gaps = [], [], [], [], []
    for (c, ids, sampled), ot, oa in zip(rows, together, alone, strict=True):
        st = verl_teacher_logprobs(ot, npl, len(c), len(ids))
        sa = verl_teacher_logprobs(oa, npl, len(c), len(ids))
        r = compare(sampled, st)
        allc.append(r)
        alla.append(compare(sampled, sa))
        nxt.append(compare(sampled[:-1], st[1:]))     # each token against the score one position later
        prev.append(compare(sampled[1:], st[:-1]))    # each token against the score one position earlier
        gaps.append((len(c), r["mean"], r["max"]))
        print(f"ROW ctx {len(c):6d} new {len(ids):4d}: max {r['max']:.4f} mean {r['mean']:.5f} "
              f"over_0.1 {r['over_0.1']}  mean sampled log-prob {sum(sampled) / len(sampled):.3f}", flush=True)

    def pooled(rs):
        n = sum(r["n"] for r in rs)
        return (max(r["max"] for r in rs), sum(r["mean"] * r["n"] for r in rs) / n, sum(r["over_0.1"] for r in rs), n)

    for name, rs in (("together", allc), ("alone", alla), ("one_later", nxt), ("one_earlier", prev)):
        mx, mean, over, n = pooled(rs)
        print(f"POOLED {name:11s}: {n} tokens, max |sampled - scored| {mx:.4f}, mean {mean:.5f}, "
              f"over 0.1: {over} ({over / n:.2%})", flush=True)
    short = [g for g in gaps if g[0] < statistics.median(lens)]
    long_ = [g for g in gaps if g[0] >= statistics.median(lens)]
    for name, gs in (("shorter half", short), ("longer half", long_)):
        if gs:
            print(f"BY_LENGTH {name}: rows {len(gs)}, mean of row means {sum(g[1] for g in gs) / len(gs):.5f}, "
                  f"max {max(g[2] for g in gs):.4f}", flush=True)
    mx, mean, _, _ = pooled(allc)
    print(f"TEACHER_SELF_CHECK_DONE together max {mx:.4f} mean {mean:.5f}; one off mean "
          f"{pooled(nxt)[1]:.3f} / {pooled(prev)[1]:.3f}", flush=True)


if __name__ == "__main__":
    run(main)
