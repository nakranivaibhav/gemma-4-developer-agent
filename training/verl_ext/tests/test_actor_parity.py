"""Phase 1, step 1d (docs/async_rl.md section 9): verl's actor on one GPU scores the frozen slice as run 9's trainer
did.

    VERL_GPU_TESTS=1 VERL_GPU_TESTS_MB=30000 envs/verl/bin/python -m pytest -s training/verl_ext/tests/test_actor_parity.py

~12 min on an RTX 5090, ~20 GB of RAM while loading. VERL_PARITY_SEGMENTS=N scores only the first N segments.
The actor is built the way verl's worker builds it, FSDPEngineWithLMHead(...).initialize() under a one-rank group,
with our patches, on E4B and run 9's step-13 adapter (the slice's adapter_in). It scores the 61 trained segments of
runs/rl/ref/e4b_v9_s0014_g4 (732,249 tokens, the longest 21,114) one at a time:
- Pass 1: run 9's own scorer (training/rl/logprob.py Scorer, built from run 9's config as its trainer builds it, with
  `back`) on the actor's module must reproduce replays/verl_a/logprobs.pt bitwise. That file is the same scorer on the
  same weights in the same env (train_step.py, no FSDP), so a gap is a finding to explain, not a tolerance. Then a
  backward, as run 9's trainer runs one. It is needed: on Gemma 4 a forward with gradients and no backward never frees
  its graph (1.35 GB per 6,800 tokens here). Every decoder layer gets the same shared_kv_states dict, the K/V-storing
  layers put their K and V in it, and non-reentrant checkpointing keeps each layer's non-tensor arguments on an autograd
  node: a loop through C++ that Python's GC cannot see. A backward releases the saved tensors and breaks it. verl never
  runs such a forward (its scoring passes run without gradients), and plain torch checkpointing does not leak.
- Pass 2: the segment as one verl row through verl's own training call, forward_backward_batch (patch T4), with the
  kept sets rebuilt from pass 1's hidden states by run 9's rule (run9_heads). Its final hidden states must equal pass
  1's, and its log-probs those of kept_head_logp called directly on them, bitwise. Against float64 its log-probs must
  be within 1e-4 (fp32 rounding: ~5e-6 on the toy); its gap to run 9, which rounds x = h.W to bf16, is printed.
- Memory: a mid-run step at run 9's max_train_tokens (28,672) through verl's training calls fits the GPU, within
  FSDP2's own copies of our trainer's peak on the same rows (ref/trainer_memory.py writes that number). It needs a
  GPU without a desktop on it (31,000 MB free); on the local RTX 5090 run the rest with -k 'not memory'.
"""
from __future__ import annotations

import json
import os
import time
from functools import partial
from pathlib import Path

import pytest
import torch

from training.verl_ext.tests.actor_rows import K, T, TOP_K, TOP_P, batch
from training.verl_ext.tests.conftest import ROOT

REF = ROOT / "runs/rl/ref/e4b_v9_s0014_g4"
CHUNK = 512                 # run 9's scorer works in chunks of 512 positions (logprob.Scorer default)
pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def run9():
    """Run 9's config, the slice's trained segments and the reference log-probs (one (L - 1,) tensor per segment)."""
    from training.rl import config as C
    from training.rl import train_step
    from training.verl_ext.ref.freeze import check

    assert not check(REF), "the reference changed since it was frozen"
    cfg = C.load(REF / "config.yaml")
    assert (cfg.temperature, cfg.top_k, cfg.top_p) == (T, TOP_K, TOP_P)
    segments = train_step.read_batch(REF / "step/batch.json.gz").segments
    ref = torch.load(REF / "replays/verl_a/logprobs.pt")
    idx = [i for i, s in enumerate(segments) if train_step.trained(s)]
    assert ref["segments"] == idx
    return cfg, [segments[i] for i in idx], ref["logprobs"]


@pytest.fixture(scope="module")
def actor(one_gpu_group):
    """verl's FSDP actor as its worker builds it, with run 9's step-13 adapter, and the loss its worker binds
    (engine_workers.py:683)."""
    import training.verl_ext  # noqa: F401  (our patches, as VERL_USE_EXTERNAL_MODULES applies them in a worker)
    from training.verl_ext.tests.test_compose import compose
    from verl.trainer.ppo.score_centering import score_centering_ppo_loss
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    os.chdir(ROOT)
    adapter = Path(next(iter(json.loads((REF / "manifest.json").read_text())["adapter_in"]))).parent
    cfg = compose([f"actor_rollout_ref.model.lora_adapter_path={adapter}"])
    mc = omega_conf_to_dataclass(cfg.actor_rollout_ref.model)
    ac = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    eng = FSDPEngineWithLMHead(mc, ac.engine, ac.optim, ac.checkpoint)
    eng.initialize()
    return eng, partial(score_centering_ppo_loss, config=ac)


def run9_heads(h, W, seg, cfg):
    """Run 9's kept set for every trained target of `seg`, from final hidden states h (L, d), in verl's head layout.
    As logprob.py _SupportLogp.forward: x = h_src @ W^T in bf16 over 512-position chunks of all L - 1 positions (the
    chunk is the GEMM's shape, so it fixes x's bits), S = select_support on vLLM's logits, and the sampled token added
    when it falls outside S. -> t (n,) the trained positions (t predicts ids[t + 1]), src (n,) the position each is
    scored from, head_ids (n, K) with S first by logit, head_lp (n, K) the sampler's log q over S (vLLM's processed
    log-probs on these hidden states), -inf after."""
    from training.rl import logprob

    ids = torch.tensor(seg["ids"], device="cuda")
    mask = torch.tensor(seg["mask"], device="cuda")
    back = torch.tensor(seg.get("back") or [0] * ids.numel(), device="cuda")
    src = torch.arange(ids.numel() - 1, device="cuda") - back[1:]
    hs = h[src]
    y = ids[1:].masked_fill(mask[1:] == 0, -100)
    t, head_ids, head_lp = [], [], []
    for s in range(0, y.numel(), CHUNK):
        yc = y[s:s + CHUNK]
        rows = (yc >= 0).nonzero().squeeze(1)
        if not rows.numel():
            continue
        z = logprob.vllm_logits(hs[s:s + CHUNK] @ W.T, cfg.temperature, cfg.model.logit_softcap)
        idx, keep, _ = logprob.select_support(z, cfg.top_k, cfg.top_p)
        y0 = yc.clamp_min(0)[:, None]
        added = ~((idx == y0) & keep).any(-1, keepdim=True)
        cand, in_s = torch.cat([idx, y0], 1), torch.cat([keep, added], 1)
        order = in_s.int().argsort(dim=1, descending=True, stable=True)[:, :K]
        lq = z.gather(1, cand).masked_fill(~in_s, float("-inf")).log_softmax(-1)
        t.append(s + rows)
        head_ids.append(cand.gather(1, order)[rows])
        head_lp.append(lq.gather(1, order)[rows])
        assert int(in_s[rows].sum(-1).max()) < K, "a kept set does not fit verl's head with its -inf marker"
    t = torch.cat(t)
    return t, src[t], torch.cat(head_ids), torch.cat(head_lp)


def verl_row(seg, t, head_ids, head_lp) -> dict:
    """The segment as verl's v1 trainer hands one sample to the actor (agent_loop.py:160-190; tests/actor_rows.py
    rollout): the prompt is everything before the first sampled token; a response row that is not trained (tool
    output) keeps the dummy head and is not complete; old_log_probs are vLLM's (bypass mode)."""
    from training.rl import train_step
    from verl.trainer.ppo.score_centering import dummy_rollout_topk

    ids, mask = torch.tensor(seg["ids"]), torch.tensor(seg["mask"])
    L = ids.numel()
    P = int(mask.nonzero()[0])
    topk_ids, topk_lp = dummy_rollout_topk(L, K)
    topk_ids[t.cpu()], topk_lp[t.cpu()] = head_ids.int().cpu(), head_lp.float().cpu()
    complete = torch.ones(L, dtype=torch.bool)
    complete[P - 1:L - 1] = mask[P:] == 1
    adv = train_step.target_adv(seg, device="cpu")                  # index i - 1 = target ids[i]
    adv = torch.full((L - 1,), float(adv)) if not isinstance(adv, torch.Tensor) else adv
    old = torch.tensor([0.0 if v is None else float(v) for v in seg["old_logp"][P:]])
    return dict(prompts=ids[:P], responses=ids[P:], input_ids=ids, attention_mask=torch.ones(L, dtype=torch.long),
                position_ids=torch.arange(L), response_mask=mask[P:], loss_mask=mask[P:].clone(), old_log_probs=old,
                advantages=adv[P - 1:], rollout_topk_ids=topk_ids, rollout_topk_log_probs=topk_lp,
                rollout_support_complete=complete, **({"back": torch.tensor(seg["back"])} if "back" in seg else {}))


def float64_logp(hs, W, head_ids, in_s, cap: float, temperature: float):
    """The same kept-set log-probs in float64, (n, K), -inf off S."""
    r, c = in_s.nonzero(as_tuple=True)
    x = (hs[r].double() * W[head_ids[r, c]].double()).sum(-1)
    table = torch.full(in_s.shape, float("-inf"), dtype=torch.float64, device=hs.device)
    table = table.index_put((r, c), cap * torch.tanh(x / cap) / temperature)
    return table - table.logsumexp(-1, keepdim=True)


def test_actor_as_built(actor):
    """What the patches promise on the GPU: our attention (T2), dropout off (T11), the LoRA in fp32 over a bf16 base
    (T12), the root unit kept gathered between forward and backward and the layers resharded (T15), the per-layer
    embedding table on the CPU (T5), the token embedding, which is the LM head, one plain bf16 copy on the GPU (T16),
    and the actor's GPU memory in expandable segments (T17; conftest's one_gpu_group starts CUDA without
    PYTORCH_CUDA_ALLOC_CONF)."""
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    from training import gemma_lora

    eng, _ = actor
    base = gemma_lora.base_of(eng.module)
    assert base.config._attn_implementation == "flex_swa_f32full"
    assert {m.p for m in eng.module.modules() if isinstance(m, torch.nn.Dropout)} == {0.0}
    text = base.model.language_model
    ple, emb = text.embed_tokens_per_layer.weight, text.embed_tokens.weight
    assert ple.device.type == "cpu" and not isinstance(ple, DTensor)
    assert emb.device.type == "cuda" and not isinstance(emb, DTensor) and emb.dtype == torch.bfloat16
    assert gemma_lora.lm_head_weight(eng.module) is emb and not emb.requires_grad
    params = [p for p in eng.module.parameters() if p is not ple and p is not emb]
    assert all(isinstance(p, DTensor) and p.device.type == "cuda" for p in params)
    assert {p.dtype for p in params if p.requires_grad} == {torch.float32}
    assert {p.dtype for p in params if not p.requires_grad} == {torch.bfloat16}
    units = [m for m in eng.module.modules() if isinstance(m, FSDPModule)]           # the root first
    resharded = [m._get_fsdp_state()._fsdp_param_group.post_forward_mesh_info is not None for m in units]
    assert resharded == [False] + [True] * base.config.get_text_config().num_hidden_layers
    torch.cuda.empty_cache()
    segments = torch.cuda.memory_snapshot()
    assert segments and all(seg["is_expandable"] for seg in segments)
    print(f"\nACTOR {len(units)} FSDP units, {sum(p.requires_grad for p in params)} trainable tensors, "
          f"{torch.cuda.memory_allocated() / 1e9:.2f} GB allocated on the GPU")


def test_scores_like_run9(actor, run9):
    from training import gemma_lora
    from training.rl import logprob, train_step
    from training.verl_ext.ops.kept_scorer import kept_head_logp

    eng, loss_fn = actor
    cfg, segments, ref = run9
    model = eng.module
    cap = cfg.model.logit_softcap
    assert cap == eng.model_config.hf_config.get_text_config().final_logit_softcapping
    score = logprob.Scorer.from_config(model, cfg)           # run 9's scorer, as its trainer builds it
    rows = []
    for k, seg in enumerate(segments[:int(os.environ.get("VERL_PARITY_SEGMENTS", "0")) or None]):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        # pass 1: run 9's scorer on verl's actor, forward and backward as in its trainer's step (train_step.py:336)
        with eng.train_mode(), gemma_lora.sdpa_ctx(), gemma_lora.final_hidden(model) as grab:
            lp, _ = score(seg["ids"], seg["mask"], cfg.temperature, **train_step.score_kw(seg))
            h = grab.pop("h")[0].detach()
            # run 9's kept sets on these hidden states, and what T4 must give on them
            W = gemma_lora.lm_head_weight(model)             # the tied embedding, never sharded (T16)
            t, src, head_ids, head_lp = run9_heads(h, W, seg, cfg)
            in_s = head_lp.isfinite()
            hit = in_s & (head_ids == torch.tensor(seg["ids"], device="cuda")[t + 1][:, None])
            want = kept_head_logp(h[src], W, head_ids, in_s, cap, T)[hit]
            f64 = float64_logp(h[src], W, head_ids, in_s, cap, T)[hit]
            del W
            (lp.sum() * 0.0).backward()                      # frees the graph, as train_step.py:134 (docstring)
        lp = lp.detach().float().cpu()
        # pass 2: verl's training call, with T4
        with eng.train_mode(), gemma_lora.final_hidden(model) as grab:
            out = eng.forward_backward_batch(batch([verl_row(seg, t, head_ids, head_lp)], return_model_output=True),
                                             loss_fn)
        got = out["model_output"]["log_probs"].values()[t]
        r9 = ref[k].cuda()[t]
        rows.append(dict(
            k=k, tokens=len(seg["ids"]), targets=t.numel(), back=int(bool(train_step.score_kw(seg))),
            pass1=torch.equal(lp, ref[k]), pass1_diff=float((lp - ref[k]).abs().max()),
            same_h=torch.equal(grab.pop("h")[0].detach(), h), t4=torch.equal(got, want),
            kept_max=int(in_s.sum(-1).max()), wide=int((in_s.sum(-1) > 1).sum()),
            t4_f64=float((got.double() - f64).abs().max()), r9_f64=float((r9.double() - f64).abs().max()),
            t4_r9_max=float((got - r9).abs().max()), t4_r9_mean=float((got - r9).abs().mean()),
            loss=float(sum(out["loss"])), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
            seconds=round(time.time() - t0, 1)))
        print("PARITY " + json.dumps(rows[-1]), flush=True)
        del h, out, got, want, f64
    print("PARITY_SUMMARY " + json.dumps({
        "segments": len(rows), "targets": sum(r["targets"] for r in rows),
        "wide_targets": sum(r["wide"] for r in rows),
        **{key: sum(r[key] for r in rows) for key in ("pass1", "same_h", "t4")},
        **{key: max(r[key] for r in rows) for key in ("pass1_diff", "t4_f64", "r9_f64", "t4_r9_max", "peak_gb")},
        "seconds": round(sum(r["seconds"] for r in rows), 1)}), flush=True)
    for key in ("pass1", "same_h", "t4"):
        assert all(r[key] for r in rows), (key, [r for r in rows if not r[key]][:3])
    assert max(r["t4_f64"] for r in rows) < 1e-4


@pytest.mark.gpu(mb=31000)
def test_memory_at_max_train_tokens(actor, run9):
    """A mid-run step at run 9's max_train_tokens through verl's training calls, in ref/trainer_memory.py's worst
    case: AdamW's states exist (a first step is taken here), and so do the LoRA gradients (a shorter row earlier in
    the step), when the 28,672-token row runs its forward and backward. It must fit the GPU, and stay within FSDP2's
    own copies of our trainer's peak on the same rows (replays/trainer_memory.json). It steps the optimizer, so it
    stays the last test in this file.

    It needs 31,000 MB free, a GPU without a desktop on it. Our trainer's process holds ~30,100 MiB at this row
    (30.56 GB reserved by PyTorch, ~994 MiB outside it: the CUDA context and loaded kernels). verl's adds FSDP2's
    copies and a one-rank NCCL communicator, which our one-GPU trainer never creates: 544 MiB of GPU memory outside
    PyTorch, the driver's for NCCL 2.27's kernels (NCCL's own buffers are 1.2 MiB; measured 2026-11-09). On the local
    RTX 5090 the desktop holds ~1.8 GB, 30,247 MB is free, and the step ran out of memory with 27.80 GiB allocated
    and 1.49 GiB outside PyTorch."""
    from training import gemma_lora
    from training.verl_ext.ref.trainer_memory import max_row, warmup_row

    eng, loss_fn = actor
    cfg, segments, _ = run9
    ours = json.loads((REF / "replays/trainer_memory.json").read_text())
    model = eng.module

    def verl_batch(seg):
        """The segment as one verl row, its kept sets rebuilt from a forward without gradients, as in pass 2."""
        masks = gemma_lora.attention_masks(model, len(seg["ids"]))
        with torch.no_grad(), eng.train_mode(), gemma_lora.sdpa_ctx(), gemma_lora.final_hidden(model) as grab:
            model(input_ids=torch.tensor([seg["ids"]], device="cuda"), logits_to_keep=1, use_cache=False,
                  **({"attention_mask": masks} if masks else {}))
        t, _, head_ids, head_lp = run9_heads(grab.pop("h")[0], gemma_lora.lm_head_weight(model), seg, cfg)
        return t.numel(), batch([verl_row(seg, t, head_ids, head_lp)])

    row = max_row(segments, cfg.model.max_train_tokens)
    _, warm = verl_batch(warmup_row(segments))
    targets, data = verl_batch(row)
    with eng.train_mode():                                      # step 1, which creates AdamW's states
        eng.forward_backward_batch(warm, loss_fn)
        eng.optimizer_step()
    with eng.train_mode():                                      # step 2: the gradients exist after its first row
        eng.forward_backward_batch(warm, loss_fn)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before, t0 = torch.cuda.memory_allocated(), time.time()
        out = eng.forward_backward_batch(data, loss_fn)
        torch.cuda.synchronize()
    # what the GPU has left while this process holds its peak (the allocator keeps what it reserved)
    headroom = torch.cuda.mem_get_info()[0] - (torch.cuda.max_memory_reserved() - torch.cuda.memory_reserved())
    got = {"tokens": len(row["ids"]), "targets": targets, "loss": float(sum(out["loss"])),
           "seconds": round(time.time() - t0, 1), "before_gb": round(before / 1e9, 2),
           "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
           "headroom_gb": round(headroom / 1e9, 2)}
    print("\nMEMORY " + json.dumps({**got, "trainer": ours}), flush=True)
    assert got["tokens"] == ours["tokens"] == cfg.model.max_train_tokens == 28672
    assert got["targets"] == ours["targets"] and ours["gpu"] == torch.cuda.get_device_name(0)
    # FSDP2's own copies on one rank, which our unwrapped trainer does not hold: one decoder layer gathered for its
    # backward (0.234 GB) and the root unit (0.057 GB, T15); 0.28 GB measured on 2026-11-09. Before T16 the
    # embedding, gathered from the forward to the end of the backward, added 1.34 GB more.
    assert got["peak_allocated_gb"] - ours["peak_allocated_gb"] < 0.35
