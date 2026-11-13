"""GPU tests (RL_GPU_TESTS=1). The real E2B policy (int4 unpacked + e2b_sft_v1 adapter) is loaded once.
Data: runs/tito_smoke1 (4 real TITO tries of one tune task under that adapter; local, not in the repo)."""
import gzip
from types import SimpleNamespace
import json
from collections import defaultdict

import pytest
import torch

from training.rl.tests.conftest import ROOT

pytestmark = pytest.mark.gpu
CAPTURE = ROOT / "runs/tito_smoke1/requests.jsonl.gz"
ADAPTER = ROOT / "runs/sft/e2b_v1/adapter"


def test_liger_per_token_logprob_and_gradient_match_hand():
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    torch.manual_seed(0)
    T, H, V, cap, temp = 300, 64, 5000, 30.0, 0.7
    h = (torch.randn(T, H, device="cuda") * 3).requires_grad_()
    W = torch.randn(V, H, device="cuda")
    y = torch.randint(0, V, (T,), device="cuda")
    y[::7] = -100
    w = torch.randn(T, device="cuda")                       # per-token weights, like A*ratio terms
    keep = y != -100
    lp_hand = torch.log_softmax(cap * torch.tanh(h @ W.T / cap) / temp, -1).gather(-1, y.clamp(min=0)[:, None])[:, 0]
    lp_hand = lp_hand * keep
    g_hand, = torch.autograd.grad((w * lp_hand).sum(), h)
    lp_lig = -LigerFusedLinearCrossEntropyLoss(softcap=cap / temp, reduction="none")(W, h / temp, y)
    g_lig, = torch.autograd.grad((w * lp_lig).sum(), h)
    assert torch.allclose(lp_lig, lp_hand, atol=1e-4)
    assert torch.allclose(g_lig, g_hand, atol=1e-4)


def test_vllm_masks_and_sampler_on_cuda():
    """vLLM's own CUDA paths (envs/harness): the sampler draws the same ids with raw and processed logprobs from the
    same logits and seeds (also through the Triton kernel, batches >= 8); the keep mask equals vLLM's PyTorch path up
    to the documented tie rule; against the Triton kernel it differs only on rows with exact ties at the k-th logit,
    and there it is a superset. Placed before the module-scoped policy loads: the subprocess needs GPU memory."""
    import subprocess
    py = ROOT / "envs/harness/bin/python"
    if not py.exists():
        pytest.skip("envs/harness missing")
    out = subprocess.run([str(py), "-I", str(ROOT / "training/rl/tests/vllm_keep_check.py"), "--cuda"], cwd=ROOT,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    res = {r["impl"]: r for r in (json.loads(x) for x in out.stdout.splitlines() if x.startswith("{"))}
    print("\n" + "\n".join(json.dumps(r) for r in res.values()))
    assert res["sampler_cuda"]["same_ids"] == res["sampler_cuda"]["rows"]
    assert res["sampler_cuda"]["processed_is_log_softmax_of_kept"]
    sf = res["sampler_forward_cuda"]                      # whole Sampler.forward, seeded and unseeded, batch 4-48
    assert sf["same_ids"] == sf["rows"] and sf["processed_is_log_softmax_of_kept"]
    assert res["pytorch_cuda"]["mismatch"] == 0
    t = res["triton_cuda"]
    assert t["mismatch"] == t.get("mismatch_ours_superset", 0) and set(t.get("mismatch_by_case", {})) <= {"bf16_ties"}


@pytest.fixture(scope="module")
def policy():
    from types import SimpleNamespace

    from training.rl import train_step
    from training.rl.logprob import Scorer
    cfg = SimpleNamespace(model=SimpleNamespace(model_dir="data/external/models/gemma-4-e2b-it-qat-w4a16-ct",
                                                offload_ple=False, attention="sdpa"))
    model = train_step.load_policy(cfg, ADAPTER)
    yield model, Scorer(model, 30.0)
    del model
    torch.cuda.empty_cache()


def tries():
    rows = sorted((json.loads(line) for line in gzip.open(CAPTURE, "rt")), key=lambda r: r["utc"])

    def key(r):                      # tito_smoke1 predates the rollout tag: group by the first tool call id
        a = [m for m in r["request"]["messages"] if m["role"] == "assistant" and m.get("tool_calls")]
        if a:
            return a[0]["tool_calls"][0]["id"]
        tc = r["response"]["choices"][0]["message"].get("tool_calls")
        return tc[0]["id"] if tc else f"single_{r['utc']}"
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r["tito"])
    return list(out.values())


def spliced_segments():
    from transformers import AutoTokenizer

    from training.rl import batch, segments
    nl, ch = batch.tokenizer_ids(AutoTokenizer.from_pretrained(ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct"))
    return [s for calls in tries() for s in segments.split(calls, nl, ch)]


def test_scorer_matches_fp32_reference_and_model_alignment(policy):
    """Shift, softcap and temperature on a real segment prefix. Reference: the same final hidden state through the
    LM head in fp32 (cap * tanh(z / cap) / T). The model's own logits are bf16 (a logit near 20 is rounded to 1/8),
    so they only check the alignment, loosely."""
    from training import gemma_lora
    model, score = policy
    s = min(spliced_segments(), key=len)
    n = 3000
    ids, mask = s.ids[:n], s.mask[:n]
    if sum(mask[1:]) == 0:
        mask = [0] + [1] * (n - 1)
    with torch.no_grad():
        lp07, raw = score(ids, mask, 0.7, raw=True)
        with gemma_lora.final_hidden(model) as grab, gemma_lora.sdpa_ctx():
            logits_bf16 = model(input_ids=torch.tensor([ids], device="cuda")).logits[0, :-1].float()
        h = grab["h"][0, :-1].float()
        z = h @ gemma_lora.lm_head_weight(model).float().T
        capped = 30.0 * torch.tanh(z / 30.0)
    y = torch.tensor(ids[1:], device="cuda")
    m = torch.tensor(mask[1:], device="cuda").bool()

    def pick(lg, t):
        return torch.log_softmax(lg / t, -1).gather(-1, y[:, None])[:, 0]
    d07, d1 = (lp07 - pick(capped, 0.7))[m].abs(), (raw - pick(capped, 1.0))[m].abs()
    dm = (lp07 - pick(logits_bf16, 0.7))[m].abs()
    print(f"\nscorer vs fp32 ref: T=0.7 mean|d| {d07.mean():.2e} max {d07.max():.2e}; T=1 mean|d| {d1.mean():.2e}"
          f" | vs bf16 model logits T=0.7 mean|d| {dm.mean():.2e}")
    # measured 2026-10-26: 1.2e-2 / 8.4e-3 (liger rounds each logit chunk to bf16, as vLLM's LM head does);
    # HF's own bf16 logits + bf16 softcap: 3.3e-2. The error is rounding, so it must also be unbiased.
    assert d07.mean() < 2e-2 and d1.mean() < 2e-2
    assert d07.mean() < dm.mean()
    assert abs((lp07 - pick(capped, 0.7))[m].mean()) < 3e-3
    assert torch.all(lp07[~m] == 0)
    shifted = (lp07[1:] - pick(capped, 0.7)[:-1])[m[1:]].abs().mean()
    assert shifted > 10 * d07.mean()                    # an off-by-one comparison is far off


def test_drift_of_the_newline_splice(policy, tmp_path):
    """Trainer (T=1) vs vLLM raw logprobs on the spliced segment with the most calls: first call (no spliced token
    in its history) vs later calls (1+ spliced newlines). Records the numbers; fails only on a gross gap."""
    _, score = policy
    seg = max((s for s in spliced_segments() if len(s.calls) > 1), key=lambda s: len(s.calls))
    with torch.no_grad():
        _, raw = score(seg.ids, seg.mask, 1.0, raw=True)
    first, later = [], []
    for i in range(1, len(seg.ids)):
        if seg.mask[i]:
            d = raw[i - 1].item() - seg.old_logp[i]
            (first if seg.call_of[i] == seg.calls[0] else later).append(d)
    f, lt = torch.tensor(first), torch.tensor(later)
    rep = {"tokens": len(seg.ids), "calls": len(seg.calls), "swaps": seg.n_swaps,
           "first": {"n": len(first), "mean": f.mean().item(), "mean_abs": f.abs().mean().item(),
                     "p99_abs": f.abs().quantile(0.99).item()},
           "later": {"n": len(later), "mean": lt.mean().item(), "mean_abs": lt.abs().mean().item(),
                     "p99_abs": lt.abs().quantile(0.99).item()}}
    (tmp_path / "drift.json").write_text(json.dumps(rep, indent=1))     # never into a run dir
    print("\ndrift:", json.dumps(rep))
    assert rep["first"]["mean_abs"] < 0.1 and rep["later"]["mean_abs"] < 0.1


def test_one_update_on_a_32k_segment_fits(policy):
    from types import SimpleNamespace

    from training import gemma_lora
    from training.rl.batch import Batch
    from training.rl.train_step import train_batch
    model, score = policy
    base = max(spliced_segments(), key=len)
    ids = (base.ids * (32_700 // len(base.ids) + 1))[:32_700]
    mask = [0] * 24_000 + [1] * 8_700
    b = Batch("x", 1, 8700, [{"rollout_id": "a", "adv": 1.0, "ids": ids, "mask": mask, "old_logp": [None] * 32_700}])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0)                 # lr 0: the module-scoped policy stays unchanged
    algo = SimpleNamespace(policy_loss="vanilla", loss_agg_mode="seq-mean-token-sum-norm", loss_scale_factor=4096.0,
                           clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=3.0, ppo_epochs=1)
    torch.cuda.reset_peak_memory_stats()
    with gemma_lora.sdpa_ctx():
        out = train_batch(score, params, opt, b, algo, 0.7, 1.0, log_mismatch=False)
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"\n32.7k-token segment: peak {peak:.1f} GB, grad norm {out['epochs'][0]['grad_norm']:.3f}, "
          f"{out['epochs'][0]['seconds']} s")
    assert out["epochs"][0]["grad_norm"] > 0 and peak < 31.0
    opt.zero_grad(set_to_none=True)


def test_kl_reference_adapter_on_the_real_policy(policy):
    """RefScorer with the SFT adapter as "ref" on the real E2B policy: train mode and the 410 trainable tensors
    survive, step-0 KL is exactly 0, a policy-only nudge moves the KL off 0 and leaves the reference unchanged, and a
    backward on a 4k-token segment stays checkpointed (2026-10-30: in eval mode a 2.4k segment peaked at 25.6 GB)."""
    from training import gemma_lora
    from training.rl import losses
    from training.rl.train_step import RefScorer
    from verl.trainer.ppo.core_algos import kl_penalty
    model, score = policy
    before = {n for n, p in model.named_parameters() if p.requires_grad}
    ref = RefScorer(model, score, ADAPTER)
    assert model.training and {n for n, p in model.named_parameters() if p.requires_grad} == before
    s = min((x for x in spliced_segments() if len(x.ids) >= 4000), key=len)
    sd = {"ids": s.ids[-4000:], "mask": s.mask[-4000:]}   # the tail: a segment's first 4k is all prompt, no targets
    m = torch.tensor(sd["mask"][1:], device="cuda").bool()
    with torch.no_grad(), gemma_lora.sdpa_ctx():
        r0, = ref([sd], 0.7)
        p0, _ = score(sd["ids"], sd["mask"], 0.7)
    assert torch.equal(r0, p0)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() / 1e9
    with gemma_lora.sdpa_ctx():
        lp, _ = score(sd["ids"], sd["mask"], 0.7)
        cfg = losses.make_config(SimpleNamespace(policy_loss="vanilla", loss_agg_mode="seq-mean-token-sum-norm",
                                                 loss_scale_factor=4096.0, clip_ratio_low=0.2, clip_ratio_high=0.2,
                                                 clip_ratio_c=3.0), 1, int(m.sum()))
        losses.kl_segment_loss(lp, r0, m, cfg)[0].backward()
    extra = torch.cuda.max_memory_allocated() / 1e9 - base
    model.zero_grad(set_to_none=True)
    print(f"\n4k-token KL backward: +{extra:.1f} GB over {base:.1f} GB allocated")
    assert extra < 6.0
    nudged = {}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".default." in n and "lora_B" in n:
                nudged[n] = p.detach().clone()
                p.mul_(1.2)
    try:
        with torch.no_grad(), gemma_lora.sdpa_ctx():
            r1, = ref([sd], 0.7)
            p1, _ = score(sd["ids"], sd["mask"], 0.7)
        kl = kl_penalty(p1[m], r1[m], "k3").mean().item()
        print(f"nudged policy: mean KL {kl:.3e}")
        assert torch.equal(r1, r0) and kl > 1e-4
    finally:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in nudged:
                    p.copy_(nudged[n])
    assert {n for n, p in model.named_parameters() if p.requires_grad} == before


# ------------------------------------------------------------------ score_support topk_topp (2026-11-03)
BATCH_V5 = ROOT / "runs/rl/e2b_v5/step_0000/batch.json.gz"     # real RL segments (local, not in the repo)


def real_segment(n=3000):
    """The last n tokens of the shortest real RL segment of e2b_v5 step 0 (the tail holds the sampled targets)."""
    from training.rl.train_step import read_batch
    if not BATCH_V5.exists():
        pytest.skip(f"{BATCH_V5} not present")
    s = min(read_batch(BATCH_V5).segments, key=lambda x: len(x["ids"]))
    ids, mask = s["ids"][-n:], s["mask"][-n:]
    assert sum(mask[1:]) > 100
    return ids, mask


def dense_support(h, W, y, cap, T, k, p, chunk):
    """Reference for the support mode: per chunk the full logits from the same bf16 matmul x = h W^T, S by the keep
    rule on vLLM's chain (vllm_logits) over a fully sorted row (sort, not topk), S + y, then a dense log_softmax of the
    fp32 logits (cap/T) tanh(x/cap) over S; also the full-vocabulary log-softmax of those same logits."""
    from training.rl.logprob import support_keep, vllm_logits
    out, outside, full = [], [], []
    for s in range(0, h.shape[0], chunk):
        x = h[s:s + chunk] @ W.T
        vals, idx = vllm_logits(x, T, cap).sort(-1, descending=True)
        keep = torch.zeros_like(vals, dtype=torch.bool).scatter_(1, idx, support_keep(vals, k, p))
        z = (cap / T) * torch.tanh(x.float() / cap)
        yc = y[s:s + chunk].clamp_min(0)
        outside.append(~keep.gather(1, yc[:, None])[:, 0])
        keep.scatter_(1, yc[:, None], True)
        out.append(torch.log_softmax(z.masked_fill(~keep, float("-inf")), -1).gather(1, yc[:, None])[:, 0])
        full.append(torch.log_softmax(z, -1).gather(1, yc[:, None])[:, 0])
    v = (y >= 0).float()
    return torch.cat(out) * v, torch.cat(outside) & (y >= 0), torch.cat(full) * v


def hidden(model, ids):
    from training import gemma_lora
    with gemma_lora.final_hidden(model) as grab:
        model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1)
    W = gemma_lora.lm_head_weight(model)
    return grab["h"][0, :-1].to(W.dtype), W


def test_support_mode_equals_dense_on_a_real_segment_and_is_at_least_full(policy):
    """On a real segment with the real model: support mode = a dense full-logits computation of log pi_S(y), and
    support log-prob >= the full-vocabulary log-prob of the same logits (renormalising over fewer tokens can only
    raise it; the gap is -log Z_S). Liger's full mode rounds (h/T) W^T in bf16, support mode h W^T (vLLM's): their
    difference is printed, not bounded here."""
    from training import gemma_lora
    from training.rl.logprob import Scorer
    model, full = policy
    ids, mask = real_segment()
    sup = Scorer(model, 30.0, "topk_topp", 64, 0.95)
    with torch.no_grad(), gemma_lora.sdpa_ctx():
        lp_s, _ = sup(ids, mask, 0.7)
        st = sup.last
        lp_liger, _ = full(ids, mask, 0.7)
        h, W = hidden(model, ids)
        assert not W.requires_grad                                  # the support path needs a frozen LM head
        y = torch.tensor(ids[1:], device="cuda").masked_fill(torch.tensor(mask[1:], device="cuda") == 0, -100)
        ref, ref_out, lp_f = dense_support(h, W, y, 30.0, 0.7, 64, 0.95, sup.chunk)
    m = y >= 0
    d = (lp_s - ref)[m].abs()
    gap = (lp_s - lp_f)[m]
    lig = (lp_s - lp_liger)[m]
    inside = ~st["outside"][m].bool()
    print(f"\nsupport vs dense: mean|d| {d.mean():.2e} max {d.max():.2e}; support - full (same x): mean "
          f"{gap.mean():.4f} min {gap.min():.2e}; support - liger: mean {lig.mean():.4f} min {lig.min():.2e}; "
          f"outside {st['outside'][m].mean():.4f}; log Z mean {st['log_z'][m].mean():.4f}; |S| mean "
          f"{st['size'][m].mean():.2f}, |S|=1 {(st['size'][m] == 1).float().mean():.3f}; H_S {st['ent_s'][m].mean():.3f} "
          f"H_full {st['ent_full'][m].mean():.3f}")
    assert d.max() < 1e-4
    assert torch.equal(st["outside"][m].bool(), ref_out[m])
    assert (lp_s[~m] == 0).all()
    assert gap.min() > -1e-5                                        # cannot be negative: fewer tokens, same logits
    assert torch.allclose(gap[inside], -st["log_z"][m][inside], atol=1e-5)


def test_support_mode_over_the_whole_vocabulary_equals_liger(policy):
    """top_k = vocabulary, top_p = 1: S is everything, so support mode must give liger's full-softmax log-probs. At
    T = 1 both round the same bf16 matmul h W^T; at T = 0.7 liger rounds (h/T) W^T instead (printed only)."""
    from training.rl.logprob import Scorer
    model, full = policy
    ids, mask = real_segment(600)
    sup = Scorer(model, 30.0, "topk_topp", 262144, 1.0, chunk=128)
    m = torch.tensor(mask[1:], device="cuda").bool()
    res = {}
    with torch.no_grad():
        for T in (1.0, 0.7):
            lp_s, _ = sup(ids, mask, T)
            lp_f, _ = full(ids, mask, T)
            res[T] = (lp_s - lp_f)[m].abs()
    print(f"\nsupport(k=V, p=1) vs liger: T 1: mean|d| {res[1.0].mean():.2e} max {res[1.0].max():.2e}; "
          f"T 0.7: mean|d| {res[0.7].mean():.2e} max {res[0.7].max():.2e}")
    assert res[1.0].max() < 1e-4


def test_support_mode_gradient_on_a_real_segment(policy):
    """The analytic backward on the real model: d/dh (h a leaf) against fp32 autograd of the same log pi_S (value
    from the same bf16 matmul, gradient through an fp32 matmul), and the LoRA gradients of a whole backward through
    the model against the same reference driven through the model."""
    from training import gemma_lora
    from training.rl.logprob import Scorer, support_logp, support_keep, vllm_logits
    model, _ = policy
    ids, mask = real_segment(700)
    T, cap, k, p = 0.7, 30.0, 64, 0.95
    y = torch.tensor(ids[1:], device="cuda").masked_fill(torch.tensor(mask[1:], device="cuda") == 0, -100)
    w = torch.randn(len(ids) - 1, generator=torch.Generator().manual_seed(3)).cuda()

    def ref_lp(h, W):
        x16 = h.detach().to(W.dtype) @ W.T
        lin = h.float() @ W.float().T
        x = lin + (x16.float() - lin).detach()
        with torch.no_grad():
            vals, idx = vllm_logits(x16, T, cap).sort(-1, descending=True)
            S = torch.zeros_like(vals, dtype=torch.bool).scatter_(1, idx, support_keep(vals, k, p))
            S[torch.arange(len(y), device="cuda"), y.clamp_min(0)] = True
        z = (cap / T) * torch.tanh(x / cap)
        return torch.log_softmax(z.masked_fill(~S, float("-inf")), -1).gather(1, y.clamp_min(0)[:, None])[:, 0] * (y >= 0)

    with torch.no_grad(), gemma_lora.sdpa_ctx():
        h0, W = hidden(model, ids)
    h1 = h0.detach().clone().requires_grad_()
    lp, st = support_logp(h1, W, y, T, cap, k, p)
    g, = torch.autograd.grad((w * lp).sum(), h1)
    h2 = h0.detach().float().requires_grad_()
    g_ref, = torch.autograd.grad((w * ref_lp(h2, W)).sum(), h2)
    dh = (g.float() - g_ref)
    rel = dh.norm() / g_ref.norm()
    size1 = (st["size"] == 1) & (y >= 0)
    print(f"\nd/dh vs fp32 reference: max|d| {dh.abs().max():.2e} (max|g| {g_ref.abs().max():.2e}), rel {rel:.2e}; "
          f"|S|=1 rows {int(size1.sum())} with zero gradient: {bool((g[size1] == 0).all())}")
    assert dh.abs().max() < 1e-3 and rel < 1e-2 and (g[size1] == 0).all()

    params = [q for q in model.parameters() if q.requires_grad]

    def lora_grads(fn):
        model.zero_grad(set_to_none=True)
        with gemma_lora.sdpa_ctx():
            (w * fn()).sum().backward()
        out = torch.cat([q.grad.detach().float().flatten() for q in params if q.grad is not None])
        model.zero_grad(set_to_none=True)
        return out

    sup = Scorer(model, cap, "topk_topp", k, p)
    ga = lora_grads(lambda: sup(ids, mask, T)[0])
    gr = lora_grads(lambda: ref_lp(*hidden(model, ids)))
    cos = (ga @ gr / (ga.norm() * gr.norm())).item()
    print(f"LoRA gradients, support mode vs the fp32 reference: cosine {cos:.6f}, |g| {ga.norm():.3e} vs {gr.norm():.3e}")
    assert cos > 0.999


def test_support_mode_32k_segment_update_fits(policy):
    from training import gemma_lora
    from training.rl.batch import Batch
    from training.rl.logprob import Scorer
    from training.rl.train_step import train_batch
    model, _ = policy
    base, _ = real_segment(3000)
    ids = (base * (32_700 // len(base) + 1))[:32_700]
    mask = [0] * 24_000 + [1] * 8_700
    sup = Scorer(model, 30.0, "topk_topp", 64, 0.95)
    b = Batch("x", 1, 8700, [{"rollout_id": "a", "adv": 1.0, "ids": ids, "mask": mask, "old_logp": [None] * 32_700}],
              logprobs_mode="processed_logprobs")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0)                 # lr 0: the module-scoped policy stays unchanged
    algo = SimpleNamespace(policy_loss="vanilla", loss_agg_mode="seq-mean-token-sum-norm", loss_scale_factor=4096.0,
                           clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=3.0, ppo_epochs=1)
    torch.cuda.reset_peak_memory_stats()
    with gemma_lora.sdpa_ctx():
        out = train_batch(sup, params, opt, b, algo, 0.7, 1.0, log_mismatch=False, support="topk_topp")
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"\n32.7k-token segment, support mode: peak {peak:.1f} GB, grad norm {out['epochs'][0]['grad_norm']:.3f}, "
          f"{out['epochs'][0]['seconds']} s, support {out['support']}")
    assert out["epochs"][0]["grad_norm"] > 0 and peak < 31.0 and out["support"]["n"] == 8700
    assert 0 <= out["support"]["support_size1_frac"] <= 1
    opt.zero_grad(set_to_none=True)


@pytest.mark.parametrize("support", ["full", "topk_topp"])
def test_channel_shift_back_scores_like_the_sequence_without_the_inserted_newline(policy, support):
    """segments.py channel_shift on the real model: in [P, x, "\\n", <channel|>, z] with back 1 at <channel|>, the
    <channel|> target is read from x's position, so its log-prob AND its LoRA gradient equal those of <channel|> in
    [P, x, <channel|>] (the context vLLM sampled it in). Without back they differ (that is the error being fixed).
    back of all zeros is bit-identical to no back. Both supports; bf16 forwards of different lengths: tolerances."""
    from training import gemma_lora
    from training.rl.logprob import Scorer
    from transformers import AutoTokenizer
    model, full = policy
    tok = AutoTokenizer.from_pretrained(ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct")
    ch, nl = tok.convert_tokens_to_ids("<channel|>"), tok.encode("\n", add_special_tokens=False)
    assert len(nl) == 1 and ch != tok.unk_token_id
    sc = full if support == "full" else Scorer(model, 30.0, "topk_topp", 64, 0.95)
    ids, mask = real_segment(3000)
    # a real case: a sampled <channel|> right after an untrained "\n" the template showed (run 5: newline template)
    js = [j for j in range(2, len(ids) - 1) if ids[j] == ch and mask[j] and ids[j - 1] == nl[0] and not mask[j - 1]]
    if not js:
        pytest.skip("no shown-newline <channel|> in the real segment")
    j = js[-1]
    P = ids[:j - 1]                                          # ... up to x, the model's last token before the newline
    exact = P + [ch]
    shifted = P + nl + [ch, ids[j + 1]]
    m_exact = [0] * len(P) + [1]
    m_shift = [0] * (len(P) + 1) + [1, 0]                    # only <channel|> trained: one target to compare
    back = [0] * len(shifted)
    back[len(P) + 1] = 1
    params = [p for p in model.parameters() if p.requires_grad]

    def run(ids, mask, **kw):
        for p in params:
            p.grad = None
        with gemma_lora.sdpa_ctx():
            lp, _ = sc(ids, mask, 0.7, **kw)
        v = lp[[i - 1 for i, m in enumerate(mask) if m][0]]
        v.backward()
        g = torch.cat([p.grad.flatten().float() for p in params if p.grad is not None])
        return v.item(), g

    v_e, g_e = run(exact, m_exact)
    v_s, g_s = run(shifted, m_shift, back=back)
    v_t, g_t = run(shifted, m_shift)
    v_z, g_z = run(shifted, m_shift, back=[0] * len(shifted))
    v_t2, g_t2 = run(shifted, m_shift)                       # the same call again: the backward's own run-to-run noise
    for p in params:
        p.grad = None
    cos = torch.nn.functional.cosine_similarity
    def rel(a, b):                                           # 0 when both are exactly zero (a sure token, topk_topp)
        n = b.norm()
        return (a - b).norm().item() if n == 0 else ((a - b).norm() / n).item()
    print(f"\n{support}: <channel|> logp exact {v_e:.5f} shifted {v_s:.5f} template-only {v_t:.5f}; grad cos "
          f"shifted {cos(g_e, g_s, 0):.6f} template-only {cos(g_e, g_t, 0):.6f}; rel grad diff zero-back "
          f"{rel(g_z, g_t):.2e}, same call twice {rel(g_t2, g_t):.2e}")
    # back of zeros takes the no-back path (logprob.py: any(back)); the value is exact, the gradient only up to the
    # backward's non-determinism (atomic adds), measured by repeating the identical call
    assert v_z == v_t == v_t2 and rel(g_z, g_t) <= max(4 * rel(g_t2, g_t), 1e-6)
    assert abs(v_s - v_e) < 2e-2 and cos(g_e, g_s, 0) > 0.999
    if support == "topk_topp":       # after the shown newline <channel|> is vLLM's only kept token: log p 0, no gradient
        assert v_t == 0.0 and g_t.abs().max() == 0
    assert (g_s - g_e).norm() / g_e.norm() < 0.05
    assert abs(v_t - v_e) > 10 * abs(v_s - v_e) or cos(g_e, g_t, 0) < 0.99    # the shift changed something real
