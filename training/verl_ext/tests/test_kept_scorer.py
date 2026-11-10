"""Phase 1, step 1b (docs/async_rl.md section 9, patch T4): the kept-set scorer, ops/kept_scorer.py.

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_kept_scorer.py      # CPU, seconds; one GPU test

kept_head_logp takes the sampler's head in verl's layout (K ids per position, S marked) and computes log pi_S of every
S entry from the S rows of the LM head only, in fp32, never the (n, V) logits. The truth is DeepSeek-V3.2's Keep
Sampling Mask done literally in float64: all V logits, softcap + temperature, everything outside S at -inf,
log_softmax. Bars: fp32 rounding on logits up to cap/T ~ 43 is ~5e-6, so 2e-5 on the value and 1e-5 relative on the
gradient into h. Prototyped in the notebook 2026-11-09 (cells 1b-1..9): value 5.4e-6, gradient 1.1e-6; run 9's full
bf16 GEMM 0.099. With bf16 h the gradient into h is the float64 one rounded to bf16 once (run 9's backward too): it
equals that rounding on 99.9% of the entries; gathering bf16 rows before the fp32 cast (the first version) rounded
each S entry's term and gave ~55% (2026-11-10).
"""
import pytest
import torch

from training.verl_ext.ops.kept_scorer import kept_head_logp

CAP, T, K = 30.0, 0.7, 65


def head_toy(seed=1, n=48, d=2560, V=4096, empty=()):
    """verl's sampler head (verl/workers/rollout/utils.py extract_response_topk_logprobs_with_coverage): per position
    the top-K ids (distinct), log-probs over S, -inf outside S. Here head_ids (n, K) is the trainer's own top-K, in_s
    (n, K) its first 1..5 entries, the sampler's log-probs near the trainer's (noise 0.3 in logit space). Rows in
    `empty` have no S (prompt rows). -> W, h (bf16), head_ids, in_s, sampler log-probs, y_col (n,): the sampled
    entry's column, one of the row's S entries."""
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(V, d, generator=g) * 0.12).bfloat16()
    h = torch.randn(n, d, generator=g).bfloat16()
    z = CAP * torch.tanh((h.double() @ W.double().T) / CAP) / T
    head_ids = z.topk(K, dim=-1).indices
    sizes = torch.randint(1, 6, (n,), generator=g)
    in_s = torch.arange(K)[None, :] < sizes[:, None]
    in_s[list(empty)] = False
    zs = (z.gather(1, head_ids) + 0.3 * torch.randn(n, K, generator=g, dtype=torch.float64)).masked_fill(~in_s, float("-inf"))
    sampler = torch.where(in_s.any(-1, keepdim=True), zs.log_softmax(-1), torch.full_like(zs, float("-inf"))).float()
    y_col = torch.randint(0, 5, (n,), generator=g) % sizes
    return W, h, head_ids, in_s, sampler, y_col


def truth(h, W, head_ids, in_s):
    """float64 (n, K): log_softmax over S of all V logits, at the head ids; -inf off S."""
    z = CAP * torch.tanh((h.double() @ W.double().T) / CAP) / T
    keep = torch.zeros_like(z, dtype=torch.bool)
    r, c = in_s.nonzero(as_tuple=True)
    keep[r, head_ids[r, c]] = True
    return z.masked_fill(~keep, float("-inf")).log_softmax(-1).gather(1, head_ids).masked_fill(~in_s, float("-inf"))


def sampled(table, y_col):
    return table.gather(1, y_col[:, None])[:, 0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_float64_truth(dtype):
    """Every S entry's value, and the gradient into h of the sampled tokens' log-probs. bf16 h (the actor's): the
    scorer still works in fp32 and the gradient comes back in h's dtype."""
    W, h, head_ids, in_s, _, y_col = head_toy()
    h64 = h.double().requires_grad_()
    ref = truth(h64, W, head_ids, in_s)
    sampled(ref, y_col).sum().backward()
    hh = h.to(dtype).requires_grad_()
    got = kept_head_logp(hh, W, head_ids, in_s, cap=CAP, temperature=T)
    sampled(got, y_col).sum().backward()
    assert got.dtype == torch.float32 and got.shape == (h.shape[0], K) and hh.grad.dtype == dtype
    assert torch.equal(got.isneginf(), ~in_s)
    assert (got.double() - ref.detach())[in_s].abs().max() < 2e-5
    if dtype == torch.float32:
        assert (hh.grad.double() - h64.grad).abs().max() / h64.grad.abs().max() < 1e-5
    else:                                 # summed over S in fp32, then rounded to bf16 once
        rows = h64.grad.abs().sum(-1) > 0
        assert (hh.grad[rows] == h64.grad[rows].to(dtype)).float().mean() >= 0.99


def test_one_token_sets_and_frozen_head():
    """A one-token S has log-prob 0 and no gradient; W (the tied embedding) gets none either."""
    W, h, head_ids, in_s, _, y_col = head_toy()
    W.requires_grad_()                    # so a missing .detach() would leave a gradient on W
    hh = h.float().requires_grad_()
    got = sampled(kept_head_logp(hh, W, head_ids, in_s, cap=CAP, temperature=T), y_col)
    got.sum().backward()
    one = in_s.sum(-1) == 1
    assert one.any() and (~one).any()
    assert got[one].eq(0).all() and hh.grad[one].eq(0).all() and hh.grad[~one].ne(0).any()
    assert W.grad is None


def test_empty_rows():
    """Rows with no S (prompt rows) come back all -inf with zero gradient, and no nan appears anywhere in the
    backward (anomaly mode raises on one)."""
    W, h, head_ids, in_s, _, _ = head_toy(empty={0, 7})
    hb = h.clone().requires_grad_()
    with torch.autograd.detect_anomaly():
        got = kept_head_logp(hb, W, head_ids, in_s, cap=CAP, temperature=T)
        got.masked_fill(~in_s, 0).sum().backward()
    assert got[[0, 7]].isneginf().all()
    assert torch.isfinite(hb.grad).all() and hb.grad[[0, 7]].eq(0).all() and hb.grad[1].ne(0).any()


def test_int32_ids():
    """verl's head ids are int32: the same bits as int64."""
    W, h, head_ids, in_s, _, _ = head_toy()
    a = kept_head_logp(h.float(), W, head_ids, in_s, cap=CAP, temperature=T)
    b = kept_head_logp(h.float(), W, head_ids.int(), in_s, cap=CAP, temperature=T)
    assert torch.equal(a, b)


@pytest.mark.parametrize("bad", ["twice", "negative_id", "id_past_vocab"])
def test_bad_ids_rejected(bad):
    """An id kept twice at one position, or one that is not a row of W (W[-1] would read the last row silently)."""
    W, h, head_ids, in_s, _, _ = head_toy()
    head_ids = head_ids.clone()
    i = int(in_s.sum(-1).argmax())                                  # a row with at least 2 S entries
    head_ids[i, 1] = {"twice": head_ids[i, 0], "negative_id": -1, "id_past_vocab": W.shape[0]}[bad]
    with pytest.raises(ValueError):
        kept_head_logp(h.float(), W, head_ids, in_s, cap=CAP, temperature=T)


def test_feeds_verl_score_centering():
    """verl's own centering term, fed our S-only head, equals the same function fed float64 full-vocabulary logits:
    the value, the log support mass (ours is already over S, so ~0) and the gradient into h. And the sampled-token
    log-prob verl ends with (full log-prob minus log p(S), score_centering.py:399) equals ours."""
    from verl.trainer.ppo.score_centering import score_centering_support_correction, score_centering_weight_fn

    W, h, head_ids, in_s, sampler, y_col = head_toy()
    wfn = score_centering_weight_fn("token", 2.0)                  # TIS cap 2, as recipe/sc_tis.yaml

    h64 = h.double().requires_grad_()
    full = (CAP * torch.tanh((h64 @ W.double().T) / CAP) / T).log_softmax(-1).gather(1, head_ids)
    c_ref, lsm_ref, q_ref = score_centering_support_correction(full, sampler, wfn)
    c_ref.sum().backward()

    h32 = h.float().requires_grad_()
    ours = kept_head_logp(h32, W, head_ids, in_s, cap=CAP, temperature=T)
    c, lsm, q = score_centering_support_correction(ours, sampler, wfn)
    c.sum().backward()

    assert (c.double() - c_ref.double()).abs().max() < 2e-5
    assert lsm.abs().max() < 1e-5                                   # verl's later subtraction becomes a no-op
    assert torch.equal(q, q_ref)
    # The centering term is a cancellation (its gradient peaks at ~2.8e-3 here, vs ~0.9 for a log-prob's), so a bar
    # relative to its own max magnifies fp32 noise. Measured 2026-11-09 (/tmp/s1b2/floor.py): ours vs float64 1.04e-7
    # absolute, all of it fp32 rounding of the head (the same S-only math in float64 gives 0 extra); verl's own fp32
    # floor 1.9e-8. Bar: 5e-7 absolute, ~5x the measured value.
    assert (h32.grad.double() - h64.grad).abs().max() < 5e-7

    verl_sampled = sampled(full.detach(), y_col) - lsm_ref.detach().double()
    assert (sampled(ours.detach(), y_col).double() - verl_sampled).abs().max() < 2e-5


@pytest.mark.gpu
def test_repeats_bitwise_on_gpu():
    """The same inputs give the same bits, value and gradient into h, as run 9's scorer does (its log-probs were
    bitwise equal run to run, replays/noise.json). A scatter-add normaliser failed this: 70,026 of 649,961 log-probs
    differed, up to 1.9e-6, and the gradient by one bf16 step (2026-11-09)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    n, d, V = 20000, 2560, 32768
    W = (torch.randn(V, d, device="cuda", generator=g) * 0.02).bfloat16()
    h = torch.randn(n, d, device="cuda", generator=g).bfloat16().requires_grad_()
    sizes = torch.randint(1, K, (n,), device="cuda", generator=g)              # wide sets: many entries per row
    in_s = torch.arange(K, device="cuda")[None] < sizes[:, None]
    head_ids = torch.randint(0, V - K, (n, 1), device="cuda", generator=g) + torch.arange(K, device="cuda")
    runs = []
    for _ in range(3):
        lp = kept_head_logp(h, W, head_ids, in_s, cap=CAP, temperature=T)[in_s]
        runs.append((lp.detach(), torch.autograd.grad(lp.sum(), h)[0]))
    for lp, grad in runs[1:]:
        assert torch.equal(lp, runs[0][0]) and torch.equal(grad, runs[0][1])
