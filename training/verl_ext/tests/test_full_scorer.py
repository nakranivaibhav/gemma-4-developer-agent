"""The full-vocabulary scorer, ops/full_scorer.py (the untruncated arm, docs/opd.md section 4.5).

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_full_scorer.py      # CPU, seconds; one GPU test

full_logp scores each sampled token over the whole vocabulary in chunks, rebuilding each chunk's logits in the
backward. The truth is the same formula done at once in float64: all V logits, softcap + temperature, log_softmax.
Bars as tests/test_kept_scorer.py: 2e-5 on the value, 1e-5 relative on the gradient into h.
"""
import pytest
import torch

from training.verl_ext.ops.full_scorer import full_logp
from training.verl_ext.ops.kept_scorer import kept_head_logp

CAP = 30.0


def toy(seed=1, n=300, d=256, V=5000):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(V, d, generator=g) * 0.25).bfloat16()
    h = torch.randn(n, d, generator=g).bfloat16()
    y = torch.randint(0, V, (n,), generator=g)
    return W, h, y


def truth(h, W, y, T):
    z = CAP * torch.tanh((h.double() @ W.double().T) / CAP) / T
    return z.log_softmax(-1).gather(1, y[:, None])[:, 0]


@pytest.mark.parametrize("T", [1.0, 0.7])
@pytest.mark.parametrize("chunk", [64, 1000])
def test_matches_float64_truth(T, chunk):
    """Values and the gradient into h of a weighted sum (verl's loss weights each token differently), across chunk
    sizes that do and do not divide n."""
    W, h, y = toy()
    wts = torch.randn(y.numel(), generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    h64 = h.double().requires_grad_()
    want = truth(h64, W, y, T)
    (want * wts).sum().backward()
    hh = h.float().requires_grad_()
    got = full_logp(hh, W, y, CAP, T, chunk=chunk)
    (got * wts.float()).sum().backward()
    assert got.dtype == torch.float32 and got.shape == y.shape
    assert (got.double() - want.detach()).abs().max() < 2e-5
    rel = (hh.grad.double() - h64.grad).norm() / h64.grad.norm()
    assert rel < 1e-5, rel


def test_bf16_hidden_states_get_a_bf16_gradient():
    """The actor's h is bf16: the gradient comes back in bf16, the float64 one rounded once."""
    W, h, y = toy(n=40)
    h64 = h.double().requires_grad_()
    truth(h64, W, y, 1.0).sum().backward()
    hb = h.clone().requires_grad_()
    full_logp(hb, W, y, CAP, 1.0, chunk=16).sum().backward()
    assert hb.grad.dtype == torch.bfloat16
    same = (hb.grad == h64.grad.bfloat16()).float().mean()
    assert same > 0.99, same


def test_kept_set_of_everything_is_the_full_softmax():
    """kept_head_logp over a head that holds every token is the full log_softmax: the two scorers agree."""
    W, h, y = toy(n=12, V=64)
    ids = torch.arange(64).expand(12, 64)
    head = kept_head_logp(h, W, ids, torch.ones(12, 64, dtype=torch.bool), CAP, 1.0)
    assert (head.gather(1, y[:, None])[:, 0] - full_logp(h, W, y, CAP, 1.0)).abs().max() < 2e-5


def test_no_logits_kept_for_the_backward():
    """Under checkpoint the forward keeps only the chunk inputs: nothing of shape (chunk, V) is saved."""
    W, h, y = toy(n=128, V=4096)
    saved = []
    hh = h.float().requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(tuple(t.shape)) or t, lambda t: t):
        out = full_logp(hh, W, y, CAP, 1.0, chunk=32)
    assert not [s for s in saved if s[-1:] == (4096,) and len(s) == 2 and s[0] != 4096], saved
    out.sum().backward()
    assert hh.grad is not None and torch.isfinite(hh.grad).all()


def test_refuses_bad_ids_and_shapes():
    W, h, y = toy(n=8, V=100)
    with pytest.raises(ValueError, match="outside the vocabulary"):
        full_logp(h, W, torch.full((8,), 100), CAP, 1.0)
    with pytest.raises(ValueError, match="hidden states"):
        full_logp(h[:7], W, y, CAP, 1.0)
    assert full_logp(h[:0], W, y[:0], CAP, 1.0).shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_real_shape():
    """E2B's head (262,144 x 1,536 bf16) on 2,048 positions: the bars hold on the GPU against float64 on the CPU."""
    g = torch.Generator().manual_seed(3)
    V, d, n = 262144, 1536, 2048
    W = (torch.randn(V, d, generator=g) * 0.05).bfloat16()
    h = torch.randn(n, d, generator=g).bfloat16()
    y = torch.randint(0, V, (n,), generator=g)
    want = torch.cat([truth(h[s:s + 256], W, y[s:s + 256], 1.0) for s in range(0, n, 256)])
    got = full_logp(h.cuda(), W.cuda(), y.cuda(), CAP, 1.0).cpu()
    assert (got.double() - want).abs().max() < 2e-5
