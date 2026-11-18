"""Attention "sdpa_swa" (training/gemma_lora.py) against plain masked attention, fp64 on the CPU.

The reference gives every query all T keys with the model's own sliding rule (key k visible to query q when
k <= q and q - k < w) as a T x T mask. sdpa_swa gives each block of w queries its 2w possible keys. Proved equal:
the output and the gradients of query, key and value, for T below, at and above the window, T not a multiple of
the window, batch 2 and grouped KV heads. A global layer (no window) must equal causal attention.
Run: uv run pytest training/tests/test_sdpa_swa.py -q
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from gemma_lora import sdpa_swa_attention, swa_block_mask  # noqa: E402

H, KV, D = 4, 2, 8
MODULE = SimpleNamespace(num_key_value_groups=H // KV)


def reference(q, k, v, w, scale):
    T = q.shape[2]
    k, v = k.repeat_interleave(H // KV, dim=1), v.repeat_interleave(H // KV, dim=1)
    i = torch.arange(T)
    mask = (i[:, None] >= i[None, :]) & ((i[:, None] - i[None, :] < w) if w else True)
    s = (q @ k.transpose(-1, -2)) * scale
    return (s.masked_fill(~mask, float("-inf")).softmax(-1) @ v).transpose(1, 2)


def tensors(B, T, seed):
    g = torch.Generator().manual_seed(seed)
    mk = lambda h: torch.randn(B, h, T, D, generator=g, dtype=torch.float64, requires_grad=True)
    return mk(H), mk(KV), mk(KV)


@pytest.mark.parametrize("B,T,w", [(1, 5, 8), (1, 8, 8), (1, 9, 8), (1, 16, 8), (1, 37, 8), (2, 21, 4), (1, 64, 1),
                                    (1, 50, None)])
def test_equals_masked_attention(B, T, w):
    scale = 0.31
    grads, outs = [], []
    for fn in (lambda q, k, v: reference(q, k, v, w, scale),
               lambda q, k, v: sdpa_swa_attention(MODULE, q, k, v, None, scaling=scale, sliding_window=w)[0]):
        q, k, v = tensors(B, T, seed=T)
        out = fn(q, k, v)
        (out * torch.linspace(-1, 1, out.numel(), dtype=torch.float64).view_as(out)).sum().backward()
        outs.append(out.detach())
        grads.append([q.grad, k.grad, v.grad])
    assert outs[0].shape == outs[1].shape == (B, T, H, D)
    assert torch.allclose(outs[0], outs[1], atol=1e-12, rtol=0)
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-12, rtol=0)


def test_block_mask_is_the_sliding_rule():
    w, n = 4, 3
    m = swa_block_mask(w, n, "cpu")
    for c in range(n):
        for i in range(w):
            p = c * w + i
            seen = {(c - 1) * w + j for j in range(2 * w) if m[c, 0, i, j]}
            assert seen == {k for k in range(p - w + 1, p + 1) if k >= 0}


def test_a_mask_is_refused():
    q, k, v = tensors(1, 6, 0)
    with pytest.raises(ValueError):
        sdpa_swa_attention(MODULE, q, k, v, torch.ones(1, 1, 6, 6, dtype=torch.bool), sliding_window=4)
