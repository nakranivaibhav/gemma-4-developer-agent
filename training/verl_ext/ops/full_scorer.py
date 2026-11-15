"""Log-probs over the whole vocabulary, chunked (the untruncated arm of the truncation A/B, docs/opd.md section 4.5).

With no top-k and no top-p the sampler keeps every token, so the trainer scores the sampled token over all V:
log p(y) = z_y - logsumexp_v z_v with z = cap * tanh(x / cap) / T, x = h . W[v] (Gemma 4's soft-cap, then the
temperature, as vLLM samples). All (n, V) logits at once would be 34 GB in fp32 at 32,768 x 262,144, so positions go
through in chunks, and each chunk's logits are rebuilt in the backward (torch.utils.checkpoint) instead of kept.
verl's chunked scorer (utils/experimental/torch_functional.py FusedLinearForPPOFunction, its use_fused_kernels path)
has no soft-cap, so it would score Gemma 4 wrong, and it forms the logits in h's dtype; Liger's and Cut
Cross-Entropy's fused kernels are not installed. Hence this one, from torch's own ops.
Precision as ops/kept_scorer.py: x is formed in fp32 from fp32 copies of h and W (a bf16 product rounds x to bf16,
up to ~0.1 off near the cap), and the GEMMs are true fp32 (TF32 would round the backward's operands: refused); the
gradient into h is summed in fp32 and rounded to h's dtype once.
W gets no gradient (the frozen tied embedding); the gradient flows into h and on to the LoRA.
Memory: W in fp32 (1.6 GB for E2B, 2.7 GB for E4B) for the call, plus a few (chunk, V) fp32 tensors at a time: ~1 GB
each at chunk 1024, so the default chunk 256 keeps the backward near 1.3 GB.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

CHUNK = 256


def tf32_matmuls() -> bool:
    """Whether CUDA fp32 matmuls may round to TF32. torch >= 2.9 raises on the legacy flag once its new
    fp32_precision API was used ("mix of the legacy and new APIs"): counted as on, so the caller refuses."""
    try:
        return bool(torch.backends.cuda.matmul.allow_tf32)
    except RuntimeError:
        return True


def _chunk_logp(h: torch.Tensor, W32: torch.Tensor, y: torch.Tensor, cap: float, temperature: float) -> torch.Tensor:
    x = h.float() @ W32.T                                   # (c, V) fp32
    z = cap * torch.tanh(x / cap) / temperature             # softcap, then temperature (as vLLM)
    return z.gather(1, y[:, None])[:, 0] - z.logsumexp(-1)


def full_logp(h: torch.Tensor, W: torch.Tensor, y: torch.Tensor, cap: float, temperature: float,
              chunk: int = CHUNK) -> torch.Tensor:
    """h (n, d) final hidden states; W (V, d) LM head; y (n,) the sampled ids. -> (n,) fp32 log p(y) over all V."""
    n, V = y.numel(), W.shape[0]
    if h.shape[0] != n:
        raise ValueError(f"{h.shape[0]} hidden states for {n} targets")
    if n and (int(y.min()) < 0 or int(y.max()) >= V):
        raise ValueError(f"a target id is outside the vocabulary [0, {V})")
    if h.is_cuda and tf32_matmuls():
        raise RuntimeError("full_logp: TF32 matmuls are on; the scorer needs true fp32 GEMMs")
    W32, y = W.detach().float(), y.long()
    grad = torch.is_grad_enabled() and h.requires_grad
    parts = []
    for s in range(0, n, chunk):
        args = (h[s:s + chunk], W32, y[s:s + chunk], cap, temperature)
        parts.append(checkpoint(_chunk_logp, *args, use_reentrant=False) if grad else _chunk_logp(*args))
    return torch.cat(parts) if parts else h.new_zeros(0, dtype=torch.float32)
