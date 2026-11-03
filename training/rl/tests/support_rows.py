"""Logit rows (already divided by the temperature, fp32) for the top-k/top-p keep-mask tests: test_support.py (pure
torch reference) and vllm_keep_check.py (vLLM's own masks, run in envs/harness). No pytest import here."""
import torch


def rows(device="cpu"):
    """-> [(case, z (n, V) fp32, k, p)]. Deterministic."""
    g = torch.Generator().manual_seed(0)
    out = []

    def randn(n, v):
        return torch.randn(n, v, generator=g)

    scales = torch.tensor([0.3, 0.7, 1.5, 3.0, 6.0, 10.0]).repeat(6)[:, None]       # flat .. sharp
    out.append(("random", randn(36, 2000) * scales, 64, 0.95))
    # bf16 logits (vLLM's LM head and softcap are bf16): many exact ties, also at the k-th value and at the top-p cut
    z = (30 * torch.tanh(randn(36, 4000) * scales * 0.7 / 30)).to(torch.bfloat16).float() / 0.7
    out.append(("bf16_ties", z, 64, 0.95))
    z = randn(16, 1000) * 0.1                         # flat: top-p keeps the whole top-k
    s = z.sort(-1, descending=True)
    for r in range(16):                                # ranks 60..69 tied with the 64th value
        z[r, s.indices[r, 59:70]] = s.values[r, 63]
    out.append(("kth_ties", z, 64, 0.95))
    out.append(("kth_ties_p1", z.clone(), 64, 1.0))
    z = randn(16, 1000)
    z[:, 7] = 20.0                                     # one token holds > 95%: top-p keeps 1
    out.append(("one_token", z, 64, 0.95))
    out.append(("p_one", randn(16, 1000) * 2, 64, 1.0))
    out.append(("k_ge_vocab", randn(16, 50) * 2, 64, 0.9))
    out.append(("small_k_p", randn(16, 300) * 2, 5, 0.5))
    z = (30 * torch.tanh(randn(4, 262144) * 4 / 30)).to(torch.bfloat16).float() / 0.7   # Gemma-sized rows
    out.append(("gemma_vocab", z, 64, 0.95))
    return [(c, z.to(device), k, p) for c, z, k, p in out]
