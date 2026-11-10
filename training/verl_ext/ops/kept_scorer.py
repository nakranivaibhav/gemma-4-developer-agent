"""Log-probs over vLLM's kept set S, from the S rows of the LM head only (patch T4, docs/async_rl.md 2.2 and 6).

DeepSeek-V3.2's Keep Sampling Mask (arXiv 2512.02556, section 3): the trainer scores the sampled token over the
set the sampler kept, log pi_S(y) = z_y - logsumexp_{v in S} z_v with z = cap * tanh(x / cap) / T, x = h . W[v].
Tokens outside S would enter that softmax at -inf and add exactly 0, so only the S rows are computed: the value is
the full-vocabulary masked log_softmax, without the (n, V) logits (15 GB at 28,672 x 262,144 bf16).
Layout: verl's sampler head, K ids per position with S marked, and the result in the same (n, K) layout, which is
what score_centering_support_correction takes. It is over S only, so its log p(S) is ~0 and verl's subtraction at
score_centering.py:399 is a no-op.
Precision: x is summed in fp32. Run 9's scorer rounded x to bf16 in a full GEMM (up to 0.099 off the float64 truth
on the toy, mean ~4e-3 on 2,048 real-shape positions); this path is ~5e-6 off (tests/test_kept_scorer.py). The
gradient into h is summed over S in fp32 and rounded to h's dtype once, as run 9's analytic backward does: h is cast
before the gather. Gathering bf16 rows first (until 2026-11-10) rounded each S entry's term to bf16 in the backward
and summed them in bf16: 42% of the gradient's entries into h differed from run 9's on a real segment (0.37% after),
and the lower layers' gradient norm in test_equivalence moved by ~1%.
Repeatable: the same inputs give the same bits on the GPU, as run 9's scorer does. The normaliser is a logsumexp
along each row of the (n, K) table. The first version summed flat entries with index_add, whose CUDA atomic adds
changed the last bits between identical calls (70,026 of 649,961 log-probs, up to 1.9e-6; 2026-11-09).
W gets no gradient (the frozen tied embedding); the gradient flows into h and on to the LoRA.
Memory: h[r] and W[ids] are gathered once per kept entry, ~0.56 GB each in fp32 for 28,672 positions x 1.9 kept,
plus h in fp32 (0.29 GB there) and the same again for its gradient in the backward.
"""
from __future__ import annotations

import torch


def _check_ids(r, ids, V: int) -> None:
    """Every kept id is a real row of W (a negative id would silently read W[-1]) and no id is kept twice at one
    position."""
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= V):
        raise ValueError(f"a kept id is outside the vocabulary [0, {V})")
    key = r * V + ids
    if key.unique().numel() != key.numel():
        raise ValueError("a (position, token) pair is listed twice in S")


def kept_head_logp(h: torch.Tensor, W: torch.Tensor, head_ids: torch.Tensor, in_s: torch.Tensor,
                   cap: float, temperature: float) -> torch.Tensor:
    """h (n, d) final hidden states; W (V, d) LM head; head_ids (n, K) the sampler's top-K ids per position (int32 as
    verl's, or int64); in_s (n, K) bool, the entry is in S (the sampler's log-prob is finite).
    -> (n, K) fp32: log pi_S(head_ids[i, j]) where in_s, -inf elsewhere. A row with no S is all -inf (prompt rows;
    the caller fills them). Only in_s entries touch W: a full (n, K) gather would be 9.4 GB at 28,672 x 65 x 2,560
    bf16."""
    n, K = head_ids.shape
    r, c = in_s.nonzero(as_tuple=True)
    ids = head_ids[r, c].long()
    _check_ids(r, ids, W.shape[0])
    x = (h.float()[r] * W[ids].detach().float()).sum(-1)            # one fp32 dot product per kept entry; cast first,
                                                                    # so the backward sums over S in fp32
    z = cap * torch.tanh(x / cap) / temperature                     # softcap, then temperature (as vLLM)
    table = torch.full((n, K), float("-inf"), device=h.device)
    table[~in_s.any(-1), 0] = 0.0                                   # a row with no S: a finite dummy, so no nan
    table = table.index_put((r, c), z)                              # in the backward of its logsumexp
    return (table - table.logsumexp(-1, keepdim=True)).masked_fill(~in_s, float("-inf"))
