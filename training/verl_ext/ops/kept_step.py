"""One training micro-batch on verl's FSDP actor, scored over vLLM's kept set S (patch T4, docs/async_rl.md 6).
Under ext.support.source full (no top-k, no top-p: the untruncated arm, docs/opd.md 4.5) T8 marks the batch
`verl_ext_support` "full", the row carries no head, and each trained token is scored over the whole vocabulary
(ops/full_scorer.py) from the same final hidden states.

verl's micro-batch for one row (ppo_micro_batch_size_per_gpu 1 and use_dynamic_bsz false: no packing), all nested
tensors with one row:
- input_ids (L,) = prompt (P) + response (R); position_ids (L,) = 0..L-1; response_mask (R,), 1 = a sampled token
  we train on;
- rollout_topk_ids / rollout_topk_log_probs (L, K): the sampler's top-K head, row j predicting token j + 1
  (verl's pad_rollout_topk: response token r at row P - 1 + r, dummy heads elsewhere); -inf = outside S;
- rollout_support_complete (L,): the head holds all of S (K = top_k + 1 and the last entry is -inf);
- back (L,) (T6): token i is predicted from position i - 1 - back[i]. Required: T9 lifts it onto every row and T19
  onto padding rows; a missing one would score channel-shift rows from the wrong position (block D review);
- token_versions (R,) (H4, optional): the policy version that sampled each trained token; with T8's step it gives
  M1's per-staleness sums (ops/staleness.py), from the same log-probs verl's loss compares;
- teacher_logprobs (L,) or (L, 1) (distillation, patch O1): the teacher's log-prob of token j + 1 at entry j, which
  verl's k1 loss compares with log_probs; M2 sums what it says about the trained tokens (ops/teacher_stats.py).
Trained positions are j = P - 1 + r with response_mask[r] = 1; their target ids[j + 1] must be in S exactly once.
verl reads model outputs over the full row, position j scoring token j + 1 (losses.py no_padding_2_padding), so
log_probs and the sc_* terms are (L,), zero off the trained positions.

What reaches verl's loss is what its own path gives it on complete rows, with or without score centering scored over
S as our trainer does: log_probs = log pi_S(y). verl's path returns the full-vocabulary log p(y) plus
sc_log_support_mass = log p(S) and subtracts it inside score_centering_ppo_loss (score_centering.py:396-399); the
difference shows only to a caller that sets return_model_output. Not emitted, all metrics: sc_train_head_mass (it
needs the full-vocabulary normaliser), sc_support_aligned, sc_sampler_tail_mass, sc_support_unknown (every trained
position is checked complete).

A row with nothing to train: verl's loss raises on it (rollout_corr_helper.py:838), and verl's v1 trainer adds such
rows when a batch does not divide into mini-batches (padding_utils.py), so at one row per micro-batch verl's own step
stops there. Ours gives it loss 0 and no metrics (verl tags padding rows to keep them out of metrics; T18 merges
the metrics of ranks that then report unequal counts). The zero is
tied to the forward, so the backward still runs through every FSDP unit in step with the other ranks. Skipping verl's
loss on one rank is safe only while that loss runs no collective: rollout_is_batch_normalize (the one that does) is
refused.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from training.verl_ext.ops.full_scorer import full_logp
from training.verl_ext.ops.kept_scorer import kept_head_logp

SENTINEL = -9999.0      # vLLM's server writes a -inf log-prob as -9999 (serving.py:1672,1726); the proxy converts it (H3)
FULL_LOGITS_ONLY = ("calculate_entropy", "calculate_sum_pi_squared", "distillation_use_topk", "distillation_only",
                    "use_fused_kernels")


@dataclass
class Row:
    ids: torch.Tensor           # (L,) token ids
    t: torch.Tensor             # (n,) trained positions j: the target is ids[j + 1]
    src: torch.Tensor           # (n,) the hidden state each target is scored from: j - back[j + 1]
    head_ids: torch.Tensor | None = None    # (n, K) the sampler's top-K ids at j; the head fields are None for a
    head_lp: torch.Tensor | None = None     # (n, K) the sampler's log-probs, -inf outside S    full-vocabulary row
    in_s: torch.Tensor | None = None        # (n, K) the entry is in S
    hit: torch.Tensor | None = None         # (n, K) the entry is the sampled token, once per row


def support_of(mb) -> str:
    """ext.support.source as T8 puts it in the batch: "sampler" (the kept set) or "full" (the whole vocabulary)."""
    from verl.utils import tensordict_utils as tu

    source = tu.get_non_tensor_data(data=mb, key="verl_ext_support", default="sampler")
    if source not in ("sampler", "full"):
        raise ValueError(f"verl_ext T4: support {source!r}: sampler or full")
    return source


def read_row(mb, full_vocab: bool = False) -> Row:
    """The trained positions of verl's one-row micro-batch, with their kept sets. Raises on what the scorer cannot
    honour: several rows, padded tensors, positions other than 0..L-1, a prompt or response length other than the
    one verl's loss slices by (losses.py no_padding_2_padding), a negative `back`, and at a trained position: an
    incomplete kept set, a head with no entry outside S (K too small to hold all of S), a NaN or +inf log-prob,
    vLLM's -9999, a sampled token not in S exactly once. full_vocab (ext.support.source full): the row carries no
    head; the checks before the head apply, and each trained token's sampled log-prob must be finite and above
    vLLM's -9999."""
    if mb.batch_size[0] != 1 or not mb["input_ids"].is_nested:
        raise ValueError("verl_ext T4: one unpadded row per micro-batch (ppo_micro_batch_size_per_gpu 1, "
                         "use_dynamic_bsz false)")
    ids = mb["input_ids"].values()
    L, dev = ids.numel(), ids.device
    if not torch.equal(mb["position_ids"].values(), torch.arange(L, device=dev)):
        raise ValueError("verl_ext T4: position_ids must be 0..L-1 (the model runs without them)")
    rmask = mb["response_mask"].values()
    P = L - rmask.numel()
    if mb["prompts"].values().numel() != P or mb["responses"].values().numel() != rmask.numel():
        raise ValueError(f"verl_ext T4: prompts {mb['prompts'].values().numel()} + responses "
                         f"{mb['responses'].values().numel()} tokens, but the row splits {P} + {rmask.numel()}")
    if "back" not in mb.keys():
        raise ValueError("verl_ext T4: no `back` field (T9 puts one on every row, T19 on padding rows)")
    back = mb["back"].values()
    if full_vocab:
        if "rollout_topk_ids" in mb.keys():
            raise ValueError("verl_ext T4: ext.support.source full, but the row carries the sampler's head "
                             "(rollout.topk_log_probs must be 0)")
        if P < 1 or back.shape != (L,):
            raise ValueError(f"verl_ext T4: row of {L} tokens, {rmask.numel()} response, back {tuple(back.shape)}")
    else:
        topk_ids, topk_lp = mb["rollout_topk_ids"].values(), mb["rollout_topk_log_probs"].values()
        complete = mb["rollout_support_complete"].values()
        if (P < 1 or back.shape != (L,) or complete.shape != (L,) or topk_ids.shape[0] != L
                or topk_lp.shape != topk_ids.shape):
            raise ValueError(f"verl_ext T4: row of {L} tokens, {rmask.numel()} response, back {tuple(back.shape)}, "
                             f"heads {tuple(topk_ids.shape)}, complete {tuple(complete.shape)}")
    t = P - 1 + rmask.nonzero().squeeze(1)
    src = t - back[t + 1]
    if (back < 0).any() or (src < 0).any():
        raise ValueError("verl_ext T4: back must be >= 0 and reach no earlier than position 0")
    if full_vocab:
        old = mb["old_log_probs"].values()[rmask.bool()].float()
        if not (old.isfinite() & (old > SENTINEL)).all():
            raise ValueError("verl_ext T4: a trained token's sampled log-prob is NaN, infinite or vLLM's -9999 "
                             "(rows.build masks them)")
        return Row(ids=ids, t=t, src=src)
    if not complete[t].all():
        raise ValueError("verl_ext T4: a trained token's kept set is incomplete (the proxy asks for top_k + 1 "
                         "log-probs, H3)")
    head_lp = topk_lp[t].float()
    if head_lp.isnan().any() or (head_lp == float("inf")).any():
        raise ValueError("verl_ext T4: a NaN or +inf log-prob at a trained position")
    if (head_lp.isfinite() & (head_lp <= SENTINEL)).any():
        raise ValueError("verl_ext T4: a log-prob <= -9999 is vLLM's -inf; the proxy must convert it (H3)")
    in_s, head_ids = head_lp.isfinite(), topk_ids[t]
    if not (~in_s).any(1).all():
        raise ValueError("verl_ext T4: a trained token's head has no entry outside S, so S may not fit in it "
                         "(K = top_k + 1, H3)")
    hit = in_s & (head_ids == ids[t + 1][:, None])
    if (hit.sum(1) != 1).any():
        raise ValueError("verl_ext T4: each trained token must be in its kept set exactly once")
    return Row(ids=ids, t=t, src=src, head_ids=head_ids, head_lp=head_lp, in_s=in_s, hit=hit)


def temperature_of(mb) -> float:
    t = mb["temperature"]
    if isinstance(t, torch.Tensor):
        if t.numel() == 0 or (t != t.reshape(-1)[0]).any():
            raise ValueError("verl_ext T4: one temperature per micro-batch")
        return float(t.reshape(-1)[0])
    return float(t)


def rollout_correction_of(loss_function) -> dict:
    """The actor's rollout_correction settings: verl binds the actor config into every loss it builds
    (engine_workers.py:679-685)."""
    config = loss_function.keywords.get("config") if isinstance(loss_function, partial) else None
    if config is None:
        raise ValueError("verl_ext T4: needs the actor config bound into verl's loss function")
    return config.policy_loss.get("rollout_correction", None) or {}


def weight_fn_of(rc: dict):
    """The importance-weight rule verl's own logits processor uses (score_centering.py:342)."""
    from verl.trainer.ppo.score_centering import score_centering_weight_fn

    return score_centering_weight_fn(rc.get("rollout_is", None), rc.get("rollout_is_threshold", 2.0))


def m1_metrics(mb, log_probs: torch.Tensor, cap: float) -> dict:
    """M1: per-staleness sums over the row's trained tokens (ops/staleness.py), when the row carries H4's
    token_versions and T8 put the step in the batch; log_probs: the trained tokens' log pi_S, in position order."""
    from verl.utils import tensordict_utils as tu
    from verl.utils.metric.utils import AggregationType, Metric

    from training.verl_ext.ops import staleness

    step = tu.get_non_tensor_data(data=mb, key="verl_ext_step", default=None)
    if step is None or "token_versions" not in mb.keys():
        return {}
    trained = mb["response_mask"].values().bool()
    versions, old = mb["token_versions"].values()[trained], mb["old_log_probs"].values()[trained]
    if versions.numel() != log_probs.numel() or (versions < 0).any():
        raise ValueError("verl_ext M1: each trained token needs its policy version (H4)")
    sums = staleness.sums(log_probs.detach().float() - old.float(), (int(step) - 1) - versions, cap)
    return {k: Metric(AggregationType.SUM, v) for k, v in sums.items()}


def m2_metrics(mb, row: Row, log_probs: torch.Tensor, loss_function, kept: torch.Tensor) -> dict:
    """M2: sums over the row's trained tokens of what the teacher says about them (ops/teacher_stats.py), when verl's
    loss is the distillation loss and the row has the teacher's log-probs (patch O1 scores every row).
    teacher_logprobs (L,) or (L, 1): entry j = the teacher's log p(token j + 1), the same layout as log_probs here.
    kept: (n,) the sampler's kept-set size per trained token (the vocabulary size for a full-vocabulary row)."""
    from verl.utils.metric.utils import AggregationType, Metric

    from training.verl_ext.ops import teacher_stats

    dc = loss_function.keywords.get("distillation_config") if isinstance(loss_function, partial) else None
    if dc is None or "teacher_logprobs" not in mb.keys():
        return {}
    teacher = mb["teacher_logprobs"].values()
    if teacher.numel() != row.ids.numel():
        raise ValueError(f"verl_ext M2: {teacher.numel()} teacher log-probs for a row of {row.ids.numel()} tokens "
                         "(k1 scores one log-prob per token)")
    sums = teacher_stats.sums(log_probs, teacher.reshape(-1)[row.t], kept, row.src != row.t,
                              dc.distillation_loss.loss_max_clamp)
    return {k: Metric(AggregationType.SUM, v) for k, v in sums.items()}


def m3_metrics(mb, row: Row, head: torch.Tensor | None) -> dict:
    """M3: kept-set Shannon entropy sums (ops/entropy_stats.py), split into thought vs answer tokens,
    when T8 put verl_ext_step in the batch (matching m1_metrics)."""
    if head is None or row.t.numel() == 0:
        return {}
    from verl.utils import tensordict_utils as tu
    from verl.utils.metric.utils import AggregationType, Metric

    from training.verl_ext.ops import entropy_stats

    if tu.get_non_tensor_data(data=mb, key="verl_ext_step", default=None) is None:
        return {}
    tids = tu.get_non_tensor_data(data=mb, key="verl_ext_thought_ids", default=None)
    is_th = (entropy_stats.thought_mask(row.ids, row.t, *tids) if tids is not None else None)
    sums = entropy_stats.sums(head, row.in_s, is_th)
    return {k: Metric(AggregationType.SUM, v) for k, v in sums.items()}


def forward_step(engine, mb, loss_function, forward_only: bool):
    """FSDPEngineWithLMHead.forward_step for training passes: -> (loss, {"model_output", "loss", "metrics"})."""
    from training import gemma_lora
    from verl.trainer.ppo.score_centering import score_centering_support_correction
    from verl.utils import tensordict_utils as tu
    from verl.utils.device import get_device_id
    from verl.workers.engine.utils import detach_tree

    if forward_only or loss_function is None:
        raise NotImplementedError("verl_ext T4: training passes only. The old-log-prob pass (bypass off, recipe "
                                  "ppo_decoupled) asks for the entropy, which needs the full vocabulary")
    for flag in FULL_LOGITS_ONLY:
        if tu.get_non_tensor_data(data=mb, key=flag, default=False):
            raise NotImplementedError(f"verl_ext T4: {flag} needs the full logits, which the kept-set scorer never "
                                      "builds")
    rc = rollout_correction_of(loss_function)
    if rc.get("rollout_is_batch_normalize", False):
        raise NotImplementedError("verl_ext T4: rollout_is_batch_normalize runs a collective inside verl's loss, "
                                  "which a row with nothing to train does not call")
    full = support_of(mb) == "full"
    centering = tu.get_non_tensor_data(data=mb, key="score_centering", default=False)
    if full and centering:
        raise NotImplementedError("verl_ext T4: score centering needs the sampler's head, which a full-vocabulary "
                                  "row does not carry")
    mb = mb.to(get_device_id())
    row = read_row(mb, full_vocab=full)
    model, L = engine.module, row.ids.numel()
    masks = gemma_lora.attention_masks(model, L)            # None under SDPA; per-layer masks under flex_swa
    with gemma_lora.final_hidden(model) as grab:
        model(input_ids=row.ids[None], logits_to_keep=1, use_cache=False,
              **({"attention_mask": masks} if masks else {}))
    h = grab["h"][0]
    W = gemma_lora.lm_head_weight(model)                    # the tied embedding, never sharded here (T16)
    cap = engine.model_config.hf_config.get_text_config().final_logit_softcapping
    head = None
    if full:    # ext.support.source full: every token was kept, so log p(y) over the whole vocabulary
        out = {"log_probs": full_logp(h[row.src], W, row.ids[row.t + 1], cap, temperature_of(mb))}
        kept = torch.full_like(row.t, W.shape[0])
    else:
        head = kept_head_logp(h[row.src], W, row.head_ids, row.in_s, cap, temperature_of(mb))     # (n, K) log pi_S
        out = {"log_probs": head[row.hit]}                  # the sampled token's log pi_S, one per trained position
        kept = row.in_s.sum(1)
        if centering:
            corr, _, q_mass = score_centering_support_correction(head, row.head_lp, weight_fn_of(rc))
            out["sc_correction"], out["sc_sampler_head_mass"] = corr, q_mass
    offsets = mb["input_ids"].offsets()
    model_output = {k: torch.nested.nested_tensor_from_jagged(v.new_zeros(L).index_put((row.t,), v), offsets)
                    for k, v in out.items()}
    if row.t.numel():
        loss, metrics = loss_function(model_output=model_output, data=mb, dp_group=engine.get_data_parallel_group())
        metrics.update(m1_metrics(mb, out["log_probs"], rc.get("rollout_is_threshold", 2.0)))
        metrics.update(m2_metrics(mb, row, out["log_probs"], loss_function, kept))
        metrics.update(m3_metrics(mb, row, head))
    else:   # nothing to train (module docstring)
        loss, metrics = h.float().sum() * 0.0, {}
    return loss, {"model_output": detach_tree(model_output), "loss": loss.detach().item(), "metrics": metrics}
