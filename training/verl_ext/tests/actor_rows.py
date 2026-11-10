"""verl's actor inputs for the actor tests (test_actor_wiring.py, fsdp_worker.py, the GPU tests): rows sampled from a
model as vLLM samples them, verl's padding rows, batches and micro-batches, verl's FSDP engine around a model, and
verl's actor on one GPU as its worker builds it."""
from __future__ import annotations

import types

import torch

T, TOP_K, TOP_P, K = 0.7, 64, 0.95, 65      # the recipe's sampling: temperature, vLLM's top-k and top-p, head size
EOS = 1


def unpatched(fn):
    """The function verl shipped, under our patches (registry.mark keeps it in __wrapped__)."""
    while hasattr(fn, "verl_ext_patch"):
        fn = fn.__wrapped__
    return fn


def engine(model, original: bool = False, engine_config=None):
    """verl's FSDPEngineWithLMHead around `model` without its __init__: the attributes its step and its micro-batch
    loop read (data-parallel group: the default one). original=True runs verl's own forward_step, the one T4
    replaces."""
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    eng = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    eng.module = model
    eng.model_config = types.SimpleNamespace(hf_config=model.config, enable_activation_offload=False)
    eng.engine_config = engine_config or types.SimpleNamespace(entropy_checkpointing=False)
    eng.pad_to_length = eng.use_ulysses_sp = eng.pass_packed_cu_seqlens = False
    eng.ulysses_device_mesh, eng.ulysses_sequence_parallel_size = None, 1
    eng._autocast_dtype, eng.scaler = torch.float32, None
    if original:
        eng.forward_step = types.MethodType(unpatched(type(eng).forward_step), eng)
    return eng


def fsdp_actor(overrides=()):
    """verl's actor on one GPU as its worker builds it (engine_workers.py:630-690), from the recipe composed with
    `overrides`: FSDPEngineWithLMHead(...).initialize() with the worker's engine settings, the loss the worker binds
    (score centering on or off), and the TrainingWorker that update_actor calls, without its __init__ (Ray and the
    process group: conftest's one_gpu_group). -> (engine, loss_fn, worker, composed config)."""
    import os
    from functools import partial

    import training.verl_ext  # noqa: F401  (our patches, as VERL_USE_EXTERNAL_MODULES applies them in a worker)
    from training.verl_ext.tests.conftest import ROOT
    from training.verl_ext.tests.test_compose import compose
    from verl.trainer.ppo.score_centering import score_centering_ppo_loss
    from verl.utils.config import omega_conf_to_dataclass
    from verl.utils.flops_counter import FlopsCounter
    from verl.utils.profiler import DistProfiler
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.engine_workers import TrainingWorker
    from verl.workers.utils.losses import ppo_loss

    os.chdir(ROOT)
    cfg = compose(list(overrides))
    a = cfg.actor_rollout_ref
    mc, ac = omega_conf_to_dataclass(a.model), omega_conf_to_dataclass(a.actor)
    ac.model_config = mc
    ec = ac.engine
    ec.use_dynamic_bsz = a.actor.use_dynamic_bsz
    ec.infer_max_token_len_per_gpu = a.rollout.log_prob_max_token_len_per_gpu
    ec.infer_micro_batch_size_per_gpu = a.rollout.log_prob_micro_batch_size_per_gpu
    ec.max_token_len_per_gpu = a.actor.ppo_max_token_len_per_gpu
    ec.micro_batch_size_per_gpu = a.actor.ppo_micro_batch_size_per_gpu
    ec.use_remove_padding = mc.get("use_remove_padding", False)
    ec.use_fused_kernels = mc.get("use_fused_kernels", False)
    eng = FSDPEngineWithLMHead(mc, ec, ac.optim, ac.checkpoint)
    eng.initialize()
    centering = (ac.policy_loss.get("rollout_correction", None) or {}).get("score_centering", False)
    loss_fn = partial(score_centering_ppo_loss if centering else ppo_loss, config=ac)
    worker = TrainingWorker.__new__(TrainingWorker)
    worker.engine, worker.loss_fn, worker.engine_config, worker.model_config = eng, loss_fn, ec, mc
    worker.device_name, worker.flops_counter = "cuda", FlopsCounter(mc.hf_config)
    worker.profiler = DistProfiler(rank=0, config=None, tool_config=None)
    return eng, loss_fn, worker, cfg


def kept_logq(z: torch.Tensor) -> torch.Tensor:
    """vLLM's top-k then top-p on logits / T (apply_top_k_top_p: ascending sort; the top-p cut keeps the last entry),
    then log-probs over what is kept: (V,) log q, -inf outside S."""
    zs, idx = z.sort()
    zs = zs.masked_fill(zs < zs[-TOP_K], float("-inf"))
    drop = zs.softmax(-1).cumsum(-1) <= 1 - TOP_P
    drop[-1] = False
    return torch.full_like(z, float("-inf")).scatter(0, idx, zs.masked_fill(drop, float("-inf")).log_softmax(-1))


@torch.no_grad()
def rollout(model, gen, P: int, R: int, adv: float, tool=(), noise: float = 0.3) -> dict:
    """One sample in verl's v1 layout (agent_loop.py:160-190): R tokens sampled from `model` as vLLM samples them.
    The sampler is not the trainer: its head is the top K of q' = q renormalized over S after N(0, noise) noise on
    log q, and old_log_probs = log q'(y). Positions in `tool` are not sampled (a tool output): a random token, a
    dummy head, not complete, not trained."""
    from verl.trainer.ppo.score_centering import dummy_rollout_topk, pad_rollout_topk

    V = model.config.get_text_config().vocab_size
    seq = torch.randint(2, V, (P,), generator=gen).tolist()
    dummy_ids, dummy_lp = dummy_rollout_topk(1, K)
    head_ids, head_lp, old = [], [], []
    for r in range(R):
        if r in tool:
            seq.append(int(torch.randint(2, V, (1,), generator=gen)))
            head_ids.append(dummy_ids[0])
            head_lp.append(dummy_lp[0])
            old.append(0.0)
            continue
        q = kept_logq(model(input_ids=torch.tensor([seq])).logits[0, -1].float() / T)
        y = int(torch.multinomial(q.exp(), 1, generator=gen))
        q_sampler = (q + noise * torch.randn(q.shape, generator=gen)).log_softmax(-1)     # -inf stays outside S
        lp, top = q_sampler.sort(descending=True)
        head_ids.append(top[:K].int())
        head_lp.append(lp[:K])
        old.append(float(q_sampler[y]))
        seq.append(y)
    ids, lps = pad_rollout_topk(torch.stack(head_ids), torch.stack(head_lp), prompt_length=P)
    complete = torch.ones(P + R, dtype=torch.bool)
    complete[[P - 1 + r for r in tool]] = False
    mask = torch.tensor([int(r not in tool) for r in range(R)])
    seq = torch.tensor(seq)
    return dict(prompts=seq[:P], responses=seq[P:], input_ids=seq, attention_mask=torch.ones(P + R, dtype=torch.long),
                position_ids=torch.arange(P + R), response_mask=mask, loss_mask=mask.clone(),
                old_log_probs=torch.tensor(old), advantages=torch.full((R,), float(adv)), rollout_topk_ids=ids,
                rollout_topk_log_probs=lps, rollout_support_complete=complete, back=torch.zeros(P + R, dtype=torch.long))


def padding_row(P: int = 3) -> dict:
    """A row as verl's padding_utils.py builds to fill a batch: EOS tokens, a 1-token response, nothing trained."""
    from verl.trainer.ppo.score_centering import dummy_rollout_topk

    ids, lps = dummy_rollout_topk(P + 1, K)
    eos, zero = torch.full((P + 1,), EOS), torch.zeros(1, dtype=torch.long)
    return dict(prompts=eos[:P], responses=eos[P:], input_ids=eos, attention_mask=torch.ones(P + 1, dtype=torch.long),
                position_ids=torch.arange(P + 1), response_mask=zero, loss_mask=zero.clone(),
                old_log_probs=torch.zeros(1), advantages=torch.zeros(1), rollout_topk_ids=ids,
                rollout_topk_log_probs=lps, rollout_support_complete=torch.ones(P + 1, dtype=torch.bool),
                back=torch.zeros(P + 1, dtype=torch.long))


def nested(samples):
    """One nested (jagged) row per sample, as the trainer reads its batch from the transfer queue, which nests every
    non-scalar field whatever the shapes (transfer_queue/storage/managers/base.py:666-672). list_of_dict_to_tensordict,
    used for the puts, would stack fields of equal shape into a dense tensor (always, for one sample), which the
    unpadded forward cannot read."""
    from tensordict import TensorDict

    return TensorDict({key: torch.nested.as_nested_tensor([s[key] for s in samples], layout=torch.jagged)
                       for key in samples[0]}, batch_size=[len(samples)])


def batch(samples, **flags):
    """verl's v1 batch as the actor gets it (nested), with the fields its trainer sets. global_batch_size counts the
    rows on every data-parallel rank."""
    from verl.utils import tensordict_utils as tu

    data = nested(samples)
    tu.assign_non_tensor(data, **{"temperature": T, "score_centering": True, "calculate_entropy": False,
                                  "use_dynamic_bsz": False, "micro_batch_size_per_gpu": 1,
                                  "global_batch_size": len(samples), **flags})
    return data


def micro_batches(data):
    """What forward_backward_batch hands forward_step on one rank: the global counts set, then one row each."""
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.utils import prepare_micro_batches

    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(data["loss_mask"].values().sum()), sp_size=1)
    return prepare_micro_batches(data)[0]


def value(metric) -> tuple[str, float]:
    """A metric as (how verl aggregates it over micro-batches, its value)."""
    if hasattr(metric, "aggregate"):                     # verl.utils.metric.Metric
        return metric.aggregation.value, float(metric.aggregate())
    return "plain", float(metric.detach() if isinstance(metric, torch.Tensor) else metric)
