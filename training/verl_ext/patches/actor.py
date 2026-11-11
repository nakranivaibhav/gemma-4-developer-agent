"""Patches on verl's FSDP actor: it trains the weights vLLM serves, the way training/rl/train_step.py does
(docs/async_rl.md 6). Each patch replaces or wraps engine methods and marks them (registry.mark)."""
from __future__ import annotations

import logging
from types import ModuleType

from training.verl_ext.patches.registry import mark, patch, when_imported

log = logging.getLogger(__name__)
ENGINE = "verl.workers.engine.fsdp.transformer_impl"


def refuse_unmatched(engine) -> None:
    """T1: settings verl accepts that would make the actor compute or sync unlike our trainer (block B review,
    2026-11-09). Each is refused before anything loads."""
    ec, mc, oc = engine.engine_config, engine.model_config, engine.optimizer_config
    qat = getattr(ec, "qat", None)
    checks = (
        ("fsdp_config.qat.enable: fake-quant layers over the unpacked int4 weights", bool(qat and qat.enable)),
        ("fsdp_config.full_determinism: other kernels and NCCL settings", bool(ec.full_determinism)),
        ("ulysses_sequence_parallel_size above 1: T4 scores whole rows", ec.ulysses_sequence_parallel_size != 1),
        ("fsdp_config.use_no_sync_for_gradient_accumulation false: a gradient sync after every row, ours syncs once "
         "per step (training/rl/dist.py)", not ec.use_no_sync_for_gradient_accumulation),
        ("model.use_liger", bool(mc.use_liger)),
        ("model.override_config keys other than attn_implementation: T1 reads the model config from disk, T4 would "
         "read the override", bool(set(mc.override_config or {}) - {"attn_implementation"})),
        ("optim other than AdamW from torch.optim with no override_optimizer_config", oc is not None and (
            oc.optimizer != "AdamW" or oc.optimizer_impl != "torch.optim" or bool(oc.override_optimizer_config))),
    )
    bad = [name for name, hit in checks if hit]
    if bad:
        raise NotImplementedError("verl_ext T1: settings our trainer does not run with: " + "; ".join(bad))


def pin_to_cpu(module):
    """T5: `module` ignores module-wide moves (.to, .cuda, .float). verl moves the whole actor to the GPU before every
    weight push (get_per_tensor_param, transformer_impl.py:993, model.to(device) in fsdp_utils.py:226): the 5.6 GB
    per-layer table would land on the GPU, and the next forward would fail, its lookup running on the CPU (block B
    review, 2026-11-09)."""
    module._apply = lambda fn, recurse=True: module
    return module


@patch("T1")
def actor_loads_like_trainer() -> None:
    """The actor's model is built by our trainer's loader, gemma_lora.load_base, so the two cannot drift:
    - T1: the int4 compressed-tensors base unpacked to bf16 (run_compressed=False). verl's _build_module passes no
      quantization_config, so the checkpoint's run_compressed (true) wins: every Linear keeps weight_packed and has no
      .weight, and PEFT fails attaching the LoRA (AttributeError, notebook 2026-11-09).
    - T2: our attention, from actor_rollout_ref.model.override_config.attn_implementation (flex_swa_f32full): loaded
      with sdpa, then switched. verl's default is flash_attention_2: not installed, and no head_dim 512.
    - T14: the rotary inverse frequencies stay fp32. verl's builder ends with module.to(bf16)
      (transformer_impl.py:333), which rounds every fp32 buffer: 0.0316228 becomes 0.0317383 on a sliding layer,
      a phase error of 1.15 rad at position 10,000 (vLLM and our trainer keep fp32).
    Also as load_base does: compressed-tensors' CPU dispatch undone (FSDP2 needs stable parameter objects), use_cache
    off. Gradient checkpointing as verl sets it (use_reentrant False, as train_step.load_policy). Before anything
    loads, refuse_unmatched refuses the settings our trainer does not run with. Test: test_actor_load.py (parameters,
    buffers and attention equal to load_policy's), test_actor_wiring.py (the refusals).
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.FSDPEngine
        orig = cls._build_module

        def _build_module(self):
            import torch

            from training import gemma_lora
            from verl.utils.torch_dtypes import PrecisionType

            refuse_unmatched(self)
            mc = self.model_config
            if mc.model_type != "language_model" or PrecisionType.to_dtype(self.engine_config.model_dtype) != torch.bfloat16:
                raise NotImplementedError(f"verl_ext T1: bf16 language models only, not {mc.model_type} in "
                                          f"{self.engine_config.model_dtype}")
            attention = mc.hf_config._attn_implementation
            if attention not in gemma_lora.ATTENTION:
                raise ValueError(f"verl_ext T1: attention {attention!r}; set actor_rollout_ref.model.override_config."
                                 f"attn_implementation to one of {gemma_lora.ATTENTION}")
            module = gemma_lora.load_base(mc.local_path, attention=attention, device="cpu")
            if mc.enable_gradient_checkpointing:
                module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            log.info("verl_ext T1: %s loaded by gemma_lora.load_base, attention %s", mc.local_path, attention)
            return module

        cls._build_module = mark(_build_module, orig, "T1")

    when_imported(ENGINE, apply)


@patch("T11")
def actor_lora_like_trainer() -> None:
    """The LoRA as train_step.py load_policy builds it: every Dropout at p 0, every trainable tensor fp32.

    - The init adapter's config carries lora_dropout 0.05 and verl loads it as is (_build_lora_module,
      PeftModel.from_pretrained); in train mode that drops 5% of the LoRA input at random, while vLLM, which sampled
      the tokens, has no dropout.
    - A new LoRA (lora_adapter_path null) is cast to fp32: verl casts it to the base dtype, bf16
      (transformer_impl.py:376-386): bf16 holds 8 significant bits, so an AdamW step under about 0.2% of a weight
      rounds away. A loaded adapter is fp32 already (PeftModel.from_pretrained up-casts it). T12 refuses any
      trainable tensor left in another dtype.
    Test: test_actor_load.py, test_actor_wiring.py.
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.FSDPEngine
        orig = cls._build_lora_module

        def _build_lora_module(self, module):
            import torch

            module = orig(self, module)
            n = 0
            for m in module.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.p, n = 0.0, n + 1
            cast = [p for p in module.parameters() if p.requires_grad and p.dtype != torch.float32]
            for p in cast:
                p.data = p.data.float()
            log.info("verl_ext T11: %d Dropout modules set to p 0, %d trainable tensors cast to fp32", n, len(cast))
            return module

        cls._build_lora_module = mark(_build_lora_module, orig, "T11")

    when_imported(ENGINE, apply)


@patch("T12")
def actor_fsdp2_like_trainer() -> None:
    """FSDP2 wraps the actor so it computes in our trainer's dtypes (training/rl/dist.py), in verl's layout (each
    decoder layer one group, the rest the root):
    - T12: MixedPrecisionPolicy(param_dtype=None, reduce_dtype=fp32) and no autocast: the base computes in bf16 and
      the LoRA in fp32, as under Accelerate's mixed_precision "no". verl casts every parameter to bf16 and wraps each
      forward in a bf16 autocast (transformer_impl.py:396-404, 457-459, 1580-1586). Not param_dtype=fp32: that would
      upcast the bf16 base.
    - T13: gemma_lora.fsdp_ready first: the vision and audio towers dropped, and the int64 weight_shape parameters
      that the int4 unpacking leaves made buffers (fully_shard raises on them). Before verl takes the full state dict
      it broadcasts, so neither is in it.
    - T5: the per-layer embedding table stays out of FSDP and on the CPU, looked up there (gemma_lora.ple_on_cpu):
      5.6 GB less on each GPU, the same values. pin_to_cpu keeps it there through verl's whole-model moves.
    - T15: the root unit (final norm, per-layer projection and its norm, 57 MB on E4B) stays gathered from the
      forward to the backward, FSDP2's own default for a root. verl's explicit reshard_after_forward=True frees it
      after the forward, and FSDP gathers it again only when the gradient reaches the model's output; T4's step
      takes the final hidden state from a hook instead, so the backward found freed weights (setStorage ... storage
      of size 0, 2-rank test 2026-11-09). The decoder layers keep verl's setting.
    - T16: the token embedding, which is also the LM head (tied), stays out of FSDP: one frozen bf16 copy on each
      GPU, never gathered. Sharded, it was gathered from the start of the forward to the end of the backward, a
      second copy next to the shard: 1.34 GB more than our trainer at every row length on one GPU (GPU memory
      snapshot, 2026-11-09), and on N GPUs still 1.34 / N more at the peak. Cost: 1.34 x (1 - 1/N) GB more while
      idle, which only matters when vLLM shares the GPU. It must stay frozen: a trainable embedding would miss
      FSDP2's gradient sync, so T12 refuses one.
    T3 (Gemma 4's KV sharing under FSDP2) needs no change on transformers 5.13.1. Refused: FSDP1, CPU offload, a
    forward-only engine, activation offload, verl's mixed_precision block. Test: test_actor_wiring.py (2 ranks).
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.FSDPEngine
        orig = cls._build_fsdp_module

        def _build_fsdp_module(self, module):
            import torch
            from torch.distributed.fsdp import MixedPrecisionPolicy

            from training import gemma_lora
            from verl.utils.fsdp_utils import apply_fsdp2, fsdp2_load_full_state_dict

            ec = self.engine_config
            if (ec.strategy != "fsdp2" or ec.offload_policy or ec.param_offload or ec.forward_only
                    or ec.mixed_precision is not None or self.model_config.enable_activation_offload):
                raise NotImplementedError("verl_ext T12: fsdp2 only, without offload, forward_only, mixed_precision "
                                          "or activation offload")
            gemma_lora.fsdp_ready(module)
            text = gemma_lora.base_of(module).model.language_model
            ignored = {*text.embed_tokens_per_layer.parameters(), *text.embed_tokens.parameters()}     # T5, T16
            if any(p.requires_grad for p in ignored):
                raise NotImplementedError("verl_ext T16: a trainable embedding (a LoRA on it, or modules_to_save) "
                                          "would sit outside FSDP2 and miss its gradient sync across ranks")
            if any(p.requires_grad and p.dtype != torch.float32 for p in module.parameters()):
                raise NotImplementedError("verl_ext T12: a trainable tensor not in fp32 (T11 casts the LoRA)")
            full_state = module.state_dict()
            kwargs = {"mesh": self.device_mesh, "offload_policy": None, "reshard_after_forward": ec.reshard_after_forward,
                      "mp_policy": MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32),
                      "ignored_params": ignored}
            apply_fsdp2(module, kwargs, ec)
            module.set_reshard_after_forward(False, recurse=False)                  # T15
            fsdp2_load_full_state_dict(module, full_state, self.device_mesh, None)
            pin_to_cpu(gemma_lora.ple_on_cpu(module, out_device=self.device_mesh.device_type))          # T5
            self._autocast_dtype, self.scaler = torch.float32, None
            log.info("verl_ext T12: FSDP2 in the trainer's dtypes, per-layer embeddings on the CPU, token embedding "
                     "unsharded")
            return module

        cls._build_fsdp_module = mark(_build_fsdp_module, orig, "T12")

    when_imported(ENGINE, apply)


@patch("T17")
def actor_expandable_segments() -> None:
    """The actor's CUDA allocator uses expandable segments, as train_step.py runs (it sets PYTORCH_CUDA_ALLOC_CONF
    before importing torch). Without them the 28,672-token row ran out of memory with 1.01 GiB reserved but unusable
    (test_actor_parity.py, 2026-11-09). verl switches them on only after a colocated weight sync
    (engine_workers.py:881), never on the disaggregated path, and a job-wide PYTORCH_CUDA_ALLOC_CONF is not an option:
    vLLM's sleep-mode allocator asserts it is off (vllm/device_allocator/cumem.py:132). So the switch is made in the
    actor's own process when FSDPEngine.initialize starts, before its first GPU allocation: PEFT loads the init
    adapter onto the GPU in _build_lora_module (0.585 GB on E4B), and FSDP's LoRA shards later reuse that memory.
    Safe with our weight sync: the NCCL checkpoint engine copies into cupy buffers, outside torch's allocator, and
    the colocated path switches the setting off around its CUDA IPC buffers itself (engine_workers.py:822).
    Test: test_actor_parity.py test_actor_as_built.
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.FSDPEngine
        orig = cls.initialize

        def initialize(self):
            from verl.utils.device import set_expandable_segments

            if self.device_mesh.device_type == "cuda":
                set_expandable_segments(True)
                log.info("verl_ext T17: expandable segments on")
            return orig(self)

        cls.initialize = mark(initialize, orig, "T17")

    when_imported(ENGINE, apply)


@patch("T4")
def actor_scores_kept_set() -> None:
    """The actor scores over vLLM's kept set S, as our trainer does, and never builds the full logits (15.0 GB for
    28,672 tokens). FSDPEngineWithLMHead.forward_step becomes ops/kept_step.py forward_step: one row per
    micro-batch, the model run with logits_to_keep=1, the trained positions scored from their final hidden states
    over the S rows of the LM head only (ops/kept_scorer.py), and verl's own score-centering correction and loss on
    the result. T6: target j + 1 is scored from hidden state j - back[j + 1] when the batch carries `back`.
    FSDPEngine.forward_backward_batch runs under gemma_lora.sdpa_ctx(): the forward and the checkpoint recompute in
    the backward use the memory-efficient SDPA kernel only, as train_step.py (any other kernel would recompute
    different activations, or fall back to "math" on the head_dim 512 layers). Test: test_actor_wiring.py.
    """
    def apply(mod: ModuleType) -> None:
        head, base = mod.FSDPEngineWithLMHead, mod.FSDPEngine
        orig_step, orig_batch = head.forward_step, base.forward_backward_batch

        def forward_step(self, micro_batch, loss_function, forward_only):
            from training.verl_ext.ops import kept_step

            return kept_step.forward_step(self, micro_batch, loss_function, forward_only)

        def forward_backward_batch(self, data, loss_function, forward_only=False):
            from training import gemma_lora

            with gemma_lora.sdpa_ctx():
                return orig_batch(self, data, loss_function, forward_only)

        head.forward_step = mark(forward_step, orig_step, "T4")
        base.forward_backward_batch = mark(forward_backward_batch, orig_batch, "T4")

    when_imported(ENGINE, apply)


@patch("T18")
def metrics_over_uneven_ranks() -> None:
    """Each metric merged over ranks as verl's formula gives for equal counts, when ranks report unequal counts.

    T4 reports no metrics for a row with nothing to train (verl pads batches with such rows), so ranks can hold
    unequal numbers of values for one metric, and a rank holding only padding reports none. verl's merge,
    Metric.aggregate_dp, raises on unequal counts (verl/utils/metric/utils.py:143), after the optimizer step; and
    it divides by the ranks that reported, so a SUM metric (each row's share of the global token mean, losses.py:91)
    would grow when a rank reports none (block B review, 2026-11-09). The wrapper on the worker's gather
    (engine_workers.py:241) merges such a metric itself, over all n ranks of the group, and hands verl one value:
    SUM = the sum of all values / n, MEAN = the mean of all values, MIN and MAX over all values. Equal counts on
    every rank: verl's own merge, untouched. Test: test_actor_wiring.py, fsdp_worker.py on 2 ranks.
    """
    def apply(mod: ModuleType) -> None:
        orig = mod.allgather_dict_into_dict

        def allgather_dict_into_dict(data, group=None):
            import numpy as np
            import torch.distributed as dist
            from verl.utils.metric.utils import AggregationType, Metric

            got = orig(data=data, group=group)
            n = dist.get_world_size(group=group)
            for key, ms in got.items():
                if not ms or not all(isinstance(m, Metric) for m in ms):
                    continue
                if len(ms) == n and len({len(m.values) for m in ms}) == 1:
                    continue
                values, agg = [v for m in ms for v in m.values], ms[0].aggregation
                merged = sum(values) / n if agg == AggregationType.SUM else Metric._aggregate(values, agg)
                got[key] = [Metric(agg, float(np.asarray(merged)))]
            return got

        mod.allgather_dict_into_dict = mark(allgather_dict_into_dict, orig, "T18")

    when_imported("verl.workers.engine_workers", apply)


@patch("W1")
def push_lora_only() -> None:
    """With a LoRA, the actor never sends vLLM its base weights.

    vLLM serves the int4 base it loads from disk (load_format auto). The actor's base is that checkpoint unpacked to
    bf16 (T1), which vLLM's int4 layers cannot take. verl's naive push asks the engine for the LoRA only
    (base_sync_done=True, engine_workers.py:840). Its other backends ask for every weight (engine_workers.py:816), as
    does a first push after a dummy load (engine_workers.py:851), and model.lora.merge sends the merged weights. Those
    raise here, until phase 5 makes the other backends send the LoRA only. Test: test_actor_wiring.py.
    """
    def apply(mod: ModuleType) -> None:
        orig = mod.FSDPEngine.get_per_tensor_param

        def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
            if self._is_lora and (not base_sync_done or self.model_config.lora.get("merge", False)):
                raise RuntimeError("verl_ext W1: the actor would push its bf16 base to vLLM; only the naive backend "
                                   "without model.lora.merge pushes the LoRA alone (rollout.checkpoint_engine.backend, "
                                   "docs/async_rl.md phase 5)")
            return orig(self, layered_summon=layered_summon, base_sync_done=base_sync_done, **kwargs)

        mod.FSDPEngine.get_per_tensor_param = mark(get_per_tensor_param, orig, "W1")

    when_imported(ENGINE, apply)


@patch("W2")
def no_rollout_weight_quantizer() -> None:
    """The actor gets no quantizer for the weights it pushes.

    For a base with a compressed-tensors quantization_config, verl's worker builds one when it starts, to quantize a
    pushed base the way vLLM serves it (engine_workers.py:733-740), and verl's FSDP engine refuses to take it ("does
    not support trainer-side rollout quantization", engine/base.py:169). Only the LoRA is pushed (W1), so it would
    never run. A rollout.quantization override is refused: vLLM would re-quantize the served model, which Kaggle
    serves as the checkpoint is. Test: test_actor_wiring.py.
    """
    def apply(mod: ModuleType) -> None:
        orig = mod.dispatch_rollout_weight_quantizer

        def dispatch_rollout_weight_quantizer(*, model_config, rollout_config, qat_config=None):
            q = getattr(rollout_config, "quantization", None)
            if q is not None and (getattr(q, "linear", None) or getattr(q, "moe", None)
                                  or getattr(q, "config_file", None)):
                raise NotImplementedError("verl_ext W2: rollout.quantization would re-quantize the served model; "
                                          "Kaggle serves the checkpoint as it is")
            return None

        mod.dispatch_rollout_weight_quantizer = mark(dispatch_rollout_weight_quantizer, orig, "W2")

    when_imported("verl.workers.engine_workers", apply)


def registered_like(new, orig):
    """verl's @register keeps its dispatch settings on the function; a wrapper of a worker method needs them too."""
    from verl.single_controller.base.decorator import MAGIC_ATTR

    setattr(new, MAGIC_ATTR, getattr(orig, MAGIC_ATTR))
    return new


@patch("W3")
def push_lora_over_checkpoint_engine() -> None:
    """separate_async pushes the LoRA alone over the checkpoint engine (nccl), as the naive push does in place.

    verl's disaggregated push asks the actor for every weight (engine_workers.py:816, get_per_tensor_param() with
    base_sync_done=False), which W1 refuses, and its receiver loads what arrives as base weights
    (checkpoint_engine/base.py CheckpointEngineWorker.update_weights, no peft_config). blockg_2p2 stopped there at its
    first push (2026-11-10). Here the actor sends the LoRA tensors (base_sync_done=True: the same tensors and names the
    naive push hands vLLM) and the receiver hands them on with base_sync_done=True and the adapter's LoraConfig, read
    from model.lora_adapter_path (the actor's is PeftModel.from_pretrained of that folder, T11), so vLLM swaps its LoRA
    (update_weights_from_ipc: remove_lora, add_lora) and keeps its int4 base. The naive and delta paths, a full model
    and model.lora.merge go to verl's code unchanged (W1 still guards those). Test: test_actor_wiring.py.
    """
    def sender(mod: ModuleType) -> None:
        orig = mod.ActorRolloutRefWorker.update_weights

        async def update_weights(self, global_steps: int = None, mode: str = "auto"):
            backend = mode if mode != "auto" else self.config.rollout.checkpoint_engine.backend
            engine = self.actor.engine
            merge = engine.model_config.lora.get("merge", False)  # peft_merge is set only on workers with a rollout
            if backend in ("naive", "delta_sharded") or not engine._is_lora or merge:      # (DetachActorWorker has none)
                return await orig(self, global_steps=global_steps, mode=mode)
            params, _ = engine.get_per_tensor_param(base_sync_done=True)
            metrics = await self.checkpoint_engine.send_weights(params, global_steps=global_steps)
            if engine.is_param_offload_enabled:
                engine.to("cpu", model=True, optimizer=False, grad=False)
            return metrics or {}

        mod.ActorRolloutRefWorker.update_weights = mark(registered_like(update_weights, orig), orig, "W3")

    def receiver(mod: ModuleType) -> None:
        orig = mod.CheckpointEngineWorker.update_weights

        async def update_weights(self, global_steps: int = None):
            lora = lora_config_of(self.model_config)
            if lora is None:
                return await orig(self, global_steps=global_steps)
            weights = self.checkpoint_engine.receive_weights(global_steps=global_steps)
            await self.server_adapter.update_weights(
                weights, global_steps=global_steps, peft_config=lora, base_sync_done=True,
                wire_format=getattr(self.checkpoint_engine, "wire_format", "named_tensors"))

        mod.CheckpointEngineWorker.update_weights = mark(registered_like(update_weights, orig), orig, "W3")

    when_imported("verl.workers.engine_workers", sender)
    when_imported("verl.checkpoint_engine.base", receiver)


def lora_config_of(model_config):
    """The actor's LoraConfig (PeftModel.from_pretrained of model.lora_adapter_path) as the dict the naive push sends
    vLLM (get_per_tensor_param: peft_config.to_dict(); vLLM's PEFTHelper.from_dict needs a dict), or None without a
    LoRA or with model.lora.merge. A LoRA built from lora_rank alone has no folder to read it from: refused."""
    lora = model_config.get("lora", {}) or {}
    if lora.get("merge", False) or not (model_config.get("lora_rank", 0) or model_config.get("lora_adapter_path")):
        return None
    path = model_config.get("lora_adapter_path")
    if not path:
        raise RuntimeError("verl_ext W3: a LoRA pushed over the checkpoint engine needs model.lora_adapter_path "
                           "(its LoraConfig is read from there)")
    cached = getattr(model_config, "_verl_ext_lora", None)
    if cached is None:
        from peft import LoraConfig, TaskType

        cfg = LoraConfig.from_pretrained(path)
        if isinstance(cfg.task_type, str):              # as verl's engine does to the actor's copy
            cfg.task_type = TaskType.CAUSAL_LM
        cached = cfg.to_dict()
        object.__setattr__(model_config, "_verl_ext_lora", cached)
    return cached
