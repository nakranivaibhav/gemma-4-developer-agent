"""Patches on verl's FSDP actor: it trains the weights vLLM serves, the way training/rl/train_step.py does
(docs/async_rl.md 6). Each patch replaces or wraps engine methods and marks them (registry.mark)."""
from __future__ import annotations

import logging
from types import ModuleType

from training.verl_ext.patches.registry import mark, patch, when_imported

log = logging.getLogger(__name__)
ENGINE = "verl.workers.engine.fsdp.transformer_impl"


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
    off. Gradient checkpointing as verl sets it (use_reentrant False, as train_step.load_policy). Test:
    test_actor_load.py (parameters, buffers and attention equal to load_policy's).
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.FSDPEngine
        orig = cls._build_module

        def _build_module(self):
            import torch

            from training import gemma_lora
            from verl.utils.torch_dtypes import PrecisionType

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
def actor_lora_dropout_zero() -> None:
    """Every Dropout in the actor at p 0 after the init adapter loads, as train_step.py load_policy does.

    The init adapter's config carries lora_dropout 0.05 and verl loads it as is (_build_lora_module,
    PeftModel.from_pretrained); in train mode that drops 5% of the LoRA input at random, while vLLM, which sampled
    the tokens, has no dropout. Test: test_actor_load.py.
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
            log.info("verl_ext T11: %d Dropout modules set to p 0", n)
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
      5.6 GB less on each GPU, the same values.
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
            full_state = module.state_dict()
            kwargs = {"mesh": self.device_mesh, "offload_policy": None, "reshard_after_forward": ec.reshard_after_forward,
                      "mp_policy": MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32),
                      "ignored_params": ignored}
            apply_fsdp2(module, kwargs, ec)
            module.set_reshard_after_forward(False, recurse=False)                  # T15
            fsdp2_load_full_state_dict(module, full_state, self.device_mesh, None)
            gemma_lora.ple_on_cpu(module, out_device=self.device_mesh.device_type)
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
