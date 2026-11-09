"""Gemma 4 + LoRA pieces shared by SFT (training/sft_train.py) and RL (training/rl/), so the two cannot drift.

- Base weights: the int4 compressed-tensors checkpoint unpacked to bf16 (run_compressed=False): the exact values the
  scorer's int4 kernel computes with. Ship the adapter separately; never merge it into the int4 weights.
- Attention: E2B global layers have head_dim 512 and 1 KV head; SDPA with GQA has no fused kernel for that and falls
  back to "math" (31 GB at 32k). GQA is turned off (transformers repeats the KV head) and the forward must run under
  `sdpa_ctx()` (memory-efficient kernel only, never a silent fallback).
- Final hidden state: read from the final norm through a hook; output_hidden_states=True would keep every layer's
  output on the GPU. The LM head is the tied input embedding.
- attention="flex_swa" (RL trainer, 2026-11-01): the sliding-window layers (head_dim 256, window 512) run FlexAttention
  with a block mask, which skips the key blocks outside the window instead of computing the full T x T and masking it;
  the global layers (head_dim 512, which FlexAttention cannot fit in the RTX 5090's 101 KB of shared memory per block)
  stay on SDPA, plain causal. The caller passes the masks (attention_masks(model, T)). Measured on run-3 segments:
  forward+backward 1.8-2.0x faster, log-probs as close to vLLM's as SDPA's, BUT on some long segments the LoRA
  gradient is wrong (run-3 step 29, segment of 10,856 tokens: 57x; tokens after the last target change it), although
  the kernel alone is exact on the same tensors (journal CORRECT 2026-11-01). Off by default; do not train with it.
  One unpadded sequence per forward only.
- attention="flex_swa_f32full" (RL trainer, 2026-11-01): flex_swa with the global layers' attention in fp32 (q/k/v
  upcast, SDPA causal, output back to bf16). The bad gradients start in layers 6-8, just under the first global
  layer (9), and come mostly from the bf16 backward of the global layers. Per-segment gradient norms over run-3
  step 29 (295 segments, vs the median of 5 setups): segments >2x / max / seconds: sdpa 8 / 12.8x / 1409,
  flex_swa 12 / 54.2x / 900, flex_swa_f32full 7 / 15.1x / 875 (runs/attn_spikes, journal 2026-11-01).
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch


# FlexAttention backward tiles for head_dim 256: torch's sm_12x default (64/64/64/64, 1 stage) needs 114,688 B of
# shared memory, the RTX 5090 has 101,376; halving the two inner tiles fits (and is no slower on our segments)
SWA_KERNEL_OPTIONS = {"bwd_BLOCK_M1": 32, "bwd_BLOCK_N1": 64, "bwd_BLOCK_M2": 64, "bwd_BLOCK_N2": 32, "bwd_num_stages": 1}
ATTENTION = ("sdpa", "flex_swa", "flex_swa_f32full")
FLEX = ("flex_swa", "flex_swa_f32full")


def flex_swa_attention(module, query, key, value, attention_mask, **kwargs):
    """attn_implementation "flex_swa": a BlockMask (sliding layers) -> FlexAttention, no mask (global layers) -> SDPA
    causal."""
    from torch.nn.attention.flex_attention import BlockMask
    from transformers.integrations.flex_attention import flex_attention_forward
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if isinstance(attention_mask, BlockMask):
        return flex_attention_forward(module, query, key, value, attention_mask, kernel_options=SWA_KERNEL_OPTIONS,
                                      **kwargs)
    if attention_mask is not None:
        raise ValueError("flex_swa: global layers take no mask (one unpadded sequence, causal)")
    return sdpa_attention_forward(module, query, key, value, None, is_causal=True, **kwargs)


def flex_swa_f32full_attention(module, query, key, value, attention_mask, **kwargs):
    """attn_implementation "flex_swa_f32full": sliding layers as flex_swa; global layers SDPA causal in fp32."""
    from transformers.integrations.sdpa_attention import repeat_kv

    if attention_mask is not None:
        return flex_swa_attention(module, query, key, value, attention_mask, **kwargs)
    g = module.num_key_value_groups
    out = torch.nn.functional.scaled_dot_product_attention(
        query.float(), repeat_kv(key, g).float(), repeat_kv(value, g).float(), is_causal=True,
        scale=kwargs["scaling"])
    return out.to(query.dtype).transpose(1, 2).contiguous(), None


def patch_attention():
    import transformers.integrations.sdpa_attention as sa
    from transformers import AttentionInterface

    sa.use_gqa_in_sdpa = lambda attention_mask, key: False
    AttentionInterface.register("flex_swa", flex_swa_attention)
    AttentionInterface.register("flex_swa_f32full", flex_swa_f32full_attention)


def sdpa_ctx():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])


def ple_on_cpu(model, out_device="cuda"):
    """embed_tokens_per_layer (E4B: 262k x 42 layers x 256, 5.6 GB bf16) on the CPU. It is a plain lookup times a
    power-of-two scale, with no gradient: it runs on the CPU and only its output (seq x 10752) moves to `out_device`.
    Exact on any device. Returns the module."""
    ple = base_of(model).model.language_model.embed_tokens_per_layer.to("cpu").requires_grad_(False)
    ple.register_forward_pre_hook(lambda m, args: (args[0].to("cpu"),))
    ple.register_forward_hook(lambda m, args, out: out.to(out_device))
    return ple


def offload_frozen_parts(model):
    """E4B: move frozen weights the text forward does not need on the GPU to CPU (~6.5 GB): the per-layer embeddings
    (ple_on_cpu) and the audio and vision towers, which are never called on text-only input."""
    ple_on_cpu(model)
    for name in ("audio_tower", "vision_tower"):
        if getattr(model.model, name, None) is not None:
            getattr(model.model, name).to("cpu")
    torch.cuda.empty_cache()
    print(f"offloaded per-layer embeddings + towers to CPU | {torch.cuda.memory_allocated() / 1e9:.1f} GB on GPU")


def fsdp_ready(model):
    """Before FSDP2 wraps the model:
    - drop the vision and audio towers (frozen, never called on text-only input): nothing of them to shard or gather;
      the LoRA adapter does not touch them, so the saved adapter is unchanged;
    - the 276 int64 `weight_shape` tensors the int4 unpacking leaves as parameters become buffers (FSDP2 shards only
      floating-point parameters)."""
    m = base_of(model).model
    for name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if getattr(m, name, None) is not None:
            setattr(m, name, None)
    for mod in model.modules():
        for name, p in list(mod._parameters.items()):
            if p is not None and not p.is_floating_point():
                del mod._parameters[name]
                mod.register_buffer(name, p.data, persistent=False)


def load_base(model_dir: str | Path, offload_ple: bool = False, attention: str = "sdpa", device: str = "cuda"):
    """device: "cuda" (one GPU), "cuda:N" (a DDP rank), "cpu" (FSDP: each rank's shard moves to its GPU later)."""
    from transformers import AutoModelForCausalLM, CompressedTensorsConfig

    if attention not in ATTENTION:
        raise ValueError(f"attention {attention!r} not in {ATTENTION}")
    patch_attention()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa",
        quantization_config=CompressedTensorsConfig(run_compressed=False),
    )
    if device == "cpu":
        # compressed-tensors "dispatches" a CPU-loaded model: each module's _parameters becomes an OffloadCache that
        # hands out a new Parameter object per access, which FSDP2 cannot track ("Some parameters are not in the
        # module tree", 2026-11-01). Undo it; the weights stay where they are.
        from compressed_tensors.offload import remove_dispatch

        remove_dispatch(model)
    if attention in FLEX:
        model.set_attn_implementation(attention)
    model.config.use_cache = False
    if offload_ple:
        if device == "cpu":
            raise ValueError("offload_ple needs the model on the GPU (not with FSDP)")
        offload_frozen_parts(model)
    return model


def base_of(model):
    """The transformers model under a PeftModel (or the model itself); a DDP wrapper is looked through."""
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def attention_masks(model, seq_len: int) -> dict | None:
    """forward(attention_mask=...) for one unpadded sequence: under flex_swa / flex_swa_f32full the per-layer-type
    masks (Gemma 4 takes a dict), else None (SDPA builds its own)."""
    base = base_of(model)
    if base.config._attn_implementation not in FLEX:
        return None
    from torch.nn.attention.flex_attention import create_block_mask

    w = base.config.get_text_config().sliding_window
    swa = create_block_mask(lambda b, h, q, k: (q >= k) & (q - k < w), None, None, seq_len, seq_len, device="cuda",
                            _compile=True)
    return {"full_attention": None, "sliding_attention": swa}


@contextmanager
def final_hidden(model):
    """with final_hidden(model) as grab: model(...); h = grab["h"]  -> output of the final norm (B, T, H)."""
    grab = {}
    hook = base_of(model).model.language_model.norm.register_forward_hook(lambda m, a, o: grab.__setitem__("h", o))
    try:
        yield grab
    finally:
        hook.remove()


def lm_head_weight(model) -> torch.Tensor:
    """The tied embedding. Under FSDP2 read it after the forward: its group stays gathered until the backward
    (Accelerate: reshard_after_forward=False); a still-sharded DTensor is gathered here."""
    w = base_of(model).get_output_embeddings().weight
    from torch.distributed.tensor import DTensor

    return w.full_tensor() if isinstance(w, DTensor) else w
