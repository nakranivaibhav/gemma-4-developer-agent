"""A tiny random Gemma 4 for CPU tests (1,052,248 parameters): every part the actor patches touch, at a size a CPU
runs in seconds. Per-layer embeddings, KV sharing (the last 2 layers reuse earlier K/V), sliding and full layers with
their own head dims, proportional RoPE with fp32 inverse frequencies, logit softcapping, tied embeddings, and the
vision and audio towers that gemma_lora.fsdp_ready drops."""
from __future__ import annotations

from pathlib import Path

import torch

TEXT = dict(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8,
            vocab_size_per_layer_input=512, sliding_window=4, final_logit_softcapping=30.0, num_kv_shared_layers=2,
            layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                         "sliding_attention", "full_attention"],
            rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6,
                                                "rope_type": "proportional"},
                             "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}})
VISION = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
              head_dim=16, global_head_dim=16)
AUDIO = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, output_proj_dims=48)
TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"   # as the model YAMLs


HEAD_GAIN = 20.0    # the final norm's gain: at T 0.7 vLLM's kept set holds 2 to 32 tokens (median 13), not ~61


def save(path: Path) -> Path:
    """Random weights (seed 0), saved in fp32. The final norm's weight is HEAD_GAIN, so the next-token distribution is
    peaked as a trained model's is (at gain 1 it is near uniform)."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=TEXT, vision_config=VISION, audio_config=AUDIO))
    with torch.no_grad():
        model.model.language_model.norm.weight.fill_(HEAD_GAIN)
    model.save_pretrained(path)
    return path


def load(path: Path, dtype: torch.dtype, lora_seed: int | None = 1):
    """The model in `dtype` (the rotary tables stay fp32, as from_pretrained keeps them), eager attention (the
    memory-efficient SDPA kernel has no CPU backend), plus a LoRA r 4 on the trained modules with random A and B
    (PEFT keeps adapters in fp32) when lora_seed is set."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="eager")
    model.config.use_cache = False
    if lora_seed is None:
        return model
    torch.manual_seed(lora_seed)
    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=TARGETS, init_lora_weights=False)
    return get_peft_model(model, cfg)
