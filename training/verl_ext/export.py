"""A verl checkpoint's LoRA as an adapter folder the Kaggle serving path loads at startup: adapter_config.json and
adapter_model.safetensors, the layout of run 9's adapter_out and of an agent's adapters/main_lora.

    envs/verl/bin/python -m training.verl_ext.export runs/rl/<run>/global_step_<N>/actor <out dir> \\
        --like agents/rl_start_e4b_pe05/adapters/main_lora

verl saves only the LoRA (actor.checkpoint.save_lora_only) as one sharded state dict per rank,
model_world_size_<W>_rank_<R>.pt, with PEFT's adapter name in the keys (`lora_A.default.weight`). The export joins
the ranks' shards in their saved dtype (verl's own merger casts to bf16; the trainer keeps the LoRA in fp32), drops the
adapter name as PEFT's save_pretrained does, and copies adapter_config.json from `--like`, the run's init adapter:
verl saves no PEFT config (lora_train_meta.json holds r and alpha, checked against it). The keys, shapes and dtypes
must equal the init adapter's.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor

FILES = ("adapter_config.json", "adapter_model.safetensors")


def load_lora(actor_dir: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's tensors, each rank's shard joined (FSDP only: a 1-D mesh, so one placement per tensor)."""
    world = json.loads((actor_dir / "fsdp_config.json").read_text())["world_size"]
    ranks = [torch.load(actor_dir / f"model_world_size_{world}_rank_{r}.pt", map_location="cpu", weights_only=False)
             for r in range(world)]
    out = {}
    for key, first in ranks[0].items():
        if not isinstance(first, DTensor):
            out[key] = first
            continue
        (place,) = first.placements
        parts = [r[key].to_local() for r in ranks]
        out[key] = torch.cat(parts, dim=place.dim) if place.is_shard() else parts[0]
    return out


def peft_name(key: str) -> str:
    """The name PEFT saves: the adapter name dropped."""
    return key.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")


def export(actor_dir: Path, out: Path, like: Path) -> Path:
    tensors = {peft_name(k): v.contiguous() for k, v in load_lora(actor_dir).items()}
    with safe_open(like / "adapter_model.safetensors", "pt") as f:
        want = {k: f.get_slice(k) for k in f.keys()}
        want = {k: (s.get_shape(), s.get_dtype()) for k, s in want.items()}
    got = {k: (list(v.shape), str(v.dtype).removeprefix("torch.")) for k, v in tensors.items()}
    dtypes = {"F32": "float32", "BF16": "bfloat16", "F16": "float16"}
    want = {k: (shape, dtypes[dt]) for k, (shape, dt) in want.items()}
    if got != want:
        missing, extra = sorted(want.keys() - got.keys()), sorted(got.keys() - want.keys())
        differ = sorted(k for k in want.keys() & got.keys() if want[k] != got[k])
        raise ValueError(f"{actor_dir} vs {like}: missing {missing[:3]} ({len(missing)}), extra {extra[:3]} "
                         f"({len(extra)}), shape/dtype {differ[:3]} ({len(differ)})")
    config = json.loads((like / "adapter_config.json").read_text())
    meta = json.loads((actor_dir / "lora_train_meta.json").read_text())
    if (meta["r"], meta["lora_alpha"]) != (config["r"], config["lora_alpha"]):
        raise ValueError(f"{actor_dir}: trained with r {meta['r']}, alpha {meta['lora_alpha']}; {like} says "
                         f"r {config['r']}, alpha {config['lora_alpha']}")
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / "adapter_model.safetensors", metadata={"format": "pt"})
    shutil.copy2(like / "adapter_config.json", out / "adapter_config.json")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("actor_dir", type=Path, help="runs/rl/<run>/global_step_<N>/actor")
    p.add_argument("out", type=Path, help="the adapter folder to write")
    p.add_argument("--like", type=Path, required=True, help="the run's init adapter (its config is copied)")
    a = p.parse_args()
    print(export(a.actor_dir, a.out, a.like))


if __name__ == "__main__":
    main()
