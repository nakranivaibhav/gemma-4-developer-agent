"""export.py: a verl LoRA checkpoint (one sharded state dict per rank, PEFT's adapter name in the keys) -> the
adapter folder Kaggle's serving path loads. On a tiny fake checkpoint written as verl writes it: DTensor shards
from two ranks joined back in their saved dtype, the adapter name dropped, the init adapter's config copied, and
every mismatch with the init adapter refused."""
from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from training.verl_ext import export

KEYS = ["base_model.model.model.language_model.layers.0.self_attn.q_proj",
        "base_model.model.model.language_model.layers.0.mlp.down_proj"]
R, ALPHA = 4, 8


def full_weights() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    out = {}
    for k in KEYS:
        out[f"{k}.lora_A.weight"] = torch.randn(R, 6, generator=g)
        out[f"{k}.lora_B.weight"] = torch.randn(10, R, generator=g)
    return out


def write_like(path, weights) -> None:
    path.mkdir()
    save_file(weights, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps({"r": R, "lora_alpha": ALPHA, "peft_type": "LORA",
                                                           "target_modules": ["q_proj", "down_proj"]}))


def write_checkpoint(path, weights, world: int, r: int = R) -> None:
    """verl's save_lora_only layout: model_world_size_W_rank_R.pt holding DTensors sharded on dim 0, keys with
    `.default.`, plus fsdp_config.json and lora_train_meta.json."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    mesh = init_device_mesh("cpu", (1,))
    path.mkdir()
    for rank in range(world):
        shard = {}
        for k, v in weights.items():
            local = v.chunk(world, dim=0)[rank].clone()
            name = k.replace(".lora_A.", ".lora_A.default.").replace(".lora_B.", ".lora_B.default.")
            shard[name] = DTensor.from_local(local, mesh, [Shard(0)], run_check=False)
        torch.save(shard, path / f"model_world_size_{world}_rank_{rank}.pt")
    (path / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": world}))
    (path / "lora_train_meta.json").write_text(json.dumps({"r": r, "lora_alpha": ALPHA, "task_type": "CAUSAL_LM"}))


@pytest.mark.parametrize("world", [1, 2])
def test_export_joins_shards(tmp_path, one_rank_group, world):
    weights = full_weights()
    write_like(tmp_path / "like", {k: torch.zeros_like(v) for k, v in weights.items()})
    write_checkpoint(tmp_path / "actor", weights, world)
    out = export.export(tmp_path / "actor", tmp_path / "out", tmp_path / "like")
    got = load_file(str(out / "adapter_model.safetensors"))
    assert got.keys() == weights.keys()
    assert all(got[k].dtype == torch.float32 and torch.equal(got[k], weights[k]) for k in weights)
    assert (out / "adapter_config.json").read_text() == (tmp_path / "like/adapter_config.json").read_text()


def test_export_refuses_mismatches(tmp_path, one_rank_group):
    weights = full_weights()
    write_like(tmp_path / "like", weights)
    missing = dict(list(weights.items())[1:])
    write_checkpoint(tmp_path / "missing", missing, 1)
    with pytest.raises(ValueError, match="missing"):
        export.export(tmp_path / "missing", tmp_path / "o1", tmp_path / "like")
    write_checkpoint(tmp_path / "bf16", {k: v.bfloat16() for k, v in weights.items()}, 1)
    with pytest.raises(ValueError, match="shape/dtype"):
        export.export(tmp_path / "bf16", tmp_path / "o2", tmp_path / "like")
    write_checkpoint(tmp_path / "rank8", weights, 1, r=8)
    with pytest.raises(ValueError, match="trained with r 8"):
        export.export(tmp_path / "rank8", tmp_path / "o3", tmp_path / "like")
    assert not any((tmp_path / o).exists() for o in ("o1", "o2", "o3"))
