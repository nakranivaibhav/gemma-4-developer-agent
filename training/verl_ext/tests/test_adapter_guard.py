"""training/verl_ext/env/adapter_guard.py on tiny real safetensors files and captures: a zero-init LoRA is the base
model, so it must never pass as trained (2026-11-15, user: tests must use the trained adapter, never the base)."""
import gzip
import json

import pytest
import torch
from safetensors.torch import save_file

from training.verl_ext.env import adapter_guard as g


def agent(tmp_path, b_value, adapter=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "agent.yaml").write_text("model: m\n" + ("adapter: main_lora\n" if adapter else ""))
    if adapter:
        d = tmp_path / "adapters" / "main_lora"
        d.mkdir(parents=True)
        save_file({"x.lora_A.weight": torch.ones(4, 8, dtype=torch.bfloat16),
                   "x.lora_B.weight": torch.full((8, 4), b_value, dtype=torch.bfloat16),
                   "y.lora_B.weight": torch.zeros(8, 4, dtype=torch.float32)}, str(d / "adapter_model.safetensors"))
    return tmp_path


@pytest.mark.parametrize("b,expect,ok", [(0.0, "zero", True), (0.0, "trained", False), (-0.0, "trained", False),
                                         (1e-3, "trained", True), (1e-3, "zero", False), (1e-3, "base", False)])
def test_files_reads_the_weights(tmp_path, b, expect, ok):
    assert g.files(agent(tmp_path, b), expect)[0] is ok


def test_base_needs_no_adapter_and_trained_needs_one(tmp_path):
    a = agent(tmp_path, 0.0, adapter=False)
    assert g.files(a, "base")[0] and not g.files(a, "trained")[0]


def test_capture_every_request_must_ask_for_the_adapter(tmp_path):
    a = agent(tmp_path, 1e-3)
    cap = tmp_path / "requests.jsonl.gz"
    rows = [{"request": {"model": "main_lora"}}] * 3
    cap.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    assert g.capture(a, [cap])[0]
    rows.append({"request": {"model": "/models/gemma-4-e4b"}})                    # one try on the base model
    cap.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    assert not g.capture(a, [cap])[0]
    assert not g.capture(agent(tmp_path / "b", 0.0, adapter=False), [cap])[0]  # base agent, adapter requests


def test_server_must_serve_this_agents_weights(tmp_path):
    """A server that lists main_lora but serves other weights, or a path that is not on this machine, is not ours."""
    mine, other = agent(tmp_path / "a", 0.0), agent(tmp_path / "b", 1e-3)
    root = lambda a: str(a / "adapters" / "main_lora")
    models = lambda r: [{"id": "base", "root": "base"}, {"id": "main_lora", "root": r}]
    assert g.server(mine, 8300, models(root(mine)))[0]
    ok, msg = g.server(mine, 8300, models(root(other)))
    assert not ok and "DIFFER" in msg
    ok, msg = g.server(mine, 8300, models("/root/gm/runs/other_run/policy_agent/adapters/main_lora"))
    assert not ok and "NOT OUR SERVER" in msg
    assert not g.server(mine, 8300, [{"id": "base", "root": "base"}])[0]

