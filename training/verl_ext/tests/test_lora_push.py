"""W3: separate_async pushes the LoRA alone over the checkpoint engine, and vLLM loads it as an adapter (CPU, fakes).

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_lora_push.py -q
"""
from __future__ import annotations

import asyncio
import types

import pytest

import training.verl_ext  # noqa: F401  (applies the patches)
from training.verl_ext.patches.actor import lora_config_of
from training.verl_ext.tests.conftest import ROOT

ADAPTER = str(ROOT / "agents/rl_start_e4b_pe05/adapters/main_lora")


class Config(dict):
    """model_config as the workers see it: .get, attributes settable."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None


def actor_worker(backend, is_lora=True, merge=False):
    calls = types.SimpleNamespace(params=[], sent=[])

    class Engine:
        _is_lora, is_param_offload_enabled = is_lora, False
        model_config = types.SimpleNamespace(lora={"merge": merge})

        def get_per_tensor_param(self, **kw):
            calls.params.append(kw)
            return iter([("lora_A", 1)]), "peft"

    class CkptEngine:
        async def send_weights(self, weights, global_steps=None):
            calls.sent.append((weights if isinstance(weights, Engine) else list(weights), global_steps))
            return {"sent": 1}

    w = types.SimpleNamespace(
        config=types.SimpleNamespace(rollout=types.SimpleNamespace(
            checkpoint_engine=types.SimpleNamespace(backend=backend))),
        actor=types.SimpleNamespace(engine=Engine()), checkpoint_engine=CkptEngine())   # no peft_merge: a trainer-only
                                                                                          # worker has none (blockg_2p2)
    return w, calls


def test_the_actor_sends_the_lora_alone_over_nccl():
    from verl.workers.engine_workers import ActorRolloutRefWorker

    w, calls = actor_worker("nccl")
    assert asyncio.run(ActorRolloutRefWorker.update_weights(w, global_steps=3)) == {"sent": 1}
    assert calls.params == [{"base_sync_done": True}] and calls.sent == [([("lora_A", 1)], 3)]


def test_the_delta_path_stays_verls():
    from verl.workers.engine_workers import ActorRolloutRefWorker

    w, calls = actor_worker("delta_sharded")
    asyncio.run(ActorRolloutRefWorker.update_weights(w, global_steps=2))
    assert calls.params == [] and calls.sent == [(w.actor.engine, 2)]     # verl hands the engine itself over


@pytest.mark.parametrize("is_lora, merge", [(False, False), (True, True)])
def test_a_full_or_merged_push_stays_verls(is_lora, merge):
    """verl's own nccl push: every weight (W1 refuses it for a LoRA with merge, as before)."""
    from verl.workers.engine_workers import ActorRolloutRefWorker

    w, calls = actor_worker("nccl", is_lora, merge)
    asyncio.run(ActorRolloutRefWorker.update_weights(w, global_steps=1))
    assert calls.params == [{}]


def receiver(model_config):
    got = {}

    class Ckpt:
        wire_format = "named_tensors"

        def receive_weights(self, global_steps=None):
            return "stream"

    class Server:
        async def update_weights(self, weights, **kw):
            got.update(kw, weights=weights)

    return types.SimpleNamespace(model_config=model_config, checkpoint_engine=Ckpt(), server_adapter=Server()), got


def test_the_rollout_side_loads_the_push_as_the_adapter():
    from verl.checkpoint_engine.base import CheckpointEngineWorker

    w, got = receiver(Config(lora_rank=64, lora_adapter_path=ADAPTER, lora={}))
    asyncio.run(CheckpointEngineWorker.update_weights(w, global_steps=4))
    lora = got["peft_config"]
    assert got["weights"] == "stream" and got["base_sync_done"] is True and got["global_steps"] == 4
    assert lora["r"] == 64 and lora is lora_config_of(w.model_config)                # read once


def test_vllm_takes_the_pushed_config():
    """The receiver's dict goes through vLLM's PEFTHelper.from_dict (TensorLoRARequest), as the naive push's does."""
    from vllm.lora.peft_helper import PEFTHelper

    h = PEFTHelper.from_dict(lora_config_of(Config(lora_rank=64, lora_adapter_path=ADAPTER, lora={})))
    assert h.r == 64 and h.lora_alpha > 0


def test_no_lora_or_merge_is_a_plain_push():
    from verl.checkpoint_engine.base import CheckpointEngineWorker

    for cfg in (Config(lora_rank=0, lora_adapter_path=None, lora={}),
                Config(lora_rank=64, lora_adapter_path=ADAPTER, lora={"merge": True})):
        w, got = receiver(cfg)
        asyncio.run(CheckpointEngineWorker.update_weights(w, global_steps=1))
        assert "peft_config" not in got and got["weights"] == "stream"


def test_a_lora_with_no_folder_is_refused():
    with pytest.raises(RuntimeError, match="W3"):
        lora_config_of(Config(lora_rank=64, lora_adapter_path=None, lora={}))
