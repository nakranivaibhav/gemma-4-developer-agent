"""Phase 4 (docs/async_rl.md 2.7): every verl default that differs from ours, on the composed run file. Each row holds
verl's default, read from verl's own ppo_trainer config (so a verl upgrade that moves a default fails here), and ours.
A table row that is behaviour rather than a key names the test that checks it (BEHAVIOUR). The table in the doc and
DOC below must list the same rows, so a row added to one is not missing from the other.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_config_defaults.py -q
"""
from __future__ import annotations

import re
from functools import cache

import pytest
from omegaconf import OmegaConf

from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_compose import OPTIONS, compose

A, R = "actor_rollout_ref.actor.", "actor_rollout_ref.rollout."
TRAIN_FILES = object()          # ours: the train pool (data.train_files)
MIRROR = object()               # ours: algorithm.rollout_correction, key for key (verl's actor loss reads the mirror)
LM_PROJECTIONS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"

ROWS = {  # key: (verl default, ours in e4b_async_v1 with its default groups)
    "trainer.use_v1": (True, True),
    "algorithm.adv_estimator": ("gae", "try_rloo"),
    "algorithm.norm_adv_by_std_in_grpo": (True, False),
    A + "optim.lr": (1e-6, 2e-5),
    A + "optim.weight_decay": (0.01, 0.0),
    A + "loss_agg_mode": ("token-mean", "seq-mean-token-sum-norm"),
    A + "loss_scale_factor": (None, 4096),
    A + "ppo_mini_batch_size": (256, 32),
    A + "optim.clip_grad": (1.0, 1.0),
    A + "use_dynamic_bsz": (False, False),
    A + "ppo_micro_batch_size_per_gpu": (None, 1),
    R + "log_prob_micro_batch_size_per_gpu": (None, 1),
    A + "use_torch_compile": (True, False),
    A + "fsdp_config.use_torch_compile": (True, False),
    A + "fsdp_config.mixed_precision": (None, None),
    A + "fsdp_config.model_dtype": ("fp32", "bf16"),
    "actor_rollout_ref.model.target_modules": ("all-linear", LM_PROJECTIONS),
    R + "temperature": (1.0, 0.7),
    R + "top_k": (-1, 64),
    R + "top_p": (1, 0.95),
    R + "n": (1, 8),
    R + "topk_log_probs": (0, 65),
    R + "load_format": ("dummy", "auto"),
    R + "tensor_model_parallel_size": (2, 1),
    "data.train_batch_size": (1024, 32),
    "data.max_prompt_length": (512, 28672),
    "data.max_response_length": (512, 28672),
    "algorithm.filter_groups.enable": (False, True),
    "algorithm.filter_groups.metric": ("reward", "solved"),
    "algorithm.rollout_correction.bypass_mode": (False, True),
    "algorithm.rollout_correction.loss_type": ("ppo_clip", "reinforce"),
    "algorithm.rollout_correction.rollout_is": (None, "token"),
    "algorithm.rollout_correction.rollout_is_threshold": (2.0, 2.0),
    "algorithm.rollout_correction.score_centering": (False, True),
    A + "policy_loss.loss_mode": ("vanilla", "bypass_mode"),
    A + "policy_loss.rollout_correction": (None, MIRROR),
    "trainer.v1.sampler.max_off_policy_threshold": (8, 5),
    "trainer.v1.separate_async.parameter_sync_step": (4, 1),           # the default topology is separate_2p2
    R + "checkpoint_engine.backend": ("naive", "nccl"),                 # (test_weight_sync: every topology)
    "trainer.save_freq": (-1, 1),
    "trainer.logger": (["console", "wandb"], ["console", "file"]),
    A + "checkpoint.save_lora_only": (False, True),                     # verl's: a CheckpointConfig field, not YAML
    "trainer.max_actor_ckpt_to_keep": (None, 3),
    "data.val_files": ("~/data/rlhf/gsm8k/test.parquet", TRAIN_FILES),
    "trainer.val_before_train": (True, False),
    "trainer.test_freq": (-1, -1),
    A + "fsdp_config.seed": (42, 42),
    R + "seed": (42, 42),
    "data.gen_batch_size": (None, None),
    "trainer.balance_batch": (True, True),
    "reward.num_workers": (8, 1),
}

BEHAVIOUR = {  # table rows that are behaviour: where each is checked
    "mixed_precision": "T12: test_actor_load.py test_actor_loads_like_load_policy, test_actor_parity.py",
    "dropout": "T11: test_actor_load.py test_actor_loads_like_load_policy",
    "gen_batch_size": "forced to 1 by v1 with filter_groups on: phase 5 (block F), test_filter_groups.py, not written yet",
    "balance_batch": "v1 does not read it; its padding row: test_actor_wiring.py test_padding_row_carries_back (T19)",
    "nonfinite": "T8 raises after verl skipped the step: test_advantage.py test_t8_stops_on_a_nonfinite_grad_norm",
    "sampler": "the deck (D1): test_tasks.py, the deck tests",
}

DOC = {  # the table's first column, exactly as in docs/async_rl.md 2.7: the ROWS keys or BEHAVIOUR entries it covers
    "`trainer.use_v1`": ["trainer.use_v1"],
    "`algorithm.adv_estimator` / `norm_adv_by_std_in_grpo`": ["algorithm.adv_estimator",
                                                               "algorithm.norm_adv_by_std_in_grpo"],
    "`actor.optim.lr` / `weight_decay`": [A + "optim.lr", A + "optim.weight_decay"],
    "`actor.loss_agg_mode` / `loss_scale_factor`": [A + "loss_agg_mode", A + "loss_scale_factor"],
    "`actor.ppo_mini_batch_size`": [A + "ppo_mini_batch_size"],
    "`actor.optim.clip_grad`": [A + "optim.clip_grad"],
    "`actor.use_dynamic_bsz` / `ppo_micro_batch_size_per_gpu` / `rollout.log_prob_micro_batch_size_per_gpu`": [
        A + "use_dynamic_bsz", A + "ppo_micro_batch_size_per_gpu", R + "log_prob_micro_batch_size_per_gpu"],
    "`actor.use_torch_compile` and `actor.fsdp_config.use_torch_compile`": [A + "use_torch_compile",
                                                                            A + "fsdp_config.use_torch_compile"],
    "`actor.fsdp_config.mixed_precision`": [A + "fsdp_config.mixed_precision", "mixed_precision"],
    "`actor.fsdp_config.model_dtype`": [A + "fsdp_config.model_dtype"],
    "`model.target_modules`": ["actor_rollout_ref.model.target_modules"],
    "LoRA dropout": ["dropout"],
    "`rollout.temperature` / `top_k` / `top_p`": [R + "temperature", R + "top_k", R + "top_p"],
    "`rollout.n` / `topk_log_probs`": [R + "n", R + "topk_log_probs"],
    "`rollout.load_format`": [R + "load_format"],
    "`rollout.tensor_model_parallel_size`": [R + "tensor_model_parallel_size"],
    "`data.train_batch_size`": ["data.train_batch_size"],
    "`data.max_prompt_length` / `max_response_length`": ["data.max_prompt_length", "data.max_response_length"],
    "`algorithm.filter_groups.enable` / `metric`": ["algorithm.filter_groups.enable",
                                                     "algorithm.filter_groups.metric"],
    "`algorithm.rollout_correction`": ["algorithm.rollout_correction.bypass_mode",
                                       "algorithm.rollout_correction.loss_type",
                                       "algorithm.rollout_correction.rollout_is",
                                       "algorithm.rollout_correction.rollout_is_threshold",
                                       "algorithm.rollout_correction.score_centering"],
    "`actor.policy_loss.loss_mode` / `policy_loss.rollout_correction`": [A + "policy_loss.loss_mode",
                                                                        A + "policy_loss.rollout_correction"],
    "`trainer.v1.sampler.max_off_policy_threshold`": ["trainer.v1.sampler.max_off_policy_threshold"],
    "`trainer.v1.separate_async.parameter_sync_step`": ["trainer.v1.separate_async.parameter_sync_step"],
    "`rollout.checkpoint_engine.backend`": [R + "checkpoint_engine.backend"],
    "`trainer.save_freq` / `logger`": ["trainer.save_freq", "trainer.logger"],
    "`actor.checkpoint.save_lora_only` / `trainer.max_actor_ckpt_to_keep`": [A + "checkpoint.save_lora_only",
                                                                             "trainer.max_actor_ckpt_to_keep"],
    "`data.val_files` / `trainer.val_before_train` / `test_freq`": ["data.val_files", "trainer.val_before_train",
                                                                    "trainer.test_freq"],
    "`actor.fsdp_config.seed` / `rollout.seed`": [A + "fsdp_config.seed", R + "seed"],
    "`data.gen_batch_size`": ["data.gen_batch_size", "gen_batch_size"],
    "`trainer.balance_batch`": ["trainer.balance_batch", "balance_batch"],
    "`reward.num_workers`": ["reward.num_workers"],
    "non-finite gradient norm": ["nonfinite"],
    "our sampler's knobs: `ext.tasks.retire_window`, `retire_lanes`, `order`, `sort_seed`, `max_groups_per_step`": [
        "sampler"],
}


@cache
def verl_base():
    from hydra import compose as hydra_compose
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        return hydra_compose(config_name="ppo_trainer")


@cache
def ours():
    return compose()


def verl_default(key: str):
    if key == A + "checkpoint.save_lora_only":
        from verl.utils.config import omega_conf_to_dataclass
        return omega_conf_to_dataclass(verl_base().actor_rollout_ref.actor.checkpoint).save_lora_only
    return OmegaConf.select(verl_base(), key)


@pytest.mark.parametrize("key", list(ROWS))
def test_row(key):
    verl, mine = ROWS[key]
    assert verl_default(key) == verl, f"verl's default for {key} is now {verl_default(key)!r}: update the table"
    got = OmegaConf.select(ours(), key)
    want = OmegaConf.select(ours(), "data.train_files") if mine is TRAIN_FILES else mine
    if mine is MIRROR:                  # every key verl has under algorithm.rollout_correction, pointing there
        got = OmegaConf.to_container(got, resolve=True)
        want = OmegaConf.to_container(OmegaConf.select(ours(), "algorithm.rollout_correction"), resolve=True)
        assert set(want) == set(OmegaConf.select(verl_base(), "algorithm.rollout_correction"))
    assert got == want, f"{key}: composed {got!r}, the table says {want!r}"


@pytest.mark.parametrize("topology", OPTIONS["topology"])
def test_weight_sync(topology):
    """nccl weight sync with a push every step in the separate layouts; verl's naive push where trainer and rollout
    share GPUs; staleness <= 4 everywhere."""
    cfg = compose([f"topology={topology}"])
    separate = cfg.trainer.v1.trainer_mode == "separate_async"
    assert cfg.actor_rollout_ref.rollout.checkpoint_engine.backend == ("nccl" if separate else "naive")
    assert not separate or cfg.trainer.v1.separate_async.parameter_sync_step == 1
    assert cfg.trainer.v1.sampler.max_off_policy_threshold == 5


def test_table_and_rows_agree():
    text = (ROOT / "docs/async_rl.md").read_text()
    table = text[text.index("### 2.7"):text.index("Source: `envs/verl")]
    cells = [m.group(1) for m in re.finditer(r"^\| (.+?) \| ", table, re.M)][1:]      # past the header
    assert cells == list(DOC), "docs/async_rl.md 2.7 and DOC list different rows"
    covered = [k for ks in DOC.values() for k in ks]
    assert sorted(covered) == sorted(set(covered)) and set(covered) == set(ROWS) | set(BEHAVIOUR)
