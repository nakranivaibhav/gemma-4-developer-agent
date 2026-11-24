"""Phase 0 (docs/async_rl.md section 9): every run file composes, under every choice of every config group.

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_compose.py

For each combination: verl's own validate_config passes; every interpolation resolves; every key we set outside `ext:`
already exists in verl's base config (a typo would otherwise add a key verl never reads, and verl's default would run
silently); no two group files set the same key (so the group order never decides a value); every value we set
arrives unchanged; every path we name exists; and the few rules that tie keys together hold.
"""
import itertools
import json
import re
from functools import cache

import pytest
from omegaconf import DictConfig, ListConfig, OmegaConf

from training.verl_ext.tests.conftest import CONFIG, ROOT

GROUPS = ["recipe", "model", "topology", "sandbox", "tasks"]
OPTIONS = {g: sorted(p.stem for p in (CONFIG / g).glob("*.yaml")) for g in GROUPS}
RUNS = sorted(p.stem for p in CONFIG.glob("*.yaml"))


def compose(overrides=(), config_name="e4b_async_v1") -> DictConfig:
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        return hydra_compose(config_name=config_name, overrides=list(overrides))


@cache
def base_keys() -> frozenset:
    from hydra import compose as hydra_compose
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        base = hydra_compose(config_name="ppo_trainer")
    return frozenset(k for k, _ in leaves(base))


def leaves(node, prefix=""):
    """(dotted key, value) for every leaf; lists are leaves."""
    if isinstance(node, (dict, DictConfig)):
        items = node.items() if isinstance(node, dict) else ((k, node._get_node(k)) for k in node.keys())
        for k, v in items:
            v = v._value() if hasattr(v, "_value") and not isinstance(v, (DictConfig, ListConfig)) else v
            yield from leaves(v, f"{prefix}.{k}" if prefix else str(k))
    else:
        yield prefix, (OmegaConf.to_container(node) if isinstance(node, ListConfig) else node)


@cache
def own_leaves(path: str) -> dict:
    """The leaves one of our files sets itself: not its defaults list, not hydra:. A group file that extends another
    group file (recipe/ppo_decoupled on recipe/sc_tis) owns the merge of both."""
    raw = OmegaConf.load(CONFIG / path)
    parents = [d for d in raw.get("defaults", []) if d != "_self_"] if "/" in path else []   # run files pick groups
    merged = OmegaConf.merge(*[OmegaConf.load((CONFIG / path).parent / f"{p}.yaml") for p in parents], raw)
    return {k: v for k, v in leaves(merged) if not k.startswith(("defaults", "hydra"))}


def get(cfg, key):
    return OmegaConf.select(cfg, key, throw_on_missing=True)


COMBOS = [dict(zip(GROUPS, c)) for c in itertools.product(*(OPTIONS[g] for g in GROUPS))]


@pytest.mark.parametrize("run", RUNS)
def test_run_file_composes(run):
    cfg = compose(config_name=run)
    assert cfg.trainer.use_v1 is True
    OmegaConf.to_container(cfg, resolve=True)


# Keys verl reads, or hands to our code, that its base config does not declare.
NOT_IN_BASE = {
    "data.deck": "the task deck's settings (${ext.tasks}): verl builds a custom dataset with config.data only "
    "(verl/trainer/ppo/utils.py:129); read in training/verl_ext/deck.py",
    "actor_rollout_ref.actor.policy_loss.rollout_correction.": "the actor-side mirror of algorithm.rollout_correction "
    "that score centering needs (verl docs/algo/rollout_corr.md; read in verl/trainer/ppo/score_centering.py:342)",
    "actor_rollout_ref.actor.checkpoint.save_lora_only": "a field of verl's CheckpointConfig dataclass that its YAML "
    "leaves out (verl/trainer/config/config.py:49; read in fsdp_checkpoint_manager.py:410)",
    "actor_rollout_ref.model.override_config.": "an open dict in verl's base config, written onto the HF config "
    "(verl/workers/config/model.py:185-220)",
    "actor_rollout_ref.rollout.engine_kwargs.vllm.": "an open dict in verl's base config (rollout.yaml: vllm: {}), "
    "passed to vLLM's server as its flags (vllm_async_server.py:302-307); test_serve_setup.py checks the flags",
    "distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.": "the teacher's open dict "
    "(distillation.yaml: engine_kwargs: {}), passed to the teacher's vLLM server like the rollout's "
    "(verl/workers/config/distillation.py:208-221); test_opd.py checks the teacher's flags",
    "trainer.v1.sampler.sampler_kwargs.": "an open dict in verl's base config (ppo_trainer.yaml: sampler_kwargs: {}), "
    "stored on ReplayBuffer.sampler_kwargs (replay_buffer.py:125,156) and read by T21 (max_rubric_groups)",
}


@pytest.mark.parametrize("path", [p.relative_to(CONFIG).as_posix() for p in sorted(CONFIG.rglob("*.yaml"))])
def test_keys_exist_in_verl(path):
    """Every key we set outside ext: is a key verl's base config already has."""
    unknown = [k for k in own_leaves(path)
               if not k.startswith(("ext.", *NOT_IN_BASE)) and k not in base_keys()]
    assert not unknown, f"{path}: keys verl does not define (typo, or a key from another verl version): {unknown}"


@pytest.mark.parametrize("choice", COMBOS, ids=lambda c: "-".join(c.values()))
def test_combination(choice):
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    cfg = compose([f"{g}={o}" for g, o in choice.items()])
    OmegaConf.to_container(cfg, resolve=True)                       # every interpolation resolves
    validate_config(config=cfg, use_reference_policy=need_reference_policy(cfg), use_critic=need_critic(cfg))

    # one owner per key, and its value arrives unchanged
    owners = {}
    for path in ["e4b_async_v1.yaml", *(f"{g}/{o}.yaml" for g, o in choice.items())]:
        for k, v in own_leaves(path).items():
            assert k not in owners, f"{k} set by both {owners[k][0]} and {path}"
            owners[k] = (path, v)
    for k, (path, v) in owners.items():
        if isinstance(v, str) and re.fullmatch(r"\$\{[^}]+\}", v):     # a pointer to another key: compare the target
            v = get(cfg, v[2:-1])
        elif isinstance(v, str) and "${" in v:                      # a string built from other keys
            v = re.sub(r"\$\{([^}]+)\}", lambda m: str(get(cfg, m.group(1))), v)
        assert get(cfg, k) == v, f"{k}: {path} sets {v!r}, composed {get(cfg, k)!r}"

    # paths we name exist
    for key in ["actor_rollout_ref.model.path", "actor_rollout_ref.model.lora_adapter_path", "data.train_files",
                "data.custom_cls.path", "actor_rollout_ref.rollout.agent.agent_loop_config_path",
                "ext.tasks.outside_jsonl", "ext.harness.base_agent"]:
        value = get(cfg, key)
        for one in [value] if isinstance(value, str) else value or []:      # train_files may be a list of pool files
            assert (ROOT / one).exists(), f"{key}: {one} does not exist"

    rollout, actor, model = cfg.actor_rollout_ref.rollout, cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.model
    # only the LoRA is ever pushed: vLLM loads the int4 base from disk (patch V1 relies on it)
    assert "dummy" not in rollout.load_format
    assert rollout.checkpoint_engine.backend != "delta_sharded"
    # the kept set: top_k + 1 log-probs prove it is complete
    assert rollout.topk_log_probs == rollout.top_k + 1
    # run 9's advantage, once per try (T7), and its loss divisor C (training/rl/config.py loss_scale_factor)
    assert cfg.algorithm.adv_estimator == "try_rloo" and actor.loss_scale_factor == 4096
    # the init adapter has the rank and alpha the trainer builds
    adapter = json.loads((ROOT / model.lora_adapter_path / "adapter_config.json").read_text())
    assert (adapter["r"], adapter["lora_alpha"]) == (model.lora_rank, model.lora_alpha)
    # served like Kaggle
    assert (rollout.max_model_len, rollout.temperature, rollout.top_k, rollout.top_p) == (32768, 0.7, 64, 0.95)
    assert rollout.logprobs_mode == "processed_logprobs"
    # what the actor patches assume (patches/actor.py): our attention, one unpacked row per forward, FSDP2 without
    # offload or verl's mixed precision, the sampler's heads in the batch
    assert model.override_config.attn_implementation == "flex_swa_f32full"
    assert actor.ppo_micro_batch_size_per_gpu == 1 and actor.use_dynamic_bsz is False
    from verl.utils.config import omega_conf_to_dataclass
    eng = omega_conf_to_dataclass(actor).engine           # what the worker builds; it takes actor.strategy
    assert (eng.strategy, eng.param_offload, eng.offload_policy, eng.mixed_precision) == ("fsdp2", False, False, None)
    assert rollout.calculate_log_probs is True
    # what our training step refuses at run time (ops/kept_step.py): an entropy term, a reference (KL) pass,
    # batch-normalized IS weights, distillation. sc_tis also skips the old-log-prob pass (bypass); ppo_decoupled's
    # asks for the entropy, refused until phase 4 decides (its file says so)
    rc = cfg.algorithm.rollout_correction
    assert actor.entropy_coeff == 0 and not actor.get("calculate_entropy", False)
    assert not actor.use_kl_loss and not cfg.algorithm.get("use_kl_in_reward", False)
    assert not rc.get("rollout_is_batch_normalize", False)
    assert not (cfg.get("distillation") or {}).get("enabled", False)
    assert rc.bypass_mode == (choice["recipe"] == "sc_tis")

    # Docker hosts are this machine (tests only), our own EC2 box, revideo, or a rented Vast VM (any remote host is
    # allowed since 2026-11-14; before that the user's rule was revideo or AWS only)
    sandbox = cfg.ext.sandbox
    assert sandbox.host in (None, "gm-aws", "revideo", "gm-dock"), sandbox.host
    assert sandbox.slots >= rollout.n


@pytest.mark.parametrize("name", OPTIONS["topology"])
def test_checkpoint_backend_imports(name):
    """The weight-sync backend each topology names is registered in this env. verl imports every engine module
    optionally, so a missing transport package (cupy for nccl) shows up only as an unregistered backend at run start
    (review 2026-11-09: cupy was missing)."""
    from verl.checkpoint_engine import CheckpointEngineRegistry
    backend = compose([f"topology={name}"]).actor_rollout_ref.rollout.checkpoint_engine.backend
    assert CheckpointEngineRegistry.get(backend).__name__
