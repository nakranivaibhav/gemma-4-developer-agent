"""Phase 0 (docs/async_rl.md section 9): the verl env runs Kaggle's serving stack, and our patches reach every process.

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_env.py            # CPU part, ~1 min
    VERL_GPU_TESTS=1 envs/verl/bin/python -m pytest training/verl_ext/tests/test_env.py -k replica   # needs a free GPU
"""
import ast
import asyncio
import importlib
import importlib.metadata as md
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from training.verl_ext.tests.conftest import CONFIG, ROOT

VERL_REV = "3c6d9b43b67c74ec343d77874cd8fa6e841523da"
PY = sys.executable


def test_versions_are_kaggles():
    """vLLM, torch and transformers are the Kaggle wheelhouse's; verl is the repo's pinned commit."""
    assert md.version("vllm") == "0.19.1"
    assert md.version("torch").split("+")[0] == "2.10.0"
    assert md.version("transformers") == "5.13.1"    # Kaggle's wheel; verl's metadata says < 5.13 (tested up to 5.12.1)
    url = json.loads(md.distribution("verl").read_text("direct_url.json"))
    assert url["vcs_info"]["commit_id"] == VERL_REV


def test_harness_pins_unchanged():
    """Every package of the harness freeze (kits/swe-agent/requirements.txt) has exactly its pinned version."""
    moved = {}
    for line in open(ROOT / "kits/swe-agent/requirements.txt"):
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        if line.endswith(".whl"):
            name, ver = line.rsplit("/", 1)[-1].split("-")[:2]
        else:
            name, ver = line.split("==")
        have = md.version(name)
        if have != ver:
            moved[name] = (ver, have)
    assert not moved, moved


def test_gemma4_parser_patched():
    """vLLM 0.19.1's Gemma 4 tool parser carries the harness env's fix for its endless loop on a stray "]"
    (kits/swe-agent/serve/patch_gemma4_parser.py, applied by build_env.sh), so verl's server parses tool calls as run
    9's did. The file is the env's own copy: patched through a hardlink, uv's cache would change too."""
    import importlib.util

    path = Path(importlib.util.find_spec("vllm.tool_parsers.gemma4_tool_parser").origin)
    r = subprocess.run([PY, "-I", str(ROOT / "kits/swe-agent/serve/patch_gemma4_parser.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert path.stat().st_nlink == 1, f"{path} is a hardlink (into uv's cache): build_env.sh copies it first"


# verl modules whose vLLM imports name things 0.19.1 does not have, and why our runs never execute them.
UNUSED_ON_OUR_PATH = {
    "utils/vllm/rocm_vllm_moe_expert_map.py": "ROCm MoE expert maps",
    "utils/vllm/vllm_fp4_utils.py": "MoE FP4 refit, reached only through apply_vllm_quant_patches (patch V1 skips it)",
    "utils/vllm/vllm_fp8_utils.py": "MoE FP8 refit: quantized base refit, never with load_format auto (patch V1)",
    "utils/vllm/vllm_quant_utils.py": "ROCm DeepSeek-V4 cache (guarded by torch.version.hip)",
    "workers/rollout/vllm_rollout/delta_weight_transfer.py": "checkpoint_engine.backend delta_sharded only",
}


def _in_import_error_try(tree):
    """Line numbers of imports inside a try whose handler catches ImportError (a fallback import)."""
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(
            h.type is None or "ImportError" in ast.unparse(h.type) or "Exception" in ast.unparse(h.type)
            for h in node.handlers
        ):
            for sub in [*node.body, *node.handlers]:                 # the import tried and its fallback
                for n in ast.walk(sub):
                    if isinstance(n, (ast.Import, ast.ImportFrom)):
                        lines.add(n.lineno)
    return lines


def test_verl_vllm_imports_resolve():
    """Every vLLM name verl imports (module level or inside a function) exists in vLLM 0.19.1, except in the modules
    listed in UNUSED_ON_OUR_PATH. Imports with an ImportError fallback are skipped."""
    warnings.filterwarnings("ignore")
    root = Path(importlib.import_module("verl").__file__).parent
    missing, checked = [], 0
    for f in sorted(root.rglob("*.py")):
        rel = str(f.relative_to(root))
        tree = ast.parse(f.read_text())
        fallback = _in_import_error_try(tree)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "vllm":
                names = [(node.module, a.name) for a in node.names]
            elif isinstance(node, ast.Import):
                names = [(a.name, None) for a in node.names if a.name.split(".")[0] == "vllm"]
            if not names or node.lineno in fallback:
                continue
            for mod, name in names:
                checked += 1
                try:
                    m = importlib.import_module(mod)
                    if name and name != "*" and not hasattr(m, name):
                        importlib.import_module(f"{mod}.{name}")
                except Exception as e:
                    if rel not in UNUSED_ON_OUR_PATH:
                        missing.append(f"{rel}:{node.lineno} {mod}.{name}: {type(e).__name__}")
    assert checked > 50
    assert not missing, "\n".join(missing)
    # the fallback import verl's LoRA push needs resolves to 0.19.1's module
    from verl.utils.vllm.utils import LoRAModel
    assert LoRAModel.__module__ == "vllm.lora.lora_model"


QUANT_PROBE = """
import sys
import verl.workers.rollout.vllm_rollout.utils as u
try:
    u.apply_vllm_quant_patches()
    print("RAN", u.apply_vllm_quant_patches.__name__)
except ImportError as e:
    print("IMPORTERROR", e)
"""


def _probe(env_extra):
    env = {k: v for k, v in os.environ.items() if k != "VERL_USE_EXTERNAL_MODULES"}
    env.update(env_extra, PYTHONPATH=str(ROOT))
    out = subprocess.run([PY, "-c", QUANT_PROBE], env=env, capture_output=True, text=True, timeout=600, cwd=ROOT)
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr[-2000:]


def test_quant_patch_crash_and_v1():
    """Without our package, verl's quantized-refit installer dies on vLLM 0.19.1 (an MXFP4 MoE class it imports is
    newer), which would kill every vLLM worker serving our int4 checkpoint. With it, patch V1 replaces the call.
    If the first assert ever fails, vLLM or verl changed and V1 may no longer be needed."""
    assert _probe({}).startswith("IMPORTERROR"), "verl's quant patches now import fine: re-check whether V1 is needed"
    assert _probe({"VERL_USE_EXTERNAL_MODULES": "training.verl_ext"}) == "RAN _skip_quant_refit_patches"


BACKEND_PROBE = """
import json
from vllm.engine.arg_utils import EngineArgs
from verl.utils.vllm.vllm_quant_utils import set_default_vllm_quantization_backends as f
qc = json.load(open("data/external/models/gemma-4-e4b-it-qat-w4a16-ct/config.json"))["quantization_config"]
kw = {}
f(qc, kw)
print(json.dumps({"kw": kw, "vllm_has": [k for k in ("linear_backend", "moe_backend") if k in EngineArgs.__dataclass_fields__]}))
"""


def _backend_probe(env_extra) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "VERL_USE_EXTERNAL_MODULES"}
    env.update(env_extra, PYTHONPATH=str(ROOT))
    out = subprocess.run([PY, "-c", BACKEND_PROBE], env=env, capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_quant_backend_flags_and_v2():
    """verl sets vLLM's linear_backend and moe_backend to deep_gemm for any quantized model that is not NVFP4
    (verl/utils/vllm/vllm_quant_utils.py:93); our int4 checkpoint counts. vLLM 0.19.1 has no linear_backend, so its CLI
    exits with code 2 and the rollout server dies (first GPU run of test_rollout_replica_serves_e4b, 2026-11-08); the
    Kaggle server passes neither (moe_backend stays vLLM's "auto"). With our package, patch V2 leaves engine_kwargs
    untouched.
    If the first assert ever fails, vLLM gained the flags: re-check whether V2 is needed."""
    off = _backend_probe({})
    assert off["vllm_has"] == ["moe_backend"], "vLLM now has linear_backend: re-check whether V2 is needed"
    assert off["kw"] == {"linear_backend": "deep_gemm", "moe_backend": "deep_gemm"}
    assert _backend_probe({"VERL_USE_EXTERNAL_MODULES": "training.verl_ext"})["kw"] == {}


# Where each patch lands: (module, attribute path) per target. Every patched function carries its id and keeps the
# function it replaces in __wrapped__ (registry.mark), so patches stacked on one method all show. A new patch adds
# its rows here, or test_patches_live_in_ray_worker fails.
ENGINE = "verl.workers.engine.fsdp.transformer_impl"
TRAINER = "verl.trainer.ppo.v1.trainer_base"
TARGETS = {
    "V1": [("verl.workers.rollout.vllm_rollout.utils", "apply_vllm_quant_patches")],
    "V2": [("verl.utils.vllm.vllm_quant_utils", "set_default_vllm_quantization_backends")],
    "T1": [(ENGINE, "FSDPEngine._build_module")],
    "T11": [(ENGINE, "FSDPEngine._build_lora_module")],
    "T12": [(ENGINE, "FSDPEngine._build_fsdp_module")],
    "T17": [(ENGINE, "FSDPEngine.initialize")],
    "T4": [(ENGINE, "FSDPEngineWithLMHead.forward_step"), (ENGINE, "FSDPEngine.forward_backward_batch")],
    "T18": [("verl.workers.engine_workers", "allgather_dict_into_dict")],
    "T19": [("verl.trainer.ppo.padding_utils", "construct_minimal_padding_template")],
    "T9": [("verl.experimental.agent_loop.agent_loop", "AgentLoopOutput.as_dict")],
    "O1": [("verl.trainer.ppo.v1.agent_loop_tq", "AgentLoopWorkerTQ._agent_loop_postprocess")],
    "T25": [("verl.trainer.ppo.v1.agent_loop_tq", "AgentLoopManagerTQ.generate_sequences")],
    "O2": [("vllm.model_executor.models.gemma4", "Gemma4ForCausalLM.__init__")],
    "T7":[(TRAINER, "PPOTrainer._compute_advantage")],
    "T8": [(TRAINER, "PPOTrainer._get_required_batch_multiple"), (TRAINER, "PPOTrainer._update_actor")],
    "T24": [(TRAINER, "PPOTrainer._update_actor")],
    "T21": [("verl.trainer.ppo.v1.replay_buffer", "ReplayBuffer._dapo_filtered_keys")],
    "T22": [("verl.trainer.ppo.v1.replay_buffer", "ReplayBuffer._evict_terminal_groups")],
    "T23": [(TRAINER, "get_seqlen_balanced_partitions")],
    "V3": [("verl.workers.rollout.vllm_rollout.vllm_async_server", "get_vision_placeholder_token_ids")],
    "V6": [("verl.workers.rollout.vllm_rollout.vllm_async_server", "vLLMHttpServer.launch_server")],
    "V5": [("vllm.v1.engine.logprobs", "LogprobsProcessor.from_new_request"),
           ("vllm.v1.engine.logprobs", "LogprobsProcessor._update_sample_logprobs")],
    "H1": [("verl.workers.rollout.vllm_rollout.vllm_async_server", "init_app_state"),
           ("vllm.entrypoints.openai.engine.serving", "OpenAIServing._check_model")],
    "H2": [("verl.workers.rollout.vllm_rollout.vllm_async_server", "vLLMHttpServer.__init__"),
           ("verl.workers.rollout.vllm_rollout.vllm_async_server", "init_app_state"),
           ("vllm.v1.engine.async_llm", "AsyncLLM.add_request")],
    "H4": [("vllm.entrypoints.openai.chat_completion.serving", "OpenAIServingChat.chat_completion_full_generator")],
    "W1": [(ENGINE, "FSDPEngine.get_per_tensor_param")],
    "W2": [("verl.workers.engine_workers", "dispatch_rollout_weight_quantizer")],
    "W3": [("verl.workers.engine_workers", "ActorRolloutRefWorker.update_weights"),
           ("verl.checkpoint_engine.base", "CheckpointEngineWorker.update_weights")],
}


def test_patches_live_in_ray_worker():
    """A Ray worker gets our patches from the job's runtime_env alone, as training/verl_ext/main.py sets it: the two
    variables are removed from this process's environment before Ray starts, so a worker cannot inherit them (as on
    a cluster started elsewhere). In the worker every patch is applied and every patched object is the live one,
    including the deferred patches that land when verl's vLLM and FSDP engine modules are first imported."""
    import ray

    from training.verl_ext.main import set_worker_env
    from training.verl_ext.patches import REGISTRY
    from training.verl_ext.tests.test_compose import compose

    assert set(TARGETS) == set(REGISTRY)
    keys = ("PYTHONPATH", "VERL_USE_EXTERNAL_MODULES")
    saved = dict(os.environ)            # set_worker_env sets more than `keys`; later tests must not see any of it
    cfg = compose()
    set_worker_env(cfg)
    runtime_env = dict(cfg.ray_kwargs.ray_init.runtime_env)
    for k in keys:
        os.environ.pop(k, None)
    try:
        ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False, log_to_driver=False,
                 runtime_env={"env_vars": dict(runtime_env["env_vars"])})

        @ray.remote(num_cpus=1)
        def probe(places):
            import importlib

            import verl
            from training.verl_ext.patches.agent_loop import actor_class
            from training.verl_ext.patches.registry import marks
            found = {}
            for mod, attr in places:
                obj = importlib.import_module(mod)
                for part in attr.split("."):
                    obj = actor_class(getattr(obj, part))   # a @ray.remote class: the class its actors run
                found[f"{mod}:{attr}"] = marks(obj)
            return list(verl.verl_ext_patches), found, os.getpid()

        expected = {}
        for p, places in TARGETS.items():
            for mod, attr in places:
                expected.setdefault(f"{mod}:{attr}", []).append(p)
        patches, found, pid = ray.get(probe.remote([k.split(":") for k in expected]), timeout=600)
    finally:
        ray.shutdown()
        os.environ.clear()
        os.environ.update(saved)
    assert pid != os.getpid()
    assert patches == list(REGISTRY)
    assert {k: sorted(v) for k, v in found.items()} == {k: sorted(v) for k, v in expected.items()}


def test_runtime_env_ours_over_verls():
    """The environment Ray starts every worker with (main.py ray_runtime_env, as verl's run_ppo builds it): verl's
    defaults, then ours, then the run's own. vLLM's runtime LoRA routes stay off ("0" over verl's "true"), and a
    variable the run sets wins over verl's (test_serve_parity.py sets VLLM_LOGGING_LEVEL over verl's WARN)."""
    from omegaconf import open_dict
    from verl.trainer.constants_ppo import PPO_RAY_RUNTIME_ENV

    from training.verl_ext.main import ray_runtime_env, set_worker_env
    from training.verl_ext.tests.test_compose import compose

    cfg = compose()
    with open_dict(cfg):
        cfg.ray_kwargs.ray_init.runtime_env = {"env_vars": {"VLLM_LOGGING_LEVEL": "INFO"}}
    saved = dict(os.environ)
    try:
        set_worker_env(cfg)
        env = ray_runtime_env(cfg)["env_vars"]
    finally:
        os.environ.clear()
        os.environ.update(saved)
    default = PPO_RAY_RUNTIME_ENV["env_vars"]     # get_ppo_ray_runtime_env drops what this process already sets
    assert (default["VLLM_ALLOW_RUNTIME_LORA_UPDATING"], default["VLLM_LOGGING_LEVEL"]) == ("true", "WARN")
    assert (env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"], env["VLLM_LOGGING_LEVEL"]) == ("0", "INFO")
    assert env["VERL_USE_EXTERNAL_MODULES"].split(",")[-1] == "training.verl_ext"


@pytest.mark.gpu
def test_rollout_replica_serves_e4b():
    """One verl vLLM rollout replica, standalone on one GPU, serves the E4B int4 base with our model config and
    returns 16 tokens with log-probs. Passed 2026-11-08 after patch V2 (156 s, runs/logs/phase0_replica.log)."""
    import ray
    from transformers import AutoTokenizer

    from training.verl_ext.main import set_worker_env
    from training.verl_ext.tests.test_compose import compose

    cfg = compose(["topology=sync_2gpu", "sandbox=local", "trainer.n_gpus_per_node=1"])
    rollout, model = cfg.actor_rollout_ref.rollout, cfg.actor_rollout_ref.model
    model.path = str(ROOT / model.path)
    model.lora_adapter_path = str(ROOT / model.lora_adapter_path)
    set_worker_env(cfg)
    ray.init(address="local", include_dashboard=False,
             runtime_env={"env_vars": dict(cfg.ray_kwargs.ray_init.runtime_env.env_vars)})
    try:
        from verl.workers.rollout.replica import get_rollout_replica_class
        replica = get_rollout_replica_class("vllm")(replica_rank=0, config=rollout, model_config=model, gpus_per_node=1)
        asyncio.run(replica.init_standalone())
        tok = AutoTokenizer.from_pretrained(model.path)
        ids = tok.apply_chat_template([{"role": "user", "content": "Write a Python function that adds two numbers."}],
                                      add_generation_prompt=True, tokenize=True)
        ids = list(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids)
        params = {"temperature": 0.7, "top_k": 64, "top_p": 0.95, "max_tokens": 16, "logprobs": True}
        out = ray.get(replica._server_handle.generate.remote(request_id="phase0", prompt_ids=ids,
                                                             sampling_params=params, image_data=None), timeout=600)
    finally:
        ray.shutdown()
    assert len(out.token_ids) == 16
    assert out.log_probs is not None and len(out.log_probs) == 16
