"""Patches on verl's vLLM rollout side: the server serves exactly as the Kaggle server does (docs/async_rl.md 6)."""
from __future__ import annotations

import logging
from types import ModuleType

from training.verl_ext.patches.registry import mark, patch, when_imported

log = logging.getLogger(__name__)


@patch("V1")
def keep_vllm_quant_methods() -> None:
    """Keep vLLM's quantized layers exactly as the Kaggle server runs them.

    verl's vLLM worker extension installs patches for refitting quantized BASE weights whenever the served model is
    quantized (verl/workers/rollout/vllm_rollout/utils.py:193; our int4 compressed-tensors checkpoint counts). We never
    refit the base: with load_format auto, verl pushes only the LoRA (verl/workers/engine_workers.py:716,
    base_sync_done; test_compose.py checks no run uses dummy). On vLLM 0.19.1 the first installer imports an MXFP4 MoE
    class that does not exist yet, so the vLLM worker dies at start with an ImportError (test_env.py reproduces it);
    the FP8 installers would wrap vLLM methods the rollout path never needs.
    """
    def apply(mod: ModuleType) -> None:
        def _skip_quant_refit_patches() -> None:
            log.info("verl_ext V1: verl's quantized-refit vLLM patches skipped (only the LoRA is pushed)")

        mod.apply_vllm_quant_patches = mark(_skip_quant_refit_patches, mod.apply_vllm_quant_patches, "V1")

    when_imported("verl.workers.rollout.vllm_rollout.utils", apply)


@patch("V2")
def no_deep_gemm_backends() -> None:
    """Serve with the backends the Kaggle server uses: none set.

    verl's vLLM server defaults linear_backend and moe_backend to deep_gemm for any quantized model that is not NVFP4
    (verl/utils/vllm/vllm_quant_utils.py:93, called from vllm_async_server.py:325; our int4 compressed-tensors
    checkpoint counts). vLLM 0.19.1 has no linear_backend flag: its CLI exits with code 2 ("unrecognized arguments:
    --linear-backend deep_gemm") and the rollout server dies. moe_backend exists there, default "auto"; the Kaggle
    server passes neither, so neither is set. The caller imports the function at call time, so replacing the module
    attribute is enough (test_env.py: test_quant_backend_flags_and_v2).
    """
    def apply(mod: ModuleType) -> None:
        def _keep_vllm_default_backends(quantization_config, engine_kwargs) -> None:
            log.info("verl_ext V2: vLLM linear/moe backends left at the served defaults")

        mod.set_default_vllm_quantization_backends = mark(_keep_vllm_default_backends,
                                                          mod.set_default_vllm_quantization_backends, "V2")

    when_imported("verl.utils.vllm.vllm_quant_utils", apply)
