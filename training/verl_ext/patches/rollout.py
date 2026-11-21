"""Patches on verl's vLLM rollout side: the server serves exactly as the Kaggle server does (docs/async_rl.md 6)."""
from __future__ import annotations

import inspect
import logging
from http import HTTPStatus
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


@patch("V3")
def no_banned_tokens() -> None:
    """Sample from the whole vocabulary, as the Kaggle server does.

    verl's server sets the logits of <|image|> (258880) and <|video|> (258884) to -inf in every forward (run_server in
    vllm_async_server.py:518: monkey_patch_model with get_vision_placeholder_token_ids). The Kaggle server bans
    nothing, and the policy we train must be the one Kaggle samples. verl's other mask, every logit past
    len(tokenizer), stays: for Gemma 4 it masks nothing, since len(tokenizer) is the vocabulary size, 262,144
    (test_serve_setup.py test_no_banned_tokens checks both).
    """
    def apply(mod: ModuleType) -> None:
        def _no_banned_tokens(processor) -> list[int]:
            return []

        mod.get_vision_placeholder_token_ids = mark(_no_banned_tokens, mod.get_vision_placeholder_token_ids, "V3")

    when_imported("verl.workers.rollout.vllm_rollout.vllm_async_server", apply)


KERNEL_SWAPS = ("VLLM_TUNED_CONFIG_FOLDER", "VLLM_BATCH_INVARIANT")   # vLLM variables that change its kernels
PARITY_TEST = "VERL_EXT_SERVE_PARITY"   # test_serve_parity.py sets it: both servers it compares get one kernel config


def refuse_kernel_swaps(server) -> None:
    """V6's check, in verl's server process before vLLM starts: raise on what would change vLLM's kernels."""
    import os

    if server.config.full_determinism:
        raise RuntimeError("verl_ext V6: rollout.full_determinism sets VLLM_BATCH_INVARIANT=1 (vllm_async_server.py), "
                           "which swaps vLLM's kernels: the rollout would no longer sample as Kaggle's server does")
    if os.environ.get(PARITY_TEST) == "1":
        return
    set_ = {k: os.environ[k] for k in KERNEL_SWAPS if os.environ.get(k, "0") not in ("", "0")}
    if set_:
        raise RuntimeError(f"verl_ext V6: {set_} changes vLLM's kernels: the rollout would no longer sample as "
                           f"Kaggle's server does (only test_serve_parity.py may, with {PARITY_TEST}=1)")


@patch("V6")
def serve_with_default_kernels() -> None:
    """verl's server refuses to start with what changes vLLM's kernels, as Kaggle's server runs them: verl's
    rollout.full_determinism (it sets VLLM_BATCH_INVARIANT=1), and the two variables VLLM_TUNED_CONFIG_FOLDER (other
    LoRA kernel configs) and VLLM_BATCH_INVARIANT, which a Ray worker inherits from the shell that started it. The
    parity test uses a tuned config on both servers it compares, and says so with VERL_EXT_SERVE_PARITY=1. Review
    C2 of block C (2026-11-09); test_serve_setup.py test_refuses_kernel_swaps.
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.vLLMHttpServer
        orig = cls.launch_server

        async def launch_server(self, *args, **kwargs):
            refuse_kernel_swaps(self)
            return await orig(self, *args, **kwargs)

        cls.launch_server = mark(launch_server, orig, "V6")

    when_imported("verl.workers.rollout.vllm_rollout.vllm_async_server", apply)


@patch("V5")
def top_logprobs_stop_at_neg_inf() -> None:
    """A request that asks for it gets each position's top log-probs only up to the first token outside the kept set.

    The kept set S needs K = 65 top log-probs per token (2.2), and vLLM's front end decodes and serializes each entry
    on its own: at K = 65 run 9's server lost 45.5-52.8% of its output tokens per second, and 2.7% with the cut
    (32 requests in flight; at 200 the change was within the run-to-run drift; phase 2). Every entry after the first -inf is -inf too, so the cut loses nothing; a list with none stays whole.
    The request opts in with vllm_xargs (ops/kept_logprobs.py has the details).
    The engine and the sampled tokens are untouched. Tests: test_serve_setup.py test_cut_top_logprobs,
    test_serve_parity.py test_cut_lists_lose_nothing.
    """
    from training.verl_ext.ops import kept_logprobs

    def apply(mod: ModuleType) -> None:
        kept_logprobs.install(mod, lambda new, old: mark(new, old, "V5"))

    when_imported("vllm.v1.engine.logprobs", apply)


SERVED_NAME = "main_lora"   # the Kaggle server's adapter name (--lora-modules main_lora=<path>); agents ask for it


def name_pushed_lora(mod: ModuleType) -> None:
    """H1, part 1: once vLLM's OpenAI app is set up, model `SERVED_NAME` names the LoRA verl pushes (id 123).
    verl picks how to call init_app_state from inspect.signature, which follows __wrapped__ (set by mark)."""
    orig = mod.init_app_state
    signature = inspect.signature(orig)

    async def init_app_state(*args, **kwargs):
        from verl.workers.rollout.vllm_rollout.utils import (
            VLLM_LORA_INT_ID,
            VLLM_LORA_PATH,
        )
        from vllm.lora.request import LoRARequest

        await orig(*args, **kwargs)
        state = signature.bind(*args, **kwargs).arguments["state"]
        state.openai_serving_models.lora_requests[SERVED_NAME] = LoRARequest(
            lora_name=SERVED_NAME, lora_int_id=VLLM_LORA_INT_ID, lora_path=VLLM_LORA_PATH)

    mod.init_app_state = mark(init_app_state, orig, "H1")


def refuse_until_pushed(mod: ModuleType) -> None:
    """H1, part 2: a request for a LoRA the engine has not loaded gets a 503 (vLLM's router sends the error's code
    as the HTTP status). _check_model runs first in every endpoint that generates.
    Asking the engine costs a call into its worker process (list_loras -> collective_rpc), so each serving object
    asks only until it has seen the LoRA loaded: a push removes and re-adds id 123 inside one engine call
    (verl's update_weights_from_ipc), between two model steps, and a sleep keeps it."""
    orig = mod.OpenAIServing._check_model

    async def _check_model(self, request):
        error = await orig(self, request)
        lora = self.models.lora_requests.get(getattr(request, "model", None))
        if error is not None or lora is None or lora.lora_int_id in getattr(self, "verl_ext_loaded", ()):
            return error
        if lora.lora_int_id in await self.engine_client.list_loras():
            self.verl_ext_loaded = {*getattr(self, "verl_ext_loaded", ()), lora.lora_int_id}
            return None
        return self.create_error_response(f"verl_ext H1: model {request.model} is not pushed yet",
                                          err_type="ServiceUnavailableError",
                                          status_code=HTTPStatus.SERVICE_UNAVAILABLE)

    mod.OpenAIServing._check_model = mark(_check_model, orig, "H1")


@patch("H1")
def serve_pushed_lora_by_name() -> None:
    """Serve the pushed LoRA over HTTP under the Kaggle server's model name, and only once it is pushed.

    verl adds the actor's LoRA to vLLM as id 123 on every push (VLLM_LORA_INT_ID, vllm_rollout/utils.py:54) and
    serves it only through its own generate(), which uses the base model while id 123 is not loaded
    (vllm_async_server.py:692-700). Our agents talk to vLLM's OpenAI server, as on Kaggle. Two changes there:
    - the app maps model "main_lora" to id 123, as the Kaggle server maps it to the adapter it loaded at start;
    - a request for it gets 503 while id 123 is not loaded, that is before the first push. Otherwise vLLM would load
      id 123 from verl's placeholder path inside the model step; that load fails, and an error there stops vLLM's
      engine (vllm/v1/engine/core.py:1106; read in the code, not run).
    """
    when_imported("verl.workers.rollout.vllm_rollout.vllm_async_server", name_pushed_lora)
    when_imported("vllm.entrypoints.openai.engine.serving", refuse_until_pushed)


def remember_server(mod: ModuleType) -> None:
    """H2, part 1: ops.resume.Server.obj is this process's vLLMHttpServer, whose gate and step counter the chat path
    reads."""
    from training.verl_ext.ops import resume

    cls = mod.vLLMHttpServer
    orig = cls.__init__

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        resume.Server.obj = self

    cls.__init__ = mark(__init__, orig, "H2")


def resume_chat_calls(mod: ModuleType) -> None:
    """H2, part 2: the chat endpoint's engine client is ops.resume.ResumingClient. Wraps H1's init_app_state; verl
    reads the signature through __wrapped__ (set by mark)."""
    from training.verl_ext.ops import resume

    orig = mod.init_app_state
    signature = inspect.signature(orig)

    async def init_app_state(*args, **kwargs):
        await orig(*args, **kwargs)
        chat = signature.bind(*args, **kwargs).arguments["state"].openai_serving_chat
        if chat is not None:
            chat.engine_client = resume.ResumingClient(chat.engine_client)

    mod.init_app_state = mark(init_app_state, orig, "H2")


def gate_engine_adds(mod: ModuleType) -> None:
    """H2, part 3: a request of the chat endpoint (ops.resume.Server.parts) waits in AsyncLLM.add_request while verl's
    gate is closed; once through, it records the policy version and counts itself in verl's `_admitting` until it is
    sent to the engine, so abort_all_requests' barrier covers it as it covers verl's own calls (no await between the
    gate check and the count: ops.resume.wait_gate). Other requests (verl's own generate(), which has its own gate)
    pass unchanged."""
    from training.verl_ext.ops import resume

    orig = mod.AsyncLLM.add_request

    async def add_request(self, request_id, *args, **kwargs):
        srv = resume.Server.obj
        if srv is None or request_id not in resume.Server.parts:
            return await orig(self, request_id, *args, **kwargs)
        await resume.wait_gate(srv)
        resume.Server.parts[request_id] = srv.global_steps
        srv._admitting += 1
        try:
            return await orig(self, request_id, *args, **kwargs)
        finally:
            srv._admitting -= 1

    mod.AsyncLLM.add_request = mark(add_request, orig, "H2")


def count_prompt_thinking(mod: ModuleType) -> None:
    """H2, part 4: vLLM's thinking budget processor sets the first check of H2's part whose prompt ends inside a
    thinking section where its budget runs out (ops.resume.thinking_state). It runs where vLLM's model runner does:
    verl's worker extension imports verl there, and verl imports this package (VERL_USE_EXTERNAL_MODULES)."""
    from training.verl_ext.ops import resume

    cls = mod.ThinkingTokenBudgetLogitsProcessor
    orig, orig_update = cls._init_state_entry, cls.update_state

    def update_state(self, batch_update):
        # update_state builds a new request's state from its prompt ids (one list per request) without its params
        self._verl_ext_parts = {id(ids) for _, params, ids, _ in (batch_update.added if batch_update else ())
                                if (params.extra_args or {}).get(resume.PART)}
        return orig_update(self, batch_update)

    def _init_state_entry(self, prompt_tok_ids, thinking_token_budget):
        state = orig(self, prompt_tok_ids, thinking_token_budget)
        parts = getattr(self, "_verl_ext_parts", ())          # a state built before any update_state: no part
        return resume.thinking_state(state) if id(prompt_tok_ids) in parts else state

    cls.update_state = mark(update_state, orig_update, "H2")
    cls._init_state_entry = mark(_init_state_entry, orig, "H2")


@patch("H2")
def resume_cut_calls() -> None:
    """Our agents' chat calls pass verl's admission gate, and a call a push cut off is sent again from where it stopped
    (ops/resume.py has the why and the limits).

    In the async modes verl closes its gate in abort_all_requests and opens it in resume_generation
    (vllm_async_server.py), and parks its own generate() calls behind it. Our agents' calls come over vLLM's OpenAI
    server and would pass by it: a call sent during the pause would wait in the paused engine, and the engine starts
    scheduling again at wake_up (vllm/v1/engine/core.py), before the new LoRA is pushed. So the engine's add_request
    waits at verl's gate, and the chat endpoint resends what the abort cut off, with the call's thinking budget; the
    budget processor counts the thinking tokens a resent part's prompt ends with from its first check on. A process
    without verl's server (a test) has the gate and the client unchanged; the processor change acts only on H2's parts
    (marked in their extra_args) whose prompt ends inside a thinking section. The Kaggle server never imports this package.
    """
    when_imported("verl.workers.rollout.vllm_rollout.vllm_async_server", remember_server)
    when_imported("verl.workers.rollout.vllm_rollout.vllm_async_server", resume_chat_calls)
    when_imported("vllm.v1.engine.async_llm", gate_engine_adds)
    when_imported("vllm.v1.sample.logits_processor.builtin", count_prompt_thinking)


def report_versions(mod: ModuleType) -> None:
    cls = mod.OpenAIServingChat
    orig = cls.chat_completion_full_generator

    async def chat_completion_full_generator(self, request, result_generator, *args, **kwargs):
        parts = []

        async def tap():
            async for out in result_generator:
                parts.append(getattr(out, "verl_ext_versions", None))
                yield out

        response = await orig(self, request, tap(), *args, **kwargs)
        if parts and parts[-1] is not None and isinstance(response, mod.ChatCompletionResponse):
            response.verl_ext = {"versions": parts[-1]}       # vLLM's response models allow extra fields
        return response

    cls.chat_completion_full_generator = mark(chat_completion_full_generator, orig, "H4")


@patch("H4")
def report_policy_versions() -> None:
    """The chat reply carries `verl_ext: {"versions": [[version, tokens], ...]}`: verl's step counter and the sampled
    tokens of each part of the call (one part unless H2 resent it), which proxy.py records in the capture and takes
    out of the agent's reply. Staleness metrics (M1) read it."""
    when_imported("vllm.entrypoints.openai.chat_completion.serving", report_versions)


@patch("O2")
def teacher_at_rollout_temperature() -> None:
    """The OPD teacher's log-probs are at the rollout temperature (docs/opd.md section 4.1).

    verl asks the teacher for prompt log-probs at temperature 1 (teacher_manager.py), and vLLM 0.19.1 applies no
    temperature to prompt log-probs (gpu_model_runner._get_prompt_logprobs_dict). vLLM's logits layer multiplies the
    soft-capped logits by its `scale` (layers/logits_processor.py): vLLM's Cohere model sets it from the config's
    `logit_scale`, Gemma 4's leaves it at 1. With this patch Gemma 4 takes it from its text config's `logit_scale` too.
    The OPD config sets that on the teacher only, to 1 / the rollout temperature (hf_overrides in
    config/distill/opd_31b_k1.yaml; check_try_rloo refuses another value), so every log-prob the teacher returns is
    log_softmax(softcap(l) / T) over the whole vocabulary: the teacher as a sampler at the student's temperature,
    before top-k and top-p. A config without `logit_scale` (every student server) is unchanged. Tests: test_opd.py
    (the scale reaches the logits layer), env/teacher_check.py on a GPU (the teacher's log-prob gaps are 1 / T times
    the unscaled ones)."""
    def apply(mod: ModuleType) -> None:
        cls = mod.Gemma4ForCausalLM
        orig = cls.__init__

        def __init__(self, *args, **kwargs):
            orig(self, *args, **kwargs)
            scale_logits_to_config(self)

        cls.__init__ = mark(__init__, orig, "O2")

    when_imported("vllm.model_executor.models.gemma4", apply)


def scale_logits_to_config(model) -> None:
    """O2: a Gemma 4 model's logits layer multiplies by its text config's `logit_scale`, when the config has one."""
    scale = float(getattr(model.config, "logit_scale", 1.0))
    if scale != 1.0:
        model.logits_processor.scale = scale
        log.warning("verl_ext O2: Gemma 4 logits scaled by %.6g (temperature %.4g)", scale, 1 / scale)
