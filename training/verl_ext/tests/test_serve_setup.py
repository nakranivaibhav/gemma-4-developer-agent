"""Phase 2 (docs/async_rl.md section 9), on CPU: verl's vLLM server is set up as run 9's rollout server was.

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_serve_setup.py      # ~1 min

- Flags: verl's arguments for its vLLM server (from its own launch_server, the server start stubbed) against run 9's
  recorded command, both read by vLLM's `serve` parser, then resolved into vLLM's engine config as `vllm serve` does.
  Only the listed differences remain, each with its reason. vLLM finds the GPU through NVML, so the resolved values
  are the GPU's with CUDA hidden too.
- V3: verl's server bans no token; the mask it keeps (every logit past len(tokenizer)) is empty for Gemma 4.
- H1: model "main_lora" names the pushed LoRA (id 123), and a request for it gets 503 until the first push.
- V5: a request with the flag gets each position's top log-probs cut after the first -inf, through vLLM's own
  LogprobsProcessor and chat code; without it, nothing changes.
The live server: test_serve_parity.py, on the GPU.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import inspect
import itertools
import json
import os
import types

import pytest

from training.verl_ext.tests.conftest import ROOT

RUN9_SERVER = ROOT / "runs/rl/e4b_v9/step_0014/rollout_server.json"     # run 9's rollout server, as it was started
MODEL = ROOT / "data/external/models/gemma-4-e4b-it-qat-w4a16-ct"

# Arguments verl's server sets otherwise than run 9's command, and why the served tokens are the same. Exact: a new
# difference fails, and so does one that went away.
ARGS_DIFFER = {
    "disable_log_stats": "logging only",
    "distributed_executor_backend": "verl runs vLLM's worker in a process of its own (mp); the same worker code",
    "enable_sleep_mode": "verl frees the GPU for training between rollouts",
    "gpu_memory_utilization": "the KV-cache budget: verl shares the GPU with the actor",
    "host": "where the server listens",
    "lora_modules": "verl pushes the LoRA; H1 names it main_lora, as run 9's --lora-modules did",
    "max_logprobs": "a cap on what a request may ask: the kept set asks 65",
    "mm_processor_cache_gb": "a cache for image inputs; our prompts are text",
    "seed": "the sampler's seed: other draws from the same distribution",
    "worker_extension_cls": "verl's worker methods: weight push, sleep, a logit mask (empty, V3)",
    # left unset by run 9's command; vLLM resolves them to the values verl sets (test_engine_config_like_run9)
    "compilation_config": "cudagraph_mode only",
    "enable_chunked_prefill": "resolved to True on both",
    "enable_prefix_caching": "resolved to True on both",
    "max_num_batched_tokens": "verl sets 2048, what vLLM resolves the unset value to on Kaggle's L4 and on our 5090 "
                              "(under 70 GB of GPU memory, arg_utils.py:2053-2057; 8192 on an H100)",
}
KAGGLE_BATCHED_TOKENS = 2048    # run 9's unset max_num_batched_tokens as Kaggle's L4 resolves it
# The rollout mode each topology's replicas start in: verl v1 starts vLLM replicas with init_hybrid when they share
# the trainer's worker group, and separate_async adds standalone ones on GPUs of their own (llm_server.py:490-501,
# trainer_separate_async.py:157-169, which gives them standalone_gpu_memory_utilization).
TOPOLOGY_MODES = {"sync_1gpu": ["HYBRID"], "sync_2gpu": ["HYBRID"], "sync_4gpu": ["HYBRID"], "colocate_2gpu": ["HYBRID"],
                  "separate_1p1": ["HYBRID", "STANDALONE"], "separate_2p2": ["HYBRID", "STANDALONE"],
                  "separate_1p1_t2": ["HYBRID", "STANDALONE"], "separate_1p2_t1": ["HYBRID", "STANDALONE"]}
# The differences left in vLLM's resolved engine config (the reasons above)
CONFIG_DIFFERS = {
    "cache_config.gpu_memory_utilization", "instance_id", "model_config.enable_sleep_mode", "model_config.max_logprobs",
    "model_config.multimodal_config",       # mm_processor_cache_gb only, checked below
    "model_config.seed", "parallel_config.distributed_executor_backend", "parallel_config.worker_extension_cls",
    "quant_config",                         # two instances of one class, their fields equal, checked below
}
NOT_ARGS = {"dispatch_function", "subparser"}       # the parser's own entries


def run9_args() -> dict:
    """Run 9's command (a printed one: a JSON value keeps its spaces, so it is split on the flags), as `vllm serve`
    reads it."""
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cmd = json.loads(RUN9_SERVER.read_text())["cmd"]
    argv, model = [], None
    for part in cmd.split(" --")[1:]:
        name, _, value = part.partition(" ")
        if name == "model":
            model = value
        else:
            argv += [f"--{name}", *([value] if value else [])]
    parser = FlexibleArgumentParser()
    ServeSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))
    args = vars(parser.parse_args(["serve", model, *argv]))
    assert args["model_tag"].endswith(f"/{MODEL.relative_to(ROOT)}")
    return args


def verl_args(topology: str = "sync_2gpu", mode: str = "HYBRID", env: dict | None = None) -> dict:
    """The arguments verl's launch_server hands to its server in one topology and rollout mode, with our patches
    applied (V2 drops a flag). The server sets environment variables in its own process (CUDA_VISIBLE_DEVICES among
    them, vllm_async_server.py:150); here that process is the test's, so its environment is put back after."""
    import ray

    import training.verl_ext  # noqa: F401  (our patches, as in the server process)
    from training.verl_ext.main import worker_env
    from training.verl_ext.tests.test_compose import compose

    cfg = compose([f"topology={topology}", "sandbox=local", "trainer.n_gpus_per_node=1"])
    rollout, model = cfg.actor_rollout_ref.rollout, cfg.actor_rollout_ref.model
    model.path, model.lora_adapter_path = str(ROOT / model.path), str(ROOT / model.lora_adapter_path)
    if mode == "STANDALONE" and rollout.get("standalone_gpu_memory_utilization") is not None:
        rollout.gpu_memory_utilization = rollout.standalone_gpu_memory_utilization
    from verl.workers.rollout.replica import RolloutMode
    from verl.workers.rollout.vllm_rollout import vllm_async_server as vas

    captured = []

    async def run_server(self, args):
        captured.append(vars(args))

    saved = dict(os.environ)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vas.vLLMHttpServer, "run_server", run_server)
        os.environ.update(worker_env())
        os.environ.update(env or {})
        ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False, log_to_driver=False)
        try:
            server = vas.vLLMHttpServer(config=rollout, model_config=model, rollout_mode=RolloutMode[mode],
                                        workers=[], replica_rank=0, node_rank=0, gpus_per_node=1, nnodes=1,
                                        cuda_visible_devices="0")
            asyncio.run(server.launch_server())
        finally:
            ray.shutdown()
            os.environ.clear()
            os.environ.update(saved)
    return captured[0]


def test_every_topology_is_listed():
    from training.verl_ext.tests.test_compose import OPTIONS
    assert sorted(TOPOLOGY_MODES) == OPTIONS["topology"]


@pytest.fixture(scope="module", params=[(t, m) for t, modes in sorted(TOPOLOGY_MODES.items()) for m in modes],
                ids=lambda tm: "-".join(tm))
def server_args(request) -> tuple[dict, dict]:
    """(run 9's, verl's) for one topology and rollout mode, the model named as `vllm serve` names it (model =
    model_tag), at its path on this machine."""
    out = []
    for args in (run9_args(), verl_args(*request.param)):
        args = {k: v for k, v in args.items() if k not in NOT_ARGS}
        args["model"] = args["model_tag"] = str(MODEL)
        out.append(args)
    return (*out, request.param[1])


def own_memory(mode: str) -> set:
    """A standalone replica has its GPU to itself and the production server's memory share (0.88): no difference."""
    return {"gpu_memory_utilization", "cache_config.gpu_memory_utilization"} if mode == "STANDALONE" else set()


def fields(obj) -> dict:
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def same(a, b) -> bool:
    """Equal type and repr: "{}" and {} print alike but are not the same value."""
    return type(a) is type(b) and repr(a) == repr(b)


def test_server_args_like_run9(server_args):
    run9, verl, mode = server_args
    want = set(ARGS_DIFFER) - own_memory(mode)
    differ = {k for k in run9.keys() | verl.keys() if not same(run9.get(k, "<absent>"), verl.get(k, "<absent>"))}
    assert differ == want, {k: (run9.get(k), verl.get(k)) for k in differ ^ want}
    a, b = fields(run9["compilation_config"]), fields(verl["compilation_config"])
    assert {k for k in a if not same(a[k], b[k])} == {"cudagraph_mode"} and a["cudagraph_mode"] is None


def test_engine_config_like_run9(server_args):
    from vllm.config import CUDAGraphMode
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext

    def resolved(args):
        args = {**args, "lora_modules": None}       # the API server's option; the engine reads --enable-lora etc.
        if args["max_num_batched_tokens"] is None:  # run 9's: as on Kaggle's L4, whatever this machine's GPU is
            args["max_num_batched_tokens"] = KAGGLE_BATCHED_TOKENS
        return AsyncEngineArgs.from_cli_args(argparse.Namespace(**args)).create_engine_config(
            UsageContext.OPENAI_API_SERVER)

    def flat(config) -> dict:
        out = {}
        for name, value in fields(config).items():
            if dataclasses.is_dataclass(value):
                out.update({f"{name}.{k}": v for k, v in fields(value).items()})
            else:
                out[name] = value
        return out

    a, b = map(resolved, server_args[:2])
    fa, fb = flat(a), flat(b)
    want = CONFIG_DIFFERS - own_memory(server_args[2])
    differ = {k for k in fa.keys() | fb.keys() if not same(fa.get(k, "<absent>"), fb.get(k, "<absent>"))}
    assert differ == want, {k: (str(fa.get(k))[:80], str(fb.get(k))[:80]) for k in differ ^ want}
    ma, mb = fields(a.model_config.multimodal_config), fields(b.model_config.multimodal_config)
    assert {k for k in ma if not same(ma[k], mb[k])} == {"mm_processor_cache_gb"}
    qa, qb = vars(a.quant_config), vars(b.quant_config)
    assert type(a.quant_config) is type(b.quant_config) and qa.keys() == qb.keys()
    assert all(same(qa[k], qb[k]) for k in qa)
    s, c = b.scheduler_config, b.compilation_config
    assert (s.max_num_batched_tokens, s.enable_chunked_prefill, b.cache_config.enable_prefix_caching,
            c.cudagraph_mode, s.max_num_seqs, b.model_config.max_model_len) == (
        2048, True, True, CUDAGraphMode.FULL_AND_PIECEWISE, 200, 32768)


@pytest.mark.parametrize("env, refused", [
    ({"VLLM_BATCH_INVARIANT": "1"}, True),
    ({"VLLM_TUNED_CONFIG_FOLDER": "/tmp"}, True),
    ({"VLLM_TUNED_CONFIG_FOLDER": "/tmp", "VERL_EXT_SERVE_PARITY": "1"}, False),
    ({"VLLM_BATCH_INVARIANT": "0"}, False),
])
def test_refuses_kernel_swaps(env, refused):
    """V6: verl's server does not start with what changes vLLM's kernels, unless the parity test says it is the one
    asking. verl's full_determinism is checked on the function alone: building a server with it would also turn on
    torch's deterministic mode in this test process."""
    from training.verl_ext.patches.rollout import refuse_kernel_swaps

    if refused:
        with pytest.raises(RuntimeError, match="V6"):
            verl_args(env=env)
    else:
        assert verl_args(env=env)["model_tag"]
    with pytest.raises(RuntimeError, match="full_determinism"):
        refuse_kernel_swaps(types.SimpleNamespace(config=types.SimpleNamespace(full_determinism=True)))


def test_no_banned_tokens():
    """V3: verl's own function (__wrapped__) bans <|image|> and <|video|>; with the patch nothing is banned. The mask
    verl keeps, every logit past len(tokenizer), is empty: the tokenizer covers the whole vocabulary."""
    from transformers import AutoConfig
    from verl.utils import hf_processor, hf_tokenizer
    from verl.workers.rollout.vllm_rollout import vllm_async_server as vas

    import training.verl_ext  # noqa: F401

    processor = hf_processor(str(MODEL))
    assert sorted(vas.get_vision_placeholder_token_ids.__wrapped__(processor)) == [258880, 258884]
    assert vas.get_vision_placeholder_token_ids(processor) == []
    vocab = AutoConfig.from_pretrained(MODEL).get_text_config().vocab_size
    assert len(hf_tokenizer(str(MODEL))) == vocab == 262144


def test_main_lora_names_the_pushed_lora():
    """H1, part 1, on a stand-in for vLLM's init_app_state, called both ways verl calls it. The real one keeps its
    signature through the patch: verl reads it to pick the call form (vllm_async_server.py:541)."""
    from verl.workers.rollout.vllm_rollout import vllm_async_server as vas
    from verl.workers.rollout.vllm_rollout.utils import VLLM_LORA_INT_ID, VLLM_LORA_PATH
    from vllm.entrypoints.openai import api_server

    import training.verl_ext  # noqa: F401
    from training.verl_ext.patches.rollout import name_pushed_lora

    assert vas.init_app_state is not api_server.init_app_state
    assert inspect.signature(vas.init_app_state) == inspect.signature(api_server.init_app_state)

    async def init_app_state(engine_client, state, args, supported_tasks=None):
        state.openai_serving_models = types.SimpleNamespace(lora_requests={})

    mod = types.SimpleNamespace(init_app_state=init_app_state)
    name_pushed_lora(mod)
    for call in (lambda s: mod.init_app_state(None, s, None, ()),
                 lambda s: mod.init_app_state(None, state=s, args=None)):
        state = types.SimpleNamespace()
        asyncio.run(call(state))
        lora = state.openai_serving_models.lora_requests["main_lora"]
        assert (lora.lora_name, lora.lora_int_id, lora.lora_path) == ("main_lora", VLLM_LORA_INT_ID, VLLM_LORA_PATH)


@pytest.mark.parametrize("model, loaded, own, want", [
    ("main_lora", set(), None, 503),            # before the first push
    ("main_lora", {123}, None, None),           # pushed
    ("base", set(), None, None),                # not a LoRA: vLLM's own answer
    ("main_lora", set(), "own error", "own error"),     # vLLM's own error comes first
], ids=["before_push", "pushed", "base_model", "own_error"])
def test_503_until_pushed(model, loaded, own, want):
    """H1, part 2, on a stand-in for vLLM's OpenAIServing with its real error response."""
    from vllm.entrypoints.openai.engine.serving import OpenAIServing
    from vllm.lora.request import LoRARequest

    from training.verl_ext.patches.rollout import refuse_until_pushed

    async def list_loras():
        return loaded

    class Serving:
        create_error_response = staticmethod(OpenAIServing.create_error_response)

        def __init__(self):
            self.models = types.SimpleNamespace(lora_requests={"main_lora": LoRARequest("main_lora", 123, "p")})
            self.engine_client = types.SimpleNamespace(list_loras=list_loras)

        async def _check_model(self, request):
            return own

    refuse_until_pushed(types.SimpleNamespace(OpenAIServing=Serving))
    got = asyncio.run(Serving()._check_model(types.SimpleNamespace(model=model)))
    if want == 503:
        assert (got.error.code, got.error.type) == (503, "ServiceUnavailableError"), got
    else:
        assert got == want


def test_503_asks_the_engine_until_pushed():
    """H1 asks the engine (a call into its worker process) on each request for main_lora only until it has seen the
    LoRA loaded; after that it serves without asking, even while a push re-adds the LoRA."""
    from vllm.entrypoints.openai.engine.serving import OpenAIServing
    from vllm.lora.request import LoRARequest

    from training.verl_ext.patches.rollout import refuse_until_pushed

    loaded, asked = [set()], []

    async def list_loras():
        asked.append(1)
        return loaded[0]

    class Serving:
        create_error_response = staticmethod(OpenAIServing.create_error_response)

        def __init__(self):
            self.models = types.SimpleNamespace(lora_requests={"main_lora": LoRARequest("main_lora", 123, "p")})
            self.engine_client = types.SimpleNamespace(list_loras=list_loras)

        async def _check_model(self, request):
            return None

    refuse_until_pushed(types.SimpleNamespace(OpenAIServing=Serving))
    serving, request = Serving(), types.SimpleNamespace(model="main_lora")
    got = []
    for now in (set(), set(), {123}, set(), {123}):
        loaded[0] = now
        r = asyncio.run(serving._check_model(request))
        got.append(None if r is None else r.error.code)
    assert (got, len(asked)) == ([503, 503, None, None, None], 3)


K = 65                      # top log-probs the kept set asks: top_k 64 + 1
BYTES = [464, 366, 386]     # Gemma's <0xE2> <0x80> <0x94>: partial UTF-8 alone, "—" together
CLOSE = 101                 # <channel|>, the token the thinking budget forces


def sampler_rows(n: int, seed: int = 0):
    """`n` positions as vLLM's sampler hands them over with processed log-probs and K top log-probs: the sampled
    token, then the top K in order, the kept set first and -inf after it. Kept sets of 1 to 64 tokens. The byte tokens
    sit among the kept tokens and the first one outside, so vLLM mends their text from the entry before or from the
    previous position. Two positions have no -inf at all: a <channel|> the thinking budget forced (logit 1e9) in a
    batch of 8 or more rows, where vLLM's Triton top-k/top-p masks nothing and the other tokens get finite log-probs
    near -1.4e9 (measured on vLLM's kernel, 2026-11-09), and a row of 65 finite log-probs, as a greedy row. Returns
    (ids, log-probs, sampled ranks, how many entries of the chat answer V5 keeps per position)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    ids, lps, ranks, keep = [], [], [], []
    for i in range(n):
        kind = {n - 1: "finite", n - 2: "forced"}.get(i, "kept")
        size = {"finite": K, "forced": 1}.get(kind, (1, 2, 3, 13, 64)[i % 5])
        top = rng.choice(np.arange(1000, 262144), K, replace=False)     # ids from 1000 up: never a byte token
        slots = rng.choice(min(size + 1, K), min(size + 1, 3), replace=False)
        top[slots] = BYTES[:len(slots)]
        if kind == "kept":
            p = np.sort(rng.dirichlet(np.ones(size)))[::-1]
            lp = np.full(K, -np.inf)
            lp[:size] = np.log(p)
            j = rng.choice(size, p=p / p.sum())
        elif kind == "forced":
            top[0], j = CLOSE, 0
            lp = np.concatenate([[0.0], np.sort(-1.43e9 - 1e3 * rng.random(K - 1))[::-1]])
        else:
            lp, j = np.sort(rng.normal(-6, 2, K))[::-1], 0
        ids.append([top[j], *top])
        lps.append([lp[j], *lp])
        ranks.append(j + 1)
        keep.append(size + 1 if kind == "kept" else K)      # the sampled token is among the top K: one entry less
    return np.array(ids, np.int32), np.array(lps, np.float32), np.array(ranks, np.int32), keep


def fed_processors(tok, ids, lps, ranks, extra_args=(None,), flat=False) -> list:
    """vLLM's LogprobsProcessor for each request (one per extra_args), all made first, then fed the rows a few
    positions per engine step (one, or more, as with speculative decoding) through update_from_output, the requests
    in turns, as vLLM's output processor feeds the requests of one batch."""
    from vllm import SamplingParams
    from vllm.v1.engine.logprobs import LogprobsProcessor
    from vllm.v1.outputs import LogprobsLists

    procs = [LogprobsProcessor.from_new_request(tokenizer=tok, request=types.SimpleNamespace(
        sampling_params=SamplingParams(logprobs=K, flat_logprobs=flat, extra_args=e))) for e in extra_args]
    bounds = [0, 1, 2, 4, 5, 8, *range(9, len(ids) + 1)]
    for a, b in itertools.pairwise(bounds):
        for proc in procs:
            lists = LogprobsLists(ids[a:b], lps[a:b], ranks[a:b])
            proc.update_from_output(types.SimpleNamespace(new_logprobs=lists, new_prompt_logprobs_tensors=None))
    return procs


def fed_processor(tok, ids, lps, ranks, extra_args=None, flat=False):
    return fed_processors(tok, ids, lps, ranks, (extra_args,), flat)[0]


def chat_logprobs(proc, tok, sampled: list[int], as_ids: bool = False) -> list[dict]:
    """What vLLM's chat server writes for these positions (choices[0].logprobs.content, as JSON); as_ids: as for a
    request with return_tokens_as_token_ids, each token written "token_id:N"."""
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    chat = object.__new__(OpenAIServingChat)    # only its log-prob methods, which read nothing else of the server
    return chat._create_chat_logprobs(sampled, proc.logprobs, tok, num_output_top_logprobs=K,
                                      return_as_token_id=as_ids).model_dump()["content"]


def test_cut_top_logprobs():
    """V5, through vLLM's own LogprobsProcessor and chat server code: a flagged request gets each position's top
    log-probs up to the first -inf (-9999 in the JSON), the kept set and one token outside it, and what it gets is the
    unflagged answer cut there, the sampled token's own entry and the mended text of byte tokens included. A list with
    no -inf stays whole; at a forced <channel|> the JSON still shows a kept set of one. Without the flag (absent, 0,
    or another key) nothing changes, also in the flat layout verl's own generate path reads: K + 1 entries per
    position (verl/workers/rollout/utils.py:254)."""
    from transformers import AutoTokenizer

    import training.verl_ext  # noqa: F401
    from training.verl_ext.ops.kept_logprobs import FLAG

    tok = AutoTokenizer.from_pretrained(MODEL)
    ids, lps, ranks, keep = sampler_rows(40)
    sampled = ids[:, 0].tolist()
    # a flagged and an unflagged request fed in turns: the flag is per request, not shared
    flagged, plain = fed_processors(tok, ids, lps, ranks, ({FLAG: 1}, None))
    cut, full = chat_logprobs(flagged, tok, sampled), chat_logprobs(plain, tok, sampled)
    for extra_args in ({FLAG: 0}, {FLAG: "0"}, {FLAG: "false"}, {"other": 1}):
        assert chat_logprobs(fed_processor(tok, ids, lps, ranks, extra_args), tok, sampled) == full
    for c, f, n in zip(cut, full, keep, strict=True):
        assert {**c, "top_logprobs": None} == {**f, "top_logprobs": None}
        assert c["top_logprobs"] == f["top_logprobs"][:n] and len(f["top_logprobs"]) == K
    # as the proxy asks (return_tokens_as_token_ids): the ids, sampled token first and once, then S and one outside
    for i, (c, f, n) in enumerate(zip(chat_logprobs(flagged, tok, sampled, as_ids=True),
                                      chat_logprobs(plain, tok, sampled, as_ids=True), keep, strict=True)):
        assert c["top_logprobs"] == f["top_logprobs"][:n]
        assert [int(e["token"].removeprefix("token_id:")) for e in c["top_logprobs"]] == \
            list(dict.fromkeys(ids[i].tolist()))[:n]
    # what V5 saves: only the cut entries are decoded, |S| + 2 per position (the sampled column, S, the first -inf)
    from vllm.v1.engine import logprobs as vlp
    decoded, real = [], vlp.convert_ids_list_to_tokens
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vlp, "convert_ids_list_to_tokens", lambda tok_, ids_: decoded.append(len(ids_)) or real(tok_, ids_))
        fed_processor(tok, ids, lps, ranks, {FLAG: 1})
    assert sum(decoded) == sum(n + 1 for n in keep), (sum(decoded), sum(n + 1 for n in keep))
    forced = cut[-2]["top_logprobs"]
    assert cut[-2]["token"] == "<channel|>" and [e["logprob"] > -9999 for e in forced] == [True] + [False] * (K - 1)
    assert sum(t in BYTES for pos in flagged.logprobs for t in pos) >= 40     # the mended tokens are in the cut lists

    flat = fed_processor(tok, ids, lps, ranks, flat=True).logprobs
    assert flat.token_ids == ids.ravel().tolist() and flat.end_indices == [(i + 1) * (K + 1) for i in range(len(ids))]
