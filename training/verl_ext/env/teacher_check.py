"""The OPD teacher alone, on the rented box before the smoke (docs/opd.md, live test L2). Loads the teacher with the
engine settings verl's server gives it (vllm_async_server.py, from the run's distillation.teacher_models entry), then:

  1. alignment: entry i of vLLM's prompt log-probs scores token i given the tokens before it (verl shifts it by one
     into teacher_logprobs, teacher_manager.py). Checked against the log-probs vLLM returns for the same tokens when
     it samples them at temperature 1: both are log_softmax of the raw logits, so they agree up to kernel noise;
     the same comparison one token off does not.
  2. temperature (patch O2): the engine's logits are multiplied by s = logit_scale (1 / the rollout temperature).
     Sampling at temperature s undoes it, so at every position the gap between the two top log-probs is s times
     larger in the prompt log-probs than in the sampled ones. The worker loads the patch as in verl's replica:
     spawned, with verl's worker extension, which imports verl, which imports this package.
  3. speed and memory: prompt log-probs as verl asks for them (the row as the prompt, max_tokens 1, temperature 1),
     one request per length, then four rows at once (patch O1 sends a try's rows together); seconds, tokens/s, and
     the GPU's peak memory.used (nvidia-smi every 0.2 s).

usage (repo root, one free GPU, envs/verl):
    CUDA_VISIBLE_DEVICES=0 envs/verl/bin/python -I training/verl_ext/env/teacher_check.py [--lengths 4000 16000 32000]
    ... --dry       print the engine settings and stop (no GPU)
    ... --set distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.76 ...   (overrides)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
RUN = "e2b_opd_v1"
EXTENSION = "verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension"   # verl's, vllm_async_server.py


def engine_args(run: str, overrides: list[str] = ()) -> dict:
    """vllm.LLM keyword arguments for the run's teacher, as verl's server builds them (its HTTP server, worker
    extension and per-replica seed aside)."""
    from verl.utils.config import omega_conf_to_dataclass

    from training.verl_ext.tests.test_compose import compose

    dist = omega_conf_to_dataclass(compose(list(overrides), config_name=run).distillation)
    (_, teacher), = dist.teacher_models.items()
    inf = teacher.inference
    compilation = {"cudagraph_mode": "FULL_AND_PIECEWISE"}
    if inf.cudagraph_capture_sizes:
        compilation["cudagraph_capture_sizes"] = list(inf.cudagraph_capture_sizes)
    return {"model": str(ROOT / teacher.model_path), "dtype": inf.dtype, "load_format": inf.load_format,
            "max_model_len": inf.max_model_len, "max_num_seqs": inf.max_num_seqs,
            "enable_chunked_prefill": inf.enable_chunked_prefill, "max_num_batched_tokens": inf.max_num_batched_tokens,
            "enable_prefix_caching": inf.enable_prefix_caching, "enable_sleep_mode": inf.enable_sleep_mode,
            "logprobs_mode": inf.logprobs_mode, "enforce_eager": inf.enforce_eager,
            "gpu_memory_utilization": inf.gpu_memory_utilization, "disable_log_stats": inf.disable_log_stats,
            "tensor_parallel_size": inf.tensor_model_parallel_size, "seed": inf.seed,
            "scheduling_policy": inf.scheduling_policy, "compilation_config": compilation,
            **dict(inf.engine_kwargs.get("vllm", None) or {})}


class PeakMemory:
    """memory.used of the given GPUs (nvidia-smi ids, comma-separated), polled by nvidia-smi; `peak` is the largest
    value seen on any of them (MiB)."""

    def __init__(self, gpu: str):
        self.gpu, self.peak, self.total, self._stop = gpu, 0, 0, threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self):
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", "-i", self.gpu, "--query-gpu=memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            for line in out.strip().splitlines():
                used, total = (int(x) for x in line.split(","))
                self.peak, self.total = max(self.peak, used), total
            time.sleep(0.2)

    def stop(self):
        self._stop.set()
        self._thread.join()


def chat_ids(tok, text: str) -> list[int]:
    """One user turn, the generation prompt added, as token ids (transformers 5 returns a BatchEncoding)."""
    out = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def long_ids(tok, n: int) -> list[int]:
    """n tokens of a chat prompt: one user turn holding this repo's Python code."""
    text = "\n\n".join(p.read_text(errors="replace") for p in sorted((ROOT / "training").rglob("*.py")))
    ids = chat_ids(tok, text)
    if len(ids) < n:
        raise ValueError(f"only {len(ids)} tokens of text, {n} asked")
    return list(ids[:n])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--lengths", type=int, nargs="+", default=[4000, 16000, 32000])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="hydra overrides of the run")
    args = ap.parse_args()
    kw = engine_args(args.run, args.set) | {"worker_extension_cls": EXTENSION}
    print("TEACHER_ENGINE", json.dumps(kw), flush=True)
    if args.dry:
        return
    os.environ.setdefault("VERL_USE_EXTERNAL_MODULES", "training.verl_ext")   # verl imports our patches (O2)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")           # as in verl's replica (a Ray actor)
    from vllm import LLM, SamplingParams, TokensPrompt

    mem = PeakMemory(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    t0 = time.time()
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    print(f"TEACHER_LOADED {time.time() - t0:.0f} s, peak {mem.peak} of {mem.total} MiB", flush=True)
    score = SamplingParams(max_tokens=1, temperature=1.0, prompt_logprobs=0)

    # 1. alignment
    prompt = chat_ids(tok, "Write a Python function that parses an ISO 8601 date with an optional time zone, then "
                           "list its edge cases.")
    gen = llm.generate([TokensPrompt(prompt_token_ids=list(prompt))],
                       SamplingParams(max_tokens=64, temperature=1.0, logprobs=0, seed=0))[0].outputs[0]
    ids, P = list(gen.token_ids), len(prompt)
    pl = llm.generate([TokensPrompt(prompt_token_ids=list(prompt) + ids)], score)[0].prompt_logprobs
    sampled = [gen.logprobs[j][t].logprob for j, t in enumerate(ids)]
    scored = [pl[P + j][t].logprob for j, t in enumerate(ids)]
    diff = max(abs(a - b) for a, b in zip(sampled, scored))
    off = sum(abs(sampled[j] - pl[P + j + 1][ids[j + 1]].logprob) for j in range(len(ids) - 1)) / (len(ids) - 1)
    print(f"TEACHER_ALIGN {len(ids)} tokens: max |sampled - scored| {diff:.4f}, mean one token off {off:.3f}, "
          f"mean sampled log-prob {sum(sampled) / len(sampled):.3f}", flush=True)

    # 2. temperature (O2)
    s = kw.get("hf_overrides", {}).get("text_config", {}).get("logit_scale", 1.0)
    gen = llm.generate([TokensPrompt(prompt_token_ids=list(prompt))],
                       SamplingParams(max_tokens=64, temperature=s, logprobs=5, seed=1))[0].outputs[0]
    ids = list(gen.token_ids)
    pl = llm.generate([TokensPrompt(prompt_token_ids=list(prompt) + ids)],
                      SamplingParams(max_tokens=1, temperature=1.0, prompt_logprobs=5))[0].prompt_logprobs
    ratios = []
    for j, lps in enumerate(gen.logprobs):
        (a, la), (b, lb) = sorted(lps.items(), key=lambda kv: -kv[1].logprob)[:2]   # the top two at temperature 1
        if la.logprob - lb.logprob > 0.05 and a in pl[P + j] and b in pl[P + j]:
            ratios.append((pl[P + j][a].logprob - pl[P + j][b].logprob) / (la.logprob - lb.logprob))
    ratio = sorted(ratios)[len(ratios) // 2] if ratios else float("nan")
    print(f"TEACHER_SCALE logit_scale {s:.6g}: median top-two gap ratio {ratio:.4f} over {len(ratios)} positions "
          f"(1 / the rollout temperature: {s:.4f})", flush=True)

    # 3. speed and memory
    for n in args.lengths:
        row = long_ids(tok, n)
        t = time.time()
        out = llm.generate([TokensPrompt(prompt_token_ids=row)], score)[0]
        s = time.time() - t
        assert len(out.prompt_logprobs) == n and out.prompt_logprobs[0] is None
        print(f"TEACHER_ROW {n} tokens: {s:.1f} s, {n / s:.0f} tok/s, peak {mem.peak} of {mem.total} MiB", flush=True)
    rows = [long_ids(tok, 8000)[i:] for i in range(4)]       # four different rows: no prefix-cache reuse
    t = time.time()
    llm.generate([TokensPrompt(prompt_token_ids=r) for r in rows], score)
    s = time.time() - t
    n = sum(len(r) for r in rows)
    mem.stop()
    print(f"TEACHER_ROWS 4 x ~8000 tokens at once: {s:.1f} s, {n / s:.0f} tok/s, peak {mem.peak} of {mem.total} MiB",
          flush=True)
    print(f"TEACHER_CHECK_DONE align {diff:.4f} scale ratio {ratio:.4f} peak {mem.peak} MiB", flush=True)


def run(main_fn) -> None:
    """main_fn(), then exit at once with vLLM's engine processes killed: after an error the engine keeps the
    interpreter alive at exit (the first box run hung until its watchdog, 2026-11-14)."""
    code = 0
    try:
        main_fn()
    except BaseException:
        traceback.print_exc()
        code = 1
    import psutil

    for child in psutil.Process().children(recursive=True):
        child.kill()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    run(main)
