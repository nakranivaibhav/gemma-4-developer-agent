"""Phase 2 (docs/async_rl.md section 9), on the GPU: verl's vLLM replica serves the pushed LoRA as run 9's rollout
server served it.

    VERL_GPU_TESTS=1 envs/verl/bin/python -m pytest training/verl_ext/tests/test_serve_parity.py -s     # ~17 min

Two servers on one GPU, one after the other, with run 9's final adapter (the slice's adapter_out_full_step: the
adapter step 14 served, adapter_in, was deleted from disk on 2026-11-09; any adapter serves this comparison):
- run 9's: serve.harness_server, serve_fast.sh from envs/harness as run 9's sampler started it (no speculative
  decoding, processed log-probs, 200 sequences), the adapter read from disk at startup;
- verl's: serve.hybrid_replica, the actor on the same GPU, the adapter loaded into the actor and pushed (H1, W1).
The same 8 of run 9's step-14 requests (evenly spaced by prompt length), one at a time:
- greedy: the prompt renders to the ids run 9 captured, and both servers return the same tokens, log-probs (top 5),
  message and finish reason, bitwise, with vLLM's LoRA kernel summing in one order on both (fixed_order_lora; both
  servers log that they read its config);
- before the first push, model "main_lora" answers 503; neither server serves vLLM's runtime LoRA routes;
- with run 9's sampling (0.7, top-k 64, top-p 0.95) and 65 log-probs as token ids, as the proxy asks for them, on the
  first 4 agent calls (ADK's summary calls carry no sampling settings and are not trained, training/rl/rollouts.py
  is_summary_call): every position's list reads as the kept set S the trainer scores (check_kept_set);
- V5: the same sampled requests with the same seed and the cut flag get the same answer, each position's top
  log-probs cut after the first -9999. One request at a time, so vLLM runs its sort top-k/top-p (batches under 8 rows);
- 8 requests in flight at once (the step's 8 shortest agent calls, 4 of them cut): steps that sample 8 rows or more run
  vLLM's Triton top-k/top-p, as training does; the same per-position checks. In batches of 8 or more a <channel|>
  the thinking budget forced has finite log-probs near -1.4e9 outside S, and V5 leaves that list whole; these
  requests stop at 128 tokens, short of their 4096-token budget (ref/serve_cost.py's kept-set pass and
  test_serve_setup.py test_cut_top_logprobs cover it);
- after a sleep and a second push of the same weights, the same greedy tokens again; after a sleep and a push with
  every lora_B zeroed on the actor, main_lora serves exactly what the base model served.
Every request has its own prefix-cache salt, so none reuses another's cache. Results: runs/logs/serve_parity/.

SERVE_ADAPTER=<adapter folder> runs the same comparison on another adapter, e.g. one training/verl_ext/export.py
wrote from a verl checkpoint (block E: an adapter verl saved, read at startup as on Kaggle, serves what verl's
replica served with it pushed); results in runs/logs/serve_parity_<folder name>/.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import pytest

from training.verl_ext.ops.kept_logprobs import FLAG
from training.verl_ext.patches.rollout import PARITY_TEST
from training.verl_ext.serve import MODEL, REF, harness_server, pinned_adapter, zero_lora_b
from training.verl_ext.tests.conftest import ROOT, gpu_free_mb

RUN9_SERVER = ROOT / "runs/rl/e4b_v9/step_0014/rollout_server.json"     # the command run 9's step 14 server ran
ADAPTER = os.environ.get("SERVE_ADAPTER")
OUT = ROOT / ("runs/logs/serve_parity" + (f"_{Path(ADAPTER).name}" if ADAPTER else ""))
N_PROMPTS, N_SAMPLED, N_BATCH, N_AGAIN = 8, 4, 8, 2
GREEDY = {"temperature": 0, "max_completion_tokens": 256, "top_logprobs": 5}
SAMPLING = ("temperature", "top_p", "top_k", "max_completion_tokens")       # set per run, the rest is run 9's
TUNED = "Using tuned LoRA kernel configs from "         # vLLM's log line (vllm/lora/ops/triton_ops/utils.py:176)

pytestmark = pytest.mark.gpu(mb=29000)      # run 9's server takes 0.88 of the GPU, checked when it starts
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # local servers: no proxy


def call(url: str, path: str, payload: dict | None = None, timeout: float = 900) -> tuple[int, dict]:
    req = urllib.request.Request(url + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def chat(url: str, payload: dict) -> dict:
    status, resp = call(url, "/chat/completions", payload)
    assert status == 200, (status, resp)
    return resp


def served(resp: dict) -> dict:
    """What a server returned for one request, without its random ids and times."""
    choice = resp["choices"][0]
    message = dict(choice["message"])
    message["tool_calls"] = [{k: v for k, v in c.items() if k != "id"} for c in message.get("tool_calls") or []]
    return {"prompt_token_ids": resp["prompt_token_ids"], "token_ids": choice["token_ids"], "message": message,
            "logprobs": choice["logprobs"], "finish_reason": choice["finish_reason"],
            "stop_reason": choice["stop_reason"]}


def body(row: dict, salt: str, **sampling) -> dict:
    """Run 9's request (messages, tools, model main_lora, thinking settings) with this run's sampling."""
    request = {k: v for k, v in row["request"].items() if k not in SAMPLING}
    return {**request, **sampling, "logprobs": True, "return_token_ids": True, "cache_salt": salt}


def sampled_body(row: dict, salt: str, seed: int, cut: bool = False) -> dict:
    """Run 9's request with run 9's sampling, 128 tokens, and log-probs as the proxy asks for them: 65 per position,
    as token ids (vLLM writes each entry's token as "token_id:N"); with V5's cut flag if `cut`."""
    sampling = {k: row["request"][k] for k in ("temperature", "top_p", "top_k")}
    assert sampling == {"temperature": 0.7, "top_p": 0.95, "top_k": 64}, sampling
    flag = {"vllm_xargs": {FLAG: 1}} if cut else {}
    return body(row, salt, **sampling, max_completion_tokens=128, top_logprobs=65, seed=seed,
                return_tokens_as_token_ids=True, **flag)


@cache
def captures() -> list[dict]:
    """The step's 341 captured requests, by prompt length (2,154 to 18,422 tokens)."""
    with gzip.open(REF / "captures.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    return sorted(rows, key=lambda r: (len(r["tito"]["prompt_ids"]), r["utc"]))


def prompts() -> list[dict]:
    """8 of the step's requests, evenly spaced by prompt length."""
    rows = captures()
    return [rows[round(i * (len(rows) - 1) / (N_PROMPTS - 1))] for i in range(N_PROMPTS)]


def agent_calls(rows: list[dict]) -> list[dict]:
    """The calls of ADK's agent (sampling settings set), not its summary calls."""
    return [r for r in rows if "temperature" in r["request"]]


def fixed_order_lora(folder) -> dict:
    """The environment that makes vLLM's LoRA kernel sum in one order, for a bitwise comparison.

    vLLM's LoRA shrink kernel (x times A) splits each sum into 64 parts under 128 tokens, 8 above, and adds them with
    atomic adds, in no fixed order (vllm/lora/ops/triton_ops/utils.py:209, kernel_utils.py:340). So run 9's server
    does not repeat itself: within one start, 4 of these 8 greedy requests parted (at bf16 ties of the top two
    tokens), and before that the chosen token's log-prob moved by up to 0.11 (2026-11-09). A tuned-config file with
    split_k 1 makes it store one sum: then run 9's server repeats bitwise, 8 of 8, within a start and across starts.
    The rest of the file is vLLM's default config under 128 tokens. Training runs and Kaggle keep vLLM's defaults
    (patch V6 refuses the variable outside this test)."""
    cfg = {"block_m": 32, "block_n": 16, "block_k": 256, "split_k": 1, "num_warps": 4, "num_ctas": 1,
           "group_size_m": 8, "num_stages": 2}
    folder.mkdir(parents=True, exist_ok=True)
    names = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
    for name in set(names.split("\n")) - {""}:      # vLLM's file name for the GPU (utils.py:155-157)
        shrink = folder / f"{name.strip().replace(' ', '_').replace('-', '_')}_SHRINK.json"
        shrink.write_text(json.dumps({"1": {s: {"1": {"1": {"1": cfg}}} for s in "123"}}))    # max_loras, slices, m, k, n
    return {"VLLM_TUNED_CONFIG_FOLDER": str(folder)}


def lora_routes(url: str) -> list[int]:
    """What vLLM's runtime LoRA routes answer: 404 when they are not served (VLLM_ALLOW_RUNTIME_LORA_UPDATING off,
    vllm/entrypoints/serve/lora/api_router.py). Asked last: a server that serves them would unload main_lora."""
    return [call(url, path, {"lora_name": "main_lora", "lora_path": "/nonexistent"})[0]
            for path in ("/unload_lora_adapter", "/load_lora_adapter")]


def wait_gpu_free(mb: int, seconds: int = 180) -> None:
    for _ in range(seconds):
        if gpu_free_mb() >= mb:
            return
        time.sleep(1)
    raise RuntimeError(f"the GPU did not free up to {mb} MB (now {gpu_free_mb()})")


def verl_side(rows: list[dict], adapter, lora_env: dict) -> dict:
    """verl's replica as its sync trainer starts it, at the topology's gpu_memory_utilization (0.50), the actor
    holding the adapter. vLLM logs at INFO (verl's default is WARN) to show its tuned-config line."""
    import ray
    from omegaconf import open_dict

    from training.verl_ext.serve import hybrid_replica
    from training.verl_ext.tests.test_compose import compose

    cfg = compose(["topology=sync_2gpu", "sandbox=local", "trainer.n_gpus_per_node=1",
                   f"actor_rollout_ref.model.lora_adapter_path={adapter}"])
    with open_dict(cfg):        # every Ray worker, vLLM's among them
        cfg.ray_kwargs.ray_init.runtime_env.env_vars = {**lora_env, PARITY_TEST: "1", "VLLM_LOGGING_LEVEL": "INFO"}
    env, out = dict(os.environ), {}
    try:
        with hybrid_replica(cfg) as server:
            url, logs = server.url, Path(ray._private.worker._global_node.get_logs_dir_path())
            out["models"] = [m["id"] for m in call(url, "/models")[1]["data"]]
            out["before_push"] = call(url, "/chat/completions", body(rows[0], "before", **GREEDY))
            server.push(0)
            out["greedy"] = [served(chat(url, body(r, f"greedy-{i}", **GREEDY))) for i, r in enumerate(rows)]
            agent = agent_calls(rows)[:N_SAMPLED]
            out["sampled"] = [served(chat(url, sampled_body(r, f"sampled-{i}", seed=i))) for i, r in enumerate(agent)]
            out["sampled_cut"] = [served(chat(url, sampled_body(r, f"sampled-{i}-cut", seed=i, cut=True)))
                                  for i, r in enumerate(agent)]
            batch = [sampled_body(r, f"batch-{i}", seed=100 + i, cut=i % 2 == 1)
                     for i, r in enumerate(agent_calls(captures())[:N_BATCH])]
            out["batch_cut"] = ["vllm_xargs" in b for b in batch]
            with ThreadPoolExecutor(len(batch)) as pool:
                out["batch"] = [served(resp) for resp in pool.map(lambda b: chat(url, b), batch)]
            base = next(m for m in out["models"] if m != "main_lora")
            out["base"] = [served(chat(url, {**body(r, f"base-{i}", **GREEDY), "model": base}))
                           for i, r in enumerate(rows[:N_AGAIN])]
            server.sleep()
            server.push(1)
            out["again"] = [served(chat(url, body(r, f"again-{i}", **GREEDY))) for i, r in enumerate(rows[:N_AGAIN])]
            server.sleep()
            out["zeroed_tensors"] = server.run_on_actor(zero_lora_b)
            server.push(2)
            out["zeroed"] = [served(chat(url, body(r, f"zeroed-{i}", **GREEDY)))
                             for i, r in enumerate(rows[:N_AGAIN])]
            out["routes"] = lora_routes(url)
        line = TUNED + lora_env["VLLM_TUNED_CONFIG_FOLDER"]
        out["tuned_config"] = any(line in p.read_text(errors="replace") for p in logs.iterdir() if p.is_file())
    finally:
        (OUT / "verl.json").write_text(json.dumps(out))         # what it got, also when it fails
        os.environ.clear()
        os.environ.update(env)
    return out


@pytest.fixture(scope="module")
def results():
    """(the requests, run 9's server's answers, verl's), each server started and stopped in turn."""
    OUT.mkdir(parents=True, exist_ok=True)
    adapter = Path(ADAPTER).resolve() if ADAPTER else pinned_adapter("adapter_out_full_step")
    rows, lora_env = prompts(), fixed_order_lora(OUT / "lora_config")
    free, log = gpu_free_mb(), OUT / "run9_server.log"
    with harness_server(adapter, log, env=lora_env) as server:
        run9 = {"cmd": server.cmd,
                "greedy": [served(chat(server.url, body(r, f"greedy-{i}", **GREEDY))) for i, r in enumerate(rows)],
                "routes": lora_routes(server.url)}
    run9["tuned_config"] = TUNED + lora_env["VLLM_TUNED_CONFIG_FOLDER"] in log.read_text()
    (OUT / "run9.json").write_text(json.dumps(run9))
    wait_gpu_free(free - 300)
    verl = verl_side(rows, adapter, lora_env)
    return rows, run9, verl


def first_difference(a: dict, b: dict) -> str:
    """Where two servers' answers to one request part, for the failure message."""
    if a["token_ids"] != b["token_ids"]:
        i = next((i for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"])) if x != y),
                 min(len(a["token_ids"]), len(b["token_ids"])))
        return f"token {i} of {len(a['token_ids'])}: {a['token_ids'][i:i + 3]} vs {b['token_ids'][i:i + 3]}"
    lp = [(x["logprob"], y["logprob"]) for x, y in zip(a["logprobs"]["content"], b["logprobs"]["content"])]
    worst = max(abs(x - y) for x, y in lp)
    if worst:
        return f"same tokens, log-probs differ by up to {worst:.3g} ({sum(x != y for x, y in lp)} of {len(lp)})"
    return next(f"{k}: {a[k]!r:.200} vs {b[k]!r:.200}" for k in a if a[k] != b[k])


def token_id(entry: dict) -> int:
    assert entry["token"].startswith("token_id:"), entry["token"]
    return int(entry["token"].removeprefix("token_id:"))


def check_kept_set(pos: dict, sampled: int, cut: bool) -> int:
    """One position's top log-probs as the trainer reads them; returns |S|. S, the kept set, is the entries above
    vLLM's -9999, first in the list, distinct ids, probabilities summing to 1; the sampled token is in S with its own
    log-prob. Uncut: 65 entries, the last outside S. Cut (V5): S and one entry outside, nothing after."""
    top = pos["top_logprobs"]
    ids, lps = [token_id(e) for e in top], [e["logprob"] for e in top]
    n = sum(lp > -9999 for lp in lps)
    assert all(lp > -9999 for lp in lps[:n]) and len(set(ids)) == len(ids), (ids, lps)
    assert token_id(pos) == sampled and ids.index(sampled) < n and lps[ids.index(sampled)] == pos["logprob"], sampled
    assert abs(sum(map(math.exp, lps[:n])) - 1) < 1e-3, lps[:n]
    assert len(top) == (n + 1 if cut else 65) and lps[-1] <= -9999, (len(top), n, cut)
    return n


def kept_sizes(responses: list[dict], cuts: list[bool]) -> list[int]:
    return [check_kept_set(pos, t, cut) for resp, cut in zip(responses, cuts, strict=True)
            for pos, t in zip(resp["logprobs"]["content"], resp["token_ids"], strict=True)]


def test_run9_server_is_run9s(results):
    """The run 9 side is run 9's server: its command is the recorded one, the machine's paths, port and adapter
    folder aside."""
    _, run9, _ = results

    def norm(cmd: str) -> str:
        cmd = cmd.replace(str(MODEL.resolve()), str(MODEL)).replace(str(ROOT), "/root/gm")
        cmd = re.sub(r"--port \d+", "--port P", cmd)
        return re.sub(r"--lora-modules main_lora=\S+", "--lora-modules main_lora=A", cmd)

    assert norm(run9["cmd"]) == norm(json.loads(RUN9_SERVER.read_text())["cmd"])


def test_both_read_the_tuned_lora_config(results):
    """Both servers logged that they read fixed_order_lora's config, so both sum the LoRA in one order."""
    _, run9, verl = results
    assert (run9["tuned_config"], verl["tuned_config"]) == (True, True)


def test_503_before_first_push(results):
    """H1, live: main_lora is listed from the start, and refused until the first push."""
    _, _, verl = results
    status, resp = verl["before_push"]
    assert (status, resp["error"]["type"]) == (503, "ServiceUnavailableError"), (status, resp)
    assert "main_lora" in verl["models"], verl["models"]


def test_runtime_lora_routes_closed(results):
    """No HTTP client can unload or swap the served LoRA: vLLM's runtime LoRA routes are not served, on run 9's server
    (the variable never set) and on verl's (main.py's "0" over verl's default "true")."""
    _, run9, verl = results
    assert run9["routes"] == verl["routes"] == [404, 404], (run9["routes"], verl["routes"])


def test_prompts_render_like_run9(results):
    """verl's server renders each request to the prompt ids run 9's server did (the capture's)."""
    rows, _, verl = results
    for row, got in zip(rows, verl["greedy"], strict=True):
        assert got["prompt_token_ids"] == row["tito"]["prompt_ids"], row["rollout_id"]


def test_greedy_like_run9(results):
    """The pushed LoRA serves exactly what run 9's server served from disk: same tokens, log-probs and message."""
    rows, run9, verl = results
    for row, a, b in zip(rows, run9["greedy"], verl["greedy"], strict=True):
        assert a == b, f"{row['rollout_id']} ({len(row['tito']['prompt_ids'])} prompt tokens): {first_difference(a, b)}"
    print(f"\nGREEDY {len(rows)} requests, {sum(len(a['token_ids']) for a in run9['greedy'])} tokens, identical")


def test_kept_set_with_65_logprobs(results):
    """Sampled with run 9's settings, one request at a time, cut and uncut: every position reads as a kept set."""
    _, _, verl = results
    sizes = kept_sizes(verl["sampled"] + verl["sampled_cut"], [False] * N_SAMPLED + [True] * N_SAMPLED)
    assert len(sizes) >= 2 * N_SAMPLED * 16, len(sizes)
    print(f"\nKEPT {len(sizes)} positions, |S| {min(sizes)} to {max(sizes)}, mean {sum(sizes) / len(sizes):.3f}")


def test_kept_set_in_batches_of_8(results):
    """The same with 8 requests in flight: steps that sample 8 rows or more run vLLM's Triton top-k/top-p, as training
    does. At a top-p cut inside a bf16 tie group Triton keeps the whole group and the sort version part of it (doc
    2.2); either way each list reads as a complete kept set."""
    _, _, verl = results
    sizes = kept_sizes(verl["batch"], verl["batch_cut"])
    assert sum(verl["batch_cut"]) == N_BATCH // 2 and len(sizes) >= N_BATCH * 16, len(sizes)
    print(f"\nBATCH {len(sizes)} positions, |S| {min(sizes)} to {max(sizes)}, mean {sum(sizes) / len(sizes):.3f}")


def test_cut_lists_lose_nothing(results):
    """V5, live: the same sampled requests with the same seed and the cut flag get the same answer, except that each
    position's top log-probs are the unflagged list cut after its first -9999: the kept set and one token outside."""
    _, _, verl = results
    sent = [0, 0]
    for full, cut in zip(verl["sampled"], verl["sampled_cut"], strict=True):
        assert {**cut, "logprobs": None} == {**full, "logprobs": None}, first_difference(full, cut)
        for f, c in zip(full["logprobs"]["content"], cut["logprobs"]["content"], strict=True):
            n = next(i + 1 for i, e in enumerate(f["top_logprobs"]) if e["logprob"] <= -9999)
            assert {**c, "top_logprobs": None} == {**f, "top_logprobs": None}
            assert c["top_logprobs"] == f["top_logprobs"][:n], (c["top_logprobs"][-2:], f["top_logprobs"][n - 2:n + 1])
            sent[0] += len(f["top_logprobs"])
            sent[1] += n
    print(f"\nCUT {sent[1]} of {sent[0]} top log-prob entries sent, the rest of each answer identical")


def test_second_push_serves_the_same(results):
    """Sleep frees the replica's GPU memory; the next push of the same weights serves the same model again."""
    _, _, verl = results
    for a, b in zip(verl["greedy"][:N_AGAIN], verl["again"], strict=True):
        assert a == b, first_difference(a, b)


def test_push_sends_new_weights(results):
    """A push serves the actor's weights as they are at the push: with every lora_B zeroed on the actor, main_lora
    serves exactly what the base model served before the sleep. (A push that changed nothing would still pass
    test_second_push_serves_the_same.)"""
    _, _, verl = results
    assert verl["zeroed_tensors"][0] > 0, verl["zeroed_tensors"]
    for a, b in zip(verl["base"], verl["zeroed"], strict=True):
        assert a == b, first_difference(a, b)
    assert verl["zeroed"] != verl["greedy"][:N_AGAIN], "the LoRA changes nothing on these requests: the check is empty"
    print(f"\nZEROED {verl['zeroed_tensors'][0]} lora_B tensors: main_lora serves the base model")
