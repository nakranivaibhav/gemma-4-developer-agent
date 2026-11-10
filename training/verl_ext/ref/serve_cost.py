"""Phase 2 measure (docs/async_rl.md section 9): what asking for the 65 top log-probs per token that prove the kept
set complete costs the rollout server, against the sampled token's log-prob alone (K = 0, run 9), without and with
patch V5 (each position's list cut after its first -inf, ops/kept_logprobs.py); and the kept sets' sizes.

    envs/verl/bin/python training/verl_ext/ref/serve_cost.py        # one free GPU, ~20 min

Run 9's rollout server (serve.harness_server) with --max-logprobs 65, serving run 9's final adapter (the slice's
adapter_out_full_step; the 2026-11-09 runs served the adapter step 14 served, adapter_in, deleted from disk since),
started through ref/vllm_v5: run 9's server Python with V5 installed and no other patch. A request opts in to the
cut, so one server answers both ways. Cost: the step's 341 captured requests with run 9's sampling, each held to
exactly 512 output tokens (min_tokens = max_tokens), all queued at once with at most C in flight: C = 32 (run 9's
step ran 32 tries) and 200 (the server's max_num_seqs). Per run: wall time, output tokens per second, response bytes
per token, the time the client spends parsing JSON (on its event loop, as a Python client does), and the CPU seconds
of the server's two processes (the API server, which turns each top log-prob into text and JSON, and the engine
core) and of the client. Each run has a prefix-cache salt of its own, shared by its requests, as one run's tries
share prefixes. The first run repeats at the end, to show drift. K = 8 and 20: runs/logs/serve_cost_try2.log (the same
flags before V5 was installed, a keep-alive client; its K = 0 and 32/65 rows match the final runs within 0.3%).
Kept sets: the agent calls once more at their own lengths with K = 65 and the cut; per position, how many entries
are inside the kept set S, and how many lists V5 left whole (no -inf among the 65 on the server, see `send`).
Writes runs/rl/ref/<name>/replays/serve_cost.json after every run, with the sha256 of the code and adapter it ran.
`--kept-only` reruns only the kept-set pass, into the JSON already there (its server, code and adapter go into
kept_set_run). The numbers are run 9's server's, at gpu_memory_utilization 0.84; verl's colocated replica (0.50 on
the 5090, 46,576 KV tokens) cannot hold 200 requests in flight, and its cost is not measured here.
"""
from __future__ import annotations

import asyncio
import collections
import gzip
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
REF = ROOT / "runs/rl/ref/e4b_v9_s0014_g4"
TOKENS = 512
RUNS = [(32, 0, False), (32, 65, False), (32, 65, True), (200, 0, False), (200, 65, False), (200, 65, True),
        (32, 0, False)]                                         # (in flight, top log-probs, V5 cut)
CODE = ["training/verl_ext/ref/serve_cost.py", "training/verl_ext/ref/vllm_v5", "training/verl_ext/ref/vllm_v5.py",
        "training/verl_ext/ops/kept_logprobs.py", "training/verl_ext/serve.py"]     # what a measurement ran
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
V5 = ROOT / "training/verl_ext/ref/vllm_v5"                     # run 9's server Python with V5 installed first
# The local RTX 5090 gives about 2.3 GB to the desktop. At run 9's 0.88 vLLM went 1.76 GiB over its budget at 200
# in flight (CUDA graphs and the sampler) and ran out of memory (2026-11-09). All runs share one setting.
GPU_UTIL = "0.84"
CLOSE = 101             # <channel|> in Gemma 4's tokenizer: the token the thinking budget forces (main checks it)


def requests() -> list[dict]:
    with gzip.open(REF / "captures.jsonl.gz", "rt") as f:
        return [json.loads(line)["request"] for line in f]


def server_pids(log: Path) -> dict[str, int]:
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace"))
    return {name: int(re.search(rf"\({name} pid=(\d+)\)", text).group(1)) for name in ("APIServer", "EngineCore")}


def cpu_s(pid: int) -> float:
    """user + system CPU seconds of a live process (fields 14 and 15 of /proc/<pid>/stat)"""
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


async def run(url: str, reqs: list[dict], c: int, k: int, cut: bool, salt: str, pids: dict,
              forced: bool = True) -> dict:
    import httpx

    from training.verl_ext.ops.kept_logprobs import FLAG

    gate, kept = asyncio.Semaphore(c), collections.Counter()
    stats = {"bytes": 0, "tokens": 0, "parse_s": 0.0, "latency_s": []}
    whole = collections.Counter()

    async def send(client, req) -> None:
        body = {**req, "logprobs": True, "top_logprobs": k, "return_token_ids": True, "cache_salt": salt}
        if forced:
            body.update(max_completion_tokens=TOKENS, min_tokens=TOKENS)
        if cut:
            body["vllm_xargs"] = {FLAG: 1}
        async with gate:
            t0 = time.perf_counter()
            r = await client.post(url + "/chat/completions", json=body)
            t1 = time.perf_counter()
            resp = json.loads(r.content)
            t2 = time.perf_counter()
        assert r.status_code == 200, r.content[:300]
        n, content = resp["usage"]["completion_tokens"], resp["choices"][0]["logprobs"]["content"]
        assert len(content) == n and (n == TOKENS or not forced), n
        if not forced:                                   # vLLM writes an off-S log-prob as -9999 (doc 2.2)
            for pos, token in zip(content, resp["choices"][0]["token_ids"], strict=True):
                top = [e["logprob"] for e in pos["top_logprobs"]]
                size = sum(lp > -9999 for lp in top)
                kept[size] += 1
                if cut and not (len(top) == size + 1 and top[-1] <= -9999):
                    # V5 cuts at the first -inf; a list with none among the 65 stays whole. Either S has 65 tokens
                    # or more, or the thinking budget forced <channel|> (logit 1e9) in a batch of 8 or more rows:
                    # there vLLM's Triton top-k/top-p masks nothing, and the other tokens get finite log-probs near
                    # -1.4e9, probability 0, written as -9999 (2026-11-09, a GPU check on vLLM's own kernel).
                    assert len(top) == k and (size == k or (size == 1 and token == CLOSE)), (token, top)
                    whole["forced_close" if size == 1 else "no_marker"] += 1
        stats["bytes"] += len(r.content)
        stats["tokens"] += n
        stats["parse_s"] += t2 - t1
        stats["latency_s"].append(t2 - t0)

    cpu0, client0 = {name: cpu_s(pid) for name, pid in pids.items()}, time.process_time()
    # A connection per request. uvicorn starts its 5 s keep-alive timer when it hands an answer to the socket.
    # Without V5 a K = 65 answer is large (5.7 KB per token), and at 200 in flight vLLM's event loop stalled 36-41 s
    # (its 10 s stats line missing that long): a large answer is not sent until the loop runs again, so the timer has
    # expired by the time the client can send its next request on that connection, and the close races that request
    # (httpx.ReadError; serve.py then stopped the server, 2026-11-09, twice: runs/logs/serve_cost_try2.log and
    # serve_cost_try3.log). Small answers survive the same stall (reproduced on the CPU, review C3). A fresh
    # connection carries no request into that.
    limits = httpx.Limits(max_connections=c, max_keepalive_connections=0)
    async with httpx.AsyncClient(timeout=3600, limits=limits, trust_env=False) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(send(client, req) for req in reqs))
        wall = time.perf_counter() - t0
    cpu = {name: cpu_s(pid) - cpu0[name] for name, pid in pids.items()}
    lat = sorted(stats["latency_s"])
    row = {"in_flight": c, "top_logprobs": k, "v5_cut": cut, "requests": len(lat), "output_tokens": stats["tokens"],
           "wall_s": round(wall, 1), "output_tok_per_s": round(stats["tokens"] / wall),
           "bytes_per_token": round(stats["bytes"] / stats["tokens"]), "client_parse_s": round(stats["parse_s"], 2),
           "latency_p50_s": round(statistics.median(lat), 1), "latency_p95_s": round(lat[int(0.95 * len(lat))], 1),
           "api_server_cpu_s": round(cpu["APIServer"], 1), "engine_core_cpu_s": round(cpu["EngineCore"], 1),
           "client_cpu_s": round(time.process_time() - client0, 1)}
    if not forced:
        n = sum(kept.values())
        row["kept_set"] = {"positions": n, "size_mean": round(sum(s * m for s, m in kept.items()) / n, 3),
                           "size_hist": dict(sorted(kept.items())), "v5_left_whole": dict(whole),
                           "share_not_past_S": {K: round(sum(m for s, m in kept.items() if s >= K) / n, 5)
                                                for K in (4, 8, 12, 16, 20, 32)}}
    return row


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(kept_only: bool) -> None:
    from transformers import AutoTokenizer

    from training.verl_ext.serve import MODEL, harness_server, pinned_adapter

    assert AutoTokenizer.from_pretrained(MODEL).convert_tokens_to_ids("<channel|>") == CLOSE
    reqs, out = requests(), REF / "replays/serve_cost.json"
    log = ROOT / "runs/logs/serve_cost_server.log"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                         check=False).stdout
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    adapter = pinned_adapter("adapter_out_full_step")
    pins = {"git": rev.strip(), "code": {p: sha256(ROOT / p) for p in CODE},
            "adapter": {str((adapter / n).relative_to(ROOT)): sha256(adapter / n) for n in ADAPTER_FILES}}
    record = json.loads(out.read_text()) if kept_only else {
        "utc": now, **pins, "server_python": str(V5), "gpu_memory_utilization": GPU_UTIL,
        "tokens_per_request": TOKENS, "runs": []}
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {"GPU_UTIL": GPU_UTIL, "VLLM_PY": str(V5)}
    with harness_server(adapter, log, model_extra="--max-logprobs 65", env=env) as server:
        assert "verl_ext V5:" in log.read_text(), "the server runs without V5"
        where = {"server_cmd": server.cmd, "server_log": str(log.relative_to(ROOT))}
        if not kept_only:
            record.update(where)
        pids = server_pids(log)
        asyncio.run(run(server.url, reqs[:16], 16, 65, False, "warmup", pids))
        for i, (c, k, cut) in enumerate([] if kept_only else RUNS):
            record["runs"].append(asyncio.run(run(server.url, reqs, c, k, cut, f"cost-{i}", pids)))
            out.write_text(json.dumps(record, indent=1))         # after every run: a later failure keeps these
            print("COST", json.dumps(record["runs"][-1]), flush=True)
        agent = [r for r in reqs if "temperature" in r]  # ADK's summary calls carry no sampling settings, untrained
        record["kept_set_run"] = asyncio.run(run(server.url, agent, 32, 65, True, "kept", pids, forced=False))
        record["kept_set_run"].update(utc=now, **pins, **where)
        out.write_text(json.dumps(record, indent=1))
        print("KEPT", json.dumps(record["kept_set_run"]), flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(kept_only=sys.argv[1:] == ["--kept-only"])
