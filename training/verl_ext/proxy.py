"""One try's capture proxy (patch H3, docs/async_rl.md 3.3), between the harness and verl's vLLM replica.

The harness talks OpenAI chat to the proxy; the proxy forwards to the replica the try is pinned to and records every
chat call in kits/swe-agent/experiments/log_proxy.py's LOG_PROXY_FULL format (one gzip member per call), so
training/rl/rollouts.read_capture reads it unchanged. Per chat call it adds:
- return_token_ids and logprobs: the exact prompt ids, sampled ids and the sampled log-probs (as log_proxy's TITO);
- top_logprobs K (65) with return_tokens_as_token_ids, and V5's cut (`vllm_xargs`): per sampled token the kept set S
  and the first entry outside it, each entry's id read from its "token_id:N" (chat's entries carry text only). K = 0
  under ext.support.source full (every token kept): no top list and no cut;
and strips those fields from the reply, so the harness gets the reply it would get without them. The record's "tito"
adds "top_ids" / "top_logprobs" per sampled token, which training/verl_ext/rows.py reads, and "versions": the policy
version and sampled tokens of each part of the call (patch H4; more than one part when H2 resent a call a weight push
cut off), taken out of the harness's reply too.

- One connection per upstream request (no keep-alive): uvicorn's 5 s keep-alive timer can expire while vLLM's loop is
  busy, and the close races the next request on that connection (phase 2).
- A 503 from H1 (the LoRA is not pushed yet) is held and sent again every 5 s, up to `hold_s`.
- A dead engine (the replica refuses the connection, or answers vLLM's EngineDeadError) is fatal: `fatal` is set,
  the harness gets a 502, and the agent loop stops the try and raises. Any other upstream failure (a connect timeout,
  no free file descriptor, a dropped connection) is answered with a 502 and recorded with it, as any other upstream
  error; rows.build then leaves the try out (tito_missing), as the sync loop does.
- Parsing a reply, cutting it for the harness and writing the record run in a thread: a 4,000-token reply with its
  65-entry top lists takes ~0.3 s that way, and on the event loop it would stall every try of this worker. The record
  is written with gzip level 1 (13x faster than level 9 on a 7.7 MB call, 11% larger).
- A call whose X-Rollout-Id is not this try's is counted (`foreign`); the agent loop reports it.
Written in the log_proxy format, not by importing log_proxy.py: that script reads its arguments at import.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import logging
import threading
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from training.verl_ext.ops.kept_logprobs import FLAG

log = logging.getLogger(__name__)
CHAT = "/v1/chat/completions"
JSON = "application/json"
DROP_HEADERS = {"host", "content-length", "accept-encoding", "connection", "x-rollout-id", "transfer-encoding"}


def upstream_body(body: dict, k: int) -> dict:
    """The harness's chat request plus H3's fields. k = 0 (ext.support.source full): the sampled log-probs only, no
    top list, so no V5 cut either."""
    out = dict(body)
    out.update(logprobs=True, top_logprobs=k, return_token_ids=True, return_tokens_as_token_ids=True)
    if k:
        out["vllm_xargs"] = {**(body.get("vllm_xargs") or {}), FLAG: 1}
    return out


def token_id(entry: dict) -> int:
    tok = entry["token"]
    if not tok.startswith("token_id:"):
        raise ValueError(f"top log-prob entry {tok!r} is not a token id (return_tokens_as_token_ids)")
    return int(tok.removeprefix("token_id:"))


def tito(resp: dict, k: int) -> dict:
    """One call's record: exact prompt ids, sampled ids, their log-probs, and per sampled token the top list."""
    ch = resp["choices"][0]
    ids, content = ch["token_ids"], ch["logprobs"]["content"]
    if len(content) != len(ids):
        raise ValueError(f"{len(ids)} sampled ids, {len(content)} log-prob entries")
    top_ids, top_lps = [], []
    for pos, t in zip(content, ids):
        if token_id(pos) != t or len(pos["top_logprobs"]) > k:
            raise ValueError(f"log-prob entry {pos['token']} for sampled id {t}, {len(pos['top_logprobs'])} top")
        top_ids.append([token_id(e) for e in pos["top_logprobs"]])
        top_lps.append([e["logprob"] for e in pos["top_logprobs"]])
    versions = (resp.get("verl_ext") or {}).get("versions")
    if versions is not None and sum(n for _, n in versions) != len(ids):
        raise ValueError(f"{len(ids)} sampled ids, versions {versions}")
    return {"prompt_ids": resp["prompt_token_ids"], "completion_ids": ids, "logprobs": [p["logprob"] for p in content],
            "finish_reason": ch.get("finish_reason"), "top_ids": top_ids, "top_logprobs": top_lps, "versions": versions}


def client_reply(resp: dict, body: dict) -> dict:
    """The reply without the fields the harness did not ask for (vLLM sends them as null when not asked) and without
    H4's versions. Copies the reply and its choices one level deep, which is all it changes; `resp` stays as it was."""
    ids, lps = body.get("return_token_ids"), body.get("logprobs")
    r = dict(resp)
    r.pop("verl_ext", None)
    if not ids:
        r["prompt_token_ids"] = None
    if resp.get("choices"):
        r["choices"] = [dict(ch, **({} if ids else {"token_ids": None}), **({} if lps else {"logprobs": None}))
                        for ch in resp["choices"]]
    return r


def engine_dead(status: int, payload: bytes) -> bool:
    return status >= 500 and b"EngineDeadError" in payload


class Proxy:
    """async with Proxy(upstream, capture, k, rollout_id) as p: the harness uses http://127.0.0.1:{p.port}/v1."""

    def __init__(self, upstream: str, capture: Path, k: int, rollout_id: str, hold_s: float = 600):
        self.upstream, self.capture, self.k, self.rollout_id, self.hold_s = upstream.rstrip("/"), capture, k, rollout_id, hold_s
        self.fatal: str | None = None
        self.dead = asyncio.Event()             # set with `fatal`
        self.calls = self.foreign = 0
        self.port = 0
        self.write_lock = threading.Lock()

    async def __aenter__(self) -> "Proxy":
        self.capture.parent.mkdir(parents=True, exist_ok=True)
        app = web.Application(client_max_size=256 * 2**20)
        app.router.add_route("*", "/{tail:.*}", self.handle)
        self.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True),
                                             timeout=aiohttp.ClientTimeout(total=None, sock_read=3600))
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = self.runner.addresses[0][1]
        return self

    async def __aexit__(self, *exc) -> None:
        await self.runner.cleanup()
        await self.session.close()

    def die(self, why: str) -> None:
        self.fatal = self.fatal or why
        self.dead.set()

    async def forward(self, method: str, path: str, headers, data: bytes | None) -> tuple[int, str, bytes]:
        """Upstream, holding H1's 503 until the first push or `hold_s`."""
        hdrs = {k: v for k, v in headers.items() if k.lower() not in DROP_HEADERS}
        until = time.monotonic() + self.hold_s
        while True:
            try:
                async with self.session.request(method, self.upstream + path, data=data, headers=hdrs) as r:
                    status, ctype, payload = r.status, r.content_type, await r.read()
            except aiohttp.ClientConnectorError as e:
                if isinstance(e.os_error, ConnectionRefusedError):
                    self.die(f"replica {self.upstream} refused the connection: {e}")
                    return 502, JSON, json.dumps({"error": self.fatal}).encode()
                return 502, JSON, json.dumps({"error": f"cannot reach replica {self.upstream}: {e!r}"}).encode()
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                return 502, JSON, json.dumps({"error": f"replica {self.upstream} call failed: {e!r}"}).encode()
            if status == 503 and b"is not pushed yet" in payload and time.monotonic() < until:
                await asyncio.sleep(5)
                continue
            if engine_dead(status, payload):
                self.die(f"replica {self.upstream}: EngineDeadError")
            return status, ctype, payload

    async def handle(self, request: web.Request) -> web.Response:
        if self.fatal:
            return web.json_response({"error": self.fatal}, status=502)
        data = await request.read() if request.can_read_body else None
        body = None
        if request.method == "POST" and request.path == CHAT:
            try:
                body = json.loads(data)
            except ValueError:
                body = None
        if not isinstance(body, dict) or body.get("stream"):
            status, ctype, payload = await self.forward(request.method, request.path_qs, request.headers, data)
            return web.Response(body=payload, status=status, content_type=ctype)
        header = request.headers.get("X-Rollout-Id")
        if header is not None and header != self.rollout_id:
            self.foreign += 1
            log.warning("verl_ext proxy %s: a call with X-Rollout-Id %r", self.rollout_id, header)
        status, ctype, payload = await self.forward("POST", request.path_qs, request.headers,
                                                    json.dumps(upstream_body(body, self.k)).encode())
        reply = await asyncio.to_thread(self.answer, status, body, payload, header)
        return web.Response(body=reply, status=status, content_type=ctype)

    def answer(self, status: int, body: dict, payload: bytes, header: str | None) -> bytes:
        """vLLM's reply -> the harness's reply, the call recorded (in a thread: see the module docstring)."""
        rec, reply, response = None, payload, None
        if status == 200:
            try:
                resp = json.loads(payload)
            except ValueError:
                resp = None
            try:
                rec = tito(resp, self.k)
            except Exception as e:                  # the try is left out; the harness still gets the reply
                rec = {"error": repr(e)}
            if isinstance(resp, dict):
                try:                                # without H4's versions and the fields it did not ask for
                    response = client_reply(resp, body)
                    reply = json.dumps(response).encode()
                except Exception as e:              # passed on as vLLM sent it
                    rec, response = {"error": repr(e)}, None
        self.record(status, body, reply, rec, header, response)
        return reply

    def record(self, status: int, body: dict, reply: bytes, rec: dict | None, header: str | None,
               response: dict | None = None) -> None:
        """One call in log_proxy's LOG_PROXY_FULL format, keyed by this try's rollout id; `response` = the reply as
        parsed, when the caller has it."""
        if response is None:
            try:
                response = json.loads(reply)
            except ValueError:
                response = {"raw": reply[:2000].decode("utf-8", "replace")}
        row = {"utc": time.time(), "status": status, "request": body, "response": response,
               "upstream": self.upstream, "rollout_id": self.rollout_id, "harness_rollout_id": header}
        if rec is not None:
            row["tito"] = rec
        line = (json.dumps(row) + "\n").encode()
        with self.write_lock:
            with gzip.open(self.capture, "ab", compresslevel=1) as fh:
                fh.write(line)
            self.calls += 1
