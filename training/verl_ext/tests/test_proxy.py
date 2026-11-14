"""The capture proxy (training/verl_ext/proxy.py, patch H3) against a fake vLLM server, on the CPU.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_proxy.py -q

The fake answers chat calls as vLLM's server does with return_token_ids, logprobs and return_tokens_as_token_ids
(entries named "token_id:N", -inf written as -9999), V5-cut lists. Checked: what goes upstream, what the harness gets
back, what the capture holds (read with training/rl/rollouts.read_capture, as the agent loop reads it), H1's 503
held until the push, a dead engine stopping the try, and H4's versions recorded and kept from the harness.
"""
from __future__ import annotations

import asyncio
import copy
import types

import aiohttp
from aiohttp import web

from training.rl import rollouts
from training.verl_ext.ops.kept_logprobs import FLAG
from training.verl_ext.proxy import Proxy, client_reply

PROMPT, SAMPLED = [2, 105, 2364], [818, 5279, 106]
TOPS = [[(818, -0.1), (9, -2.4), (77, -9999.0)], [(5279, 0.0), (3, -9999.0)], [(106, -0.3), (1, -1.4), (5, -9999.0)]]
REQUEST = {"model": "main_lora", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.7, "top_p": 0.95,
           "top_k": 64, "max_tokens": 64}


def reply(body: dict) -> dict:
    """At most top_logprobs entries per token, as vLLM sends (none for top_logprobs 0)."""
    n = body.get("top_logprobs", 65)
    content = [{"token": f"token_id:{t}", "logprob": top[0][1], "bytes": None,
                "top_logprobs": [{"token": f"token_id:{i}", "logprob": lp, "bytes": None} for i, lp in top[:n]]}
               for t, top in zip(SAMPLED, TOPS)]
    return {"id": "x", "object": "chat.completion", "model": body["model"], "prompt_token_ids": PROMPT,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop",
                         "token_ids": SAMPLED, "logprobs": {"content": content}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 3}}


class Fake:
    """vLLM's chat server; `script`: statuses to answer with first (503 = H1's not pushed, 500 = engine dead)."""

    def __init__(self, script=(), mangle=False, drop=False, versions=None):
        self.script, self.seen, self.mangle, self.drop = list(script), [], mangle, drop
        self.versions = versions                           # H4's [[version, tokens], ...] in the reply

    async def chat(self, request):
        body = await request.json()
        self.seen.append((body, dict(request.headers)))
        if self.drop:                                      # the connection drops before any answer
            request.transport.close()
            await asyncio.sleep(0.1)
            return web.Response()
        if self.script:
            code = self.script.pop(0)
            msg = "verl_ext H1: model main_lora is not pushed yet" if code == 503 else "EngineDeadError: dead"
            return web.json_response({"error": {"message": msg}}, status=code)
        out = reply(body)
        if self.mangle:                                    # text entries, as without return_tokens_as_token_ids
            out["choices"][0]["logprobs"]["content"][0]["token"] = "hello"
        if self.versions is not None:
            out["verl_ext"] = {"versions": self.versions}
        return web.json_response(out)

    async def models(self, request):
        return web.json_response({"data": [{"id": "main_lora"}]})

    async def __aenter__(self):
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/v1/models", self.models)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.url = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        return self

    async def __aexit__(self, *exc):
        await self.runner.cleanup()


async def harness_call(port: int, body: dict = REQUEST) -> tuple[int, dict]:
    async with aiohttp.ClientSession() as s:
        async with s.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                          headers={"X-Rollout-Id": "run_p1/task"}) as r:
            return r.status, await r.json()


def test_chat_call_captured(tmp_path):
    async def go():
        async with Fake() as up, Proxy(up.url, tmp_path / "cap.jsonl.gz", 65, "run_p1/task") as p:
            status, got = await harness_call(p.port)
            async with aiohttp.ClientSession() as s, s.get(f"http://127.0.0.1:{p.port}/v1/models") as r:
                models = await r.json()
            return up, p, status, got, models

    up, p, status, got, models = asyncio.run(go())
    assert status == 200 and models["data"][0]["id"] == "main_lora" and p.calls == 1 and p.fatal is None
    assert p.foreign == 0
    sent, headers = up.seen[0]
    assert sent == {**REQUEST, "logprobs": True, "top_logprobs": 65, "return_token_ids": True,
                    "return_tokens_as_token_ids": True, "vllm_xargs": {FLAG: 1}}
    assert "X-Rollout-Id" not in headers and "x-rollout-id" not in {k.lower() for k in headers}
    want = reply(REQUEST)
    want["prompt_token_ids"], want["choices"][0]["token_ids"], want["choices"][0]["logprobs"] = None, None, None
    assert got == want                                     # the reply without the fields the harness did not ask for
    calls, stats = rollouts.read_capture(tmp_path / "cap.jsonl.gz")
    assert stats["calls"] == 1 and list(calls) == ["run_p1/task"]
    c = calls["run_p1/task"][0]
    assert (c["prompt_ids"], c["completion_ids"], c["logprobs"]) == (PROMPT, SAMPLED, [-0.1, 0.0, -0.3])
    assert c["top_ids"] == [[i for i, _ in t] for t in TOPS] and c["top_logprobs"] == [[lp for _, lp in t] for t in TOPS]
    assert c["params"] == {"temperature": 0.7, "top_p": 0.95, "top_k": 64} and c["finish_reason"] == "stop"
    assert c["versions"] is None                           # no H4 upstream


def test_full_vocab_call_asks_for_no_head(tmp_path):
    """K = 0 (ext.support.source full, docs/opd.md 4.5): the sampled log-probs only, no top list, no V5 cut; the
    capture holds empty top lists and the request's uncut sampling."""
    body = {**REQUEST, "temperature": 1.0, "top_k": -1, "top_p": 1.0}

    async def go():
        async with Fake() as up, Proxy(up.url, tmp_path / "cap.jsonl.gz", 0, "r/t") as p:
            return up, await harness_call(p.port, body)

    up, (status, got) = asyncio.run(go())
    sent, _ = up.seen[0]
    assert status == 200 and sent == {**body, "logprobs": True, "top_logprobs": 0, "return_token_ids": True,
                                      "return_tokens_as_token_ids": True}
    calls, _ = rollouts.read_capture(tmp_path / "cap.jsonl.gz")
    c = calls["r/t"][0]
    assert c["top_ids"] == c["top_logprobs"] == [[], [], []] and c["logprobs"] == [-0.1, 0.0, -0.3]
    assert c["params"] == {"temperature": 1.0, "top_p": 1.0, "top_k": -1} and c["completion_ids"] == SAMPLED


def test_versions_recorded_not_sent_on(tmp_path):
    """H4's versions (a call H2 sent again after a push: 2 tokens under policy 3, 1 under policy 4) go into the
    capture and not to the harness, whose reply is the one without them."""
    async def go():
        async with Fake(versions=[[3, 2], [4, 1]]) as up, Proxy(up.url, tmp_path / "cap.jsonl.gz", 65, "r/t") as p:
            return await harness_call(p.port)

    status, got = asyncio.run(go())
    want = reply(REQUEST)
    want["prompt_token_ids"], want["choices"][0]["token_ids"], want["choices"][0]["logprobs"] = None, None, None
    assert status == 200 and got == want and "verl_ext" not in got
    calls, _ = rollouts.read_capture(tmp_path / "cap.jsonl.gz")
    assert calls["r/t"][0]["versions"] == [[3, 2], [4, 1]] and calls["r/t"][0]["completion_ids"] == SAMPLED


def test_versions_that_miss_tokens_leave_the_try_out(tmp_path):
    """Versions covering 2 of the 3 sampled tokens: the call records an error, as any reply the capture cannot trust."""
    async def go():
        async with Fake(versions=[[3, 2]]) as up, Proxy(up.url, tmp_path / "cap.jsonl.gz", 65, "r/t") as p:
            return await harness_call(p.port)

    status, got = asyncio.run(go())
    calls, _ = rollouts.read_capture(tmp_path / "cap.jsonl.gz")
    assert status == 200 and "3 sampled ids, versions [[3, 2]]" in calls["r/t"][0]["error"] and "verl_ext" not in got


def test_503_until_pushed_is_held(tmp_path):
    async def go():
        async with Fake(script=[503, 503]) as up, Proxy(up.url, tmp_path / "cap.jsonl.gz", 65, "r/t") as p:
            return up, p, await harness_call(p.port)

    up, p, (status, _) = asyncio.run(go())
    assert status == 200 and len(up.seen) == 3 and p.fatal is None
    assert p.foreign == 1                                  # its X-Rollout-Id (run_p1/task) is not the try's (r/t)


def test_dead_engine_is_fatal(tmp_path):
    async def go():
        async with Fake(script=[500]) as up, Proxy(up.url, tmp_path / "cap.jsonl.gz", 65, "r/t") as p:
            first = await harness_call(p.port)
            second = await harness_call(p.port)               # not sent upstream: the try is over
            return up, p, first, second

    up, p, first, second = asyncio.run(go())
    assert first[0] == 500 and second[0] == 502 and len(up.seen) == 1
    assert p.fatal and "EngineDeadError" in p.fatal and p.dead.is_set()
    calls, _ = rollouts.read_capture(tmp_path / "cap.jsonl.gz")
    assert "error" in calls["r/t"][0]                      # recorded: rows.build would leave the try out


def test_refused_connection_is_fatal(tmp_path):
    async def go():
        async with Fake() as up:
            url = up.url
        async with Proxy(url, tmp_path / "cap.jsonl.gz", 65, "r/t") as p:   # nothing listens there any more
            return p, await harness_call(p.port)

    p, (status, _) = asyncio.run(go())
    assert status == 502 and p.fatal and "refused" in p.fatal


def test_bad_reply_leaves_the_try_out(tmp_path):
    """A reply whose entries are not token ids: the call records an error, and the harness still gets the reply
    without the fields it did not ask for (block F review: it got vLLM's reply as sent)."""
    async def go():
        async with Fake(mangle=True, versions=[[0, 3]]) as up, \
                Proxy(up.url, tmp_path / "cap.jsonl.gz", 65, "r/t") as p:
            return p, await harness_call(p.port)

    p, (status, got) = asyncio.run(go())
    want = reply(REQUEST)
    want["prompt_token_ids"], want["choices"][0]["token_ids"], want["choices"][0]["logprobs"] = None, None, None
    assert status == 200 and got == want and "verl_ext" not in got and p.fatal is None
    calls, _ = rollouts.read_capture(tmp_path / "cap.jsonl.gz")
    assert "not a token id" in calls["r/t"][0]["error"]


def test_dropped_connection_is_not_fatal(tmp_path):
    """The replica drops a call (no answer): the harness gets a 502, the call is recorded, the try goes on."""
    async def go():
        async with Fake(drop=True) as up, Proxy(up.url, tmp_path / "cap.jsonl.gz", 65, "r/t") as p:
            return p, await harness_call(p.port)

    p, (status, got) = asyncio.run(go())
    assert status == 502 and p.fatal is None and not p.dead.is_set() and "call failed" in got["error"]
    calls, _ = rollouts.read_capture(tmp_path / "cap.jsonl.gz")
    assert p.calls == 1 and len(calls["r/t"]) == 1


def test_connect_error_other_than_refused_is_not_fatal(tmp_path, monkeypatch):
    """A connect error that is not a refusal (here no free file descriptor) is a 502 for that call, not a dead engine:
    only a refused connection means the replica is gone."""
    def no_fd(*args, **kwargs):
        key = types.SimpleNamespace(host="127.0.0.1", port=1, ssl=None)
        raise aiohttp.ClientConnectorError(key, OSError(24, "Too many open files"))

    async def go():
        async with Fake() as up, Proxy(up.url, tmp_path / "cap.jsonl.gz", 65, "r/t") as p:
            monkeypatch.setattr(p.session, "request", no_fd)
            return p, await harness_call(p.port)

    p, (status, got) = asyncio.run(go())
    assert status == 502 and p.fatal is None and "cannot reach" in got["error"] and p.calls == 1


def test_client_reply_leaves_the_reply_as_it_was():
    """client_reply copies what it changes: the reply it was given (also what the capture records) keeps its fields."""
    resp = reply(REQUEST)
    before = copy.deepcopy(resp)
    stripped = client_reply(resp, REQUEST)
    kept = client_reply(resp, {**REQUEST, "return_token_ids": True, "logprobs": True})
    assert resp == before and kept == before
    assert stripped["prompt_token_ids"] is None and stripped["choices"][0]["token_ids"] is None
    assert stripped["choices"][0]["logprobs"] is None and stripped["choices"][0]["message"] == before["choices"][0][
        "message"]
