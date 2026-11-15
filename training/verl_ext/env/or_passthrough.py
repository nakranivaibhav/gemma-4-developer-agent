"""A vLLM-shaped front for a Gemma model served on OpenRouter: the harness's own chat requests go through unchanged
(same messages, tools, temperature, top_p, top_k, thinking on), only the model id and the vLLM-only fields are mapped.

Why (2026-11-15, user): finish the 31B teacher's clock eval on a hosted 4-bit Gemma 4 31B, so the rented GPUs stop
billing for it. NOT kits/swe-agent/teacher/proxy.py: that one rewrites the prompt and makes the teacher answer in
JSON; here the model answers natively, so the tries stay comparable with the ones a local vLLM served.

  /v1/models, /health, /metrics          what kits/swe-agent/experiments/hist.sh and box_eval.py probe
  /v1/chat/completions                   -> https://openrouter.ai/api/v1/chat/completions

Mapping: model -> --model; max_completion_tokens -> max_tokens; chat_template_kwargs.enable_thinking +
thinking_token_budget -> reasoning {enabled, max_tokens}; return_token_ids / logprobs (the capture proxy's TITO
fields) dropped; provider routing pinned to --quant endpoints in --providers order. The reply keeps OpenRouter's
choices and usage (Gemma tokens, so the Kaggle clock counts the same), with the model id set back and
reasoning_content mirrored from reasoning as vLLM's Gemma parser does. One line per call goes to --log (provider,
tokens, cost; never the key). Retries 429 / 5xx / transport errors with backoff; 401/402/403 are fatal for the call.

usage: OPENROUTER_API_KEY=... python3 -I or_passthrough.py --port 8300 --served <model id the harness sends> \
         --model google/gemma-4-31b-it --quant fp4 --providers CoreWeave,DeepInfra --log runs/logs/or_pass.jsonl
Stdlib only.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

URL = "https://openrouter.ai/api/v1/chat/completions"
KEEP = ("messages", "tools", "tool_choice", "temperature", "top_p", "top_k", "stop", "seed")
LOCK = threading.Lock()


def to_openrouter(req, a):
    out = {k: req[k] for k in KEEP if k in req}
    out["model"] = a.model
    out["max_tokens"] = req.get("max_completion_tokens") or req.get("max_tokens") or 8192
    if isinstance(out.get("top_k"), float):
        out["top_k"] = int(out["top_k"])
    for m in out.get("messages", []):          # one field for past thoughts: the duplicate is vLLM's own alias
        if isinstance(m, dict) and "reasoning_content" in m:
            m.setdefault("reasoning", m["reasoning_content"])
            del m["reasoning_content"]
    if (req.get("chat_template_kwargs") or {}).get("enable_thinking"):
        out["reasoning"] = {"enabled": True, **({"max_tokens": int(req["thinking_token_budget"])}
                                               if req.get("thinking_token_budget") else {})}
    else:
        out["reasoning"] = {"enabled": False}
    # require_parameters: only endpoints that honour every sampling field sent (top_k is not supported by all)
    prov = {"allow_fallbacks": True, "require_parameters": True, **({"quantizations": [a.quant]} if a.quant else {})}
    if a.providers:
        prov["order"] = a.providers
        prov["allow_fallbacks"] = False if a.strict else True
    out["provider"] = prov
    out["usage"] = {"include": True}
    return out


def from_openrouter(resp, served):
    resp["model_openrouter"], resp["model"] = resp.get("model"), served
    for ch in resp.get("choices") or []:
        m = ch.get("message") or {}
        if m.get("reasoning") is not None:
            m.setdefault("reasoning_content", m["reasoning"])
        m.pop("reasoning_details", None)
        if m.get("tool_calls") and ch.get("finish_reason") not in ("tool_calls", "length"):
            ch["finish_reason"] = "tool_calls"
        if not m.get("tool_calls") and m.get("content") is None:
            m["content"] = ""
    return resp


def call(body, key, timeout, tries=6):
    data, wait = json.dumps(body).encode(), 2.0
    for k in range(tries):
        try:
            rq = urllib.request.Request(URL, data=data, method="POST", headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "eval"})
            with urllib.request.urlopen(rq, timeout=timeout) as r:
                d = json.loads(r.read())
            if d.get("choices"):
                return 200, d
            code, d = int((d.get("error") or {}).get("code") or 502), d      # 200 with an error body
        except urllib.error.HTTPError as e:
            code = e.code
            try:
                d = json.loads(e.read())
            except Exception:
                d = {"error": {"message": f"http {code}"}}
        except Exception as e:                                               # transport: timeout, reset
            code, d = 599, {"error": {"message": type(e).__name__}}
        if code in (400, 401, 402, 403, 404) or k == tries - 1:
            return code, d
        time.sleep(wait)
        wait = min(wait * 2, 30)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, obj, ctype="application/json"):
        b = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        a = self.server.args
        if self.path.startswith("/v1/models"):
            return self.send(200, {"object": "list", "data": [{"id": a.served, "object": "model", "root": a.served,
                                                               "parent": None, "owned_by": "openrouter:" + a.model}]})
        if self.path.startswith("/metrics"):
            return self.send(200, b"", "text/plain")
        return self.send(200, {})

    def do_POST(self):
        a = self.server.args
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not self.path.endswith("/chat/completions"):
            return self.send(404, {"error": {"message": "only chat completions"}})
        try:
            req = json.loads(raw)
        except ValueError:
            return self.send(400, {"error": {"message": "bad json"}})
        if req.get("stream"):
            return self.send(400, {"error": {"message": "streaming not supported by this front"}})
        t0 = time.time()
        code, d = call(to_openrouter(req, a), a.key, a.timeout_s)
        row = {"utc": round(t0, 1), "s": round(time.time() - t0, 1), "status": code,
               "rollout": self.headers.get("X-Rollout-Id")}
        if code == 200:
            u = d.get("usage") or {}
            row.update(provider=d.get("provider"), prompt=u.get("prompt_tokens"), completion=u.get("completion_tokens"),
                       cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"), cost=u.get("cost"),
                       finish=(d["choices"][0] or {}).get("finish_reason"))
            d = from_openrouter(d, a.served)
        else:
            row["error"] = str((d.get("error") or {}).get("message"))[:200]
        if a.log:
            with LOCK, open(a.log, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        self.send(code if code != 599 else 502, d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--served", required=True, help="model id the harness sends (its MODEL_DIR path)")
    ap.add_argument("--model", default="google/gemma-4-31b-it")
    ap.add_argument("--quant", default="fp4", help="only endpoints with this quantization ('' = any)")
    ap.add_argument("--providers", default="", help="comma list, tried in this order")
    ap.add_argument("--strict", action="store_true", help="only the listed providers, no fallback")
    ap.add_argument("--timeout-s", type=float, default=600)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    a.providers = [p for p in a.providers.split(",") if p]
    a.key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not a.key:
        sys.exit("OPENROUTER_API_KEY is not set")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    srv.daemon_threads = True
    srv.args = a
    print(f"OR_PASS :{a.port} serves {a.served!r} from {a.model} quant={a.quant or 'any'} providers={a.providers or 'any'}",
          flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
