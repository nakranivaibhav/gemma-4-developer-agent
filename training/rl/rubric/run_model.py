"""Send rubric requests to the judge model, one single-shot call per request, and store the raw replies.

usage: GEMINI_PROXY_KEY=... python3 training/rl/rubric/run_model.py <requests.jsonl> <answers.jsonl> [--config
       training/rl/rubric/neon.yaml] [--limit N]
  requests.jsonl rows carry {id, messages}; answers.jsonl gets {id, text, finish_reason, usage, seconds, error}.
  An id already answered without an error is skipped, so a stopped run resumes. Prints calls, errors and tokens.

The client is the teacher's (kits/swe-agent/teacher/providers.py): streamed OpenAI-compatible chat completions with
retries. The key is read from the environment variable named in the config and is never printed or written.
`extra_body` in the config is merged into every request (for example the thinking level, see neon_low.yaml).
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "kits/swe-agent/teacher"))
import providers  # noqa: E402


def make_model(cfg: dict):
    """The teacher's client for this config, with the config's `extra_body` merged into every request (fields the
    client does not know: the thinking level, the reply's JSON schema)."""
    model = providers.make(cfg)
    extra = cfg.get("extra_body") or {}
    if extra:
        body = model.body
        model.body = lambda *args, **kw: {**body(*args, **kw), **extra}
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("requests")
    ap.add_argument("answers")
    ap.add_argument("--config", default=str(Path(__file__).with_name("neon.yaml")))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    model = make_model(cfg)
    done = set()
    if Path(a.answers).exists():
        done = {r["id"] for r in map(json.loads, open(a.answers)) if not r.get("error")}
    todo = [r for r in map(json.loads, open(a.requests)) if r["id"] not in done]
    todo = todo[: a.limit] if a.limit else todo
    lock, tot = threading.Lock(), {"calls": 0, "errors": 0, "prompt": 0, "completion": 0, "reasoning": 0}

    def one(req: dict) -> None:
        t0, row = time.time(), {"id": req["id"]}
        try:
            r = model.complete(req["messages"], json_mode=False, thinking=False, temperature=cfg["temperature"],
                               max_tokens=cfg["max_tokens"])
            row.update(text=r["text"], finish_reason=r.get("finish_reason"), usage=r.get("usage"), error=None)
        except Exception as e:
            row.update(text="", error=f"{type(e).__name__}: {e}"[:300])
        row["seconds"] = round(time.time() - t0, 1)
        with lock:
            tot["calls"] += 1
            tot["errors"] += bool(row["error"])
            for k in ("prompt", "completion", "reasoning"):
                tot[k] += (row.get("usage") or {}).get(k) or 0
            with open(a.answers, "a") as f:
                f.write(json.dumps(row) + "\n")
            if tot["calls"] % 20 == 0:                   # a line now and then: progress, and the watchdog sees life
                print(f"{tot['calls']} of {len(todo)} calls, {tot['errors']} errors", flush=True)

    with ThreadPoolExecutor(cfg.get("concurrency", 8)) as pool:
        list(pool.map(one, todo))
    print(f"skipped {len(done)} already answered; {tot}")


if __name__ == "__main__":
    main()
