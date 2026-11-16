"""How close is each takeover model's turn to what the student itself would write? Score every sampled turn under the
student model (vLLM prompt_logprobs): mean negative log-likelihood per token of the turn given its context, split into
the thought (up to `<channel|>`) and the action (the tool call). Lower = more like the student's own distribution
(an on-policy turn). The student's own live turns from the same runs are the reference.

Input: SFT exports (kits/swe-agent/teacher/takeover.py export) with `context`, `target_full`, `author`.
Run where the servers are (the prompts are long; prompt_logprobs returns one entry per prompt token). Serve with a small
--max-num-batched-tokens (2048): full-vocab logits for every prompt token of a 8k chunk OOMed a 5090 (2026-11-15).
usage: python -I analysis/takeover_nll.py --ports 8031 8032 8033 8034 --n 120 --out nll.json <arm>=<whole_in.jsonl> ...
"""
import argparse
import json
import math
import random
import statistics as S
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+", help="arm=path")
ap.add_argument("--ports", nargs="+", type=int, default=[8031])
ap.add_argument("--n", type=int, default=120, help="sampled turns per arm and author")
ap.add_argument("--max-tokens", type=int, default=30000, help="skip rows longer than this (context + turn)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--conc", type=int, default=2, help="requests in flight per server (prompt_logprobs is memory-heavy)")
ap.add_argument("--out", default="nll.json")
a = ap.parse_args()


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


MODEL = json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.ports[0]}/v1/models"))["data"][0]["id"]


def score(job):
    try:
        return _score(job)
    except Exception as e:                  # e.g. a prompt over the server's max_model_len
        return {"arm": job[1]["_arm"], "author": job[1]["author"], "error": f"{type(e).__name__}: {e}"[:200]}


def _score(job):
    i, row = job
    port = a.ports[i % len(a.ports)]
    ctx, tgt = row["context"], row["target_full"]
    cut = tgt.find("<channel|>")
    n_ctx = len(post(port, "/tokenize", {"model": MODEL, "prompt": ctx, "add_special_tokens": False})["tokens"])
    n_th = len(post(port, "/tokenize", {"model": MODEL, "prompt": ctx + tgt[:cut + len("<channel|>")],
                                        "add_special_tokens": False})["tokens"]) if cut >= 0 else n_ctx
    r = post(port, "/v1/completions", {"model": MODEL, "prompt": ctx + tgt, "max_tokens": 1, "temperature": 0,
                                       "prompt_logprobs": 0, "add_special_tokens": False})
    lp = r["choices"][0]["prompt_logprobs"]
    toks = []
    for d in lp[n_ctx:]:
        if not d:
            continue
        v = next(iter(d.values()))          # with prompt_logprobs 0 the only entry is the actual prompt token
        toks.append(max(v["logprob"], -50.0))
    th = toks[:max(n_th - n_ctx, 0)]
    ac = toks[max(n_th - n_ctx, 0):]
    return {"arm": row["_arm"], "author": row["author"], "n": len(toks), "nll": -sum(toks) / max(len(toks), 1),
            "nll_thought": -sum(th) / len(th) if th else None, "nll_action": -sum(ac) / len(ac) if ac else None,
            "n_thought": len(th), "n_action": len(ac)}


rng = random.Random(a.seed)
jobs = []
for spec in a.files:
    arm, path = spec.split("=", 1)
    rows = {"teacher": [], "e2b_live": []}
    for line in open(path):
        r = json.loads(line)
        if r.get("author") in rows and r.get("target_full") and len(r["context"]) + len(r["target_full"]) < a.max_tokens * 3:
            r["_arm"] = arm
            rows[r["author"]].append(r)
    for au, rs in rows.items():
        jobs += rng.sample(rs, min(a.n, len(rs)))
with ThreadPoolExecutor(a.conc * len(a.ports)) as ex:
    res = list(ex.map(score, enumerate(jobs)))
json.dump(res, open(a.out, "w"))
print(f"errors: {sum('error' in r for r in res)} of {len(res)}")
res = [r for r in res if "error" not in r]
print(f"{'arm':12s} {'author':9s} {'n':>4s} {'nll/tok':>8s} {'thought':>8s} {'action':>8s} {'thought_tok':>11s}")
for arm in dict.fromkeys(r["arm"] for r in res):
    for au in ("teacher", "e2b_live"):
        g = [r for r in res if r["arm"] == arm and r["author"] == au]
        if not g:
            continue
        f = lambda k: S.mean(r[k] for r in g if r[k] is not None)
        print(f"{arm:12s} {au:9s} {len(g):4d} {f('nll'):8.3f} {f('nll_thought'):8.3f} {f('nll_action'):8.3f} "
              f"{S.median(r['n_thought'] for r in g):11.0f}")
