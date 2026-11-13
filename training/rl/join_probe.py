"""Segment-join variants on one saved RL step: what each costs and how far it moves the trainer's log-probs.

Rebuilds the step's trained tries from its capture + ledger (as loop._batch does) and splits them under each variant
(segments.JoinRules; check() runs on every try). CPU mode counts segments, trainer tokens and dropped targets. GPU mode
(--score) also scores every target under the step's own policy (the adapter that sampled it, sha-checked against
batch.json.gz), no gradient. "today" (the v2 rule) is exact by construction, so for each variant:
  delta = log p(variant) - log p(today) over the same sampled tokens = the error that variant's join adds;
  gap   = log p - vLLM logprob, the number train_step logs as mismatch (numerics + any join error).
A variant whose delta stays at the numeric noise level is safe to train with.

usage: uv run python -m training.rl.join_probe --run-dir runs/rl/e2b_v2 --step 15 [--tries 30] [--score]
  GPU mode needs the GPU free (pause the RL loop first: touch <run_dir>/STOP).
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from . import batch as batch_mod, config as C, rollouts, segments as seg_mod

VARIANTS = {   # name -> (newline_runs, model overrides)
    "today": (False, {}),
    "mine_noargs": (True, {"eos_swap": True}),
    "mine": (True, {"eos_swap": True, "args_splice": True}),
    "yours_noargs": (True, {"newline_version": "template", "eos_swap": True}),
    "yours": (True, {"newline_version": "template", "eos_swap": True, "args_splice": True}),
}


def load_tries(run_dir: Path, step: int):
    sd = run_dir / f"step_{step:04d}"
    with gzip.open(sd / "batch.json.gz", "rt") as fh:
        b = json.load(fh)
    trained = sorted({s["rollout_id"] for s in b["segments"]})
    r = json.loads((sd / "rollout.done").read_text())
    cap, stats = rollouts.read_capture(r["capture"])
    rows = rollouts.read_ledger(run_dir / "ledger.jsonl", set(r["run_ids"]))
    ro = {x.rollout_id: x for x in rollouts.build(rows, cap, b["policy_sha"], capture_stats=stats)}
    return b["policy_sha"], [ro[t] for t in trained]


def split_all(tries, cfg, tok):
    nl, ch = batch_mod.tokenizer_ids(tok)
    out = {}
    for name, (runs, over) in VARIANTS.items():
        model = replace(cfg.model, newline_runs=runs, **over)
        rules = batch_mod.join_rules(tok, model)
        segs = {}
        for t in tries:
            ss = seg_mod.split(t.calls, nl, ch, runs, rules)
            seg_mod.check(ss, t.calls)
            segs[t.rollout_id] = ss
        out[name] = segs
    return out


def counts(name, segs) -> dict:
    ss = [s for v in segs.values() for s in v]
    kinds = Counter()
    for s in ss:
        kinds.update(s.joins)
    return {"variant": name, "segments": len(ss), "trainer_tokens": sum(map(len, ss)),
            "targets": sum(s.n_targets for s in ss), "dropped": sum(len(s.dropped) for s in ss),
            "max_len": max(map(len, ss)), **{f"join:{k}": v for k, v in sorted(kinds.items())}}


def score(segs_by_variant, cfg, adapter: Path, tok):
    import torch

    from training import gemma_lora
    from .logprob import Scorer
    from .train_step import load_policy

    model = load_policy(cfg, adapter)
    model.eval()
    sc = Scorer.from_config(model, cfg)        # the run's model.score_support
    # the temperature vLLM's logprobs are at: raw (score_support full) = 1; processed (topk_topp) = the rollout's
    temp = cfg.temperature if cfg.model.score_support == "topk_topp" else 1.0
    lp = {}       # variant -> {(rollout, call, pos): (trainer logp, vLLM logp, token id)}
    with torch.no_grad(), gemma_lora.sdpa_ctx():
        for name, segs in segs_by_variant.items():
            t0, d = time.time(), {}
            for rid, ss in segs.items():
                for s in ss:
                    if not s.n_targets:
                        continue
                    v, _ = sc(s.ids, s.mask, temp, back=s.back)
                    v = v.cpu().tolist()
                    for x in range(1, len(s.ids)):
                        if s.mask[x]:
                            d[(rid, s.call_of[x], s.pos_of[x])] = (v[x - 1], s.old_logp[x], s.ids[x])
            lp[name] = d
            print(f"scored {name}: {len(d)} targets in {time.time() - t0:.0f} s", flush=True)
    return lp


def report(lp, tok) -> dict:
    import statistics

    ref = lp["today"]
    out = {}
    for name, d in lp.items():
        keys = [k for k in d if k in ref]
        gap = sorted(abs(d[k][0] - d[k][1]) for k in keys)
        r = {"targets": len(keys), "gap_mean_abs": statistics.fmean(gap), "gap_p99": gap[int(0.99 * (len(gap) - 1))]}
        if name != "today":
            delta = {k: d[k][0] - ref[k][0] for k in keys}
            a = sorted(abs(x) for x in delta.values())
            by_tok, by_call = defaultdict(float), defaultdict(list)
            for k, x in delta.items():
                by_tok[tok.convert_ids_to_tokens(d[k][2])] += abs(x)
                c = k[1]
                by_call["1" if c == 0 else "2-3" if c < 3 else "4-7" if c < 7 else "8+"].append(abs(x))
            tot = sum(a) or 1.0
            r.update({"delta_mean_abs": statistics.fmean(a), "delta_p99": a[int(0.99 * (len(a) - 1))],
                      "delta_max": a[-1], "n_delta_over_0.1": sum(x > 0.1 for x in a),
                      "share_in_top_1pct": sum(a[-max(1, len(a) // 100):]) / tot,
                      "top_tokens": sorted(((t, round(v, 2)) for t, v in by_tok.items()), key=lambda z: -z[1])[:8],
                      "by_call": {b: round(statistics.fmean(v), 5) for b, v in sorted(by_call.items())}})
        out[name] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--tries", type=int, default=0, help="random sample of trained tries (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", action="store_true", help="GPU: score every variant under the step's policy")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    cfg = C.load(a.run_dir / "config.yaml")
    tok = AutoTokenizer.from_pretrained(C.ROOT / cfg.model.model_dir)
    sha, tries = load_tries(a.run_dir, a.step)
    if a.tries:
        tries = random.Random(a.seed).sample(tries, min(a.tries, len(tries)))
    segs = split_all(tries, cfg, tok)
    res = {"step": a.step, "tries": len(tries), "counts": [counts(n, s) for n, s in segs.items()]}
    for c in res["counts"]:
        print(json.dumps(c))
    if a.score:
        from .publish import sha16

        adapter = a.run_dir / f"step_{a.step - 1:04d}" / "adapter_out" if a.step else C.ROOT / cfg.init_adapter
        if sha16(adapter / "adapter_model.safetensors") != sha:
            raise SystemExit(f"{adapter} is not the policy that sampled step {a.step} ({sha})")
        res["scores"] = report(score(segs, cfg, adapter, tok), tok)
        for n, r in res["scores"].items():
            print(n, json.dumps(r))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
