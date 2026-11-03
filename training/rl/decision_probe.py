"""Tool call or plain text? P(<|tool_call>) right after the thought closes, under a series of saved RL adapters.

e2b_v2 (2026-10-31) collapsed into plain-text final answers (no submit_patch) from step 18 on, after the step-17
segment-join switch. This probe fixes a set of real decision points -- the position right after <channel|> in
captured completions of one rollout -- and scores log P(<|tool_call>) there under each adapter, no gradient, at the
sampling temperature. The change from one adapter to the next is what that step's update did to the choice.
Decision points are split by what the sampling policy actually emitted next: a tool call, or text.
Always the full-vocabulary softmax, also for runs with model.score_support topk_topp: <|tool_call> is scored where it
was not sampled, and over the top-k/top-p support it reads exactly 0 whenever it is alone in S (whatever the margin)
and gets a made-up finite value when it is outside S (sampling probability 0).

usage: uv run python -m training.rl.decision_probe --run-dir runs/rl/e2b_v2 --capture-step 16 \
         --adapters 10,12,14,15,16,17,18,19,20,22,25,29 [--n-tool 200] [--n-text 100] --out FILE
  adapter k = runs/rl/e2b_v2/step_k/adapter_out (the policy after step k's update); -1 = the init adapter.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import time
from pathlib import Path

from . import config as C, rollouts

CHANNEL_END, TOOL_CALL = 101, 48       # <channel|>, <|tool_call>


def decision_points(capture: str, n_tool: int, n_text: int, seed: int):
    cap, _ = rollouts.read_capture(capture)
    tool, text = [], []
    for rid, t in ((rid, t) for rid, calls in cap.items() for t in calls):
        c = t.get("completion_ids") or []
        if CHANNEL_END not in c or c.index(CHANNEL_END) + 1 >= len(c):
            continue
        j = c.index(CHANNEL_END)
        p = {"id": rid, "ctx": t["prompt_ids"] + c[: j + 1], "next": c[j + 1]}
        (tool if c[j + 1] == TOOL_CALL else text).append(p)
    rnd = random.Random(seed)
    return rnd.sample(tool, min(n_tool, len(tool))), rnd.sample(text, min(n_text, len(text))), len(tool), len(text)


def score(cfg, adapter: Path, points, temperature: float) -> list[float]:
    import torch

    from training import gemma_lora
    from .logprob import Scorer
    from .train_step import load_policy

    model = load_policy(cfg, adapter)
    model.eval()
    sc = Scorer(model, cfg.model.logit_softcap)    # full softmax in every mode (module docstring)
    out = []
    with torch.no_grad(), gemma_lora.sdpa_ctx():
        for p in points:
            ids = p["ctx"] + [TOOL_CALL]
            lp, _ = sc(ids, [0] * (len(ids) - 1) + [1], temperature)
            out.append(lp[-1].item())
    del model, sc
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--capture-step", type=int, required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--n-tool", type=int, default=200)
    ap.add_argument("--n-text", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = C.load(a.run_dir / "config.yaml")
    temp = cfg.temperature
    r = json.loads((a.run_dir / f"step_{a.capture_step:04d}" / "rollout.done").read_text())
    tool, text, nt, nx = decision_points(r["capture"], a.n_tool, a.n_text, a.seed)
    print(f"decision points in step {a.capture_step}'s capture: {nt} tool-call, {nx} text; scoring {len(tool)} + "
          f"{len(text)} at T={temp}", flush=True)
    res = {"capture_step": a.capture_step, "temperature": temp, "n_tool_all": nt, "n_text_all": nx, "adapters": {}}
    for k in (int(x) for x in a.adapters.split(",")):
        ad = C.ROOT / cfg.init_adapter if k < 0 else a.run_dir / f"step_{k:04d}" / "adapter_out"
        t0 = time.time()
        lp = score(cfg, ad, tool + text, temp)
        lt, lx = lp[: len(tool)], lp[len(tool):]
        row = {"p_tool_at_tool": statistics.fmean(math.exp(v) for v in lt),
               "p_tool_at_text": statistics.fmean(math.exp(v) for v in lx) if lx else None,
               "logp_tool_at_tool": lt, "logp_tool_at_text": lx}
        res["adapters"][k] = row
        print(f"adapter {k}: mean P(tool_call) at tool points {row['p_tool_at_tool']:.4f}, at text points "
              f"{row['p_tool_at_text']}  ({time.time() - t0:.0f} s)", flush=True)
        a.out.write_text(json.dumps(res))
    print("DECISION_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
