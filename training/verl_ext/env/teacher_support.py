"""How much of the teacher's probability lies on the student's kept set (docs/opd.md 4.3), from a finished run's tries.

The student samples from its kept set S (top-k, then top-p, at the rollout temperature) and trains on log-probs
renormalized over S; the teacher scores the sampled token over its whole vocabulary at the same temperature (O2).
Per trained token, from the teacher's top-64 prompt log-probs over the try's rows (rebuilt from the capture as the
run built them):
  - p_T(S), the teacher's mass on S (counted over the members of S inside the teacher's top 64: a lower bound, exact
    when all of S is inside). -log p_T(S) is the part of the k1 estimate no student inside S can remove, and
    1 - p_T(S) is teacher mass the student never samples: no gradient reaches it through kept-set log-probs.
  - the sampled token outside the teacher's top 64, or outside its top-64-then-top-p-0.95 set: a teacher cut like
    the student would give it log-prob -inf.
Positions predicted from a shifted context (T6 back != 0) and heads that miss part of S are left out, and counted.

usage (repo root, one free GPU, envs/verl, after the run):
    CUDA_VISIBLE_DEVICES=0 envs/verl/bin/python -I training/verl_ext/env/teacher_support.py runs/rl/opd_smoke \
        [--max-rows 48] [--set <hydra overrides of the run, e.g. the teacher's gpu_memory_utilization>]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from training.verl_ext.env.teacher_check import EXTENSION, RUN, engine_args, run  # noqa: E402


def run_rows(run_dir: Path, rules) -> list:
    """Every trained row of the run's tries, rebuilt from each try's ledger row and capture."""
    from training.verl_ext.agent_loop import build_try

    rows = []
    for note in sorted(run_dir.glob("tries/step_*/*/rows.json")):
        out = note.parent
        if not (out / "task.jsonl").exists():
            continue
        task = json.loads((out / "task.jsonl").read_text().splitlines()[0])["instance_id"]
        t, _ = build_try(out, out.name, f"{out.name}/{task}", rules)
        if t is not None:
            rows += [r for r in t.rows if any(r.response_mask)]
    return rows


def teacher_set(entries: dict, k: int, p: float) -> set[int]:
    """The ids a sampler with top-k k, then top-p p, keeps, from the teacher's top entries (vLLM's rule: a token stays
    while the mass ranked above it, renormalized over the top k, is below p)."""
    top = sorted(((t, lp) for t, lp in entries.items() if lp.rank <= k), key=lambda e: e[1].rank)
    z = sum(math.exp(lp.logprob) for _, lp in top)
    keep, above = set(), 0.0
    for t, lp in top:
        if above >= p * z:
            break
        keep.add(t)
        above += math.exp(lp.logprob)
    return keep


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--set", nargs="*", default=[], help="hydra overrides of the run")
    ap.add_argument("--top", type=int, default=64, help="the teacher's prompt log-probs per position")
    ap.add_argument("--max-rows", type=int, default=48)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    from training.verl_ext import rows as rows_mod
    from training.verl_ext.tests.test_compose import compose

    cfg = compose(list(args.set), config_name=args.run)
    ro = cfg.actor_rollout_ref.rollout
    if int(ro.top_k) <= 0:      # the full arm (opd_ab=full): no kept set and no heads to measure against
        raise SystemExit(f"teacher_support: {args.run} samples with top_k {ro.top_k}; this measures the kept arm only")
    tok = AutoTokenizer.from_pretrained(str(ROOT / cfg.actor_rollout_ref.model.path))
    rows = run_rows(args.run_dir, rows_mod.Rules.from_verl_config(cfg, tok, ROOT))
    random.Random(0).shuffle(rows)
    rows = rows[:args.max_rows]
    print(f"SUPPORT_ROWS {len(rows)} rows, {sum(len(r.ids) for r in rows)} tokens, student top_k {ro.top_k} "
          f"top_p {ro.top_p} temperature {ro.temperature}", flush=True)

    os.environ.setdefault("VERL_USE_EXTERNAL_MODULES", "training.verl_ext")   # verl imports our patches (O2)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams, TokensPrompt

    kw = engine_args(args.run, args.set) | {"worker_extension_cls": EXTENSION}
    kw["max_logprobs"] = max(args.top, int(kw.get("max_logprobs") or 0))
    llm = LLM(**kw)
    score = SamplingParams(max_tokens=1, temperature=1.0, prompt_logprobs=args.top)
    s_size, head_sum, p_s, exact, out_top, out_set, set_size, k1, floor = ([] for _ in range(9))
    skipped = {"back": 0, "incomplete": 0}
    t0 = time.time()
    for r in rows:
        pl = llm.generate([TokensPrompt(prompt_token_ids=r.ids)], score)[0].prompt_logprobs
        P = len(r.prompt_ids)
        for j, y in enumerate(r.response_ids):
            if not r.response_mask[j]:
                continue
            if r.back[P + j]:
                skipped["back"] += 1
                continue
            if not bool(r.complete[j]):
                skipped["incomplete"] += 1
                continue
            lps = r.topk_logprobs[j]
            S = [int(t) for t in r.topk_ids[j][torch.isfinite(lps)]]
            e = pl[P + j]
            mass = sum(math.exp(e[t].logprob) for t in S if t in e)
            s_size.append(len(S))
            head_sum.append(abs(float(torch.logsumexp(lps[torch.isfinite(lps)], 0))))
            p_s.append(mass)
            exact.append(all(t in e for t in S))
            out_top.append(e[y].rank > args.top)
            kept = teacher_set(e, int(ro.top_k), float(ro.top_p))
            out_set.append(y not in kept)
            set_size.append(len(kept))
            k1.append(r.response_logprobs[j] - e[y].logprob)
            floor.append(-math.log(max(mass, 1e-30)))
    n = len(p_s)
    mean = lambda xs: sum(xs) / max(len(xs), 1)  # noqa: E731
    print(f"SUPPORT_POSITIONS {n} trained tokens scored in {time.time() - t0:.0f} s (left out: {skipped})", flush=True)
    print(f"SUPPORT_STUDENT |S| median {quantile(s_size, 0.5):.0f} mean {mean(s_size):.1f}; "
          f"|log sum of the head over S| median {quantile(head_sum, 0.5):.2e} (0 = the head is renormalized over S)",
          flush=True)
    print(f"SUPPORT_TEACHER_MASS p_T(S) mean {mean(p_s):.4f} median {quantile(p_s, 0.5):.4f} p10 {quantile(p_s, 0.1):.4f} "
          f"p1 {quantile(p_s, 0.01):.4f}; share below 0.9 {mean([x < 0.9 for x in p_s]):.4f}, below 0.5 "
          f"{mean([x < 0.5 for x in p_s]):.4f}; exact (S inside the teacher's top {args.top}) {mean(exact):.4f}",
          flush=True)
    print(f"SUPPORT_TEACHER_CUT sampled token outside the teacher's top {args.top} {mean(out_top):.4f}, outside its top "
          f"{int(ro.top_k)} + top-p {float(ro.top_p)} set {mean(out_set):.4f} (that set's size median "
          f"{quantile(set_size, 0.5):.0f})", flush=True)
    print(f"SUPPORT_K1 mean k1 {mean(k1):.4f} = floor -log p_T(S) {mean(floor):.4f} + the rest {mean(k1) - mean(floor):.4f}",
          flush=True)
    print(f"SUPPORT_DONE positions {n} p_T(S) mean {mean(p_s):.4f} outside teacher set {mean(out_set):.4f}", flush=True)


if __name__ == "__main__":
    run(main)
