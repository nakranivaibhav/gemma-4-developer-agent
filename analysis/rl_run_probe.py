"""Where an RL run's gradient pushed, step by step, from the run's own files (no model, no GPU).

Written for the run-5 collapse (docs/rl_notes.md section 7, 2026-11-03). Three read-only views of runs/rl/<name>/:

  uv run python analysis/rl_run_probe.py metrics  runs/rl/e2b_v5
      per step from metrics.jsonl: solved / no-submit / nudged tries, trained tries, mean reward, loss, pre-clip grad
      norm, KL (when logged), trainer-vs-vLLM mismatch.
  uv run python analysis/rl_run_probe.py launched runs/rl/e2b_v5
      per step and lane from ledger.jsonl, over EVERY launched try (the batch stats only see the mixed groups the
      sampler kept, so they hide a decline): tries, solved in the Kaggle clock, no-submit endings, median tool calls
      and output tokens.
  uv run python analysis/rl_run_probe.py tokens   runs/rl/e2b_v5 0 5 10 15 20 24
      per step from step_NNNN/batch.json.gz, over the trained target tokens: the token classes (thought = from
      <|channel> to the next <channel|> or untrained token; tool_call = the <|tool_call> token; span = a nudged answer
      in turn mode; other = everything else the model wrote), each with its count, the sum of the advantages it was
      trained with (the net push), the mean vLLM log-prob of the sampled tokens (an entropy proxy: the model's own
      samples under its own distribution; lower = flatter) and the share sampled below p = e^-5. Then the same
      log-prob split by the sign of the try's advantage, and the length and call count of positive vs negative tries.
"""
from __future__ import annotations

import collections as C
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct/tokenizer.json"
NO_SUBMIT = "Agent completed execution without calling submit_patch"


def special_ids() -> dict[str, int]:
    tok = json.loads(TOKENIZER.read_text())
    added = {t["content"]: t["id"] for t in tok.get("added_tokens", [])}
    return {n: added[n] for n in ("<|tool_call>", "<|channel>", "<channel|>", "<turn|>")}


def fmt(v, w=7, p=3):
    if isinstance(v, bool) or v is None:
        return f"{str(v):>{w}}"
    if isinstance(v, float):
        return f"{v:{w}.{p}f}"
    return f"{v:>{w}}"


def metrics(run: Path):
    print("step | solved no_sub nudged nudge_tok trained  mean_r |    loss grad_norm      kl |  mm_k3 mm_abs | roll_s train_s")
    for line in (run / "metrics.jsonl").open():
        r = json.loads(line)
        b, t = r.get("batch") or {}, r.get("train") or {}
        e0 = (t.get("epochs") or [{}])[0] if isinstance(t.get("epochs"), list) else (t.get("epoch0") or {})
        mm = t.get("mismatch") or {}
        print(f"{r['step']:4d} | {fmt(b.get('kind:solved'), 6)} {fmt(b.get('kind:policy:no_submit'), 6)} "
              f"{fmt(b.get('nudged_tries'), 6)} {fmt(b.get('nudge_turn_tokens'), 9)} {fmt(b.get('trained_tries'), 7)} "
              f"{fmt(b.get('mean_reward'), 7)} | {fmt(e0.get('loss'), 7, 4)} {fmt(e0.get('grad_norm'), 9, 4)} "
              f"{fmt(e0.get('kl'), 7, 4)} | {fmt(mm.get('k3_kl'), 6)} {fmt(mm.get('mean_abs_diff'), 6)} | "
              f"{fmt((r.get('rollout') or {}).get('seconds'), 6, 0)} {fmt(t.get('seconds'), 7, 0)}")


def launched(run: Path):
    by = C.defaultdict(list)
    for line in (run / "ledger.jsonl").open():
        r = json.loads(line)
        m = re.search(r"_s(\d{4})_([ko])\d+$", str(r.get("run_id", "")))
        if m:
            by[(int(m.group(1)), m.group(2))].append(r)
    print("step lane | tries solved  rate | no_submit empty_patch | med_calls med_out_tok")
    for (step, lane), rs in sorted(by.items()):
        solved = sum(bool(r.get("resolved_kaggle")) for r in rs)
        print(f"{step:4d} {lane:4s} | {len(rs):5d} {solved:6d} {solved / len(rs):5.3f} | "
              f"{sum((r.get('harness_error') or '').startswith(NO_SUBMIT) for r in rs):9d} "
              f"{sum((r.get('patch_chars') or 0) == 0 for r in rs):11d} | "
              f"{st.median([r.get('tool_calls') or 0 for r in rs]):9.1f} {st.median([r.get('kaggle_out_tokens') or 0 for r in rs]):11.0f}")


def tokens(run: Path, steps: list[int]):
    ids = special_ids()
    tc, ch0, ch1, turn1 = ids["<|tool_call>"], ids["<|channel>"], ids["<channel|>"], ids["<turn|>"]
    print("step |   B | class        n_tokens   sum_adv  mean_lp  p<e-5 | lp pos-adv  lp neg-adv")
    for step in steps:
        with gzip.open(run / f"step_{step:04d}/batch.json.gz", "rt") as fh:
            b = json.load(fh)
        acc = C.defaultdict(lambda: {"n": 0, "adv": 0.0, "lp": [], "rare": 0, "lp_pos": [], "lp_neg": []})
        stops = {ch1: [0, 0.0, []], turn1: [0, 0.0, []]}   # the tokens that end a thought / a text reply
        length = C.Counter()
        for s in b["segments"]:
            if s["adv"] == 0 and not s.get("adv_spans"):
                continue
            seg_ids, mask, old = s["ids"], s["mask"], s["old_logp"]
            length[s["rollout_id"]] += sum(mask[1:])
            span_val = {i: v for a, e, v in (s.get("adv_spans") or []) for i in range(a, e)}
            in_thought = False
            for i in range(1, len(seg_ids)):
                t = seg_ids[i]
                if t == ch0:
                    in_thought = True
                if not mask[i]:                      # an untrained token (tool result, template newline) ends a thought
                    in_thought = False
                    continue
                if t == tc:
                    cls = "tool_call"
                elif in_thought:
                    cls = "thought"
                elif i in span_val:
                    cls = "span"
                else:
                    cls = "other"
                if t == ch1:
                    in_thought = False
                if t in stops:
                    st_ = stops[t]; st_[0] += 1; st_[1] += span_val.get(i, s["adv"])
                    if old[i] is not None:
                        st_[2].append(old[i])
                a = acc[cls]
                a["n"] += 1
                a["adv"] += span_val.get(i, s["adv"])
                if old[i] is not None:
                    a["lp"].append(old[i])
                    a["rare"] += old[i] < -5
                    (a["lp_pos"] if s["adv"] > 0 else a["lp_neg"]).append(old[i])
        mean = lambda xs: st.mean(xs) if xs else float("nan")
        for cls in ("thought", "other", "tool_call", "span"):
            a = acc[cls]
            print(f"{step:4d} | {b['n_tries']:3d} | {cls:10s} {a['n']:10d} {a['adv']:9.1f} {mean(a['lp']):8.3f} "
                  f"{a['rare'] / max(a['n'], 1):6.3f} | {mean(a['lp_pos']):10.3f} {mean(a['lp_neg']):11.3f}")
        print(f"{step:4d} | stop tokens: end_thought n {stops[ch1][0]} sum_adv {stops[ch1][1]:.1f} lp {mean(stops[ch1][2]):.3f}"
              f" | end_turn n {stops[turn1][0]} sum_adv {stops[turn1][1]:.1f} lp {mean(stops[turn1][2]):.3f}")
        tries = [t for t in b["tries"] if t.get("adv") is not None and not t.get("exclude")]
        pos = [t for t in tries if t["adv"] > 0]
        neg = [t for t in tries if t["adv"] < 0]
        tok_of = lambda ts: mean([length[t["rollout_id"]] for t in ts])
        calls = lambda ts: mean([t["n_calls"] for t in ts])
        tw = sum(t["adv"] * length[t["rollout_id"]] for t in tries) / max(sum(length[t["rollout_id"]] for t in tries), 1)
        print(f"{step:4d} | tries: pos {len(pos)} (adv {mean([t['adv'] for t in pos]):.3f}, {tok_of(pos):.0f} tokens, "
              f"{calls(pos):.1f} calls)  neg {len(neg)} (adv {mean([t['adv'] for t in neg]):.3f}, {tok_of(neg):.0f} tokens, "
              f"{calls(neg):.1f} calls)  token-weighted mean adv {tw:.3f}")


def main(argv):
    if len(argv) < 2 or argv[0] not in ("metrics", "launched", "tokens"):
        raise SystemExit(__doc__)
    run = Path(argv[1])
    if argv[0] == "metrics":
        metrics(run)
    elif argv[0] == "launched":
        launched(run)
    else:
        tokens(run, [int(x) for x in argv[2:]] or [0, 5, 10, 15, 20, 25])


if __name__ == "__main__":
    main(sys.argv[1:])
