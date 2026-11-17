"""Phase 3, step 1 (docs/async_rl.md section 9): a try's rows (training/verl_ext/rows.py) are the segments run 9's
batch builder made from the same try.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_agent_loop_replay.py -q

Data: run 9's step 14 (runs/rl/e4b_v9: its ledger, the box's capture and traces, the stored batch), the tries of its
32 kept groups. Skipped where those files are absent (they stay local).
- Reference: training/rl/batch.make on the same rollouts, with every valid try trained (advantage.compute patched to
  1.0 and outcome_mixed to every task, so a zero-advantage try gets its segments too). Unpatched, the same call must
  give the stored batch.json.gz, which shows the inputs are run 9's.
- The proxy's top lists are planted: per sampled token [the token, MARK + 100,000 x call + position] with [its
  log-prob, -9999] (S = the token, then one entry outside S). The marker names the call and position a head came from.
- Per try: the exclusion and the reward; per trained segment: ids, mask, back, old log-probs, the turn floor (where
  batch.make's adv_spans are, with their value) and every head, decoded back to the captured token it was planted for.
  With rows.py's off-context rule (risk 14) off this is equality; with it on, the rows differ only at the targets it
  flags, each one right after an untrained token.
- The rule on the frozen slice (runs/rl/ref/e4b_v9_s0014_g4): 222 targets, the 215 <channel|> targets after the
  template's \\n\\n and 7 <|tool_call> targets after a forced close; they hold every target where run 9's trainer and
  vLLM differ by more than 5 nats (replays/verl_a/logprobs.pt: the trainer at the slice's adapter_in, step 13's).
- Planted defects: a head without an entry outside S and a head without the sampled token are masked and counted.
- H4's versions are planted too: every call sampled by policy 13 (step 14 trains on step 13's policy), one part.
"""
from __future__ import annotations

import copy
import gzip
import json
import math
import os
from collections import Counter

import pytest
import torch

from training.verl_ext.tests.conftest import ROOT

RUN = ROOT / "runs/rl/e4b_v9"
STEP = RUN / "step_0014"
SLICE = ROOT / "runs/rl/ref/e4b_v9_s0014_g4"
MARK = 1_000_000            # planted ids past the vocabulary (262,144): MARK + 100,000 x call + position
BIG_GAP = 5.0               # nats between run 9's trainer and vLLM (risk 14)


def plant(calls: list[dict]) -> None:
    """The proxy's top lists for one try's captured calls, V5-cut: S = the sampled token, then one entry outside S;
    and H4's versions: one part, policy 13."""
    from training.verl_ext.rows import SENTINEL

    for n, c in enumerate(calls):
        if "error" in c:
            continue
        assert len(c["completion_ids"]) < 100_000
        c["top_ids"] = [[t, MARK + 100_000 * n + j] for j, t in enumerate(c["completion_ids"])]
        c["top_logprobs"] = [[lp, SENTINEL] for lp in c["logprobs"]]
        c["versions"] = [[13, len(c["completion_ids"])]]


@pytest.fixture(scope="module")
def step14(tmp_path_factory):
    """Run 9's step 14 as its loop read it (loop.py _batch): config, tokenizer, the kept groups' ledger rows and
    captured calls (heads planted), traces under a root of their own, the stored batch."""
    from transformers import AutoTokenizer

    from training.rl import config as C
    from training.rl import rollouts
    from training.verl_ext.rows import Rules

    done = STEP / "rollout.done"
    if not (done.exists() and (RUN / "ledger.jsonl").exists() and (STEP / "batch.json.gz").exists()):
        pytest.skip("run 9's step 14 is not on this machine")
    run_ids = json.loads(done.read_text())["run_ids"]
    capture = RUN / "traces_box" / run_ids[0].rsplit("_", 1)[0] / "requests.jsonl.gz"     # rl_e4b_v9_s0014
    if not capture.exists():
        pytest.skip(f"{capture} is not on this machine")
    cfg = C.load(RUN / "config.yaml")
    tok = AutoTokenizer.from_pretrained(ROOT / cfg.model.model_dir)
    root = tmp_path_factory.mktemp("root")
    (root / "runs").symlink_to(RUN / "traces_box")          # ledger rows name their traces runs/<run_id>/traces/...
    cap, stats = rollouts.read_capture(capture)
    kept = set(json.loads((STEP / "sampled.json").read_text())["kept"])
    rows = [r for r in rollouts.read_ledger(RUN / "ledger.jsonl", set(run_ids)) if r["id"] in kept]
    cap = {rid: c for rid, c in cap.items() if rid.split("/", 1)[1] in kept}
    for calls in cap.values():
        plant(calls)
    with gzip.open(STEP / "batch.json.gz", "rt") as f:
        stored = json.load(f)
    return dict(cfg=cfg, tok=tok, rules=Rules.from_rl_config(cfg, tok, root), rows=rows, cap=cap, stats=stats,
                stored=stored)


def reference(d: dict, every_try: bool, max_train_tokens: int | None = None):
    """batch.make on the step's rollouts, built as run 9's loop built them; every_try: advantage 1.0 for every valid
    try and every group counted as mixed, so every valid try gets its segments."""
    from training.rl import batch as batch_mod
    from training.rl import rollouts

    rules, tok, cfg = d["rules"], d["tok"], d["cfg"]
    ro = rollouts.build(d["rows"], d["cap"], d["stored"]["policy_sha"], capture_stats=dict(d["stats"]),
                        nudge_penalty=rules.nudge_penalty, root=rules.root, nudge_mode=rules.nudge_mode,
                        tool_call_id=rules.tool_call_id, decode=tok.decode, sampling=rules.sampling,
                        strict_sampling=True, think_cap=rules.think_cap)
    args = (ro, cfg.algo, max_train_tokens or cfg.model.max_train_tokens, d["stored"]["policy_sha"], rules.newline_ids,
            rules.channel_id, cfg.model.newline_runs, rules.joins)
    if not every_try:
        return batch_mod.make(*args, logprobs_mode=d["stored"]["logprobs_mode"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(batch_mod.advantage, "compute", lambda rewards, *a, **k: [1.0] * len(rewards))
        mp.setattr(batch_mod, "outcome_mixed", lambda valid, *a: {r.task for r in valid})
        return batch_mod.make(*args, logprobs_mode=d["stored"]["logprobs_mode"])


def ours(d: dict, row: dict, off_context: bool = True, calls: list[dict] | None = None, rules=None):
    import training.verl_ext.rows as rows_mod

    rid = f"{row['run_id']}/{row['id']}"
    calls = d["cap"].get(rid, []) if calls is None else calls
    if off_context:
        return rows_mod.build(row, calls, rules or d["rules"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rows_mod, "off_context", lambda segs, calls: [])
        return rows_mod.build(row, calls, rules or d["rules"])


def check_row(r, seg: dict, calls: list[dict]) -> None:
    """One row against one batch.make segment, and its heads against the captured calls."""
    ids, mask, old = seg["ids"], seg["mask"], seg["old_logp"]
    p = mask.index(1)
    assert (r.prompt_ids, r.response_ids, r.response_mask) == (ids[:p], ids[p:], mask[p:])
    assert r.response_logprobs == [x if m else 0.0 for x, m in zip(old[p:], mask[p:])]
    assert r.back == (seg.get("back") or [0] * len(ids))
    floor = [math.nan] * len(ids)
    for a, b, v in seg["adv_spans"]:
        floor[a:b] = [v] * (b - a)
    # rows.build's floor is -turn_penalty; run 9's span holds min(the try's advantage, -turn_penalty), which is what T7
    # trains (min(advantage, floor)). Compare that: on a try whose advantage is under -turn_penalty the two differ
    trained_floor = [x if math.isnan(x) else min(seg["adv"], x) for x in r.floor]
    assert [repr(x) for x in trained_floor] == [repr(x) for x in floor[p:]]
    trained = torch.tensor(r.response_mask, dtype=torch.bool)
    assert torch.equal(r.complete, trained)
    hi, hl = r.topk_ids[trained], r.topk_logprobs[trained]
    assert torch.equal(hi[:, 0], torch.tensor(r.response_ids, dtype=torch.int32)[trained])
    assert torch.equal(hl[:, 0], torch.tensor(r.response_logprobs, dtype=torch.float32)[trained])
    assert bool((hl[:, 1:] == float("-inf")).all())
    where = [divmod(int(m) - MARK, 100_000) for m in hi[:, 1]]
    assert where == sorted(set(where)), "heads out of order or repeated"
    for (n, j), t, lp in zip(where, hi[:, 0].tolist(), hl[:, 0].tolist()):
        assert (calls[n]["completion_ids"][j], float(torch.tensor(calls[n]["logprobs"][j], dtype=torch.float32))) == (t, lp)


def segments_by_try(batch) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for s in batch.segments:
        out.setdefault(s["rollout_id"], []).append(s)
    return out


def test_reference_is_run9s_batch(step14):
    """Unpatched, batch.make on these inputs gives the batch run 9 trained on at step 14."""
    b, stored = reference(step14, every_try=False), step14["stored"]
    got = json.loads(json.dumps(b.to_dict()))
    for key in ("policy_sha", "n_tries", "n_tokens", "logprobs_mode", "tries", "segments"):
        assert got[key] == stored[key], key


def test_rows_are_batch_makes_segments(step14):
    """Every try of the step: rows.py's rows equal batch.make's segments of the same try (off-context rule off), and
    with the rule on they differ only at the targets it flags."""
    b = reference(step14, every_try=True)
    segs, info = segments_by_try(b), {t["rollout_id"]: t for t in b.tries}
    seen, flagged = Counter(), Counter()
    for row in step14["rows"]:
        rid = f"{row['run_id']}/{row['id']}"
        calls, t = step14["cap"].get(rid, []), ours(step14, row, off_context=False)
        assert t.exclude == info[rid]["exclude"], rid
        if t.exclude:
            seen[f"excluded:{t.exclude}"] += 1
            continue
        assert t.reward == info[rid]["reward"], rid
        want = [s for s in segs[rid] if any(s["mask"])]
        assert len(t.rows) == len(want) and t.stats["head_logprob_differs"] == 0, rid
        assert t.stats["incomplete_masked"] == t.stats["not_in_s_masked"] == 0, rid
        for r, s in zip(t.rows, want):
            check_row(r, s, calls)
        seen["tries"] += 1
        seen["rows"] += len(t.rows)
        seen["nudge_spans"] += sum(bool(s["adv_spans"]) for s in want)
        seen["back"] += sum(any(s.get("back") or []) for s in want)
        seen["forced_masked"] += t.stats["forced_masked"]
        seen["over_16k"] += sum(len(s["ids"]) > 16384 for s in want)
        on = ours(step14, row)
        assert on.exclude is None and len(on.rows) == len(t.rows), rid
        for a, c in zip(t.rows, on.rows):
            assert (a.ids, a.back, a.floor) == (c.ids, c.back, c.floor)
            assert len(a.prompt_ids) == len(c.prompt_ids)
            gone = [i for i, (x, y) in enumerate(zip(a.response_mask, c.response_mask)) if x != y]
            # each flagged target was trained and follows an untrained token of the response
            assert all(a.response_mask[i] == 1 and c.response_mask[i] == 0 for i in gone)
            assert all(i > 0 and a.response_mask[i - 1] == 0 for i in gone)
            flagged.update(step14["tok"].convert_ids_to_tokens([a.response_ids[i] for i in gone]))
            assert c.response_logprobs == [0.0 if i in gone else x for i, x in enumerate(a.response_logprobs)]
        assert on.stats["off_context_masked"] == sum(t2 != t1 for a, c in zip(t.rows, on.rows)
                                                     for t1, t2 in zip(a.response_mask, c.response_mask))
    print(f"\nREPLAY {dict(seen)}; off-context flagged {dict(flagged)}")
    # pinned on 2026-11-10: a change in how rows are built shows here even when every per-try check still holds
    assert dict(seen) == {"tries": 256, "rows": 487, "nudge_spans": 34, "back": 290, "forced_masked": 173,
                          "over_16k": 105}
    assert dict(flagged) == {"<channel|>": 1306, "<|tool_call>": 76}


def test_off_context_rule_on_the_frozen_slice(step14):
    """Over the slice's trained segments the rule flags 222 targets, 215 <channel|> and 7 <|tool_call>, and these
    hold every target where run 9's trainer and vLLM differ by more than 5 nats."""
    from training.rl import train_step

    if not (SLICE / "replays/verl_a/logprobs.pt").exists():
        pytest.skip("the frozen slice's trainer log-probs are not on this machine")
    batch = train_step.read_batch(SLICE / "step/batch.json.gz")
    ref = torch.load(SLICE / "replays/verl_a/logprobs.pt")
    big = set()                                      # (rollout id, segment ids as a tuple, position)
    for i, lp in zip(ref["segments"], ref["logprobs"]):
        s = batch.segments[i]
        for t in range(1, len(s["ids"])):
            if s["mask"][t] and abs(float(lp[t - 1]) - s["old_logp"][t]) > BIG_GAP:
                big.add((s["rollout_id"], tuple(s["ids"]), t))
    wanted = {(s["rollout_id"], tuple(s["ids"])) for s in batch.segments if train_step.trained(s)}
    flagged, by_token = set(), Counter()
    rows = {f"{r['run_id']}/{r['id']}": r for r in step14["rows"]}
    for rid in sorted({s["rollout_id"] for s in batch.segments}):
        t, on = ours(step14, rows[rid], off_context=False), ours(step14, rows[rid])
        for a, c in zip(t.rows, on.rows):
            if (rid, tuple(a.ids)) not in wanted:
                continue
            p = len(a.prompt_ids)
            for i, (x, y) in enumerate(zip(a.response_mask, c.response_mask)):
                if x != y:
                    flagged.add((rid, tuple(a.ids), p + i))
                    by_token[step14["tok"].convert_ids_to_tokens(a.response_ids[i])] += 1
    print(f"\nSLICE flagged {len(flagged)} {dict(by_token)}; {len(big)} gaps over {BIG_GAP} nats, "
          f"{len(big - flagged)} of them not flagged")
    assert (len(flagged), dict(by_token)) == (222, {"<channel|>": 215, "<|tool_call>": 7})
    assert len(big) == 207 and big <= flagged


def test_planted_defects_are_masked(step14):
    """Four heads planted in one row, each masked and counted, the rest of the try unchanged: no entry outside S
    (incomplete); the sampled token missing; the sampled token only at the -inf entry (outside S, the bf16 tie at
    the top-p edge, 2.2); the sampled token twice in S (in S exactly once is the rule)."""
    from training.verl_ext.rows import SENTINEL

    row = next(r for r in step14["rows"] if ours(step14, r, off_context=False).rows)
    rid = f"{row['run_id']}/{row['id']}"
    clean = ours(step14, row, off_context=False)
    r0 = clean.rows[0]
    trained = [i for i, m in enumerate(r0.response_mask) if m]
    hit = trained[len(trained) // 2:][:4]                  # mid-row, so the row's response still starts where it did
    (n1, j1), (n2, j2), (n3, j3), (n4, j4) = (divmod(int(r0.topk_ids[i, 1]) - MARK, 100_000) for i in hit)
    calls = copy.deepcopy(step14["cap"][rid])
    t1 = calls[n1]["completion_ids"][j1]
    calls[n1]["top_ids"][j1] = [t1] + [x for x in range(70) if x != t1][:64]          # 65 entries, all in S
    calls[n1]["top_logprobs"][j1] = [-0.01] * 65
    calls[n2]["top_ids"][j2] = [calls[n2]["completion_ids"][j2] + 1, MARK]           # the sampled token missing
    calls[n2]["top_logprobs"][j2] = [-0.01, SENTINEL]
    t3 = calls[n3]["completion_ids"][j3]
    calls[n3]["top_ids"][j3] = [t3 + 1, t3]                                          # sampled only at the -inf entry
    calls[n3]["top_logprobs"][j3] = [-0.01, SENTINEL]
    t4 = calls[n4]["completion_ids"][j4]
    calls[n4]["top_ids"][j4] = [t4, t4, MARK]                                        # sampled twice in S
    calls[n4]["top_logprobs"][j4] = [-0.01, -0.02, SENTINEL]
    t = ours(step14, row, off_context=False, calls=calls)
    assert (t.stats["incomplete_masked"], t.stats["not_in_s_masked"]) == (1, 3)

    def full(r):                                            # the mask over the whole sequence
        return [0] * len(r.prompt_ids) + r.response_mask

    p = len(r0.prompt_ids)
    assert full(t.rows[0]) == [0 if i - p in hit else m for i, m in enumerate(full(r0))]
    assert [full(x) for x in t.rows[1:]] == [full(x) for x in clean.rows[1:]]


def test_full_vocab_rows_skip_the_heads(step14):
    """The step's tries built for the untruncated arm (Rules.full_vocab, K = 0, docs/opd.md 4.5): no row carries a
    head, and each try trains the tokens the kept-set build trains plus the ones it masked for their head; a head
    planted without the sampled token is masked by the kept-set build only; a sampled log-prob of vLLM's -9999 is
    masked and counted instead."""
    import dataclasses

    from training.verl_ext.rows import SENTINEL

    full = dataclasses.replace(step14["rules"], full_vocab=True, k=0)

    def trained(t):
        return sum(sum(r.response_mask) for r in t.rows)

    n = 0
    for row in step14["rows"]:
        kept, ful = ours(step14, row), ours(step14, row, rules=full)
        assert kept.exclude == ful.exclude
        if kept.exclude:
            continue
        n += 1
        assert all(r.topk_ids is None and r.topk_logprobs is None and r.complete is None for r in ful.rows)
        masked = kept.stats["incomplete_masked"] + kept.stats["not_in_s_masked"]
        assert trained(ful) == trained(kept) + masked and ful.stats["bad_logprob_masked"] == 0
    assert n
    row = next(r for r in step14["rows"] if ours(step14, r).rows)
    rid = f"{row['run_id']}/{row['id']}"
    clean_kept, clean = ours(step14, row), ours(step14, row, rules=full)
    r0 = clean_kept.rows[0]
    trained_at = [i for i, m in enumerate(r0.response_mask) if m]
    n1, j1 = divmod(int(r0.topk_ids[trained_at[len(trained_at) // 2], 1]) - MARK, 100_000)
    calls = copy.deepcopy(step14["cap"][rid])
    calls[n1]["top_ids"][j1] = [calls[n1]["completion_ids"][j1] + 1, MARK]             # the sampled token missing
    calls[n1]["top_logprobs"][j1] = [-0.01, SENTINEL]
    kept_bad, full_bad = ours(step14, row, calls=calls), ours(step14, row, rules=full, calls=calls)
    assert kept_bad.stats["not_in_s_masked"] == 1 and trained(kept_bad) == trained(clean_kept) - 1
    assert trained(full_bad) == trained(clean)
    calls = copy.deepcopy(step14["cap"][rid])
    mid = calls[len(calls) // 2]
    mid["logprobs"] = [SENTINEL] * len(mid["logprobs"])
    bad = ours(step14, row, rules=full, calls=calls)
    assert bad.stats["bad_logprob_masked"] > 0
    assert trained(bad) == trained(clean) - bad.stats["bad_logprob_masked"]


def test_too_long_try_is_not_trained(step14):
    """With max_train_tokens at 16,384 the tries with a segment over it are not trained, the same tries batch.make
    leaves out (no try of the step is over run 9's 28,672)."""
    import dataclasses

    limit = 16_384
    b = reference(step14, every_try=True, max_train_tokens=limit)
    long = {t["rollout_id"] for t in b.tries if t["exclude"] == "too_long_for_training"}
    rules = dataclasses.replace(step14["rules"], max_train_tokens=limit)
    got = set()
    for row in step14["rows"]:
        t = ours(step14, row, off_context=False, rules=rules)
        if t.exclude == "too_long_for_training":
            assert t.rows == []
            got.add(f"{row['run_id']}/{row['id']}")
    assert got == long and len(long) > 0, (len(got), len(long))


def test_agent_loop_outputs(step14):
    """Every try through SweAgentLoop's post-processing (agent_loop.check_rows, agent_loop.outputs) and verl's
    AgentLoopOutput.as_dict, which the v1 path calls on each row (agent_loop_tq.py): with T9 a multi-turn row keeps
    its heads, its turn count, its `back` (T6), its turn floor (T20) and its token versions (H4), all now row fields;
    verl's padded head layout holds our heads; every row carries the try's reward and outcome, and as verl's
    min/max_global_steps the policy versions of its trained tokens (13: verl counts staleness 0 at step 14)."""
    from verl.experimental.agent_loop.agent_loop import AgentLoopOutput

    from training.verl_ext.agent_loop import check_rows, outputs
    from training.verl_ext.patches.registry import marks

    assert marks(AgentLoopOutput.as_dict) == ["T9"]
    rules = step14["rules"]
    n_rows = n_multi = n_floor = 0
    for row in step14["rows"]:
        t = ours(step14, row)
        if t.exclude:
            with pytest.raises(AssertionError):     # the loop returns [] before outputs for a try it leaves out
                outputs(t, rules)
            continue
        check_rows(t, rules)
        outs = outputs(t, rules)
        assert len(outs) == len(t.rows) and all(o.reward_score == t.reward for o in outs)
        for o, r in zip(outs, t.rows):
            d = o.as_dict()
            P, R = len(r.prompt_ids), len(r.response_ids)
            assert d["num_turns"] == 2 * len(t.rollout.calls) + 1
            assert torch.equal(d["back"], torch.tensor(r.back)) and "back" not in d["extra_fields"]
            floor = torch.tensor(r.floor, dtype=torch.float32)
            assert d["turn_floor"].shape == (R,) and "turn_floor" not in d["extra_fields"]
            assert torch.equal(d["turn_floor"].isnan(), floor.isnan())
            assert torch.equal(d["turn_floor"].nan_to_num(), floor.nan_to_num())
            n_floor += int((~floor.isnan()).sum())
            info, ef = d["extra_fields"]["reward_extra_info"], d["extra_fields"]
            assert info == {"reward": t.reward, "solved": float(t.solved), "rows": len(t.rows)}
            assert ef["min_global_steps"] == ef["max_global_steps"] == 13 and "token_versions" not in ef
            mask = torch.tensor(r.response_mask, dtype=torch.bool)
            assert d["token_versions"].dtype == torch.long and d["token_versions"].shape == (R,)
            assert (d["token_versions"][mask] == 13).all() and (d["token_versions"][~mask] == -1).all()
            assert torch.equal(d["prompts"], torch.tensor(r.prompt_ids)) and torch.equal(d["responses"], torch.tensor(r.response_ids))
            assert torch.equal(d["rollout_log_probs"], torch.tensor(r.response_logprobs, dtype=torch.float32))
            # verl's layout: head row P - 1 + j predicts response token j; dummy heads elsewhere count as complete
            assert d["rollout_topk_ids"].shape == (P + R, step14["rules"].k)
            assert torch.equal(d["rollout_topk_ids"][P - 1:P - 1 + R], r.topk_ids)
            assert torch.equal(d["rollout_topk_log_probs"][P - 1:P - 1 + R], r.topk_logprobs)
            assert torch.equal(d["rollout_support_complete"][P - 1:P - 1 + R], r.complete)
            assert d["rm_scores"][-1] == t.reward and d["extra_fields"]["reward_extra_info"]["reward"] == t.reward
            n_rows += 1
            n_multi += d["num_turns"] > 2
    print(f"\nOUTPUTS {n_rows} rows, {n_multi} multi-turn, {n_floor} floored tokens")
    assert n_rows == 487 and n_multi > 0 and n_floor > 0


def test_counted_try_sends_its_reward_row(step14):
    """A try run 9 counts but trains nothing of (rows.COUNTED) sends one reward row: verl's padding row shape, nothing
    trained, the try's reward at the last position and its outcome, `rows` 0; T4 reads it as a padding row."""
    import dataclasses

    from training.verl_ext.agent_loop import outputs
    from training.verl_ext.ops import kept_step
    from training.verl_ext.rows import COUNTED

    rules = dataclasses.replace(step14["rules"], max_train_tokens=16_384)
    t = next(x for x in (ours(step14, r, rules=rules) for r in step14["rows"]) if x.exclude == "too_long_for_training")
    assert t.exclude in COUNTED and t.rows == []
    (o,) = outputs(t, rules)
    d = o.as_dict()
    assert d["token_versions"].tolist() == [-1]                 # nothing trained
    assert d["extra_fields"]["min_global_steps"] == d["extra_fields"]["max_global_steps"] == 13    # the try's calls
    assert d["prompts"].numel() == 127 and d["responses"].numel() == 1 and not d["response_mask"].any()
    assert d["rm_scores"].tolist() == [float(torch.tensor(t.reward, dtype=torch.float32))]
    assert d["extra_fields"]["reward_extra_info"] == {"reward": t.reward, "solved": float(t.solved), "rows": 0}
    assert d["turn_floor"].isnan().all() and not d["back"].any()
    d["input_ids"] = torch.cat([d["prompts"], d["responses"]])
    d["position_ids"] = torch.arange(d["input_ids"].numel())
    mb = {k: torch.nested.as_nested_tensor([d[k]], layout=torch.jagged)
          for k in ("prompts", "responses", "input_ids", "position_ids", "response_mask", "back", "rollout_topk_ids",
                    "rollout_topk_log_probs", "rollout_support_complete")}
    from tensordict import TensorDict
    assert kept_step.read_row(TensorDict(mb, batch_size=1)).t.numel() == 0


def test_check_rows_refuses(step14):
    """The loop's asserts fire on a row with no trained token (the last row here), a trained token with an incomplete
    head and a row over max_train_tokens."""
    import dataclasses

    from training.verl_ext.agent_loop import check_rows

    t = next(x for x in (ours(step14, r) for r in step14["rows"]) if len(x.rows) >= 2)
    rules = step14["rules"]
    check_rows(t, rules)
    r = t.rows[-1]
    bad = [dataclasses.replace(r, response_mask=[0] * len(r.response_mask)),
           dataclasses.replace(r, complete=torch.zeros_like(r.complete))]
    for b in bad:
        with pytest.raises(AssertionError):
            check_rows(dataclasses.replace(t, rows=t.rows[:-1] + [b]), rules)
    with pytest.raises(AssertionError):
        check_rows(t, dataclasses.replace(rules, max_train_tokens=max(len(x.ids) for x in t.rows) - 1))


def test_check_harness_reads_the_agent_folder():
    """The loop's start-up check reads the base agent's agent.yaml (with its !include tags) and refuses an
    ext.harness.search_similar_code the agent folder disagrees with."""
    from omegaconf import open_dict

    from training.verl_ext.agent_loop import check_harness
    from training.verl_ext.tests.test_compose import compose

    cfg = compose()
    check_harness(cfg)
    with open_dict(cfg):
        cfg.ext.harness.search_similar_code = not cfg.ext.harness.search_similar_code
    with pytest.raises(ValueError, match="search_similar_code"):
        check_harness(cfg)


def test_harness_env_is_run9s(tmp_path):
    """The env one try's harness gets: run 9's settings (runs/rl/e4b_v9/config.yaml: wall guard 30 min, plain
    decoding, this machine's Docker; the Kaggle clock on, as since 2026-10-23, its cut 480 s since 2026-11-17: the SFT
    harness's 8 minutes, run 9 had 330), what hist.sh sets
    per sample (MODEL_PORT, RUN_ID, CONCURRENCY), the proxy as the server, the try's own task row and server note.
    No LOG_PROXY_TITO: our proxy records the calls, not log_proxy.py."""
    import yaml

    from training.verl_ext.agent_loop import harness_env
    from training.verl_ext.tests.test_compose import compose

    cfg = compose(["sandbox=local"])
    run9 = yaml.safe_load((RUN / "config.yaml").read_text())
    env = harness_env(cfg, "run_s0003_abcd1234_p2", 41234, tmp_path, 3, tmp_path / "task.jsonl")
    assert int(env["WALL_GUARD_MINUTES"]) == run9["rollout"]["wall_guard_minutes"] == 30
    assert env["KAGGLE_CLOCK_CAP_S"] == "480" and env.get("KAGGLE_CLOCK", "on") != "off"
    assert env["KAGGLE_CALL_STOP"] == "1"                 # the 50-call budget ends the try (user, 2026-11-17)
    off = harness_env(compose(["sandbox=local", "ext.harness.call_budget_stop=false"]), "r", 1, tmp_path, 1, tmp_path / "t")
    assert off["KAGGLE_CALL_STOP"] == "0"
    assert run9["rollout"]["spec"] == "" and run9["rollout"]["docker_host"] is None
    assert env.get("DOCKER_HOST") == os.environ.get("DOCKER_HOST")          # sandbox=local adds none
    assert {k: env[k] for k in ("MODEL_PORT", "RUN_ID", "CONCURRENCY", "ROLLOUT_TAG")} == {
        "MODEL_PORT": "41234", "RUN_ID": "run_s0003_abcd1234_p2", "CONCURRENCY": "1", "ROLLOUT_TAG": "1"}
    assert env["MODEL_DIR"] == str(ROOT / cfg.actor_rollout_ref.model.path)
    assert (env["TASKS_JSONL"], env["SERVER_JSON"], env["LEDGER"]) == (
        str(tmp_path / "task.jsonl"), str(tmp_path / "server.json"), str(tmp_path / "ledger.jsonl"))
    assert "LOG_PROXY_TITO" not in env or env["LOG_PROXY_TITO"] == os.environ.get("LOG_PROXY_TITO")


def test_back_of_the_wrong_length_is_refused(step14):
    """T9 lifts `back` out of extra_fields only when it has one entry per token of the row (T6's field)."""
    from training.verl_ext.agent_loop import outputs

    t = next(x for x in (ours(step14, r) for r in step14["rows"]) if x.rows)
    o = outputs(t, step14["rules"])[0]
    o.as_dict()
    o.extra_fields["back"] = o.extra_fields["back"][:-1]
    with pytest.raises(ValueError, match="verl_ext T6: back has"):
        o.as_dict()


def test_versions_of_calls_sent_again(step14):
    """H4 per token: a try whose calls H2 sent again after a push (each call: its first third under policy 12, the
    rest under 13) gives each trained token its own version, the row's span (12, 13) and staleness up to 1; the
    rows themselves are the one-part try's. A wrong-length field is refused (T9); a call without versions (no H4)
    stops the try, as does a version the server never set (None: a call before the first push)."""
    from training.verl_ext.agent_loop import outputs

    row = next(r for r in step14["rows"] if len(ours(step14, r).rows) >= 2)
    rid = f"{row['run_id']}/{row['id']}"
    one = ours(step14, row)
    calls = copy.deepcopy(step14["cap"][rid])
    for c in calls:
        if "error" not in c:
            n = len(c["completion_ids"])
            c["versions"] = [[12, n // 3], [13, n - n // 3]]
    t = ours(step14, row, calls=calls)
    assert [r.ids for r in t.rows] == [r.ids for r in one.rows] and [r.response_mask for r in t.rows] == [
        r.response_mask for r in one.rows]
    seen = []
    for o, r in zip(outputs(t, step14["rules"]), t.rows):
        d = o.as_dict()
        mask = torch.tensor(r.response_mask, dtype=torch.bool)
        got = d["token_versions"][mask].tolist()
        assert (d["token_versions"][~mask] == -1).all()
        assert (d["extra_fields"]["min_global_steps"], d["extra_fields"]["max_global_steps"]) == (min(got), max(got))
        for j, v in zip(mask.nonzero().flatten().tolist(), got):     # the planted head names the call and position
            n, q = divmod(int(r.topk_ids[j, 1]) - MARK, 100_000)
            assert v == (12 if q < len(calls[n]["completion_ids"]) // 3 else 13), (j, n, q, v)
        seen += got
    assert set(seen) == {12, 13} and len(seen) == sum(sum(r.response_mask) for r in t.rows)
    o = outputs(t, step14["rules"])[0]
    o.extra_fields["token_versions"] = o.extra_fields["token_versions"][:-1]
    with pytest.raises(ValueError, match="verl_ext H4: token_versions has"):
        o.as_dict()
    bare = copy.deepcopy(step14["cap"][rid])
    for c in bare:
        c.pop("versions", None)
    with pytest.raises(ValueError, match="verl_ext H4: no policy versions"):
        outputs(ours(step14, row, calls=bare), step14["rules"])
    unset = copy.deepcopy(step14["cap"][rid])
    unset[0]["versions"] = [[None, len(unset[0]["completion_ids"])]]
    with pytest.raises(ValueError, match="policy version None"):
        ours(step14, row, calls=unset)


def test_aborted_call_leaves_the_try_out(step14):
    """A call that ended "abort" (one H2 did not send again: the gate was open) leaves its try out, uncounted."""
    from training.verl_ext.rows import COUNTED

    row = next(r for r in step14["rows"] if ours(step14, r).rows)
    calls = copy.deepcopy(step14["cap"][f"{row['run_id']}/{row['id']}"])
    calls[len(calls) // 2]["finish_reason"] = "abort"
    t = ours(step14, row, calls=calls)
    assert t.exclude == "aborted_call" and not t.rows and t.exclude not in COUNTED


def test_max_train_tokens_boundary(step14):
    """A try is left out only when a segment is longer than max_train_tokens: at exactly its longest segment it trains."""
    import dataclasses

    t, row = next((x, r) for x, r in ((ours(step14, r), r) for r in step14["rows"])
                  if len(x.rows) == 1 and not x.exclude and not x.stats["rows_untrained"])
    n = len(t.rows[0].ids)
    at = ours(step14, row, rules=dataclasses.replace(step14["rules"], max_train_tokens=n))
    below = ours(step14, row, rules=dataclasses.replace(step14["rules"], max_train_tokens=n - 1))
    assert not at.exclude and below.exclude == "too_long_for_training"


def test_risk14_backstop(step14):
    """If the off-context masks did not take, the backstop refuses the try: a <channel|> target still trained off
    context raises."""
    import training.verl_ext.rows as rows_mod

    row = next(r for r in step14["rows"] if ours(step14, r).stats["off_context_masked"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rows_mod, "untrain", lambda s, i: None)
        with pytest.raises(AssertionError, match="risk 14"):
            ours(step14, row)
