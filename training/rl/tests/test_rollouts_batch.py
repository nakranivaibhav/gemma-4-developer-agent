import gzip
import json
from types import SimpleNamespace

import pytest

from training.rl import batch as B, rollouts as R
from training.rl.tests.conftest import CH, NEWLINES, NL1, NL2, call, ledger_row

SYS = [1, 2, 3]


def algo(**kw):
    d = dict(adv_estimator="rloo", norm_adv_by_std=False, min_group_size=2, count_zero_adv_tries=True)
    d.update(kw)
    return SimpleNamespace(**d)


def write_capture(path, rows):
    with gzip.open(path, "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def cap_row(rid, c, utc, status=200, tito=True):
    row = {"utc": utc, "status": status, "request": {}, "response": {}, "rollout_id": rid}
    if tito:
        row["tito"] = {k: c[k] for k in ("prompt_ids", "completion_ids", "logprobs", "finish_reason")}
    return row


def test_read_capture_groups_by_rollout_and_orders_by_time(tmp_path):
    p = tmp_path / "c.jsonl.gz"
    a0, a1 = call(SYS, [10, 50]), call(SYS + [10, 50, 60], [20, 106])
    write_capture(p, [cap_row("r/a", a1, 2.0), cap_row("r/b", call(SYS, [11, 50]), 1.5), cap_row("r/a", a0, 1.0),
                      {"utc": 3.0, "status": 200, "request": {}, "response": {}}])
    cap, stats = R.read_capture(p)
    assert [c["prompt_ids"] for c in cap["r/a"]] == [a0["prompt_ids"], a1["prompt_ids"]]
    assert stats == {"calls": 4, "untagged": 1, "summary": 0}


def test_compaction_summary_calls_are_left_out(tmp_path):
    p = tmp_path / "c.jsonl.gz"
    a0, a1 = call(SYS, [10, 50]), call([4, 5], [20, 106])
    summ = cap_row("r/a", call([7], [8, 106]), 1.5)
    summ["request"] = {"messages": [{"role": "user", "content": R.SUMMARY_PROMPT + " ... summarize"}]}
    write_capture(p, [cap_row("r/a", a0, 1.0), summ, cap_row("r/a", a1, 2.0)])
    cap, stats = R.read_capture(p)
    assert [c["prompt_ids"] for c in cap["r/a"]] == [a0["prompt_ids"], a1["prompt_ids"]]
    assert stats == {"calls": 3, "untagged": 0, "summary": 1}


def test_failed_call_has_error_record(tmp_path):
    p = tmp_path / "c.jsonl.gz"
    write_capture(p, [cap_row("r/a", call(SYS, [10]), 1.0, status=500, tito=False)])
    cap, _ = R.read_capture(p)
    assert "error" in cap["r/a"][0]


def test_context_overflow_400_call_is_dropped_and_the_try_keeps_its_fail(tmp_path):
    # 2026-11-04 QA: vLLM's 400 (prompt past max_model_len - max_tokens) has no tito; kept as an error call it made
    # build() exclude the try as tito_missing although classify scored it policy:context_overflow = 0
    p = tmp_path / "c.jsonl.gz"
    a0 = call(SYS, [10, 50])
    write_capture(p, [cap_row("p1/a", a0, 1.0), cap_row("p1/a", call(SYS, [11]), 2.0, status=400, tito=False)])
    cap, stats = R.read_capture(p)
    assert len(cap["p1/a"]) == 1 and stats["client_error_dropped"] == 1
    err = "Sandbox execution error: litellm.ContextWindowExceededError: litellm.BadRequestError: x"
    ro = R.build([ledger_row("p1", "a", False, harness_error=err)], cap, "aaaa")[0]
    assert ro.exclude is None and ro.reward == 0.0 and ro.outcome.kind == "policy:context_overflow"


def test_server_error_call_without_tito_still_excludes(tmp_path):
    p = tmp_path / "c.jsonl.gz"
    write_capture(p, [cap_row("p1/a", call(SYS, [10, 50]), 1.0), cap_row("p1/a", call(SYS, [11]), 2.0, status=503, tito=False)])
    cap, _ = R.read_capture(p)
    ro = R.build([ledger_row("p1", "a", False)], cap, "aaaa")[0]
    assert ro.exclude == "tito_missing"


def test_build_classifies_and_excludes():
    cap = {"p1/a": [call(SYS, [10, 50])], "p2/a": [call(SYS, [11, 50])], "p4/a": [{"utc": 0, "error": "x"}]}
    rows = [ledger_row("p1", "a", True), ledger_row("p2", "a", False),
            ledger_row("p3", "a", harness_error="litellm.InternalServerError: x"),   # infra
            ledger_row("p4", "a", False), ledger_row("p5", "a", False)]               # tito error, no calls
    ro = {r.rollout_id: r for r in R.build(rows, cap, "aaaa")}
    assert ro["p1/a"].reward == 1.0 and ro["p2/a"].reward == 0.0
    assert ro["p3/a"].exclude == "infra:server_error" and ro["p3/a"].reward is None
    assert ro["p4/a"].exclude == "tito_missing" and ro["p5/a"].exclude == "no_calls"


def test_restarted_try_is_excluded():
    cap = {"p1/a": [call(SYS, [10, 50]), call(SYS + [10, 50, 60], [11, 50]), call(SYS, [12, 50])]}
    (r,) = R.build([ledger_row("p1", "a", True)], cap, "aaaa")
    assert r.exclude == "restarted"


def test_on_policy_guard():
    with pytest.raises(ValueError, match="on-policy guard"):
        R.build([ledger_row("p1", "a", True, sha="bbbb")], {"p1/a": [call(SYS, [10])]}, "aaaa")


def test_duplicate_ledger_rows_and_orphan_calls_raise():
    c = {"p1/a": [call(SYS, [10])]}
    with pytest.raises(ValueError, match="two ledger rows"):
        R.build([ledger_row("p1", "a"), ledger_row("p1", "a")], c, "aaaa")
    with pytest.raises(ValueError, match="no ledger row"):
        R.build([], c, "aaaa")
    with pytest.raises(ValueError, match="rollout id"):
        R.build([], {}, "aaaa", capture_stats={"untagged": 3})


def group(task, rewards, n_calls=1):
    """Ledger rows + capture for one task; each try makes n_calls append-only calls with one newline splice."""
    rows, cap = [], {}
    for i, r in enumerate(rewards):
        run = f"p{i}"
        hist, calls = list(SYS), []
        for k in range(n_calls):
            g = [10 + i, NL1, CH, 30, 50]
            calls.append(call(hist, g))
            hist = hist + [10 + i, NL2, CH, 30, 50] + [60 + k]     # template re-render: NL2
        rows.append(ledger_row(run, task, bool(r)))
        cap[f"{run}/{task}"] = calls
    return rows, cap


def make(groups, **kw):
    rows, cap = [], {}
    for task, rw, n in groups:
        r, c = group(task, rw, n)
        rows += r
        cap.update(c)
    ro = R.build(rows, cap, "aaaa")
    return B.make(ro, algo(**kw), kw.pop("max_train_tokens", 10_000) if "max_train_tokens" in kw else 10_000,
                  "aaaa", NEWLINES, CH)


def test_batch_counts_B_tries_including_zero_advantage():
    b = make([("a", [1, 0, 0], 2), ("b", [1, 1, 1], 2)])
    assert b.n_tries == 6
    assert b.n_tokens == 6 * 2 * 5
    assert {s["rollout_id"].split("/")[1] for s in b.segments} == {"a"}   # uniform group b is not trained
    assert b.stats["zero_adv"] == 3 and b.stats["mixed_groups"] == 1


def test_batch_counts_only_nonzero_when_configured():
    b = make([("a", [1, 0, 0], 2), ("b", [1, 1, 1], 2)], count_zero_adv_tries=False)
    assert b.n_tries == 3 and b.n_tokens == 3 * 2 * 5


def test_splice_makes_one_segment_per_try_and_targets_match():
    b = make([("a", [1, 0], 3)])
    assert len(b.segments) == 2 and b.stats["swaps"] == 2 * 2
    for s in b.segments:
        assert sum(s["mask"]) == 3 * 5
        assert s["adv"] in (1.0, -1.0)


def test_excluded_try_shrinks_group_and_is_not_counted():
    rows, cap = group("a", [1, 0, 0], 1)
    rows[2]["harness_error"] = "litellm.InternalServerError: x"
    b = B.make(R.build(rows, cap, "aaaa"), algo(), 10_000, "aaaa", NEWLINES, CH)
    assert b.n_tries == 2
    assert sorted(s["adv"] for s in b.segments) == [-1.0, 1.0]
    assert b.stats["excluded:infra:server_error"] == 1


def test_too_long_try_is_untrained_but_counted():
    rows, cap = group("a", [1, 0], 1)
    ro = R.build(rows, cap, "aaaa")
    b = B.make(ro, algo(), 4, "aaaa", NEWLINES, CH)
    assert b.segments == [] and b.n_tries == 2 and b.stats["too_long"] == 2


def test_round_trip():
    b = make([("a", [1, 0], 1)])
    assert B.Batch.from_dict(json.loads(json.dumps(b.to_dict()))).to_dict() == b.to_dict()


def test_tokenizer_ids_on_real_tokenizer():
    from transformers import AutoTokenizer
    from training.rl.config import ROOT
    tok = AutoTokenizer.from_pretrained(ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct")
    nl, ch = B.tokenizer_ids(tok)
    assert tok.convert_ids_to_tokens(ch) == "<channel|>"
    assert {107, 108} <= nl and all(set(tok.decode([i])) == {"\n"} for i in nl)


def test_logprobs_mode_round_trips_through_batch_json_gz_and_old_batches_read_as_raw(tmp_path):
    from training.rl import subset_batch
    from training.rl.train_step import read_batch
    rows, cap = group("a", [1, 0], 1)
    b = B.make(R.build(rows, cap, "aaaa"), algo(), 10_000, "aaaa", NEWLINES, CH, logprobs_mode="processed_logprobs")
    p = tmp_path / "batch.json.gz"
    with gzip.open(p, "wt") as fh:
        json.dump(b.to_dict(), fh)
    back = read_batch(p)
    assert back.logprobs_mode == "processed_logprobs" and back.to_dict() == b.to_dict()
    assert subset_batch.subset(back, {"a"}).logprobs_mode == "processed_logprobs"
    old = b.to_dict()
    del old["logprobs_mode"]                         # a batch written before the field existed
    assert B.Batch.from_dict(old).logprobs_mode == "raw_logprobs"
    assert make([("a", [1, 0], 1)]).logprobs_mode == "raw_logprobs"
    with pytest.raises(ValueError, match="logprobs_mode"):
        B.make(R.build(rows, cap, "aaaa"), algo(), 10_000, "aaaa", NEWLINES, CH, logprobs_mode="processed")


def test_train_step_refuses_a_batch_of_the_other_logprobs_mode():
    from training.rl import config as C
    from training.rl.train_step import check_logprobs_mode
    base = {"name": "t", "init_adapter": "runs/rl/base_init/adapter", "base_agent": "agents/rl_start_e2b_zero",
            "rollout": {"tasks": "fastapi_14463", "tries": 4, "concurrency": 8}}
    full = C.from_dict(base)
    sup = C.from_dict({**base, "model": {"score_support": "topk_topp"}})
    raw_b, proc_b = B.Batch("x", 1, 1), B.Batch("x", 1, 1, logprobs_mode="processed_logprobs")
    assert check_logprobs_mode(raw_b, full) and check_logprobs_mode(proc_b, sup)
    with pytest.raises(SystemExit, match="raw_logprobs.*topk_topp needs processed_logprobs"):
        check_logprobs_mode(raw_b, sup)
    with pytest.raises(SystemExit, match="processed_logprobs.*full needs raw_logprobs"):
        check_logprobs_mode(proc_b, full)
    assert check_logprobs_mode(raw_b, sup, allow_mismatch=True) is False      # offline comparison: allowed, flagged
