"""The failed-group rubric in the RL run (ext.reward.rubric_size, training/rl/rubric/README.md): the judge's score of
one try folder (live.Judge, with a scripted judge), the rewards and advantages it gives (ops/advantage.py
rubric_rewards, T7) and what the agent loop puts on a try's rows. CPU only, no network.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_rubric.py -q
"""
from __future__ import annotations

import asyncio
import json
import math
import types
from pathlib import Path

import pytest
import torch

from training.rl.rubric import live
from training.verl_ext.ops.advantage import rubric_rewards, try_advantages
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_advantage import Store, config, kv_batch, per_try, trainer_base  # noqa: F401

SIZE = 0.5
GOLD = ("diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n"
        "@@ -1 +1 @@ def f():\n-    return 1\n+    return 2\n")
TRY = GOLD.replace("return 2", "return 3")
OTHER_FILE = TRY.replace("pkg/core.py", "pkg/other.py")
LISTS = [{"id": "t1", "text": json.dumps({"place": [{"file": "pkg/core.py", "symbol": "f"}], "lines": [
    {"id": "L1", "kind": "add", "must": "f returns 2", "quote": "assert f() == 2"},
    {"id": "L2", "kind": "add", "must": "f takes no argument", "quote": "f()"},
    {"id": "L3", "kind": "keep", "must": "g still returns 0", "quote": "assert g() == 0"}]})},
    {"id": "broken", "text": "not json"}]


def reply(place="yes", l1="yes", l2="yes", l3="yes") -> str:
    line = lambda i, a: {"id": i, "evidence": "    return 3", "why": "w", "answer": a}
    return json.dumps({"place": {"why": "w", "answer": place},
                       "lines": [line("L1", l1), line("L2", l2), line("L3", l3)]})


class Scripted:
    """The judge's client: returns the next scripted reply, raises a scripted exception."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def complete(self, messages, **kw):
        self.calls.append(messages)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"text": item, "usage": {"prompt": 1, "completion": 1}}


def try_folder(root: Path, name: str, diff: str, task: str = "t1", f2p=(0, 2), p2p=(4, 4), log: str = "") -> Path:
    d = root / name
    (d / "patches").mkdir(parents=True)
    (d / "test_outputs").mkdir()
    (d / "ledger.jsonl").write_text(json.dumps({"id": task, "outside": {
        "f2p_pass": f2p[0], "f2p_total": f2p[1], "p2p_pass": p2p[0], "p2p_total": p2p[1]}}) + "\n")
    (d / "task.jsonl").write_text(json.dumps({"instance_id": task, "problem_statement": "f must return 2",
                                              "patch": GOLD, "test_patch": "assert f() == 2"}) + "\n")
    (d / "patches" / f"{task}.diff").write_text(diff)
    (d / "test_outputs" / f"{task}.log").write_text(log)
    return d


def judge(tmp_path, *script) -> live.Judge:
    lists = tmp_path / "lists.jsonl"
    lists.write_text("".join(json.dumps(r) + "\n" for r in LISTS))
    return live.Judge(lists, ROOT / "training/rl/rubric/neon_low_schema.yaml", model=Scripted(*script))


BAD = json.dumps({"place": {"answer": "yes"}, "lines": [{"id": "L1", "answer": "yes", "evidence": "x"}]})   # 2 lines missing


def test_score_follows_the_formula(tmp_path):
    """file 0.10 + place 0.15 + 0.50 x add share + 0.25 x target share, times 0.5 + 0.5 x kept."""
    j = judge(tmp_path, reply(), reply(l2="no", l3="no"), reply(place="no", l1="no", l2="no"))
    full = j.score(try_folder(tmp_path, "a", TRY, f2p=(1, 2)))
    assert full["ok"] and full["score"] == pytest.approx(0.10 + 0.15 + 0.50 + 0.125)
    half = j.score(try_folder(tmp_path, "b", TRY, f2p=(0, 2), p2p=(3, 4)))         # add 1/2, keep line lost: kept 0
    assert half["score"] == pytest.approx((0.10 + 0.15 + 0.25) * 0.5)
    wrong = j.score(try_folder(tmp_path, "c", OTHER_FILE, p2p=(2, 4)))             # nothing earned
    assert wrong["ok"] and wrong["score"] == 0.0
    assert full["diff_id"] == half["diff_id"] != wrong["diff_id"]
    system, user = j.model.calls[0]
    assert system["content"].startswith("You check one attempt") and "## attempt_diff" in user["content"]
    assert "required tests passed: 1 of 2" in user["content"] and "return 3" in user["content"]


def test_a_load_failure_halves_the_score(tmp_path):
    j = judge(tmp_path, reply())
    r = j.score(try_folder(tmp_path, "a", TRY, f2p=(0, 2), p2p=(0, 4), log="E   ImportError: no module\n"))
    assert r["score"] == pytest.approx((0.10 + 0.15 + 0.50) * 0.5)


def test_an_empty_patch_scores_0_without_a_call(tmp_path):
    j = judge(tmp_path)
    r = j.score(try_folder(tmp_path, "a", ""))
    assert (r["ok"], r["score"], j.model.calls) == (True, 0.0, [])


@pytest.mark.parametrize("script, task, why", [
    ((RuntimeError("gave up after 6 retries"),) * 3, "t1", "judge call failed"),
    (("no json here",) * 3, "t1", "form checks"),
    ((RuntimeError("gave up"), "no json here", BAD), "t1", "form checks"),
    ((), "t2", "no to-do list"), ((), "broken", "no to-do list")])
def test_a_try_that_cannot_be_scored_is_not_ok(tmp_path, script, task, why):
    """Three calls that all fail (or no list): no score. The last failure is the reason, all three are kept."""
    j = judge(tmp_path, *script)
    r = j.score(try_folder(tmp_path, "a", TRY, task=task))
    assert not r["ok"] and r["score"] is None and why in r["why"]
    assert len(j.model.calls) == len(script) == r.get("attempts", 0) == len(r.get("failed", []))


@pytest.mark.parametrize("script", [(RuntimeError("gave up after 6 retries"), reply()), ("no json here", reply()),
                                    (BAD, RuntimeError("timed out"), reply())])
def test_a_failed_call_is_asked_again(tmp_path, script):
    """A call that fails or a reply that fails the form checks is asked again, up to 3 calls: the first good reply
    gives the score, the same score a first-time answer gets, and the note keeps why the earlier calls failed."""
    j = judge(tmp_path, *script)
    d = try_folder(tmp_path, "a", TRY, f2p=(1, 2))
    r = j.score(d)
    assert r["ok"] and r["score"] == pytest.approx(0.10 + 0.15 + 0.50 + 0.125)
    assert (r["attempts"], len(r["failed"]), len(j.model.calls)) == (len(script), len(script) - 1, len(script))
    assert j.model.calls[0] == j.model.calls[-1]                       # the same request each time
    assert json.loads((d / "rubric.json").read_text()) == r and j.score(d) == r and len(j.model.calls) == len(script)


def test_one_good_reply_is_one_call(tmp_path):
    j = judge(tmp_path, reply())
    r = j.score(try_folder(tmp_path, "a", TRY))
    assert (r["attempts"], r["failed"], len(j.model.calls)) == (1, [], 1)
    assert j.unread == ["broken"]


def test_a_folder_that_cannot_be_read_is_unscored(tmp_path):
    (tmp_path / "a").mkdir()
    r = judge(tmp_path).score(tmp_path / "a")
    assert not r["ok"] and r["diff_id"] == 0.0 and "not readable" in r["why"]


def test_evidence_not_in_the_diff_is_counted_not_voided(tmp_path):
    text = reply().replace("    return 3", "    return 99")
    r = judge(tmp_path, text).score(try_folder(tmp_path, "a", TRY))
    assert r["ok"] and r["score"] > 0 and len(r["form"]) == 2 and r["form"][0].startswith("evidence")


def test_the_answer_is_kept_in_the_try_folder(tmp_path):
    """A second call reads rubric.json; a try that could not be scored is asked again."""
    j = judge(tmp_path, *[RuntimeError("down")] * 3, reply())
    d = try_folder(tmp_path, "a", TRY)
    assert not j.score(d)["ok"] and len(j.model.calls) == 3                 # its three calls, all failed
    first = j.score(d)
    assert first["ok"] and json.loads((d / "rubric.json").read_text())["score"] == first["score"]
    assert j.score(d) == json.loads(json.dumps(first)) and len(j.model.calls) == 4


def rows(spec):
    """spec: [(group, try, reward, solved, score, diff_id)] -> one row per try."""
    return ([f"{g}_{t}_0" for g, t, *_ in spec], [x[2] for x in spec], [x[3] for x in spec], [x[4] for x in spec],
            [x[5] for x in spec])


def test_only_groups_without_a_pass_take_the_rubric():
    keys, rewards, solved, scores, diffs = rows([
        ("mixed", 0, 1.0, True, 0.0, 0.0), ("mixed", 1, 0.0, False, 0.8, 1.0), ("mixed", 2, -0.2, False, 0.1, 2.0),
        ("nopass", 0, 0.0, False, 0.6, 1.0), ("nopass", 1, -0.2, False, 0.2, 2.0), ("nopass", 2, 0.0, False, 0.0, 3.0),
        ("flat", 0, 0.0, False, 0.3, 1.0), ("flat", 1, -0.2, False, 0.3, 2.0),
        ("unscored", 0, 0.0, False, 0.9, 1.0), ("unscored", 1, 0.0, False, None, 2.0),
        ("lone", 0, 0.0, False, 0.9, 1.0)])
    new, taken, counts = rubric_rewards(keys, rewards, solved, scores, diffs, SIZE, min_group_size=2)
    assert taken == {"nopass"}
    assert new == pytest.approx([1.0, 0.0, -0.2, 0.3, -0.1, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0])
    assert counts == {"rubric_nopass_groups": 3, "rubric_groups": 1, "rubric_flat_groups": 1,
                      "rubric_unscored_groups": 1, "rubric_tries": 3, "rubric_mean_score": round(0.8 / 3, 4)}
    n = len(keys)
    adv, c = try_advantages(keys, new, solved, torch.full((n, 1), math.nan), torch.ones(n, 1, dtype=torch.long),
                            min_group_size=2, outcome_mixed_only=True, rubric_groups=taken)
    got = per_try(adv, keys)
    assert got["mixed_0"] == pytest.approx(1.1) and got["mixed_1"] == pytest.approx(-0.4)      # as without the rubric
    assert [got[f"nopass_{i}"] for i in range(3)] == pytest.approx([0.35, -0.25, -0.1])
    assert all(got[k] == 0 for k in ("flat_0", "flat_1", "unscored_0", "unscored_1", "lone_0"))
    assert c["mixed_groups"] == 1 and c["zero_adv_tries"] == 5


def test_the_same_diff_shares_its_best_score():
    """Two tries with one diff and a flaky test: both get the better score; with nothing else in the group it is
    flat."""
    keys, rewards, solved, scores, diffs = rows([
        ("g", 0, 0.0, False, 0.4, 7.0), ("g", 1, 0.0, False, 0.6, 7.0), ("g", 2, 0.0, False, 0.1, 8.0),
        ("h", 0, 0.0, False, 0.4, 7.0), ("h", 1, 0.0, False, 0.6, 7.0)])
    new, taken, counts = rubric_rewards(keys, rewards, solved, scores, diffs, SIZE, min_group_size=2)
    assert new == pytest.approx([0.3, 0.3, 0.05, 0.0, 0.0]) and taken == {"g"} and counts["rubric_flat_groups"] == 1


def info(reward, solved, score=0.0, ok=1.0, diff=0.0):
    return {"reward_extra_info": {"reward": reward, "solved": float(solved), "rubric": score, "rubric_ok": ok,
                                  "diff_id": diff, "signal": 1.0 if solved else SIZE * score}}


def t7(trainer_base, monkeypatch, size):
    extra = {"g_0_0": info(1.0, True), "g_1_0": info(0.0, False, 0.9, diff=1.0),
             "n_0_0": info(0.0, False, 0.6, diff=1.0), "n_1_0": info(-0.2, False, 0.2, diff=2.0)}
    store = Store({k: {"response_mask": torch.ones(2, dtype=torch.long),
                       "rm_scores": torch.tensor([0.0, x["reward_extra_info"]["reward"]]),
                       "turn_floor": torch.full((2,), math.nan), "extra_fields": x} for k, x in extra.items()})
    monkeypatch.setattr(trainer_base, "tq", store)
    metrics, cfg = {}, config(ext__reward__rubric_size=size)
    trainer_base.PPOTrainer._compute_advantage(types.SimpleNamespace(config=cfg, global_steps=5),
                                               kv_batch(list(extra)), metrics)
    adv = [store.put[1]["advantages"][i].tolist()[0] for i in range(4)]
    line = json.loads((Path(cfg.trainer.default_local_dir) / "trained.jsonl").read_text())
    return adv, metrics, line


def test_t7_adds_the_rubric_in_the_group_without_a_pass(trainer_base, monkeypatch):
    adv, metrics, line = t7(trainer_base, monkeypatch, SIZE)
    assert adv == pytest.approx([1.0, -1.0, 0.4, -0.4])              # n: 0.3 against -0.1
    assert metrics["verl_ext/rubric_groups"] == 1 and metrics["verl_ext/rubric_tries"] == 2
    assert metrics["verl_ext/zero_adv_tries"] == 0 and metrics["verl_ext/mixed_groups"] == 1
    assert line["rubric_groups"] == 1 and line["groups"] == ["g", "n"]


def test_t7_without_the_rubric_ignores_the_scores(trainer_base, monkeypatch):
    adv, metrics, line = t7(trainer_base, monkeypatch, 0.0)
    assert adv == pytest.approx([1.0, -1.0, 0.0, 0.0])               # the thinking cap's rule: not mixed by outcome
    assert "verl_ext/rubric_groups" not in metrics and line == {"step": 5, "groups": ["g", "n"], "tries": 4}


@pytest.mark.parametrize("metric, ok", [("solved", False), ("signal", True)])
def test_the_group_filter_must_read_signal(trainer_base, metric, ok):
    """With the filter on `solved` a group without a pass never reaches T7."""
    from training.verl_ext.patches.trainer import check_try_rloo
    cfg = config(ext__reward__rubric_size=SIZE, algorithm__filter_groups={"enable": True, "metric": metric})
    if ok:
        check_try_rloo(cfg)
    else:
        with pytest.raises(ValueError, match="filter_groups.metric"):
            check_try_rloo(cfg)
    check_try_rloo(config(algorithm__filter_groups={"enable": True, "metric": "solved"}))    # rubric off: as today


def test_what_the_agent_loop_puts_on_a_try(tmp_path):
    from training.verl_ext.agent_loop import rubric_info
    j = judge(tmp_path, reply(), RuntimeError("down"))
    run = lambda solved, d: asyncio.run(rubric_info(j, SIZE, types.SimpleNamespace(solved=solved), d))
    assert run(True, tmp_path) == {"rubric": 0.0, "rubric_ok": 1.0, "diff_id": 0.0, "signal": 1.0}
    got = run(False, try_folder(tmp_path, "a", TRY, f2p=(2, 2)))
    assert got == {"rubric": pytest.approx(1.0), "rubric_ok": 1.0, "diff_id": live.diff_id(TRY),
                   "signal": pytest.approx(0.5)}
    assert all(isinstance(v, float) for v in got.values())                         # verl carries numbers
    failed = run(False, try_folder(tmp_path, "b", TRY))
    assert (failed["rubric"], failed["rubric_ok"], failed["signal"]) == (0.0, 0.0, 0.0)


def test_verls_group_filter_on_signal_keeps_scored_groups(monkeypatch):
    """verl's own replay buffer with algorithm.filter_groups.metric=signal: a group without a pass reaches the batch
    when its tries' signals differ; an all-pass group and a flat group without a pass are dropped, as today."""
    import uuid

    from training.verl_ext.tests.test_filter_groups import buffer, uids_of
    rb, tq, _ = buffer(monkeypatch, "sync", batch=2)
    rb.filter_groups_metric = "signal"

    def group(signals: list[float]) -> str:
        uid = str(uuid.uuid4())
        tq.parts["train"][uid] = ({"is_prompt": True, "global_steps": 1, "status": "finished"}, {})
        for s, v in enumerate(signals):
            tq.parts["train"][f"{uid}_{s}_0"] = ({"min_global_steps": 1, "max_global_steps": 1}, {"extra_fields": {
                "reward_extra_info": {"reward": float(v == 1.0), "solved": float(v == 1.0), "signal": v}}})
        return uid
    won, flat, zero = group([1.0] * 8), group([0.2] * 8), group([0.0] * 8)
    keep = [group([1.0] + [0.0] * 7), group([0.0] * 6 + [0.05, 0.4])]
    meta, metrics = rb.sample(global_steps=1, partition_id="train", batch_size=2)
    assert uids_of(meta) == set(keep) and metrics["training/filter_groups/evicted_samples"] == 3
    assert not any(k.split("_")[0] in (won, flat, zero) for k in tq.parts["train"])


def test_a_floor_of_zero_never_rewards_and_still_punishes():
    """ext.reward.failed_edit_zero_cap gives a refused edit's tokens the floor 0 (rows.py): in a rubric group the
    try ranked first gets advantage 0 there and its positive advantage elsewhere; the try ranked last keeps its
    negative advantage on every token."""
    from training.verl_ext.ops.advantage import try_advantages
    keys = [f"g1_{i}_0" for i in range(4)]
    rewards, nan = [0.4, 0.2, 0.1, 0.0], float("nan")
    floors = torch.tensor([[nan, 0.0, nan]] * 4)
    adv, _ = try_advantages(keys, rewards, [False] * 4, floors, torch.ones(4, 3), min_group_size=2,
                            outcome_mixed_only=True, rubric_groups={"g1"})
    assert adv[0].tolist() == pytest.approx([0.3, 0.0, 0.3]) and adv[3].tolist() == pytest.approx([-0.7 / 3] * 3)
    assert adv[1, 1] == 0 and adv[1, 0] > 0 and adv[2, 1] < 0


def test_a_list_without_add_lines_gives_no_add_credit():
    """check_score.read: no keep lines means nothing to lose (keep 1.0), but no add lines must not mean every add
    line is done; it gave add 1.0, the full add weight, before 2026-11-21 (review item 3)."""
    import check_score
    diff = "+++ b/a.py\n+x = 1\n"
    keep_only = {"diff": diff, "lines": [["L1", "keep"]]}
    reply = json.dumps({"place": {"why": "", "answer": "yes"},
                        "lines": [{"id": "L1", "evidence": "", "why": "", "answer": "yes"}]})
    problems, ans = check_score.read(keep_only, reply)
    assert ans["add"] == 0.0 and ans["keep"] == 1.0
    add_only = {"diff": diff, "lines": [["L1", "add"]]}
    reply = json.dumps({"place": {"why": "", "answer": "yes"},
                        "lines": [{"id": "L1", "evidence": "x = 1", "why": "", "answer": "yes"}]})
    problems, ans = check_score.read(add_only, reply)
    assert ans["add"] == 1.0 and ans["keep"] == 1.0 and not problems
