"""Regression tests for the sampler defects found by the 2026-11-01 QA (docs/qa_trainer_multigpu_2026-11-01.md,
section 4), adapted from its counter-examples (runs/qa/trainer_multigpu_2026-11-01/qa_sampler/test_qa.py) to assert
the fixed behaviour."""
import gzip
import json
import random
import threading
import time

import pytest

from training.rl import sampler as S
from training.rl.tests.conftest import ledger_row
from training.rl.tests.test_sampler import FakeHost, FakeProc, make_cfg, simulate


def realistic_start_lane(tmp_path, rates, stagger=0.05, seed=0):
    """Like run_tasks TASK_FEED: skip tasks this run id already has in the ledger; stop at the first END."""
    lock, rng = threading.Lock(), random.Random(seed)

    def start_lane(cfg, agent_dir, ln, ledger_path, label, prefix):
        for rid in ln.run_ids:
            done_before = set()
            if ledger_path.exists():
                done_before = {json.loads(x)["id"] for x in open(ledger_path) if json.loads(x)["run_id"] == rid}

            def runner(rid=rid, skip=done_before):
                seen = set()
                while True:
                    lines = ln.feed.read_text().split() if ln.feed.exists() else []
                    closed = False
                    for t in lines:
                        if t == "END":
                            closed = True
                            break
                        if t in seen:
                            continue
                        seen.add(t)
                        if t in skip:
                            continue
                        time.sleep(rng.random() * 0.02)
                        with lock, open(ledger_path, "a") as fh:
                            fh.write(json.dumps(ledger_row(rid, t, resolved_kaggle=rng.random() < rates[t])) + "\n")
                    if closed:
                        return
                    time.sleep(0.01)
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            ln.procs.append(FakeProc(th, tmp_path / rid, ln.candidates))
            time.sleep(stagger)
    return start_lane


def setup(monkeypatch, tmp_path, **samp):
    cfg, out_ids = make_cfg(tmp_path, **samp)
    pool = [f"k{i}" for i in range(6)]
    rates = {**{t: 0.5 for t in pool}, **{t: (0.0 if i % 3 == 0 else 0.4) for i, t in enumerate(out_ids)}}
    sd = cfg.run_dir / "step_0000"
    sd.mkdir(parents=True)
    ledger = cfg.run_dir / "ledger.jsonl"
    FakeHost.images, FakeHost.pulls = set(), []
    simulate(monkeypatch, tmp_path, rates, ledger)
    return cfg, out_ids, pool, rates, sd, ledger


def quiet(*a, **k):
    pass


def test_resume_after_feeds_closed_finishes(monkeypatch, tmp_path):
    cfg, out_ids, pool, rates, sd, ledger = setup(monkeypatch, tmp_path)
    monkeypatch.setattr(S, "start_lane", realistic_start_lane(tmp_path, rates))
    res = S.run(cfg, tmp_path / "agent", "rl_t_s0000", sd, ledger, "lbl", pool, 0, log=quiet)
    res2 = S.run(cfg, tmp_path / "agent", "rl_t_s0000", sd, ledger, "lbl", pool, 0, log=quiet)   # killed after close
    assert res2["kept"] == res["kept"]                    # same launch order -> the same kept groups


def test_outside_launches_never_repeat_or_skip(monkeypatch, tmp_path):
    cfg, out_ids, pool, rates, sd, ledger = setup(monkeypatch, tmp_path, prefetch=6)
    st = S.State(cfg.run_dir / "sampler_state.json")
    order = st.outside_order(out_ids)
    st.save()
    slow = f"img/{order[1]}"                              # the 2nd outside task's image is slow to pull in step 0
    gate = threading.Event()
    orig = FakeHost.docker

    def docker(self, *args, timeout=0):
        if args[0] == "pull" and args[-1] == slow:
            gate.wait(10)
        return orig(self, *args, timeout=timeout)
    monkeypatch.setattr(FakeHost, "docker", docker)
    monkeypatch.setattr(S, "start_lane", realistic_start_lane(tmp_path, rates, stagger=0))
    S.run(cfg, tmp_path / "agent", "rl_t_s0000", sd, ledger, "lbl", pool, 0, log=quiet)
    gate.set()
    l0 = [t for t in (sd / "rl_t_s0000.outside.feed").read_text().split() if t != "END"]
    sd1 = cfg.run_dir / "step_0001"
    sd1.mkdir()
    S.run(cfg, tmp_path / "agent", "rl_t_s0001", sd1, ledger, "lbl", pool, 1, log=quiet)
    l1 = [t for t in (sd1 / "rl_t_s0001.outside.feed").read_text().split() if t != "END"]
    assert not set(l0) & set(l1)                          # no repeat within the cycle
    q1 = json.loads((sd1 / "sampler_plan.json").read_text())["outside"]
    assert not set(l0) & set(q1)
    left = [t for t in order if t not in set(l0)]
    assert q1 == left                                     # the held-back task is not skipped: it heads step 1


def test_starved_step_closes_instead_of_waiting_forever(monkeypatch, tmp_path):
    cfg, out_ids, pool, rates, sd, ledger = setup(monkeypatch, tmp_path)
    for t in pool:
        rates[t] = 0.0                                    # Kaggle groups all fail: never mixed
    monkeypatch.setattr(FakeHost, "free", lambda self, fresh=False: (500.0, 1.0))   # RAM below ram_gate_gb
    monkeypatch.setattr(S, "start_lane", realistic_start_lane(tmp_path, rates, stagger=0))
    monkeypatch.setattr(S, "STALL_S", 0.5)
    logs, out = [], {}
    th = threading.Thread(target=lambda: out.update(S.run(cfg, tmp_path / "agent", "rl_t_s0000", sd, ledger, "lbl",
                                                          pool, 0, log=logs.append)), daemon=True)
    th.start()
    th.join(10.0)
    assert not th.is_alive() and any("stalled" in x for x in logs)
    assert out["kept"] == [] and out["starved_seconds"]["outside_ram"] > 0
    assert (sd / "rl_t_s0000.kaggle.feed").read_text().split()[-1] == "END"


def test_runners_are_stopped_when_run_raises(monkeypatch, tmp_path):
    cfg, out_ids, pool, rates, sd, ledger = setup(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(FakeProc, "terminate", lambda self: calls.append("terminate"))
    monkeypatch.setattr(S, "capture_has_tito", lambda p: False)
    with pytest.raises(RuntimeError, match="tito"):
        S.run(cfg, tmp_path / "agent", "rl_t_s0000", sd, ledger, "lbl", pool, 0, log=quiet)
    assert len(calls) == 2 * cfg.rollout.tries            # every runner of both lanes


def test_lane_never_has_more_groups_in_flight_than_slots():
    ln = S.Lane("outside", "o", {}, 32, ["a", "b"], None, None)
    assert ln.slots(8) == 4
    assert S.pick_lane([ln], {"outside": 4}, 8, {"outside": 1.0}, {"outside": "a"}) is None
    assert S.pick_lane([ln], {"outside": 3}, 8, {"outside": 1.0}, {"outside": "a"}) is ln


def test_capture_tito_skips_a_failed_first_call(tmp_path):
    f = tmp_path / "c.jsonl.gz"
    with gzip.open(f, "wt") as fh:                        # log_proxy writes "tito" only when status == 200
        fh.write(json.dumps({"utc": 1, "status": 500, "request": {}, "response": {}, "rollout_id": "r/t"}) + "\n")
        fh.write(json.dumps({"utc": 2, "status": 200, "rollout_id": "r/t", "tito": {"prompt_ids": [1]}}) + "\n")
    assert S.capture_has_tito(f) is True
    g = tmp_path / "d.jsonl.gz"
    with gzip.open(g, "wt") as fh:
        fh.write(json.dumps({"utc": 1, "status": 200, "rollout_id": "r/t"}) + "\n")
    assert S.capture_has_tito(g) is False


def test_ledger_tail_unicode_partial_line(tmp_path):
    p = tmp_path / "l.jsonl"
    t = S.LedgerTail(p, {"a"})
    r1 = json.dumps({"run_id": "a", "id": "x", "s": "é✓"}, ensure_ascii=False)
    p.write_text(r1 + "\n" + r1[:10], encoding="utf-8")
    assert len(t.new()) == 1
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(r1[10:] + "\n")
    got = t.new()
    assert len(got) == 1 and got[0]["s"] == "é✓" and t.new() == []


def test_promoted_tasks_join_the_outside_lane(monkeypatch, tmp_path):
    cfg, out_ids, pool, rates, sd, ledger = setup(monkeypatch, tmp_path)
    promo = [f"repo__new-{i}" for i in range(3)]
    with open(tmp_path / "out.jsonl", "a") as fh:         # promoted tasks have rows in the same jsonl
        for t in promo:
            fh.write(json.dumps({"instance_id": t, "docker_image": f"img/{t}"}) + "\n")
    (tmp_path / "promoted.ids").write_text("\n".join(promo) + "\n")
    for t in promo:
        rates[t] = 0.5
    st = S.State(cfg.run_dir / "sampler_state.json")    # the run's deck exists before the screen promotes anything
    st.outside_order(out_ids)
    st.save()
    d = cfg.to_dict()
    d["sampling"]["outside_promoted"] = str(tmp_path / "promoted.ids")
    from training.rl import config as C
    cfg = C.from_dict(d)
    res = S.run(cfg, tmp_path / "agent", "rl_t_s0000", sd, ledger, "lbl", pool, 0, log=quiet)
    plan = json.loads((sd / "sampler_plan.json").read_text())
    assert plan["outside"][:3] == promo and res["promoted_in_queue"] == 3
    assert set(promo) <= set((sd / "rl_t_s0000.outside.tasks").read_text().split())
