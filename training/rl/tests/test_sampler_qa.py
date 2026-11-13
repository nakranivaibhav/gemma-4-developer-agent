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


def slow_simulate(monkeypatch, tmp_path, rates, ledger, seed=0):
    """simulate() with tries that take 0.15-0.45 s, each in its own thread: groups stay in flight long enough for the
    lanes' slot limits to bind (the fast simulate() finishes a group within a poll)."""
    from training.rl import rollout
    lock, rng = threading.Lock(), random.Random(seed)

    def start_lane(cfg, agent_dir, ln, ledger_path, label, prefix):
        for rid in ln.run_ids:
            def runner(rid=rid):
                seen, busy = set(), []
                while True:
                    lines = ln.feed.read_text().split() if ln.feed.exists() else []
                    for t in [t for t in lines if t not in seen and t != "END"]:
                        seen.add(t)

                        def one(t=t, d=0.15 + rng.random() * 0.3, ok=rng.random() < rates[t]):
                            time.sleep(d)
                            with lock, open(ledger_path, "a") as fh:
                                fh.write(json.dumps(ledger_row(rid, t, resolved_kaggle=ok)) + "\n")
                        th = threading.Thread(target=one, daemon=True)
                        th.start()
                        busy.append(th)
                    if "END" in lines and all(t in seen for t in lines if t != "END"):
                        for th in busy:
                            th.join()
                        return
                    time.sleep(0.01)
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            ln.procs.append(FakeProc(th, tmp_path / rid, ln.candidates))

    simulate(monkeypatch, tmp_path, rates, ledger, seed)      # the server / proxy / host stand-ins
    monkeypatch.setattr(S, "start_lane", start_lane)


@pytest.mark.parametrize("out_conc,lo,hi", [(84, 0.0, 0.2), (48, 0.35, 1.0)])
def test_kaggle_frac_holds_only_when_the_kaggle_lane_has_few_slots(monkeypatch, tmp_path, out_conc, lo, hi):
    """Run 6 (kaggle_frac 0.1): the launch share is a target, not a cap: a lane with free slots launches while the
    other is full. Scaled to tries 4 / concurrency 96: run 6's split (Kaggle 12 = 3 groups, outside 84 = 21) keeps the
    Kaggle lane near 10% of launches; run 5's even split (48/48) lets it take far more (measured 57%)."""
    from training.rl.tests import test_sampler as T
    monkeypatch.setattr(T, "BASE", {**T.BASE, "rollout": {**T.BASE["rollout"], "concurrency": 96}})
    cfg, out_ids = make_cfg(tmp_path, n_out=300, groups=32, max_groups=80, kaggle_frac=0.1,
                            outside_concurrency=out_conc, prefetch=40, prior_mixed=[0.5, 0.35])
    pool = [f"k{i}" for i in range(25)]
    rates = {**{t: 0.5 for t in pool}, **{t: (0.0 if i % 2 == 0 else 0.4) for i, t in enumerate(out_ids)}}
    sd = cfg.run_dir / "step_0000"
    sd.mkdir(parents=True)
    ledger = cfg.run_dir / "ledger.jsonl"
    FakeHost.images, FakeHost.pulls = set(), []
    slow_simulate(monkeypatch, tmp_path, rates, ledger)
    res = S.run(cfg, tmp_path / "agent", "p", sd, ledger, "lbl", pool, 0, log=quiet)
    log = S.launch_log(sd, "p")
    share = sum(1 for lane, _ in log if lane == "kaggle") / len(log)
    assert len(res["kept"]) == 32 and lo <= share <= hi, share


def test_run6_config_loads_with_its_sampling_and_scoring():
    from training.rl import config as C
    cfg = C.load("training/configs/rl_e2b_v6.yaml", [])
    s, m = cfg.sampling, cfg.model
    assert (s.kaggle_frac, s.retire_window, s.cancel_unpickable) == (0.1, 3, True)
    assert cfg.rollout.concurrency - s.outside_concurrency == 3 * cfg.rollout.tries    # 3 Kaggle groups in flight
    assert s.outside_jsonl.endswith("train_v1_1.jsonl") and m.score_support == "topk_topp" and m.channel_shift
    assert cfg.logprobs_mode == "processed_logprobs" and m.newline_version == "template"
    ids = S.outside_candidates(s)
    S.check_outside_train_only(ids)
    have = {json.loads(line)["instance_id"] for line in open(C.ROOT / s.outside_jsonl)}
    assert ids and not [t for t in ids if t not in have]


def test_kaggle_frac_zero_never_launches_a_kaggle_group(monkeypatch, tmp_path):
    """2026-11-06 (test_v4: every Kaggle task is test): a lane with launch share 0 must never launch, even when the
    other lane is full and its own pool is not empty. Before the guard pick_lane took the Kaggle lane whenever the
    outside lane had no free slot (it is the only lane with room)."""
    from training.rl.tests import test_sampler as T
    monkeypatch.setattr(T, "BASE", {**T.BASE, "rollout": {**T.BASE["rollout"], "concurrency": 96}})
    cfg, out_ids = make_cfg(tmp_path, n_out=300, groups=16, max_groups=60, kaggle_frac=0.0,
                            outside_concurrency=48, prefetch=40, prior_mixed=[0.5, 0.35])
    pool = [f"k{i}" for i in range(25)]
    rates = {**{t: 0.5 for t in pool}, **{t: (0.0 if i % 2 == 0 else 0.4) for i, t in enumerate(out_ids)}}
    sd = cfg.run_dir / "step_0000"
    sd.mkdir(parents=True)
    ledger = cfg.run_dir / "ledger.jsonl"
    FakeHost.images, FakeHost.pulls = set(), []
    slow_simulate(monkeypatch, tmp_path, rates, ledger)
    res = S.run(cfg, tmp_path / "agent", "p", sd, ledger, "lbl", pool, 0, log=quiet)
    log = S.launch_log(sd, "p")
    assert log and sum(1 for lane, _ in log if lane == "kaggle") == 0
    assert len(res["kept"]) == 16 and all(t not in pool for t in res["kept"])
