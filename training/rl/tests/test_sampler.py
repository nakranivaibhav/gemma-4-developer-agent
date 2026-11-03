"""Dynamic sampling (training/rl/sampler.py): the pure pieces, then the whole control loop against simulated runners
(threads that read the lane feeds and write ledger rows) and a simulated Docker host. No GPU, no Docker."""
import json
import random
import threading
import time

import pytest

from training.rl import config as C, rollout, sampler as S
from training.rl.tests.conftest import ledger_row

BASE = {"name": "t", "init_adapter": "runs/sft/e2b_v1/adapter", "base_agent": "agents/r09_e2b_8tool_sft",
        "rollout": {"tasks": "fastapi_14463", "tries": 4, "concurrency": 16}}


def group(task, order, solved, n=4, lane="kaggle"):
    return S.Group(task, lane, order, [ledger_row(f"r{i}", task, resolved_kaggle=i < solved) for i in range(n)])


def test_group_mixed_counts_valid_tries_only():
    assert group("a", 0, 1).mixed(2) and not group("a", 0, 0).mixed(2) and not group("a", 0, 4).mixed(2)
    g = group("a", 0, 1)
    g.rows[1:] = [ledger_row("x", "a", harness_error="docker.errors.APIError: boom")] * 3   # excluded tries
    assert g.counts() == (1, 1) and not g.mixed(2)                                      # 1 valid try: no baseline


def test_select_keeps_first_mixed_in_launch_order_not_finish_order():
    gs = [group("late", 5, 2), group("allfail", 0, 0), group("early", 1, 1), group("mid", 3, 3)]
    assert [g.task for g in S.select(gs, 2, 2)] == ["early", "mid"]


def test_mixed_rate_shrinks_toward_prior():
    assert S.mixed_rate({}, "kaggle", 0.5) == 0.5
    assert S.mixed_rate({"kaggle": (8, 0)}, "kaggle", 0.5) == pytest.approx(0.25)
    assert S.mixed_rate({}, "kaggle", 0.5, done=8, mixed=8) == pytest.approx(0.75)


def test_pick_lane_follows_share_and_room():
    k = S.Lane("kaggle", "k", {}, 8, [], None, None, launched=["a", "b", "c"])
    o = S.Lane("outside", "o", {}, 8, [], None, None, launched=["x"])
    share = {"kaggle": 0.5, "outside": 0.5}
    assert S.pick_lane([k, o], {"kaggle": 0, "outside": 0}, 4, share, {"kaggle": "d", "outside": "y"}) is o
    assert S.pick_lane([k, o], {"kaggle": 0, "outside": 3}, 4, share, {"kaggle": "d", "outside": "y"}) is k   # o full
    assert S.pick_lane([k, o], {"kaggle": 0, "outside": 0}, 4, share, {"kaggle": "d", "outside": None}) is k  # no image
    assert S.pick_lane([k, o], {"kaggle": 3, "outside": 3}, 4, share, {"kaggle": "d", "outside": "y"}) is None


def test_outside_order_skips_launched_ids_and_starts_a_new_cycle(tmp_path):
    st = S.State(tmp_path / "s.json")
    ids = [f"o{i}" for i in range(10)]
    first = st.outside_order(ids)
    assert sorted(first) == ids and st.outside_order(ids) == first
    st.mark_used([first[0], first[2], first[3]])          # launched out of order (a slow image held first[1] back)
    want = [first[1]] + first[4:]
    assert st.outside_order(ids) == want                  # nothing repeated, nothing skipped
    st.save()
    st2 = S.State(tmp_path / "s.json")
    assert st2.outside_order(ids) == want
    st2.mark_used(want)
    assert st2.outside_order(ids) == first                # all launched once: a new cycle, same order


def test_outside_order_promotions_go_first_and_edits_never_reshuffle(tmp_path):
    st = S.State(tmp_path / "s.json")
    ids = [f"o{i}" for i in range(6)]
    first = st.outside_order(ids)
    st.mark_used(first[:2])
    got = st.outside_order(ids + ["p1", "p2"])            # the screen promoted two tasks
    assert got == ["p1", "p2"] + first[2:]
    st.mark_used(["p1"])
    gone = first[3]
    rest = [t for t in ids if t != gone] + ["p1", "p2"]    # a candidate removed from the list
    assert st.outside_order(rest) == ["p2"] + [t for t in first[2:] if t != gone]


def test_old_cursor_state_is_converted(tmp_path):
    st = S.State(tmp_path / "s.json")
    ids = [f"o{i}" for i in range(5)]
    first = st.outside_order(ids)
    st.d.pop("outside_used")
    st.d["outside_cursor"] = 2                            # a state file from before the change
    assert st.outside_order(ids) == first[2:] and "outside_cursor" not in st.d


# ---------------------------------------------------------------- simulated step
class FakeProc:
    def __init__(self, thread, out, cand):
        self.t, self.args = thread, ["py", "run_tasks.py", "agent", str(out), str(cand)]

    def poll(self):
        return None if self.t.is_alive() else 0

    def wait(self, timeout=None):
        self.t.join(timeout)

    def kill(self):
        pass

    def terminate(self):
        pass


class FakeHost:
    images: set = set()
    pulls: list = []

    def __init__(self, env, remote):
        pass

    def docker(self, *args, timeout=0):
        class R:
            returncode, stdout, stderr = 0, "", ""
        if args[0] == "pull":
            time.sleep(0.01)
            FakeHost.images.add(args[-1])
            FakeHost.pulls.append(args[-1])
        elif args[0] == "rmi":
            FakeHost.images.discard(args[-1])
        return R()

    def has(self, img):
        return img in FakeHost.images

    def free(self, fresh=False):
        return 500.0, 20.0


def simulate(monkeypatch, tmp_path, rates, ledger, seed=0):
    """start_lane stand-in: one thread per run id reads the lane feed and writes a ledger row per task."""
    lock, rng = threading.Lock(), random.Random(seed)

    def start_lane(cfg, agent_dir, ln, ledger_path, label, prefix):
        for rid in ln.run_ids:
            def runner(rid=rid):
                seen = set()
                while True:
                    lines = ln.feed.read_text().split() if ln.feed.exists() else []
                    new = [t for t in lines if t not in seen and t != "END"]
                    for t in new:
                        seen.add(t)
                        time.sleep(rng.random() * 0.02)
                        with lock, open(ledger_path, "a") as fh:
                            fh.write(json.dumps(ledger_row(rid, t, resolved_kaggle=rng.random() < rates[t])) + "\n")
                    if "END" in lines and not new:
                        return
                    time.sleep(0.01)
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            ln.procs.append(FakeProc(th, tmp_path / rid, ln.candidates))

    class Srv:
        def poll(self):
            return None

        def terminate(self):
            pass

    monkeypatch.setattr(S, "POLL_S", 0.02)
    monkeypatch.setattr(S, "start_lane", start_lane)
    monkeypatch.setattr(S, "start_server", lambda *a, **k: Srv())
    monkeypatch.setattr(S, "start_proxy", lambda *a, **k: Srv())
    monkeypatch.setattr(S, "stop_server", lambda: None)
    monkeypatch.setattr(S, "Host", FakeHost)
    monkeypatch.setattr(rollout, "remove_leftover_sandboxes", lambda *a, **k: 0)


def make_cfg(tmp_path, n_out=40, **samp):
    ids = [f"repo__x-{i}" for i in range(n_out)]
    (tmp_path / "out.ids").write_text("\n".join(ids) + "\n")
    with open(tmp_path / "out.jsonl", "w") as fh:
        for t in ids:
            fh.write(json.dumps({"instance_id": t, "docker_image": f"img/{t}"}) + "\n")
    d = json.loads(json.dumps(BASE))
    d["out_root"] = str(tmp_path / "rl")
    d["sampling"] = {"groups": 6, "outside_tasks": str(tmp_path / "out.ids"), "outside_jsonl": str(tmp_path / "out.jsonl"),
                     "outside_concurrency": 8, "prefetch": 6, "kaggle_frac": 0.5, **samp}
    return C.from_dict(d), ids


def test_step_reaches_the_mixed_target_and_commits_once(monkeypatch, tmp_path):
    cfg, out_ids = make_cfg(tmp_path)
    pool = [f"k{i}" for i in range(6)]
    rates = {**{t: 0.5 for t in pool}, **{t: (0.0 if i % 3 == 0 else 0.4) for i, t in enumerate(out_ids)}}
    sd = cfg.run_dir / "step_0000"
    sd.mkdir(parents=True)
    ledger = cfg.run_dir / "ledger.jsonl"
    FakeHost.images, FakeHost.pulls = set(), []
    simulate(monkeypatch, tmp_path, rates, ledger)
    res = S.run(cfg, tmp_path / "agent", "rl_t_s0000", sd, ledger, "lbl", pool, 0, log=lambda s: None)
    assert len(res["kept"]) == 6
    rows = [json.loads(x) for x in open(ledger)]
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    for t in res["kept"]:                                   # every kept group: 4 tries, mixed
        s = sum(r["resolved_kaggle"] for r in by[t])
        assert len(by[t]) == 4 and 0 < s < 4
    for ln in ("kaggle", "outside"):
        assert (sd / f"rl_t_s0000.{ln}.feed").read_text().split()[-1] == "END"
    st = json.loads((cfg.run_dir / "sampler_state.json").read_text())
    n_out = res["lanes"]["outside"]["launched"]
    assert len(st["outside_used"]) == n_out and st["committed_step"] == 0
    logged = (sd / "rl_t_s0000.launch.log").read_text().split("\n")
    assert len([x for x in logged if x]) == res["lanes"]["kaggle"]["launched"] + n_out
    assert sum(v[0] for v in st["history"].values()) == res["lanes"]["kaggle"]["done"] + res["lanes"]["outside"]["done"]
    assert res["lanes"]["kaggle"]["launched"] <= len(pool)
    assert set(FakeHost.pulls) <= {f"img/{t}" for t in out_ids}
    assert json.loads((sd / "sampled.json").read_text())["kept"] == res["kept"]
    # a resumed phase (same step) must not count the step twice
    S.run(cfg, tmp_path / "agent", "rl_t_s0000", sd, ledger, "lbl", pool, 0, log=lambda s: None)
    st2 = json.loads((cfg.run_dir / "sampler_state.json").read_text())
    assert st2["outside_used"] == st["outside_used"] and st2["history"] == st["history"]


def test_kaggle_only_and_short_when_the_cap_is_hit(monkeypatch, tmp_path):
    d = json.loads(json.dumps(BASE))
    d["out_root"] = str(tmp_path / "rl")
    d["sampling"] = {"groups": 5, "max_groups": 5}
    cfg = C.from_dict(d)
    pool = [f"k{i}" for i in range(8)]
    rates = {t: (0.0 if i < 4 else 0.5) for i, t in enumerate(pool)}
    sd = cfg.run_dir / "step_0000"
    sd.mkdir(parents=True)
    simulate(monkeypatch, tmp_path, rates, cfg.run_dir / "ledger.jsonl", seed=1)
    res = S.run(cfg, tmp_path / "agent", "p", sd, cfg.run_dir / "ledger.jsonl", "lbl", pool, 0, log=lambda s: None)
    assert res["lanes"]["kaggle"]["launched"] == 5 and len(res["kept"]) < 5 and "outside" not in res["lanes"]


def test_sampler_server_is_the_training_rollout_and_records_its_start(monkeypatch, tmp_path):
    """sampler.run starts the step's server with train_rollout=True (processed logprobs in topk_topp mode; lanes and
    sandbox cleanup do not ask for it) and writes sd/rollout_server.json for the batch stamp."""
    d = json.loads(json.dumps(BASE))
    d["out_root"] = str(tmp_path / "rl")
    d["sampling"] = {"groups": 2, "max_groups": 3}
    cfg = C.from_dict(d)
    pool = [f"k{i}" for i in range(4)]
    sd = cfg.run_dir / "step_0000"
    sd.mkdir(parents=True)
    simulate(monkeypatch, tmp_path, {t: 0.5 for t in pool}, cfg.run_dir / "ledger.jsonl", seed=2)
    seen, real = [], rollout.hist_env
    monkeypatch.setattr(rollout, "hist_env", lambda *a, **k: (seen.append(k.get("train_rollout", False)), real(*a, **k))[1])
    S.run(cfg, tmp_path / "agent", "rl_zz_test_s0000", sd, cfg.run_dir / "ledger.jsonl", "lbl", pool, 0,
          log=lambda s: None)
    assert seen.count(True) == 1 and seen[0] is True                  # the server env first, nothing else
    rec = json.loads((sd / rollout.SERVER_RECORD).read_text())
    assert rec["logprobs_mode"] is None and rec["serve_log"].endswith("serve_rl_zz_test_s0000.log")   # fake server


def test_proxy_needs_tito_and_capture_check(tmp_path):
    with pytest.raises(ValueError, match="LOG_PROXY_TITO"):
        S.start_proxy(tmp_path, {"PATH": "/usr/bin"})
    import gzip
    f = tmp_path / "c.jsonl.gz"
    assert S.capture_has_tito(f) is None                          # nothing captured yet
    with gzip.open(f, "wt") as fh:
        fh.write(json.dumps({"utc": 1, "rollout_id": "r/t"}) + "\n")
    assert S.capture_has_tito(f) is False
    with gzip.open(f, "wt") as fh:
        fh.write(json.dumps({"utc": 1, "rollout_id": "r/t", "tito": {"prompt_ids": [1]}}) + "\n")
    assert S.capture_has_tito(f) is True


def test_outside_test_tasks_are_refused():
    test_id = (C.ROOT / "data/outside/test_v1/test_v1_outside.ids").read_text().split()[0]
    with pytest.raises(ValueError, match="test task"):
        S.check_outside_train_only(["repo__x-1", test_id])
    for like in ("encode__httpx-3412", "Colin-b__httpx_auth-93", "MushroomMaula__fastapi_login-1", "psf__requests-1"):
        with pytest.raises(ValueError, match="holdout-like"):
            S.check_outside_train_only(["repo__x-1", like])
    S.check_outside_train_only(["repo__x-1", "dgasmith__opt_einsum-72"])


def test_tasks_from_a_test_repo_are_refused(tmp_path, monkeypatch):
    (tmp_path / "data/outside/test_v3").mkdir(parents=True)
    (tmp_path / "data/outside/test_v3/test_v3_outside.ids").write_text("jlowin__fastmcp-128\n")
    (tmp_path / "data/outside/test_v3/test_v3_kaggle.ids").write_text("rich_2725\n")
    monkeypatch.setattr(S, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="test repo"):
        S.check_outside_train_only(["repo__x-1", "JLowin__FastMCP-9"])     # another task, same repo, any case
    assert S.test_repo_ids(["jlowin__fastmcp-1", "jlowin__fastmcp_extra-1", "rich_1"]) == ["jlowin__fastmcp-1"]
    S.check_outside_train_only(["repo__x-1", "jlowin__fastmcp_extra-1"])   # a different repo with a shared prefix


def test_real_training_inputs_hold_no_test_repo():
    for p in ("training/rl/pools/outside_e2b_pass1.txt", "data/outside/screen_rl_promoted.ids"):
        f = C.ROOT / p
        if f.exists():
            S.check_outside_train_only(S.read_ids(f))


def test_train_only_guard_refuses_to_run_without_the_test_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "ROOT", tmp_path)                 # a box with no data/outside/test_v1
    with pytest.raises(FileNotFoundError, match="test ids"):
        S.check_outside_train_only(["repo__x-1"])


def test_train_only_guard_also_reads_test_v2(tmp_path, monkeypatch):
    (tmp_path / "data/outside/test_v2").mkdir(parents=True)
    (tmp_path / "data/outside/test_v2/x.ids").write_text("repo__only-in-v2-7\n")
    monkeypatch.setattr(S, "ROOT", tmp_path)                    # no test_v1 here: test_v2 alone is enough
    with pytest.raises(ValueError, match="test task"):
        S.check_outside_train_only(["repo__x-1", "repo__only-in-v2-7"])
    S.check_outside_train_only(["repo__x-1"])


# ---------------------------------------------------------------- cancel + retire (2026-11-02)
def test_unpickable_needs_want_done_mixed_launched_before():
    done = lambda g: len(g.rows) >= 4
    gs = [group("a", 0, 2), group("b", 1, 0), group("c", 2, 1), S.Group("hang", "kaggle", 3), group("d", 4, 3)]
    assert [g.task for g in S.unpickable(gs, 2, 2, done)] == ["hang"]      # a, c mixed and launched before it
    gs2 = [group("a", 0, 2), S.Group("hang", "kaggle", 1), group("c", 2, 1), group("d", 3, 3)]
    assert S.unpickable(gs2, 2, 2, done) == []                              # only 1 mixed before it: still pickable
    assert S.unpickable(gs, 3, 2, done) == []                               # target not met


def rcfg(**kw):
    d = json.loads(json.dumps(BASE))
    d["sampling"] = {"groups": 4, "retire_window": 3, **kw}
    return C.from_dict(d).sampling


def test_retire_after_three_high_groups_and_recheck_returns_a_slipping_task():
    s, tasks = rcfg(), {}
    for k, solved in enumerate((7, 8, 7)):                                  # 22 of 24: retired at step 2
        out = S.retire_update(tasks, k, {"t": (8, solved)}, s)
    assert out["retired"] == ["t"] and tasks["t"]["retired_at"] == 2
    assert "t" in S.retired_now(tasks, 3, s) and "t" in S.retired_now(tasks, 11, s)
    assert "t" not in S.retired_now(tasks, 12, s)                           # due a re-check 10 steps later
    out = S.retire_update(tasks, 12, {"t": (8, 8)}, s)                      # still solved: stays retired
    assert out["rechecked"] == ["t"] and out["returned"] == [] and "t" in S.retired_now(tasks, 13, s)
    out = S.retire_update(tasks, 22, {"t": (8, 6)}, s)                      # slipped below 7 of 8: back
    assert out["returned"] == ["t"] and tasks["t"]["retired_at"] is None and tasks["t"]["apps"] == [[22, 8, 6]]
    assert "t" not in S.retired_now(tasks, 23, s)


def test_retire_never_on_noise_or_all_fail():
    s, tasks = rcfg(), {}
    for k, solved in enumerate((6, 7, 4, 6, 7)):                            # fastapi_14303 in run 5
        S.retire_update(tasks, k, {"a": (8, solved)}, s)
    for k in range(12):
        S.retire_update(tasks, k, {"z": (8, 0)}, s)
    assert tasks["a"]["retired_at"] is None and tasks["z"]["retired_at"] is None
    S.retire_update(tasks, 0, {"x": (2, 2)}, s)                             # few valid tries count by valid tries
    S.retire_update(tasks, 1, {"x": (8, 8)}, s)
    S.retire_update(tasks, 2, {"x": (8, 6)}, s)                             # 16 of 18 = 0.89 < 0.9
    assert tasks["x"]["retired_at"] is None


def test_retire_settings_are_validated():
    with pytest.raises(ValueError, match="retire"):
        rcfg(retire_frac=0.0)
    with pytest.raises(ValueError, match="retire"):
        rcfg(retire_recheck_every=0)


def test_step_cancels_a_hung_group_that_cannot_be_kept(monkeypatch, tmp_path):
    """Kaggle-only step, 2 groups wanted: the first two launched are mixed, the third hangs. The step must end
    without it, keep the same two groups waiting would keep, and remove the leftover sandboxes."""
    d = json.loads(json.dumps(BASE))
    d["out_root"] = str(tmp_path / "rl")
    d["sampling"] = {"groups": 2, "max_groups": 20}
    cfg = C.from_dict(d)
    pool = [f"k{i}" for i in range(8)]
    sd = cfg.run_dir / "step_0000"
    sd.mkdir(parents=True)
    ledger = cfg.run_dir / "ledger.jsonl"
    lock, stop = threading.Lock(), threading.Event()
    removed = []

    def start_lane(cfg_, agent_dir, ln, ledger_path, label, prefix):
        for j, rid in enumerate(ln.run_ids):
            def runner(rid=rid, j=j):
                seen = []
                while not stop.is_set():
                    lines = ln.feed.read_text().split() if ln.feed.exists() else []
                    for t in [t for t in lines if t not in seen and t != "END"]:
                        seen.append(t)
                        idx = lines.index(t)
                        if idx == 2:                              # the third group launched hangs
                            stop.wait(30)
                            return
                        solved = (j < 2) if idx < 2 else False     # first two: 2 of 4 solved; rest all-fail
                        time.sleep(0.01)
                        with lock, open(ledger_path, "a") as fh:
                            fh.write(json.dumps(ledger_row(rid, t, resolved_kaggle=solved)) + "\n")
                    if "END" in lines and len(seen) >= len([x for x in lines if x != "END"]):
                        return
                    time.sleep(0.01)
            th = threading.Thread(target=runner, daemon=True)
            th.start()
            fp = FakeProc(th, tmp_path / rid, ln.candidates)
            fp.terminate = stop.set
            ln.procs.append(fp)

    class Srv:
        def poll(self):
            return None

        def terminate(self):
            pass

    monkeypatch.setattr(S, "POLL_S", 0.02)
    monkeypatch.setattr(S, "start_lane", start_lane)
    monkeypatch.setattr(S, "start_server", lambda *a, **k: Srv())
    monkeypatch.setattr(S, "start_proxy", lambda *a, **k: Srv())
    monkeypatch.setattr(S, "stop_server", lambda: None)
    monkeypatch.setattr(rollout, "remove_leftover_sandboxes", lambda ids, env, **k: removed.append(list(ids)) or 0)
    t0 = time.time()
    res = S.run(cfg, tmp_path / "agent", "p", sd, ledger, "lbl", pool, 0, log=lambda s: None)
    assert time.time() - t0 < 10                                          # did not wait the 30 s hang
    launched = [x for x in (sd / "p.kaggle.feed").read_text().split() if x != "END"]
    assert res["kept"] == launched[:2]
    assert res["cancelled"] == launched[2:] and len(launched) >= 3     # the hung group + any queued behind it
    assert removed and removed[-1] == [f"p_k{j}" for j in range(1, 5)]


@pytest.mark.parametrize("step,launched_ok", [(5, False), (12, True)])
def test_step_leaves_retired_tasks_out_until_their_recheck(monkeypatch, tmp_path, step, launched_ok):
    d = json.loads(json.dumps(BASE))
    d["out_root"] = str(tmp_path / "rl")
    d["sampling"] = {"groups": 2, "max_groups": 8, "retire_window": 3}
    cfg = C.from_dict(d)
    pool = [f"k{i}" for i in range(6)]
    cfg.run_dir.mkdir(parents=True)
    (cfg.run_dir / "sampler_state.json").write_text(json.dumps(
        {"tasks": {"k3": {"apps": [[0, 8, 8], [1, 8, 8], [2, 8, 8]], "retired_at": 2, "rechecked_at": None}}}))
    sd = cfg.run_dir / f"step_{step:04d}"
    sd.mkdir(parents=True)
    ledger = cfg.run_dir / "ledger.jsonl"
    simulate(monkeypatch, tmp_path, {t: 0.5 for t in pool}, ledger, seed=3)
    res = S.run(cfg, tmp_path / "agent", f"p{step}", sd, ledger, "lbl", pool, step, log=lambda s: None)
    plan = json.loads((sd / "sampler_plan.json").read_text())["kaggle"]
    assert ("k3" in plan) == launched_ok and (res["retired_out"] == ([] if launched_ok else ["k3"]))
    st = json.loads((cfg.run_dir / "sampler_state.json").read_text())
    if launched_ok and "k3" in [x for x in (sd / f"p{step}.kaggle.feed").read_text().split()]:
        assert st["tasks"]["k3"]["rechecked_at"] == step                  # the re-check was recorded


def test_train_only_guard_reads_every_test_version():
    for v in ("test_v1", "test_v2", "test_v3"):
        f = sorted((C.ROOT / "data/outside" / v).glob("*outside.ids"))
        if not f:
            continue
        t = f[0].read_text().split()[-1]
        with pytest.raises(ValueError, match="test task"):
            S.check_outside_train_only(["repo__x-1", t])
