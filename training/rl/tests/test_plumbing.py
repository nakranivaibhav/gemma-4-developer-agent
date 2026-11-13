"""config, publish, rollout command building, GPU sharing, and the loop's resume logic (stubbed phases)."""
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from training.rl import config as C, gpu, loop as L, publish, rollout
from training.rl.tests.conftest import ROOT

BASE = {"name": "t", "init_adapter": "runs/sft/e2b_v1/adapter", "base_agent": "agents/r09_e2b_8tool_sft",
        "rollout": {"tasks": "fastapi_14463", "tries": 4, "concurrency": 8}}


@pytest.fixture(autouse=True)
def _pre_test_v4_kaggle_pool(request, monkeypatch):
    """The loop fixtures train on fastapi_14463 (tune), a Kaggle TEST task since test_v4 (2026-11-06), which
    rollout.check_train_only now refuses. These tests check the loop's plumbing, not that guard, so here the Kaggle
    test-id set is empty; the test_train_only_guard* tests read the real data/outside/test_v*/*_kaggle.ids."""
    if not request.node.name.startswith("test_train_only_guard"):
        from training.rl import sampler
        monkeypatch.setattr(sampler, "kaggle_test_ids", lambda: set())


def cfg(**over):
    d = json.loads(json.dumps(BASE))
    for k, v in over.items():
        d[k] = {**d.get(k, {}), **v} if isinstance(v, dict) else v
    return C.from_dict(d)


# ---------------------------------------------------------------- config
def test_config_defaults_and_temperature_from_agent():
    c = cfg()
    assert c.algo.adv_estimator == "rloo" and c.algo.loss_agg_mode == "seq-mean-token-sum-norm"
    assert c.temperature == 0.7


@pytest.mark.parametrize("bad", [{"typo": 1}, {"algo": {"lr": 1}}, {"rollout": {"tasks": "x", "triez": 2}}])
def test_unknown_keys_fail(bad):
    d = {**BASE, **bad} if "rollout" not in bad else {**BASE, **bad}
    with pytest.raises(ValueError, match="unknown"):
        C.from_dict(d)


@pytest.mark.parametrize("over", [{"rollout": {"tries": 1}}, {"rollout": {"concurrency": 10}},
                                  {"algo": {"adv_estimator": "gae"}}, {"algo": {"loss_agg_mode": "seq-mean-token-mean"}},
                                  {"algo": {"ppo_epochs": 0}}, {"optim": {"lr": 0}},
                                  {"algo": {"use_kl_loss": True, "kl_coef": -0.1}},
                                  {"algo": {"use_kl_loss": True, "kl_type": "full"}},
                                  {"algo": {"use_kl_loss": True, "kl_ref": "sft"}}])
def test_validation(over):
    with pytest.raises(ValueError):
        cfg(**over)


def test_load_with_overrides_and_dump_round_trip(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(BASE))
    c = C.load(p, ["algo.loss_scale_factor=2048", "optim.betas=[0.9, 0.99]"])
    assert c.algo.loss_scale_factor == 2048 and c.optim.betas == (0.9, 0.99)
    p2 = tmp_path / "d.yaml"
    p2.write_text(yaml.safe_dump(c.to_dict()))
    assert C.load(p2) == c


# ---------------------------------------------------------------- publish
def fake_adapter(d: Path, payload=b"weights"):
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text("{}")
    (d / "adapter_model.safetensors").write_bytes(payload)
    return d


def fake_agent(d: Path):
    (d / "prompts").mkdir(parents=True)
    (d / "agent.yaml").write_text("name: x\nadapter: main_lora\n")
    (d / "prompts" / "system.md").write_text("hi")
    fake_adapter(d / "adapters" / "main_lora", b"OLD")
    return d


def test_make_agent_replaces_adapter_and_returns_its_sha(tmp_path):
    base, ad = fake_agent(tmp_path / "base"), fake_adapter(tmp_path / "ad", b"NEW")
    sha = publish.make_agent(base, ad, tmp_path / "out")
    lora = tmp_path / "out" / "adapters" / "main_lora"
    assert (lora / "adapter_model.safetensors").read_bytes() == b"NEW"
    assert sha == publish.sha16(ad / "adapter_model.safetensors")
    assert (tmp_path / "out" / "prompts" / "system.md").read_text() == "hi"
    assert sorted(p.name for p in lora.iterdir()) == sorted(publish.ADAPTER_FILES)
    assert publish.make_agent(base, ad, tmp_path / "out") == sha          # idempotent
    assert not (tmp_path / "out.tmp").exists()


def test_make_agent_missing_files(tmp_path):
    base = fake_agent(tmp_path / "base")
    (tmp_path / "ad").mkdir()
    with pytest.raises(FileNotFoundError):
        publish.make_agent(base, tmp_path / "ad", tmp_path / "out")


def test_sha16_matches_run_tasks_pin():
    # the ledger pin of tito_smoke1 (agents/r09_e2b_8tool_sft) is 67ea0f492938acfc
    p = ROOT / "agents/r09_e2b_8tool_sft/adapters/main_lora/adapter_model.safetensors"
    if not p.exists():
        pytest.skip("adapter not present")
    assert publish.sha16(p) == "67ea0f492938acfc"


# ---------------------------------------------------------------- rollout
class FakeRunner:
    """Records commands; each hist.sh call writes `per_call` ledger rows."""

    def __init__(self, ledger, run_ids, tasks, per_call):
        self.calls, self.ledger, self.rows, self.per_call = [], ledger, [(r, t) for r in run_ids for t in tasks], per_call

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw.get("env", {})))
        if cmd[0] == "bash":
            with open(self.ledger, "a") as fh:
                for r, t in self.rows[:self.per_call]:
                    fh.write(json.dumps({"run_id": r, "id": t}) + "\n")
            self.rows = self.rows[self.per_call:]
        return subprocess.CompletedProcess(cmd, 0, stdout="")


def test_rollout_env_command_and_resume(tmp_path):
    c = cfg(rollout={"spec": "", "docker_host": "unix:///tmp/x.sock", "concurrency": 64})
    ids = ["a", "b", "c"]
    run_ids = [f"pre_p{k}" for k in range(1, 5)]
    fr = FakeRunner(tmp_path / "l.jsonl", run_ids, ids, per_call=7)          # 12 expected: needs 2 attempts
    rr = rollout.run(c, tmp_path / "agent", "pre", ids, 4, tmp_path / "l.jsonl", tmp_path / "t.tasks", "lbl",
                     runner=fr)
    hist = [x for x in fr.calls if x[0][0] == "bash"]
    assert len(hist) == 2 and rr.run_ids == run_ids and rr.expected == 12
    cmd, env = hist[0]
    assert cmd[1:] == ["kits/swe-agent/experiments/hist.sh", str(tmp_path / "agent"), "pre", str(tmp_path / "t.tasks"),
                       "4", "12"]                                            # total capped at expected, multiple of 4
    assert env["LOG_PROXY_TITO"] == "1" and env["ROLLOUT_TAG"] == "1" and env["SPEC"] == ""
    assert env["DOCKER_HOST"] == "unix:///tmp/x.sock" and env["SERVE_AGENT"] == str(tmp_path / "agent")
    assert env["LEDGER"] == str(tmp_path / "l.jsonl") and env["SAMPLE_TAG"] == "p"
    assert (tmp_path / "t.tasks").read_text().split() == ids
    assert any(x[0][:2] == ["docker", "ps"] for x in fr.calls)               # leftover sandboxes checked


def test_rollout_skips_when_complete_and_ngram_unsets_spec(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEC", "stale")
    c = cfg(rollout={"spec": "ngram"})
    assert "SPEC" not in rollout.hist_env(c, tmp_path, tmp_path / "l", "x")
    fr = FakeRunner(tmp_path / "l.jsonl", ["pre_p1", "pre_p2", "pre_p3", "pre_p4"], ["a"], per_call=4)
    rollout.run(c, tmp_path, "pre", ["a"], 4, tmp_path / "l.jsonl", tmp_path / "t", "x", runner=fr)
    n = len(fr.calls)
    rollout.run(c, tmp_path, "pre", ["a"], 4, tmp_path / "l.jsonl", tmp_path / "t", "x", runner=fr)
    assert len(fr.calls) == n                                                # nothing re-run


def test_train_only_guard():
    import sys
    sys.path.insert(0, str(ROOT / "kits/swe-agent/run"))
    import manifest
    split = {r["id"]: r["split"] for r in manifest.rows()}
    hold = next(t for t, s in split.items() if s == "holdout")
    tune = next(t for t, s in split.items() if s == "tune")
    rollout.check_train_only([])                                             # an empty pool passes
    with pytest.raises(ValueError, match="Kaggle test task"):                # test_v4: every tune task is test
        rollout.check_train_only([tune])
    with pytest.raises(ValueError, match="tune tasks only"):
        rollout.check_train_only([tune, hold])


def test_train_only_guard_reads_every_kaggle_test_file(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "kits/swe-agent/run"))
    import manifest
    from training.rl import sampler
    tune = next(r["id"] for r in manifest.rows() if r["split"] == "tune")
    monkeypatch.setattr(sampler, "ROOT", tmp_path)                           # a box with no test ids at all
    with pytest.raises(FileNotFoundError, match="Kaggle test ids"):
        rollout.check_train_only([tune])
    rollout.check_train_only([])                                             # nothing to check: passes
    (tmp_path / "data/outside/test_v9").mkdir(parents=True)
    (tmp_path / "data/outside/test_v9/test_v9_kaggle.ids").write_text("other_1\n")
    (tmp_path / "data/outside/test_v9/test_v9_outside.ids").write_text(tune + "\n")   # not a Kaggle ids file
    rollout.check_train_only([tune])
    (tmp_path / "data/outside/test_v9/test_v9_kaggle.ids").write_text("other_1\n" + tune + "\n")
    with pytest.raises(ValueError, match="1 Kaggle test task"):
        rollout.check_train_only([tune])


# ---------------------------------------------------------------- gpu sharing
def test_wait_free_needs_two_quiet_checks():
    seq = iter([(True, 30000), (False, 1000), (False, 30000), (True, 30000), (False, 30000), (False, 30000)])
    state = {}

    def nxt():
        state["v"] = next(seq)

    logs = []
    gpu.wait_free(28000, poll_s=0, log=logs.append, running=lambda: (nxt(), state["v"][0])[1],
                  free=lambda: state["v"][1], sleep=lambda s: None)
    assert len(logs) == 5                       # quiet at polls 5 and 6: returns on the 6th, logs polls 1-5


def test_hold_is_removed_only_if_ours(tmp_path, monkeypatch):
    h = tmp_path / "hold"
    monkeypatch.setattr(gpu, "HOLD", h)
    with gpu.hold():
        assert h.exists()
    assert not h.exists()
    h.write_text("someone else")
    with gpu.hold():
        pass
    assert h.read_text() == "someone else"


# ---------------------------------------------------------------- loop
def stub_loop(tmp_path, fail=None, **over):
    c = cfg(out_root=str(tmp_path), steps=3, **{"eval": {"every": 2}, **over})
    calls = []

    def mk(phase):
        def f(k, sd):
            calls.append((k, phase))
            if fail and fail.pop((k, phase), None):
                raise RuntimeError(f"boom {k} {phase}")
            if phase == "train":
                fake_adapter(sd / "adapter_out", f"v{k + 1}".encode())
            return {"ok": phase}
        return f

    lp = L.Loop(c, log=lambda s: None, impl={p: mk(p) for p in L.PHASES})
    lp.prepare()
    return lp, calls


def test_loop_runs_phases_in_order_with_eval_schedule(tmp_path):
    lp, calls = stub_loop(tmp_path)
    assert lp.run() == 3
    assert calls == [(0, "agent"), (0, "eval"), (0, "rollout"), (0, "batch"), (0, "train"),
                     (1, "agent"), (1, "rollout"), (1, "batch"), (1, "train"),
                     (2, "agent"), (2, "eval"), (2, "rollout"), (2, "batch"), (2, "train")]
    m = [json.loads(line) for line in open(lp.dir / "metrics.jsonl")]
    assert [x["step"] for x in m] == [0, 1, 2]
    assert lp.policy_in(2) == lp.step_dir(1) / "adapter_out"
    assert lp.policy_in(0) == ROOT / "runs/sft/e2b_v1/adapter"


def test_loop_resumes_at_the_failed_phase(tmp_path):
    lp, calls = stub_loop(tmp_path, fail={(1, "batch"): True})
    with pytest.raises(RuntimeError):
        lp.run()
    calls.clear()
    lp.run()
    assert calls[:3] == [(1, "batch"), (1, "train"), (2, "agent")]      # step 0 and step 1's agent/rollout not redone


def test_loop_stop_file_and_max_steps(tmp_path):
    lp, calls = stub_loop(tmp_path)
    assert lp.run(max_steps=1) == 1
    (lp.dir / "STOP").write_text("")
    assert lp.run() == 0


def test_loop_refuses_changed_config(tmp_path):
    lp, _ = stub_loop(tmp_path)
    lp2 = L.Loop(cfg(out_root=str(tmp_path), steps=4, eval={"every": 2}), log=lambda s: None)
    with pytest.raises(SystemExit):
        lp2.prepare()
    lp2.prepare(force=True)


def test_train_without_signal_carries_the_policy_over(tmp_path):
    lp, _ = stub_loop(tmp_path)
    sd = lp.step_dir(1)
    sd.mkdir(parents=True)
    fake_adapter(lp.step_dir(0) / "adapter_out", b"v1")
    (lp.step_dir(0) / "optim.pt").write_bytes(b"opt")
    (sd / "batch.done").write_text(json.dumps({"segments": 0}))
    out = L.Loop._train(lp, 1, sd)
    assert out["skipped"] == "no_signal"
    assert (sd / "adapter_out" / "adapter_model.safetensors").read_bytes() == b"v1"
    assert (sd / "optim.pt").read_bytes() == b"opt"


# ---------------------------------------------------------------- pool, scan, two-part eval, final eval (2026-10-29)
def test_prepare_writes_pool_from_rollout_tasks_once(tmp_path):
    lp, _ = stub_loop(tmp_path)
    assert lp.pool() == ["fastapi_14463"]
    lp.pool_file.write_text("fastapi_14463\nfastapi_14303\n")
    lp.prepare()                                                             # a resume keeps the grown pool
    assert lp.pool() == ["fastapi_14463", "fastapi_14303"]


def test_scan_runs_on_its_schedule_and_final_eval_after_the_last_step(tmp_path):
    lp, calls = stub_loop(tmp_path, eval={"every": 0, "final": True}, scan={"every": 2, "tasks": "fastapi_14303"})
    assert lp.run() == 3
    assert [c for c in calls if c[1] in ("scan", "eval")] == [(2, "scan"), (3, "eval")]
    assert calls[-2:] == [(3, "agent"), (3, "eval")]                         # final policy = step 2's adapter_out
    assert lp.policy_in(3) == lp.step_dir(2) / "adapter_out"
    m = [json.loads(line) for line in open(lp.dir / "metrics.jsonl")]
    assert m[-1]["step"] == 3 and m[-1]["final"] is True
    calls.clear()
    assert lp.run() == 0 and calls == []                                     # all done: nothing re-run


def test_no_final_eval_when_stopped_early(tmp_path):
    lp, calls = stub_loop(tmp_path, eval={"every": 0, "final": True})
    lp.run(max_steps=2)
    assert not any(c[0] == 3 for c in calls)


def scored_rows(run_id, solved: dict):
    return [{"run_id": run_id, "id": t, "resolved_kaggle": s, "resolved": s} for t, s in solved.items()]


def fake_rollout_tasks(lp, results: dict):
    """_rollout_tasks stub: writes the given ledger rows for prefix_p1 and records the calls."""
    seen = []

    def f(prefix, sd, ids, tries, label, extra_env=None):
        seen.append((prefix, list(ids), tries, extra_env))
        with open(lp.ledger, "a") as fh:
            for r in scored_rows(f"{prefix}_p1", {t: results.get(t, False) for t in ids}):
                fh.write(json.dumps(r) + "\n")
        return rollout.RolloutRun(prefix, [f"{prefix}_p1"], Path("/dev/null"), lp.ledger, len(ids) * tries)
    return f, seen


def test_scan_adds_solved_tasks_to_the_pool(tmp_path):
    lp, _ = stub_loop(tmp_path, scan={"every": 2, "tasks": "fastapi_14463+fastapi_14303+fastapi_14301"})
    lp._rollout_tasks, seen = fake_rollout_tasks(lp, {"fastapi_14301": True})
    sd = lp.step_dir(2)
    sd.mkdir(parents=True)
    out = L.Loop._scan(lp, 2, sd)
    assert seen[0][1] == ["fastapi_14303", "fastapi_14301"]                 # pool tasks are not scanned
    assert out["added"] == ["fastapi_14301"] and out["pool_size"] == 2
    assert lp.pool() == ["fastapi_14463", "fastapi_14301"]
    assert (sd / "pool_after_scan.txt").read_text().split() == lp.pool()


def test_scan_refuses_holdout_tasks(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "kits/swe-agent/run"))
    import manifest
    hold = next(r["id"] for r in manifest.rows() if r["split"] == "holdout")
    lp, _ = stub_loop(tmp_path, scan={"every": 2, "tasks": hold})
    lp._rollout_tasks, _ = fake_rollout_tasks(lp, {})
    sd = lp.step_dir(2)
    sd.mkdir(parents=True)
    with pytest.raises(ValueError, match="tune tasks only"):
        L.Loop._scan(lp, 2, sd)


def test_eval_runs_kaggle_then_outside_part_with_vm_env(tmp_path):
    ids = tmp_path / "o.ids"
    ids.write_text("ext__a-1\next__b-2\n")
    ev = {"every": 0, "final": True, "tasks": "fastapi_14463", "tries": 2, "outside_tasks": str(ids),
          "outside_jsonl": "data/outside/x.jsonl", "outside_docker_host": "unix:///tmp/vm.sock"}
    lp, _ = stub_loop(tmp_path, eval=ev)
    lp._rollout_tasks, seen = fake_rollout_tasks(lp, {"fastapi_14463": True, "ext__b-2": True})
    out = L.Loop._eval(lp, 3, lp.step_dir(3))
    assert [s[0] for s in seen] == ["rl_t_e0003", "rl_t_f0003"] and seen[0][3] is None
    env = seen[1][3]
    assert env["DOCKER_HOST"] == "unix:///tmp/vm.sock" and env["TASKS_JSONL"].endswith("data/outside/x.jsonl")
    assert env["OUTSIDE_REMOTE"] == "revideo"
    assert out["parts"]["kaggle"]["solved_in_clock"] == 1 and out["parts"]["outside"]["solved_in_clock"] == 1
    assert out["tries"] == 3 and out["rate"] == round(2 / 3, 4)


@pytest.mark.parametrize("over", [{"eval": {"outside_tasks": "x.ids"}},
                                  {"eval": {"outside_tasks": "x.ids", "outside_jsonl": "y.jsonl"}},
                                  {"scan": {"every": 5}}])
def test_eval_outside_and_scan_validation(over):
    with pytest.raises(ValueError):
        cfg(**over)


def test_eval_kaggle_lane_reads_repaired_rows_only_when_set(tmp_path):
    ev = {"every": 0, "tasks": "fastapi_14463", "tries": 1, "kaggle_jsonl": "data/outside/test_v2/test_v2_kaggle.jsonl"}
    lp, _ = stub_loop(tmp_path, eval=ev)
    lp._rollout_tasks, seen = fake_rollout_tasks(lp, {})
    L.Loop._eval(lp, 1, lp.step_dir(1))
    assert seen[0][3] == {"TASKS_JSONL": str(ROOT / "data/outside/test_v2/test_v2_kaggle.jsonl")}
    lp2, _ = stub_loop(tmp_path / "b", eval={"every": 0, "tasks": "fastapi_14463", "tries": 1})
    lp2._rollout_tasks, seen2 = fake_rollout_tasks(lp2, {})
    L.Loop._eval(lp2, 1, lp2.step_dir(1))
    assert seen2[0][3] is None                                  # default: run_tasks.py reads data/tasks.jsonl


def test_eval_kaggle_jsonl_must_exist():
    with pytest.raises(ValueError, match="kaggle_jsonl"):
        cfg(eval={"kaggle_jsonl": "data/outside/test_v2/nope.jsonl"})
