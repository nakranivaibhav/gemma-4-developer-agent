"""sampling.order sorted + retire on both lanes (run 7, 2026-11-04): the pure pieces, the shuffle defaults kept as they
were, then several whole simulated steps (training/rl/tests/test_sampler.py's simulated runners and Docker host), then
a dry run of the real run-7 inputs. No GPU, no Docker."""
import json
import random

import pytest

from training.rl import config as C, sampler as S
from training.rl.tests.test_sampler import BASE, FakeHost, make_cfg, simulate


def scfg(**samp):
    d = json.loads(json.dumps(BASE))
    d["sampling"] = {"groups": 2, **samp}
    return C.from_dict(d).sampling


def write_labels(path, labels: dict):
    path.write_text("id,difficulty\n" + "".join(f"{t},{v}\n" for t, v in labels.items()))
    return str(path)


# ---------------------------------------------------------------- pure pieces
def test_sorted_order_is_label_then_known_before_extra_then_a_stable_hash():
    labels = {"a": 2, "b": 1, "c": 1, "d": 1, "e": 3}
    got = S.sorted_order(["a", "b", "c", "d", "e"], labels, 0, extra={"c"})
    assert got[-2:] == ["a", "e"] and got[2] == "c"           # label 1 known (b, d), then label-1 extra c, then 2, 3
    assert set(got[:2]) == {"b", "d"}
    # the tie-break of a task does not depend on what else is in the list
    big = [f"t{i}" for i in range(200)]
    lab = {t: 1 for t in big}
    full = S.sorted_order(big, lab, 0)
    some = random.Random(1).sample(big, 50)
    assert S.sorted_order(some, lab, 0) == [t for t in full if t in set(some)]
    assert S.sorted_order(big, lab, 1) != full                # the seed matters
    assert S.sorted_order(big[::-1], lab, 0) == full          # the input order does not
    assert S.sorted_order(["b", "b", "c"], labels, 0) == S.sorted_order(["b", "c"], labels, 0)   # no duplicates


def test_sorted_order_refuses_an_unlabelled_task():
    with pytest.raises(ValueError, match="no difficulty label"):
        S.sorted_order(["a", "zz"], {"a": 1}, 0)


def test_difficulty_labels_merge_csvs_and_skip_blank_labels(tmp_path):
    f1 = write_labels(tmp_path / "a.csv", {"k1": 1, "k2": 4})
    (tmp_path / "b.csv").write_text("id,repo,difficulty\nrepo__x-1,repo,2\nrepo__x-2,repo,\n")
    assert S.difficulty_labels([f1, str(tmp_path / "b.csv")]) == {"k1": 1, "k2": 4, "repo__x-1": 2}


def test_new_settings_are_validated():
    with pytest.raises(ValueError, match="order"):
        scfg(order="random")
    with pytest.raises(ValueError, match="retire_lanes"):
        scfg(retire_lanes=["kaggle", "elsewhere"])
    with pytest.raises(ValueError, match="needs sampling.order: sorted"):
        scfg(retire_lanes=["kaggle", "outside"])              # the shuffled deck would run dry
    with pytest.raises(ValueError, match="needs sampling.difficulty"):
        scfg(order="sorted")
    with pytest.raises(ValueError, match="outside_extra"):
        scfg(outside_extra="x.ids", difficulty=["a.csv"], order="sorted")       # no outside_tasks
    s = scfg(order="sorted", difficulty=["a.csv"], retire_lanes=["kaggle", "outside"])
    assert s.retire_lanes == ("kaggle", "outside") and s.difficulty == ("a.csv",)


def test_defaults_keep_run_6_behaviour(tmp_path):
    s = scfg()
    assert s.order == "shuffle" and s.retire_lanes == ("kaggle",) and s.outside_extra is None
    cfg, out_ids = make_cfg(tmp_path, retire_window=3)
    pool = [f"k{i}" for i in range(10)]
    st = S.State(tmp_path / "s.json")
    st.d["tasks"] = {"k3": {"apps": [[0, 8, 8]] * 3, "retired_at": 2, "rechecked_at": None},
                     out_ids[0]: {"apps": [[0, 8, 8]] * 3, "retired_at": 2, "rechecked_at": None}}
    kq, oq = S.lane_orders(cfg, pool, st, 5)
    want = list(pool)
    random.Random(5).shuffle(want)                            # the pre-change code: Random(step).shuffle
    assert kq == [t for t in want if t != "k3"]
    assert oq == S.State(tmp_path / "t.json").outside_order(out_ids)   # the deck, the outside retiree still in it


def test_frozen_outside_list_ignores_later_promotions(tmp_path):
    ids = [f"repo__x-{i}" for i in range(6)]
    (tmp_path / "known.ids").write_text("\n".join(ids[:3]) + "\n")
    (tmp_path / "extra.ids").write_text("\n".join(ids) + "\n")       # overlaps the known ones: they stay known
    prom = tmp_path / "prom.ids"
    prom.write_text(ids[4] + "\n")
    d = json.loads(json.dumps(BASE))
    d["sampling"] = {"groups": 2, "order": "sorted", "outside_tasks": str(tmp_path / "known.ids"),
                     "outside_jsonl": "x.jsonl", "outside_concurrency": 8, "outside_promoted": str(prom), "outside_extra": str(tmp_path / "extra.ids"),
                     "difficulty": [write_labels(tmp_path / "l.csv", {t: 1 for t in ids})]}
    s = C.from_dict(d).sampling
    st = S.State(tmp_path / "s.json")
    first = st.sorted_outside(s, S.difficulty_labels(s.difficulty))
    assert sorted(first) == sorted(ids) and st.d["sorted_outside_known"] == 4
    assert set(first[:4]) == {ids[0], ids[1], ids[2], ids[4]}        # known (incl. the promotion) before extra
    prom.write_text(ids[4] + "\n" + ids[5] + "\n")                    # a later promotion
    st.save()
    assert S.State(tmp_path / "s.json").sorted_outside(s, {}) == first


# ---------------------------------------------------------------- whole simulated steps
def sorted_cfg(tmp_path, n_out=40, **samp):
    out = [f"repo__x-{i}" for i in range(n_out)]
    pool = [f"k{i}" for i in range(8)]
    lab = {**{t: (1 if i < 10 else 2 if i < 25 else 3) for i, t in enumerate(out)},
           **{t: (1 if i < 4 else 2) for i, t in enumerate(pool)}}
    labels = write_labels(tmp_path / "labels.csv", lab)
    cfg, _ = make_cfg(tmp_path, n_out, order="sorted", difficulty=[labels], retire_window=3, retire_recheck_every=3,
                      retire_lanes=["kaggle", "outside"], max_groups=40, **samp)
    return cfg, out, pool


def run_step(cfg, tmp_path, pool, k, ledger):
    sd = cfg.run_dir / f"step_{k:04d}"
    sd.mkdir(parents=True, exist_ok=True)
    return S.run(cfg, tmp_path / "agent", f"rl_t_s{k:04d}", sd, ledger, "lbl", pool, k, log=lambda s: None), sd


def finished(res, lane):
    """Tasks of a lane whose group finished (all tries in): only those feed the retire rule; a group cancelled at the
    close (cancel_unpickable) never finishes and does not count."""
    return {t for ln, t, n, k, rows in res["groups"] if ln == lane and rows >= 4}


def feed(sd, k, lane):
    return [t for t in (sd / f"rl_t_s{k:04d}.{lane}.feed").read_text().split() if t != "END"]


def test_sorted_steps_launch_from_the_top_retire_both_lanes_and_recheck(monkeypatch, tmp_path):
    """8 steps. Outside: the label-1 tasks repo__x-0..9 always pass except x-2 (mixed); Kaggle: k0..k3 label 1, k1 always
    passes. Always-passing tasks launched in 3 straight steps retire, leave both lanes' queues, come back for one re-check
    group 3 steps later, stay retired while still passing and return once they slip (x-0 set to 0.0 at the re-check)."""
    cfg, out, pool = sorted_cfg(tmp_path)
    rates = {**{t: 0.5 for t in pool}, "k1": 1.0, **{t: (1.0 if i < 10 else 0.5) for i, t in enumerate(out)},
             out[2]: 0.5, out[30]: 0.0}
    ledger = cfg.run_dir / "ledger.jsonl"
    FakeHost.images, FakeHost.pulls = set(), []
    simulate(monkeypatch, tmp_path, rates, ledger, seed=7)
    labels = S.difficulty_labels(cfg.sampling.difficulty)
    full_out = S.sorted_order(out, labels, 0)
    full_k = S.sorted_order(pool, labels, 0)
    hist = []
    for k in range(8):
        if k == 5:
            rates[out[0]] = 0.0                               # x-0 slips before its re-check
        res, sd = run_step(cfg, tmp_path, pool, k, ledger)
        plan = json.loads((sd / "sampler_plan.json").read_text())
        st = json.loads((cfg.run_dir / "sampler_state.json").read_text())
        hist.append((plan, res, st))
        # the plan is the full sorted list minus what is retired and not due
        assert plan["outside"] == [t for t in full_out if t in set(plan["outside"])]
        assert plan["kaggle"] == [t for t in full_k if t in set(plan["kaggle"])]
        # launches come from the top: every launched task is within the first launched + prefetch of the plan
        for lane, q in (("outside", plan["outside"]), ("kaggle", plan["kaggle"])):
            got = feed(sd, k, lane)
            assert set(got) <= set(q[:len(got) + cfg.sampling.prefetch]), (k, lane, got)
        assert "outside_used" not in st                       # no deck in sorted mode
        assert res["order"] == "sorted" and res["depth"]["outside"]["list"] == len(out)
        assert len(res["groups"]) == res["lanes"]["kaggle"]["launched"] + res["lanes"]["outside"]["launched"]
    tasks = hist[-1][2]["tasks"]
    # every always-passing outside task launched in steps 0, 1, 2 retired at step 2
    first3 = [finished(hist[k][1], "outside") for k in range(3)]
    ret2 = {t for t in out[:10] if t != out[2] and all(t in f for f in first3)}
    assert ret2 and all(t in hist[2][1]["retire"]["retired"] for t in ret2)
    assert out[2] not in hist[2][1]["retire"]["retired"]                 # mixed: never retires
    assert all(d["retired_at"] is None for t, d in tasks.items() if rates[t] == 0.0 and t != out[0])   # all-fail never
    # retired at 2: out of the plans of steps 3 and 4, back in at the re-check step 5
    for t in ret2:
        assert t not in hist[3][0]["outside"] and t not in hist[4][0]["outside"] and t in hist[5][0]["outside"]
    # the Kaggle lane follows the same rule
    k_first3 = [finished(hist[k][1], "kaggle") for k in range(3)]
    assert all("k1" in f for f in k_first3)                  # 6 of 6 seeds (2026-11-04): k1 is near the top
    assert "k1" in hist[2][1]["retire"]["retired"] and "k1" not in hist[3][0]["kaggle"] and "k1" in hist[5][0]["kaggle"]
    # x-0 slipped: its re-check group at step 5 sends it back to the pool with fresh history
    assert out[0] in ret2 and out[0] in finished(hist[5][1], "outside")
    assert out[0] in hist[5][1]["retire"]["returned"] and tasks[out[0]]["retired_at"] is None
    assert tasks[out[0]]["apps"][0][0] == 5 and out[0] in hist[6][0]["outside"]
    # a still-passing task re-checked at 5 stays retired, out again at 6
    stay = [t for t in ret2 if t != out[0] and t in finished(hist[5][1], "outside")]
    for t in stay:
        assert t in hist[5][1]["retire"]["rechecked"] and t not in hist[6][0]["outside"]
    assert stay                                                # a re-check that kept a task retired


def test_sorted_resume_does_not_count_a_step_twice(monkeypatch, tmp_path):
    cfg, out, pool = sorted_cfg(tmp_path)
    rates = {**{t: 0.5 for t in pool}, **{t: 1.0 for t in out[:10]}, **{t: 0.5 for t in out[10:]}}
    ledger = cfg.run_dir / "ledger.jsonl"
    FakeHost.images, FakeHost.pulls = set(), []
    simulate(monkeypatch, tmp_path, rates, ledger, seed=2)
    run_step(cfg, tmp_path, pool, 0, ledger)
    st = json.loads((cfg.run_dir / "sampler_state.json").read_text())
    run_step(cfg, tmp_path, pool, 0, ledger)                  # the same step again (a resumed phase)
    st2 = json.loads((cfg.run_dir / "sampler_state.json").read_text())
    assert st2["tasks"] == st["tasks"] and st2["history"] == st["history"]
    assert all(len(d["apps"]) == 1 for d in st2["tasks"].values())


def test_between_steps_prefetch_pulls_the_next_steps_top(monkeypatch, tmp_path):
    cfg, out, pool = sorted_cfg(tmp_path)
    st = S.State(cfg.run_dir / "sampler_state.json")
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    full = st.sorted_outside(cfg.sampling, S.difficulty_labels(cfg.sampling.difficulty))
    st.d["tasks"] = {full[0]: {"apps": [[0, 8, 8]] * 3, "retired_at": 2, "rechecked_at": None}}   # retired at 2
    st.save()
    (cfg.run_dir / "config.yaml").write_text("")
    class Host(FakeHost):                                     # its own lists: earlier tests' pull threads may
        images, pulls = set(), []                             # still append to FakeHost's

        def docker(self, *args, timeout=0):
            if args[0] == "pull":
                Host.images.add(args[-1])
                Host.pulls.append(args[-1])

            class R:
                returncode, stdout, stderr = 0, "", ""
            return R()

        def has(self, img):
            return img in Host.images
    monkeypatch.setattr(S, "Host", Host)
    monkeypatch.setattr(S, "POLL_S", 0.01)
    S.prefetch_main(cfg, 3)
    want = [f"img/{t}" for t in full[1:1 + cfg.sampling.prefetch]]   # the retired top task is skipped
    assert sorted(Host.pulls) == sorted(want)
    assert S.lane_orders(cfg, pool, S.State(cfg.run_dir / "sampler_state.json"), 3)[1] == full[1:]


# ---------------------------------------------------------------- the real run-7 inputs
V7 = C.ROOT / "training/configs/rl_e2b_v7.yaml"


@pytest.mark.skipif(not V7.exists(), reason="no run-7 config")
def test_run7_inputs_dry_run(tmp_path):
    cfg = C.load(V7)
    s = cfg.sampling
    assert s.order == "sorted" and set(s.retire_lanes) == {"kaggle", "outside"} and s.retire_window == 3
    labels = S.difficulty_labels(s.difficulty)
    pool = S.read_ids(C.ROOT / cfg.rollout.tasks)
    st = S.State(tmp_path / "s.json")
    kq, oq = S.lane_orders(cfg, pool, st, 0)
    assert sorted(kq) == sorted(pool) and len(oq) == len(set(oq))
    known = S.outside_candidates(s)
    extra = [t for t in S.read_ids(C.ROOT / s.outside_extra) if t not in set(known)]
    assert len(oq) == len(set(known) | set(extra))
    S.check_outside_train_only(oq)
    rows = S.outside_rows(s.outside_jsonl)
    assert not [t for t in oq if t not in rows]
    # within each label the known candidates come first, and labels never go down
    lab = [labels[t] for t in oq]
    assert lab == sorted(lab)
    for v in set(lab):
        tier = [t in set(known) for t in oq if labels[t] == v]
        assert tier == sorted(tier, reverse=True)
    assert [labels[t] for t in kq] == sorted(labels[t] for t in kq)
