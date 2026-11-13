"""ext.reward.outcome (2026-11-13): the run file names how a clock-cut try is scored; rows.Rules carries it to
rollouts.build. strict (a cut is 0) stays the default, also for a run file without the key."""
import pytest
import yaml
from omegaconf import OmegaConf

from training.verl_ext import rows
from training.verl_ext.tests.conftest import ROOT


def test_run_file_names_the_outcome_and_it_is_strict():
    cfg = yaml.safe_load((ROOT / "training/verl_ext/config/e4b_async_v1.yaml").read_text())
    assert cfg["ext"]["reward"]["outcome"] == "strict"


def test_a_run_file_without_the_key_is_strict():
    rw = OmegaConf.create({"nudge_penalty": 0.5})
    assert rows.reward_outcome(rw.get("outcome", "strict")) == "strict"


def test_a_wrong_name_stops_at_start():
    assert rows.reward_outcome("at_cut") == "at_cut"
    with pytest.raises(ValueError, match="ext.reward.outcome"):
        rows.reward_outcome("kaggle")


def test_rules_default_is_strict():
    assert rows.Rules.__dataclass_fields__["outcome"].default == "strict"


def test_from_verl_config_reads_the_run_files_key():
    """The real run file, composed with and without the override, through Rules.from_verl_config."""
    from transformers import AutoTokenizer

    from training.verl_ext.tests.test_compose import compose
    cfg = compose(["ext.reward.outcome=at_cut"])
    model = ROOT / cfg.actor_rollout_ref.model.path
    if not model.exists():
        pytest.skip(f"{model} is not on this machine")
    tok = AutoTokenizer.from_pretrained(model)
    assert rows.Rules.from_verl_config(cfg, tok, ROOT).outcome == "at_cut"
    assert rows.Rules.from_verl_config(compose(), tok, ROOT).outcome == "strict"


def test_build_hands_the_outcome_to_rollouts_build(monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def fake(*a, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(rows.rollouts, "build", fake)
    monkeypatch.setattr(rows.rollouts, "adapter_sha", lambda row: "aaaa")
    rules = rows.Rules.__new__(rows.Rules)
    for name, f in rows.Rules.__dataclass_fields__.items():
        object.__setattr__(rules, name, None)
    object.__setattr__(rules, "outcome", "at_cut")
    with pytest.raises(Stop):
        rows.build({"run_id": "r", "id": "t"}, [], rules)
    assert seen["outcome"] == "at_cut"


def test_make_pool_judges_tasks_with_the_runs_outcome(tmp_path, monkeypatch):
    """A task whose tries all pass, two of them cut: mixed under strict (stays in the pool), all-solved under at_cut
    (dropped, as verl's filter_groups would drop its group)."""
    import json

    from training.verl_ext import make_pool
    base = {"id": "t1", "run_id": "r", "resolved": True, "harness_error": None}
    tries = [dict(base, resolved_kaggle=True, kaggle_cut=False)] * 6 + \
            [dict(base, resolved_kaggle=False, kaggle_cut=True, kaggle_cut_stopped=True)] * 2
    (tmp_path / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tries))
    monkeypatch.setattr(make_pool, "ROOT", tmp_path)
    assert make_pool.uniform_tasks("ledger.jsonl", 8) == (set(), 1)
    assert make_pool.uniform_tasks("ledger.jsonl", 8, "at_cut") == ({"t1"}, 1)
