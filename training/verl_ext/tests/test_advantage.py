"""Patches T7, T8 and T20 (docs/async_rl.md 6, phase 4): run 9's advantage per try on verl's rows, and one optimizer
step over the batch divided by its tries. CPU only.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_advantage.py -q
"""
from __future__ import annotations

import gzip
import json
import math
import tempfile
import types
from pathlib import Path

import pytest
import torch

from training.verl_ext.ops.advantage import try_advantages
from training.verl_ext.tests.conftest import ROOT

REF = ROOT / "runs/rl/ref/e4b_v9_s0014_g4"
TURN_PENALTY = 0.5          # run 9's rollout.nudge_penalty, the floor batch.make puts on nudged answers


def rows(spec, R: int = 4):
    """spec: [(group, try, reward, solved, n_rows)] -> keys, rewards, solved, floors (nan), masks (all trained)."""
    keys, rewards, solved = [], [], []
    for g, t, r, s, n in spec:
        for i in range(n):
            keys.append(f"{g}_{t}_{i}")
            rewards.append(r)
            solved.append(s)
    n = len(keys)
    return keys, rewards, solved, torch.full((n, R), math.nan), torch.ones(n, R, dtype=torch.long)


def per_try(adv, keys) -> dict:
    return {k.rsplit("_", 1)[0]: round(float(adv[i, 0]), 6) for i, k in enumerate(keys)}


def test_frozen_slice_matches_run9():
    """Run 9's step 14 slice (4 groups of 8): each try's advantage and each nudged span's value as batch.make stored
    them, bit for bit; the divisor is batch.make's n_tries."""
    b = json.load(gzip.open(REF / "step/batch.json.gz", "rt"))
    tries = {t["rollout_id"]: t for t in b["tries"]}
    session = {rid: i for i, rid in enumerate(tries)}
    segs = b["segments"]
    R = max(len(s["ids"]) for s in segs)
    keys, rewards, solved = [], [], []
    floors, mask = torch.full((len(segs), R), math.nan), torch.zeros(len(segs), R, dtype=torch.long)
    seen = {}
    for n, s in enumerate(segs):
        t = tries[s["rollout_id"]]
        keys.append(f"{t['task']}_{session[s['rollout_id']]}_{seen.setdefault(s['rollout_id'], 0)}")
        seen[s["rollout_id"]] += 1
        rewards.append(t["reward"])
        solved.append(t["kind"] == "solved")
        mask[n, :len(s["mask"])] = torch.tensor(s["mask"])
        for a, e, _ in s["adv_spans"]:
            floors[n, a:e] = -TURN_PENALTY
    # every try of the slice has rows here, as in the slice: no try is left out
    assert len({k.rsplit("_", 1)[0] for k in keys}) == len(tries) == b["n_tries"] == 32
    adv, counts = try_advantages(keys, rewards, solved, floors, mask, min_group_size=2, outcome_mixed_only=True)
    assert counts["tries"] == b["n_tries"] and counts["groups"] == counts["mixed_groups"] == 4
    for n, s in enumerate(segs):
        m = torch.tensor(s["mask"], dtype=torch.bool)
        want = torch.full((len(s["ids"]),), float(s["adv"]))
        for a, e, v in s["adv_spans"]:
            want[a:e] = v
        assert torch.equal(adv[n, :len(s["ids"])][m], want[m]), n
        assert not adv[n, :len(s["ids"])][~m].any() and not adv[n, len(s["ids"]):].any()
    assert counts["floored_tokens"] == sum(sum(s["mask"][a:e]) for s in segs for a, e, _ in s["adv_spans"]) > 0


def test_short_groups_are_rloo():
    """verl's GRPO without std x 8/7 is RLOO only for groups of 8 (block D review M1): a lone try gets 0, a group of 2
    gets r - r_other, a group of 7 its exact leave-one-out baseline."""
    spec = [("a", 0, 1.0, True, 1),                                     # lone try
            ("b", 0, 1.0, True, 2), ("b", 1, 0.0, False, 1),           # 2 tries, 3 rows: the 2-row try counts once
            *[("c", i, float(i % 2), bool(i % 2), 1) for i in range(7)]]
    keys, rewards, solved, floors, mask = rows(spec)
    adv, counts = try_advantages(keys, rewards, solved, floors, mask, min_group_size=2, outcome_mixed_only=True)
    got = per_try(adv, keys)
    assert got["a_0"] == 0.0 and (got["b_0"], got["b_1"]) == (1.0, -1.0)
    c = [float(i % 2) for i in range(7)]
    for i in range(7):
        assert got[f"c_{i}"] == round(c[i] - (sum(c) - c[i]) / 6, 6)
    assert counts["tries"] == 10 and counts["groups"] == 3 and counts["mixed_groups"] == 2


def test_min_group_size_is_used():
    """A group smaller than min_group_size gets 0 even with different rewards (run 9's compute); at 2, a group of 2
    trains."""
    keys, rewards, solved, floors, mask = rows([("b", 0, 1.0, True, 1), ("b", 1, 0.0, False, 1)])
    at3, counts = try_advantages(keys, rewards, solved, floors, mask, min_group_size=3, outcome_mixed_only=False)
    at2, _ = try_advantages(keys, rewards, solved, floors, mask, min_group_size=2, outcome_mixed_only=False)
    assert not at3.any() and counts["zero_adv_tries"] == 2 and counts["mixed_groups"] == 0
    assert per_try(at2, keys) == {"b_0": 1.0, "b_1": -1.0}


def test_rows_of_a_try_must_agree():
    keys, rewards, solved, floors, mask = rows([("a", 0, 1.0, True, 2), ("a", 1, 0.0, False, 1)])
    rewards[1] = 0.5
    with pytest.raises(ValueError, match="disagree"):
        try_advantages(keys, rewards, solved, floors, mask, min_group_size=2, outcome_mixed_only=True)


def test_turn_floor():
    """T20: min(the try's advantage, floor) on floored trained tokens only; a try with advantage 0 trains its nudged
    answer at the floor (train_step.py:65); a floor on an untrained token stays 0."""
    keys, rewards, solved, floors, mask = rows([("a", 0, 1.0, True, 1), ("a", 1, 0.0, False, 1),
                                                ("z", 0, 0.0, False, 1), ("z", 1, 0.0, False, 1)])
    floors[:, 1:3] = -TURN_PENALTY
    mask[:, 2] = 0
    adv, counts = try_advantages(keys, rewards, solved, floors, mask, min_group_size=2, outcome_mixed_only=False)
    assert adv[0].tolist() == [1.0, -0.5, 0.0, 1.0] and adv[1].tolist() == [-1.0, -1.0, 0.0, -1.0]
    assert adv[2].tolist() == adv[3].tolist() == [0.0, -0.5, 0.0, 0.0]          # group z: equal rewards, adv 0
    assert counts["floored_tokens"] == 4 and counts["zero_adv_tries"] == 2


def test_outcome_mixed_rule():
    """With the thinking cap on, a group whose tries all fail (or all solve) gets 0 even when penalties make the
    rewards differ (batch.make outcome_mixed); off, run 9 trains the penalty differences."""
    keys, rewards, solved, floors, mask = rows([("f", 0, 0.0, False, 1), ("f", 1, -0.2, False, 1)])
    on, _ = try_advantages(keys, rewards, solved, floors, mask, min_group_size=2, outcome_mixed_only=True)
    off, _ = try_advantages(keys, rewards, solved, floors, mask, min_group_size=2, outcome_mixed_only=False)
    assert not on.any() and per_try(off, keys) == {"f_0": 0.2, "f_1": -0.2}


# ---- the patches on verl's trainer, with stand-ins for TransferQueue and the worker group ----

@pytest.fixture(scope="module")
def trainer_base():
    import training.verl_ext  # noqa: F401  (registers our patches)
    from verl.trainer.ppo.v1 import trainer_base

    from training.verl_ext.patches.registry import marks
    assert "T7" in marks(trainer_base.PPOTrainer._compute_advantage)
    assert "T8" in marks(trainer_base.PPOTrainer._update_actor)
    return trainer_base


class Store:
    """TransferQueue's kv calls over a dict: key -> {field: value}."""

    def __init__(self, rows: dict):
        self.rows, self.put = rows, None

    def kv_batch_get(self, keys, partition_id, select_fields):
        from tensordict import TensorDict
        out = {}
        for f in select_fields:
            vals = [self.rows[k][f] for k in keys]
            out[f] = (torch.nested.as_nested_tensor(vals, layout=torch.jagged) if isinstance(vals[0], torch.Tensor)
                      else vals)
        tensors = {f: v for f, v in out.items() if isinstance(v, torch.Tensor)}
        td = TensorDict(tensors, batch_size=len(keys))
        for f, v in out.items():
            if not isinstance(v, torch.Tensor):
                td[f] = v
        return td

    def kv_batch_put(self, keys, partition_id, fields):
        self.put = (keys, fields)
        return "put"


def config(estimator="try_rloo", think=0.2, mask_close=True, **over):
    """The keys T7 and T8 read, as the recipe sets them; `over` sets dotted keys (a__b = a.b)."""
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({
        "algorithm": {"adv_estimator": estimator, "use_kl_in_reward": False,
                      "rollout_correction": {"bypass_mode": True, "loss_type": "reinforce", "rollout_rs": None}},
        "ext": {"reward": {"think_cap_penalty": think, "mask_forced_think_close": mask_close}},
        "actor_rollout_ref": {"actor": {"calculate_entropy": False, "entropy_coeff": 0.0, "ppo_epochs": 1,
                                        "use_kl_loss": False, "loss_agg_mode": "seq-mean-token-sum-norm",
                                        "data_loader_seed": 42,
                                        "policy_loss": {"loss_mode": "bypass_mode",
                                                        "rollout_correction": {"score_centering": True}}},
                              "rollout": {"temperature": 0.7, "n": 8}},
        "distillation": None,
        "trainer": {"default_local_dir": tempfile.mkdtemp(),
                    "v1": {"trainer_mode": "colocate_async", "colocate_async": {"parameter_sync_step": 1}}}})
    for k, v in over.items():
        OmegaConf.update(cfg, k.replace("__", "."), v)
    return cfg


def kv_batch(keys, pad: int = 0):
    from transfer_queue import KVBatchMeta
    keys = keys + [f"padabc_{i}_0" for i in range(pad)]
    return KVBatchMeta(keys=keys, tags=[{"is_padding": k.startswith("pad")} for k in keys], partition_id="train")


def test_t7_writes_run9s_advantage(trainer_base, monkeypatch):
    """_compute_advantage under try_rloo: rewards from rm_scores, outcomes from extra_fields, floors from turn_floor;
    padding rows get 0; advantages = returns, one entry per response token."""
    lens = {"g_0_0": 3, "g_0_1": 2, "g_1_0": 4, "padabc_0_0": 1}
    rew = {"g_0_0": 1.0, "g_0_1": 1.0, "g_1_0": 0.0, "padabc_0_0": 0.0}
    store = Store({k: {"response_mask": torch.ones(n, dtype=torch.long),
                       "rm_scores": torch.tensor([0.0] * (n - 1) + [rew[k]]),
                       "turn_floor": torch.full((n,), math.nan),
                       "extra_fields": {"reward_extra_info": {"reward": rew[k], "solved": float(rew[k] == 1.0)}}}
                   for k, n in lens.items()})
    store.rows["g_1_0"]["turn_floor"][1] = -TURN_PENALTY
    monkeypatch.setattr(trainer_base, "tq", store)
    metrics = {}
    config_used = config()
    out = trainer_base.PPOTrainer._compute_advantage(types.SimpleNamespace(config=config_used, global_steps=3),
                                                    kv_batch(["g_0_0", "g_0_1", "g_1_0"], pad=1), metrics)
    assert out == "put"
    keys, fields = store.put
    adv = [fields["advantages"][i].tolist() for i in range(4)]
    assert adv == [[1.0] * 3, [1.0] * 2, [-1.0, -1.0, -1.0, -1.0], [0.0]]
    assert torch.equal(fields["returns"].values(), fields["advantages"].values())
    assert metrics["verl_ext/tries"] == 2 and metrics["verl_ext/floored_tokens"] == 1
    assert metrics["verl_ext/signal_tokens"] == 9                    # every response token of the two tries
    trained = Path(config_used.trainer.default_local_dir) / "trained.jsonl"
    assert [json.loads(x) for x in trained.read_text().splitlines()] == [{"step": 3, "groups": ["g"], "tries": 2}]


@pytest.mark.parametrize("think, mask_close, want", [(0.2, True, [0.0, 0.0]), (0.2, False, [0.0, 0.0]),
                                                     (0.0, True, [0.0, 0.0]), (0.0, False, [-0.2, 0.2])])
def test_t7_outcome_rule_follows_the_thinking_cap(trainer_base, monkeypatch, think, mask_close, want):
    """Two unsolved tries with different rewards (one paid a penalty): with the thinking cap on (a penalty or the
    forced close masked) their group is not mixed by outcome and trains nothing; with it off, RLOO trains the
    difference (batch.make outcome_mixed)."""
    rew = {"g_0_0": -0.2, "g_1_0": 0.0}
    store = Store({k: {"response_mask": torch.ones(1, dtype=torch.long), "rm_scores": torch.tensor([r]),
                       "turn_floor": torch.full((1,), math.nan),
                       "extra_fields": {"reward_extra_info": {"reward": r, "solved": 0.0}}} for k, r in rew.items()})
    monkeypatch.setattr(trainer_base, "tq", store)
    trainer_base.PPOTrainer._compute_advantage(types.SimpleNamespace(config=config(think=think, mask_close=mask_close), global_steps=3),
                                               kv_batch(list(rew)), {})
    got = [store.put[1]["advantages"][i].item() for i in range(2)]
    assert got == pytest.approx(want, abs=1e-7)


def test_t7_rewards_must_agree(trainer_base, monkeypatch):
    """T7 takes the float64 reward from reward_extra_info and refuses one rm_scores (float32) does not hold."""
    store = Store({"g_0_0": {"response_mask": torch.ones(2, dtype=torch.long), "rm_scores": torch.tensor([0.0, 0.5]),
                             "turn_floor": torch.full((2,), math.nan),
                             "extra_fields": {"reward_extra_info": {"reward": 0.25, "solved": 0.0}}}})
    monkeypatch.setattr(trainer_base, "tq", store)
    with pytest.raises(ValueError, match="disagree"):
        trainer_base.PPOTrainer._compute_advantage(types.SimpleNamespace(config=config(), global_steps=3), kv_batch(["g_0_0"]), {})


REFUSED = [("algorithm.use_kl_in_reward", True), ("actor_rollout_ref.actor.use_kl_loss", True),
           ("algorithm.rollout_correction.bypass_mode", False),
           ("algorithm.rollout_correction.loss_type", "ppo_clip"),
           ("algorithm.rollout_correction.rollout_rs", "token_k1"),
           ("actor_rollout_ref.actor.policy_loss.loss_mode", "vanilla"),      # PPO-clip on vLLM's log-probs
           ("actor_rollout_ref.actor.ppo_epochs", 2), ("actor_rollout_ref.actor.loss_agg_mode", "token-mean"),
           ("trainer.v1.colocate_async.parameter_sync_step", 2)]                # two updates per push


@pytest.mark.parametrize("key, value", REFUSED)
def test_t7_refuses(trainer_base, monkeypatch, key, value):
    """Each setting under which T7 and T8 would not give run 9's step, refused before anything is read."""
    monkeypatch.setattr(trainer_base, "tq", Store({}))
    cfg = config(**{key.replace(".", "__"): value})
    with pytest.raises(ValueError, match=key.removeprefix("actor_rollout_ref.")):
        trainer_base.PPOTrainer._compute_advantage(types.SimpleNamespace(config=cfg, global_steps=3), kv_batch(["g_0_0"]), {})


@pytest.mark.parametrize("overrides", [[], ["algorithm.rollout_correction.rollout_is=null",
                                            "algorithm.rollout_correction.score_centering=false"]])
def test_the_recipe_passes_the_check(overrides):
    """The composed run file, and run 9's loss as test_equivalence sets it, pass check_try_rloo (main.py runs it at
    launch)."""
    from training.verl_ext.patches.trainer import check_try_rloo
    from training.verl_ext.tests.test_compose import compose

    check_try_rloo(compose(overrides))


def test_t8_one_step_divided_by_tries(trainer_base):
    """verl's worker gets one mini-batch of every row (padding included), the tries as the loss's divisor and the step
    (M1 counts staleness from it); the batch pads to the data-parallel size only. M1's per-bucket sums come back as
    verl_ext/staleness/* (test_staleness.py has the formulas). Another estimator keeps verl's own path."""
    sent = []
    m1 = {"verl_ext/m1/s0/n": [6.0], "verl_ext/m1/s0/k3": [0.06], "verl_ext/m1/s0/capped": [0.0],
          "verl_ext/m1/s0/w": [6.0], "verl_ext/m1/s0/w2": [6.0], "verl_ext/m1/s2/n": [2.0], "verl_ext/m1/s2/k3": [0.5],
          "verl_ext/m1/s2/capped": [1.0], "verl_ext/m1/s2/w": [2.5], "verl_ext/m1/s2/w2": [4.25]}

    class Group:
        def update_actor(self, batch):
            sent.append(dict(batch.extra_info))
            return {"metrics": {"mfu": 0.1, "loss": [0.5], "grad_norm": [0.23], **m1}}

    fake = types.SimpleNamespace(config=config(), actor_rollout_wg=Group(), use_critic=False, global_steps=7)
    batch = kv_batch(["g_0_0", "g_0_1", "g_1_0", "h_0_0"], pad=2)
    metrics = {"verl_ext/signal_tokens": 5}
    trainer_base.PPOTrainer._update_actor(fake, batch, metrics)
    assert sent[0]["global_batch_size"] == 3 and sent[0]["mini_batch_size"] == 6 and sent[0]["epochs"] == 1
    assert sent[0]["score_centering"] is True and sent[0]["dataloader_kwargs"] == {"shuffle": False}
    assert sent[0]["temperature"] == 0.7                     # kept_step scores at it: 1.0 would move every log-prob
    assert sent[0]["verl_ext_step"] == 7
    assert metrics["actor/loss"] == 0.5 and "perf/mfu/actor" in metrics and metrics["verl_ext/skipped_no_signal"] == 0
    assert not any("m1" in k for k in metrics)
    assert metrics["verl_ext/staleness/s0/k3"] == pytest.approx(0.01) and metrics["verl_ext/staleness/s0/ess"] == 1.0
    assert metrics["verl_ext/staleness/s2/tis_cap_share"] == 0.5 and metrics["verl_ext/staleness/s2/k3"] == 0.25
    assert metrics["verl_ext/staleness/s2/ess"] == pytest.approx(2.5 ** 2 / (2 * 4.25))
    assert metrics["verl_ext/staleness/s2/token_share"] == 0.25
    assert trainer_base.PPOTrainer._get_required_batch_multiple(fake, 2) == 2
    grpo = types.SimpleNamespace(config=config("grpo"), use_critic=False, global_steps=0)
    grpo.config.actor_rollout_ref.actor.ppo_mini_batch_size = 32
    grpo.config.trainer = {"critic_warmup": 0}
    assert trainer_base.PPOTrainer._get_required_batch_multiple(grpo, 2) == 256


def test_t8_stops_without_m1_sums(trainer_base):
    """A step that trains tokens and gets no per-staleness sums back: the rows' token_versions did not reach T4,
    which then reports nothing. T8 raises rather than log a step without M1 (block F review)."""
    class Group:
        def update_actor(self, batch):
            return {"metrics": {"mfu": 0.1, "loss": [0.5], "grad_norm": [0.23]}}

    fake = types.SimpleNamespace(config=config(), actor_rollout_wg=Group(), use_critic=False, global_steps=2)
    with pytest.raises(RuntimeError, match="token_versions"):
        trainer_base.PPOTrainer._update_actor(fake, kv_batch(["g_0_0", "g_0_1"]), {"verl_ext/signal_tokens": 3})


@pytest.mark.parametrize("norms", [[float("nan")], [float("inf")], None])
def test_t8_stops_on_a_nonfinite_grad_norm(trainer_base, norms):
    """A non-finite (or missing) gradient norm raises after verl's worker skipped the step, as run 9 raises before
    its optimizer step (train_step.py:171)."""
    out = {"mfu": 0.1, "loss": [0.5], **({} if norms is None else {"grad_norm": norms})}

    class Group:
        def update_actor(self, batch):
            return {"metrics": dict(out)}

    fake = types.SimpleNamespace(config=config(), actor_rollout_wg=Group(), use_critic=False, global_steps=2)
    with pytest.raises(FloatingPointError, match="grad norm"):
        trainer_base.PPOTrainer._update_actor(fake, kv_batch(["g_0_0", "g_0_1"]), {"verl_ext/signal_tokens": 3})


def test_t8_makes_no_update_without_signal(trainer_base):
    """No token with a nonzero advantage: verl's worker is not called (its Adam step would still move every weight),
    as run 9 carries the policy and optimizer over (loop.py:292). No count from T7 at all raises."""
    class Group:
        def update_actor(self, batch):
            raise AssertionError("update_actor called on a step with no signal")

    fake = types.SimpleNamespace(config=config(), actor_rollout_wg=Group(), use_critic=False, global_steps=3)
    batch, metrics = kv_batch(["g_0_0", "g_1_0"]), {"verl_ext/signal_tokens": 0}
    assert trainer_base.PPOTrainer._update_actor(fake, batch, metrics) is batch
    assert metrics == {"verl_ext/signal_tokens": 0, "verl_ext/skipped_no_signal": 1}
    with pytest.raises(RuntimeError, match="signal_tokens"):
        trainer_base.PPOTrainer._update_actor(fake, batch, {})
