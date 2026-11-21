"""Phase 5, block F (docs/async_rl.md section 9): verl's async replay buffer drops groups past the recipe's staleness,
and M1 reports the off-policy numbers per staleness bucket.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_staleness.py -q

The recipe sets trainer.v1.sampler.max_off_policy_threshold 5 with strategy drop (recipe/sc_tis.yaml): a group
whose prompt was queued at step s is trained at step g only while g - s + 1 <= 5, so staleness g - s is at most 4
(replay_buffer.py ReplayBufferAsync._stale_terminal_keys). The step is the prompt's own tag (global_steps, set when
it is queued or re-issued), not our rows' min/max_global_steps. A dropped group asks refill_fn for one prompt.
The fake TransferQueue and the buffer built by verl's trainer code are test_filter_groups'.

M1 (ops/staleness.py) on rows sampled from a tiny Gemma (test_actor_wiring's): T4 reports per-bucket sums with the
loss, verl merges them as its worker does, T8's finish gives the four numbers per bucket.
"""
from __future__ import annotations

import math

import pytest
import torch

from training.verl_ext.tests.actor_rows import batch, engine, micro_batches, padding_row, rollout, value
from training.verl_ext.tests.test_actor_wiring import loss_fn, model, on_cpu, tiny  # noqa: F401  (fixtures)
from training.verl_ext.tests.test_compose import compose
from training.verl_ext.tests.test_filter_groups import buffer, uids_of


def test_recipe_bound():
    s = compose().trainer.v1.sampler
    assert s.max_off_policy_threshold == 5 and s.max_off_policy_strategy == "drop"


def test_threshold_5_keeps_staleness_4_and_drops_5(monkeypatch):
    rb, tq, asked = buffer(monkeypatch, "colocate_async", batch=2)
    old = tq.group([True, False] * 4, step=1)                     # at step 6: staleness 5
    edge = tq.group([False, True] * 4, step=2)                    # staleness 4
    new = tq.group([True] + [False] * 7, step=6)                  # staleness 0
    meta, metrics = rb.sample(global_steps=6, partition_id="train", batch_size=2)
    assert uids_of(meta) == {edge, new} and asked == [1]
    assert old not in tq.parts["train"] and not any(k.startswith(old) for k in tq.parts["train"])
    assert metrics["training/off_policy/evicted_samples"] == 1
    assert metrics["training/off_policy/evicted_samples_staleness/max"] == 6     # verl logs the span, g - s + 1


def test_oldest_groups_go_first(monkeypatch):
    """Among groups within the bound, the batch takes the oldest (replay_buffer.py _select_prompt_uids)."""
    rb, tq, _ = buffer(monkeypatch, "colocate_async", batch=1)
    later = tq.group([True, False] * 4, step=5)
    first = tq.group([True, False] * 4, step=3)
    meta, _ = rb.sample(global_steps=6, partition_id="train", batch_size=1)
    assert uids_of(meta) == {first} and later in tq.parts["train"]


# ------------------------------------------------------------------------------ M1 on verl's micro-batches (T4, T8)
STEP = 7            # the step trained: a token sampled under version v has staleness (STEP - 1) - v


def with_versions(sample: dict, versions: list[int]) -> dict:
    """The row with H4's token_versions: its trained tokens' versions cycle through `versions`, -1 elsewhere."""
    v = torch.full((sample["responses"].numel(),), -1, dtype=torch.long)
    trained = sample["response_mask"].bool().nonzero().squeeze(1)
    v[trained] = torch.tensor(versions * len(trained))[:len(trained)]
    return {**sample, "token_versions": v}


@pytest.fixture(scope="module")
def versioned(model):
    """Three rows sampled with noise 1.0 (some weights past the TIS cap): staleness 0 and 1; 0 only; 2, 0 and 3."""
    gen = torch.Generator().manual_seed(0)
    return [with_versions(rollout(model, gen, P=7, R=14, adv=1.3, tool=(5, 6, 7), noise=1.0), [6, 5]),
            with_versions(rollout(model, gen, P=4, R=9, adv=-0.6, noise=1.0), [6]),
            with_versions(rollout(model, gen, P=10, R=6, adv=0.45, noise=1.0), [4, 6, 3])]


def test_m1_numbers_per_bucket(model, versioned, loss_fn, on_cpu):
    """T4 reports per-bucket sums with the loss; merged as verl's worker merges a rank's micro-batches
    (postprocess_batch_func's append_to_dict, then train_mini_batch's), T8's finish gives per bucket k3, the share of
    TIS weights over the cap, the ESS of the capped weights and the token share, here computed again from the
    log-probs verl's loss compares (model_output against old_log_probs). A padding row (T19: versions -1) reports
    nothing. On a micro-batch of one bucket M1's numbers are verl's own rollout_corr metrics."""
    from verl.utils.metric.utils import Metric
    from verl.utils.py_functional import append_to_dict, rename_dict

    from training.verl_ext.ops import kept_step, staleness

    cap = kept_step.rollout_correction_of(loss_fn).get("rollout_is_threshold", 2.0)
    pad = {**padding_row(), "token_versions": torch.full((1,), -1, dtype=torch.long)}
    eng, rank, ratios, buckets = engine(model), {}, [], []
    for mb in micro_batches(batch(versioned + [pad], verl_ext_step=STEP)):
        with torch.no_grad():
            _, out = eng.forward_step(mb, loss_fn, False)
        m, row = out["metrics"], kept_step.read_row(mb)
        append_to_dict(rank, m)
        if not row.t.numel():
            assert m == {}                                                   # the padding row
            continue
        trained = mb["response_mask"].values().bool()
        r = out["model_output"]["log_probs"].values()[row.t].double() - mb["old_log_probs"].values()[trained].double()
        b = (STEP - 1) - mb["token_versions"].values()[trained]
        ratios.append(r)
        buckets.append(b)
        if b.unique().numel() == 1:                                          # one bucket: verl's own metrics
            k = f"verl_ext/m1/s{int(b[0])}/"
            n, w, w2 = (value(m[k + x])[1] for x in ("n", "w", "w2"))
            assert value(m[k + "k3"])[1] / n == pytest.approx(value(m["rollout_corr/k3_kl"])[1], rel=1e-4)
            assert value(m[k + "capped"])[1] / n == pytest.approx(
                value(m["rollout_corr/rollout_is_ratio_fraction_high"])[1], abs=1e-6)
            assert w * w / (n * w2) == pytest.approx(value(m["rollout_corr/rollout_is_eff_sample_size"])[1], rel=1e-4)
    merged = {}
    for key, val in rank.items():                                            # train_mini_batch, one rank
        append_to_dict(merged, {key: Metric.aggregate_dp(val) if isinstance(val, list) else val})
    got = staleness.finish(rename_dict(merged, "actor/"))
    r, b = torch.cat(ratios), torch.cat(buckets)
    assert sorted(b.unique().tolist()) == [0, 1, 2, 3]
    assert {k.split("/")[2] for k in got} == {"s0", "s1", "s2", "s3"} and len(got) == 16
    assert any((r[b == s].exp() > cap).any() for s in range(4))             # the cap cuts some weights here
    for s in range(4):
        x = r[b == s]
        w, wc = x.exp(), x.exp().clamp(max=cap)
        want = {"k3": (w - x - 1).mean(), "tis_cap_share": (w > cap).double().mean(),
                "ess": wc.sum() ** 2 / (x.numel() * wc.square().sum()), "token_share": x.numel() / r.numel()}
        for name, v in want.items():
            assert got[f"verl_ext/staleness/s{s}/{name}"] == pytest.approx(float(v), rel=1e-5, abs=1e-8), (s, name)


def test_all_weights_zero_gives_ess_zero_not_a_crash():
    """A bucket whose log ratios are all -inf has capped weights summing to 0: ess is 0, finish does not raise."""
    from training.verl_ext.ops import staleness
    raw = staleness.sums(torch.tensor([-math.inf, -math.inf]), torch.tensor([1, 1]), cap=2.0)
    out = staleness.finish({"actor/" + k: v for k, v in raw.items()})
    assert out["verl_ext/staleness/s1/ess"] == 0.0 and out["verl_ext/staleness/s1/token_share"] == 1.0
