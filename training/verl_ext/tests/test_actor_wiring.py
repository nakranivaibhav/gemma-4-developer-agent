"""Phase 1, step 1c (docs/async_rl.md section 9): our training step wired into verl's FSDP engine (T4, T6, T12, T13),
on the tiny random Gemma 4 of tiny_gemma.py with a LoRA, on CPU.

    envs/verl/bin/python -m pytest training/verl_ext/tests/test_actor_wiring.py      # ~1 min

- T4 against verl's own step, the method our patch replaces (its __wrapped__). Rollouts are sampled from the tiny
  model itself as vLLM samples (T 0.7, top-k 64, top-p 0.95, a 65-entry head), with a perturbed sampler (the IS
  ratios are not 1) and non-zero advantages, and scored by the real recipe's loss (bypass mode, token IS, score
  centering). Per micro-batch: the loss, the sampled token's log pi_S (verl: log p(y) - sc_log_support_mass), the
  centering term, the sampler's head mass and the metrics. Over forward_backward_batch: the LoRA gradients. All in
  fp32, so the two paths differ by rounding only.
- T6: with `back`, each target is scored from its shifted hidden state; checked against a float64 full-vocabulary
  oracle.
- A row with nothing to train (verl's padding rows): verl's step raises on it, ours adds nothing to the batch.
- What the scorer cannot honour raises.
- T12, T13, T5, T15 and T16 on 2 ranks: fsdp_worker.py under torchrun (gloo). T16 refuses a trainable embedding.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import partial

import pytest
import torch

from training.verl_ext.tests import tiny_gemma
from training.verl_ext.tests.actor_rows import T, batch, engine, micro_batches, padding_row, rollout, value
from training.verl_ext.tests.conftest import ROOT

# metrics verl's own path reports and ours does not (ops/kept_step.py docstring)
VERL_ONLY = {"actor/sc_train_head_mass", "actor/sc_support_aligned", "actor/sc_sampler_tail_mass",
             "actor/sc_support_unknown"}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return tiny_gemma.save(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="module")
def model(tiny):
    m = tiny_gemma.load(tiny, torch.float32)
    m.train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})    # as T1 sets it
    return m


@pytest.fixture(scope="module")
def loss_fn():
    """verl's loss for the real recipe (sc_tis), as its worker builds it (engine_workers.py:683)."""
    from training.verl_ext.tests.test_compose import compose
    from verl.trainer.ppo.score_centering import score_centering_ppo_loss
    from verl.utils.config import omega_conf_to_dataclass

    return partial(score_centering_ppo_loss, config=omega_conf_to_dataclass(compose().actor_rollout_ref.actor))


@pytest.fixture
def on_cpu(monkeypatch, one_rank_group):
    """verl has no CPU platform (its device helpers raise without a GPU): point them at the CPU."""
    import training.verl_ext  # noqa: F401  (applies our patches, as in a worker)
    import verl.utils.device as device
    import verl.workers.engine.fsdp.transformer_impl as impl

    for mod in (device, impl):
        monkeypatch.setattr(mod, "get_device_id", lambda: "cpu")
        monkeypatch.setattr(mod, "get_device_name", lambda: "cpu")


@pytest.fixture(scope="module")
def samples(model):
    gen = torch.Generator().manual_seed(0)
    return [rollout(model, gen, P=7, R=14, adv=1.3, tool=(5, 6, 7)), rollout(model, gen, P=4, R=9, adv=-0.6),
            rollout(model, gen, P=10, R=6, adv=0.45)]


def test_step_matches_verl(model, samples, loss_fn, on_cpu):
    from training.verl_ext.ops import kept_step

    ours, theirs = engine(model), engine(model, original=True)
    full_gap, corr = [], []
    for mb in micro_batches(batch(samples)):
        t = kept_step.read_row(mb).t
        with torch.no_grad():
            loss_a, out_a = theirs.forward_step(mb, loss_fn, False)
            loss_b, out_b = ours.forward_step(mb, loss_fn, False)
        a, b = out_a["model_output"], out_b["model_output"]
        a_lp, b_lp = a["log_probs"].values()[t], b["log_probs"].values()[t]
        torch.testing.assert_close(b_lp, a_lp - a["sc_log_support_mass"].values()[t], atol=2e-5, rtol=0)
        torch.testing.assert_close(b["sc_correction"].values()[t], a["sc_correction"].values()[t], atol=2e-6, rtol=0)
        torch.testing.assert_close(b["sc_sampler_head_mass"].values()[t], a["sc_sampler_head_mass"].values()[t],
                                   atol=1e-6, rtol=0)
        full_gap.append(float((b_lp - a_lp).abs().max()))
        corr.append(float(a["sc_correction"].values()[t].abs().max()))
        assert loss_a.item() != 0 and loss_b.item() == pytest.approx(loss_a.item(), rel=1e-5)
        assert set(out_a["metrics"]) - set(out_b["metrics"]) == VERL_ONLY
        assert set(out_b["metrics"]) < set(out_a["metrics"])
        for k in out_b["metrics"]:
            (agg_a, va), (agg_b, vb) = value(out_a["metrics"][k]), value(out_b["metrics"][k])
            assert agg_a == agg_b and vb == pytest.approx(va, rel=1e-4, abs=1e-6), k
    # the checks can tell the two scorings apart: S holds 93-96% of p, and the centering term is not ~0
    assert min(full_gap) > 1e-2 and max(corr) > 1e-3, (full_gap, corr)


def test_gradients_match_verl(model, samples, loss_fn, on_cpu):
    grads = []
    for eng in (engine(model, original=True), engine(model)):
        model.zero_grad(set_to_none=True)
        eng.forward_backward_batch(batch(samples), loss_fn)
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad})
    a, b = grads
    assert a.keys() == b.keys() and len(a) == 76          # 38 LoRA modules, A and B
    scale = max(float(g.abs().max()) for g in a.values())
    worst = max(float((a[n] - b[n]).abs().max()) for n in a)
    assert scale > 0 and worst <= 1e-4 * scale, (worst, scale)


def test_back_scores_shifted_hidden_state(model, loss_fn, on_cpu):
    """T6: token i is predicted from position i - 1 - back[i]."""
    from training import gemma_lora
    from training.verl_ext.ops import kept_step

    gen = torch.Generator().manual_seed(1)
    P, R = 6, 12
    s = rollout(model, gen, P, R, 0.8)
    wide = (s["rollout_topk_log_probs"][P - 1:P - 1 + R].isfinite().sum(1) > 1).nonzero().squeeze(1)
    assert wide.numel() >= 3                  # where S holds one token, any hidden state scores log pi_S = 0
    s["back"] = torch.zeros(P + R, dtype=torch.long)
    s["back"][P + wide[:3]] = torch.tensor([1, 2, 1])
    other = rollout(model, gen, 5, 7, -0.3)
    other["back"] = torch.zeros(12, dtype=torch.long)
    mb = micro_batches(batch([s, other]))[0]
    row = kept_step.read_row(mb)
    with torch.no_grad():
        _, out = engine(model).forward_step(mb, loss_fn, False)
        with gemma_lora.final_hidden(model) as grab:
            model(input_ids=row.ids[None], use_cache=False)
    h, W = grab["h"][0].double(), gemma_lora.lm_head_weight(model).detach().double()
    cap = model.config.get_text_config().final_logit_softcapping
    in_s = torch.zeros(row.t.numel(), W.shape[0], dtype=torch.bool).scatter(1, row.head_ids.long(), row.in_s)

    def oracle(src):        # float64, the full vocabulary: softcap, temperature, masked to S, log_softmax
        z = cap * torch.tanh(h[src] @ W.T / cap) / T
        return z.masked_fill(~in_s, float("-inf")).log_softmax(-1).gather(1, row.ids[row.t + 1][:, None])[:, 0]

    want, unshifted = oracle(row.src), oracle(row.t)
    torch.testing.assert_close(out["model_output"]["log_probs"].values()[row.t].double(), want, atol=2e-5, rtol=0)
    shifted = row.src != row.t
    assert int(shifted.sum()) == 3 and float((want - unshifted)[shifted].abs().min()) > 1e-3


def test_row_with_nothing_to_train(model, samples, loss_fn, on_cpu):
    """verl's synthetic padding row (padding_utils.py): verl's own step raises on it (rollout_corr_helper.py:838).
    Ours adds nothing: loss 0, no metrics, a zero gradient that still reaches every LoRA module (the backward runs
    through every FSDP unit), and a batch holding it trains as verl trains the batch without it."""
    from training.verl_ext.ops import kept_step

    pad = micro_batches(batch([samples[1], padding_row()]))[1]
    assert kept_step.read_row(pad).t.numel() == 0
    with torch.no_grad(), pytest.raises(ValueError, match="at least one valid token"):
        engine(model, original=True).forward_step(pad, loss_fn, False)
    model.zero_grad(set_to_none=True)
    loss, out = engine(model).forward_step(pad, loss_fn, False)
    loss.backward()
    assert loss.item() == 0.0 and out["loss"] == 0.0 and out["metrics"] == {}
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) == 76 and all(g is not None and not g.any() for g in grads)

    grads = []
    for eng, rows in ((engine(model, original=True), samples[:2]), (engine(model), [samples[0], padding_row(),
                                                                                    samples[1]])):
        model.zero_grad(set_to_none=True)
        eng.forward_backward_batch(batch(rows, global_batch_size=3), loss_fn)
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad})
    scale = max(float(g.abs().max()) for g in grads[0].values())
    worst = max(float((grads[0][n] - grads[1][n]).abs().max()) for n in grads[0])
    assert scale > 0 and worst <= 1e-4 * scale, (worst, scale)


@pytest.mark.parametrize("defect, match", [
    ("incomplete", "incomplete"), ("sentinel", "-9999"), ("positions", "position_ids"), ("outside_s", "exactly once"),
    ("calculate_entropy", "calculate_entropy"), ("forward_only", "training passes only"),
    ("batch_normalize", "rollout_is_batch_normalize")])
def test_refuses(defect, match, model, samples, loss_fn, on_cpu):
    s = {k: v.clone() for k, v in samples[1].items()}
    P = s["prompts"].numel()
    j = P - 1 + 2                       # the row that predicts response token 2 (trained)
    if defect == "incomplete":
        s["rollout_support_complete"][j] = False
    elif defect == "sentinel":
        s["rollout_topk_log_probs"][j, -1] = -9999.0      # vLLM's -inf, not converted (H3)
    elif defect == "positions":
        s["position_ids"] += 1
    elif defect == "outside_s":
        kept = set(s["rollout_topk_ids"][j][s["rollout_topk_log_probs"][j].isfinite()].tolist())
        s["input_ids"][j + 1] = s["responses"][2] = next(v for v in range(2, 512) if v not in kept)
    if defect == "batch_normalize":
        from training.verl_ext.tests.test_compose import compose
        from verl.utils.config import omega_conf_to_dataclass

        cfg = compose(["+actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=true"])
        loss_fn = partial(loss_fn.func, config=omega_conf_to_dataclass(cfg.actor_rollout_ref.actor))
    flags = {"calculate_entropy": True} if defect == "calculate_entropy" else {}
    mb = micro_batches(batch([s, samples[2]], **flags))[0]
    with pytest.raises((ValueError, NotImplementedError), match=match):
        engine(model).forward_step(mb, loss_fn, defect == "forward_only")


def test_trainable_embedding_refused(tiny, loss_fn):
    """T16 keeps the token embedding out of FSDP2, so it must stay frozen: a trainable one (a LoRA on it, or
    modules_to_save) would miss the gradient sync across ranks. T12 refuses it before wrapping anything."""
    import training.verl_ext  # noqa: F401  (our patches)
    from training import gemma_lora

    m = tiny_gemma.load(tiny, torch.bfloat16)
    gemma_lora.base_of(m).model.language_model.embed_tokens.weight.requires_grad_(True)
    with pytest.raises(NotImplementedError, match="T16"):
        engine(m, engine_config=loss_fn.keywords["config"].engine)._build_fsdp_module(m)


def test_fsdp2_two_ranks(tiny, tmp_path):
    """fsdp_worker.py on 2 ranks: verl's FSDP2 actor as T12, T13, T5, T15 and T16 build it, trained by our step."""
    out = tmp_path / "fsdp"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                        "-m", "training.verl_ext.tests.fsdp_worker", str(tiny), str(out)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    for rank in range(2):
        got = json.loads((out / f"rank{rank}.json").read_text())
        # T5: the per-layer embeddings stay a plain CPU tensor, with rank 0's values on every rank
        assert got["ple"] == {"plain": True, "device": "cpu", "requires_grad": False, "equal": True}, got
        # T16: the token embedding, also the LM head, is not sharded either: rank 0's values on every rank
        assert got["embed"] == {"plain": True, "device": "cpu", "requires_grad": False, "equal": True,
                                "tied": True}, got
        # T12: the base stays bf16 and the LoRA fp32, no autocast; 6 decoder layers + the root, all sharded
        assert got["dtypes"] == {"lora": ["torch.float32"], "base": ["torch.bfloat16"]}, got
        assert (got["autocast"], got["scaler"]) == ("torch.float32", None), got
        assert got["sharded"] is True and got["fsdp_modules"] == 7, got
        assert got["reshard_after_forward"] == [False] + [True] * 6, got                # T15: the root stays gathered
        assert got["buffers_differ"] == [] and got["n_buffers"] == got["n_buffers_ref"] > 0, got
        # T13: the int64 parameter is a buffer; verl's own wrap fails on it
        assert got["int64_params"] == [] and "floating point" in got["unpatched_error"], got
        # one mini-batch over 2 ranks (one of them a padding row) trains as the unsharded model on the real rows
        assert got["loss"] == pytest.approx(got["loss_ref"], rel=1e-6) and got["loss_ref"] != 0, got
        assert got["grad_names_equal"] and got["grad_max"] > 0 and got["grad_diff"] <= 1e-6 * got["grad_max"], got
