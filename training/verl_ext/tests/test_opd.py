"""On-policy distillation (docs/opd.md): the run file, what check_try_rloo refuses, O1, M2, T8's distillation branch,
and one step of verl's distillation loss on rows scored by T4, against the loss computed by hand.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_opd.py -q      # ~1 min
"""
from __future__ import annotations

import asyncio
import inspect
import json
import math
import types
from functools import partial

import pytest
import torch
from omegaconf import OmegaConf

from training.verl_ext.tests import tiny_gemma
from training.verl_ext.tests.actor_rows import batch, engine, micro_batches, rollout, unpatched, value
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_advantage import config, kv_batch, trainer_base  # noqa: F401  (fixture)
from training.verl_ext.tests.test_compose import compose, own_leaves

RUN = "e2b_opd_v1"
OWN = {"trainer.experiment_name", "trainer.default_local_dir", "ext.harness.base_agent"}   # the rest as e4b_async_v1


# ---- the run file ----

def test_run_repeats_the_e4b_run_knobs():
    """The OPD run file repeats e4b_async_v1.yaml's run knobs (hydra reads its search path from the file named on the
    command line only, so one cannot include the other); it differs in its name, folder and start agent alone."""
    ours, theirs = own_leaves(f"{RUN}.yaml"), own_leaves("e4b_async_v1.yaml")
    assert ours.keys() - theirs.keys() == {"ext.harness.base_agent"} and theirs.keys() <= ours.keys()
    assert {k for k in theirs if ours[k] != theirs[k]} | {"ext.harness.base_agent"} == OWN


def test_run_composes():
    """verl's checks pass and check_try_rloo admits the run; the teacher's pool and lengths fit what the rollout
    serves; groups are not filtered by outcome; the start agent's LoRA has the trainer's rank."""
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import omega_conf_to_dataclass, validate_config

    from training.verl_ext.patches.trainer import check_try_rloo

    cfg = compose(config_name=RUN)
    OmegaConf.to_container(cfg, resolve=True)
    validate_config(config=cfg, use_reference_policy=need_reference_policy(cfg), use_critic=need_critic(cfg))
    check_try_rloo(cfg)
    rollout_cfg, model = cfg.actor_rollout_ref.rollout, cfg.actor_rollout_ref.model
    dist = omega_conf_to_dataclass(cfg.distillation)          # runs verl's validate_and_prepare_for_distillation
    (key, teacher), = dist.teacher_models.items()
    inf = teacher.inference
    assert key == "default" and dist.distillation_loss.loss_settings.use_estimator
    assert teacher.num_replicas * inf.tensor_model_parallel_size == cfg.distillation.n_gpus_per_node == 2
    assert (inf.prompt_length, inf.response_length, inf.max_model_len) == (rollout_cfg.max_model_len, 1,
                                                                           rollout_cfg.max_model_len + 1)
    assert inf.temperature == 1.0 and inf.name == "vllm"
    assert (cfg.trainer.n_gpus_per_node, rollout_cfg.n_gpus_per_node) == (1, 1)
    assert cfg.algorithm.filter_groups.enable is False
    assert cfg.algorithm.rollout_correction.score_centering is False
    assert cfg.actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering is False
    assert (rollout_cfg.temperature, rollout_cfg.top_k, rollout_cfg.top_p) == (0.7, 64, 0.95)
    agent = ROOT / cfg.ext.harness.base_agent
    adapter = json.loads((ROOT / model.lora_adapter_path / "adapter_config.json").read_text())
    assert (adapter["r"], adapter["lora_alpha"]) == (model.lora_rank, model.lora_alpha)
    assert "gemma-4-e2b" in (agent / "agent.yaml").read_text() and model.path.endswith("gemma-4-e2b-it-qat-w4a16-ct")
    assert cfg.ext.sandbox.host == "revideo" and cfg.ext.sandbox.slots >= rollout_cfg.n


def test_e4b_run_has_no_distillation():
    assert not compose().distillation.enabled


@pytest.mark.parametrize("override, key", [
    ("distillation.distillation_loss.loss_mode=forward_kl_topk", "loss_mode estimator"),   # needs the full logits
    ("distillation.distillation_loss.use_task_rewards=true", "use_task_rewards"),
    ("distillation.distillation_loss.use_policy_gradient=false", "use_policy_gradient"),
])
def test_refuses(override, key):
    from training.verl_ext.patches.trainer import check_try_rloo

    with pytest.raises(ValueError, match=key):
        check_try_rloo(compose([override], config_name=RUN))


# ---- O1: the teacher scores every row ----

def test_o1_scores_every_row_but_the_last():
    """The rows before the last go to verl's per-output call, with the try's kwargs; one output, or none, is left to
    verl's postprocess."""
    from training.verl_ext.patches.agent_loop import score_rows_but_last

    calls = []

    class Worker:
        async def _compute_teacher_logprobs(self, output, prompt_ids, response_ids, validate, sample_kwargs):
            calls.append((output, prompt_ids, response_ids, validate, sample_kwargs))
            await asyncio.sleep(0)

    rows = [types.SimpleNamespace(prompt_ids=[1, 2], response_ids=[3]),
            types.SimpleNamespace(prompt_ids=[1, 2, 3, 4], response_ids=[5, 6]),
            types.SimpleNamespace(prompt_ids=[9], response_ids=[2])]
    asyncio.run(score_rows_but_last(Worker(), rows, False, {"uid": "u", "session_id": 3}))
    assert [c[0] for c in calls] == rows[:2]
    assert calls[1][1:] == ([1, 2, 3, 4], [5, 6], False, {"uid": "u", "session_id": 3})
    calls.clear()
    for one in (rows[:1], rows[0], []):
        asyncio.run(score_rows_but_last(Worker(), one, False, {}))
    assert calls == []


def test_o1_lands_on_verls_postprocess_which_scores_the_last_output_only():
    """O1 wraps the v1 worker's postprocess; verl's own scores outputs[-1] alone (its TODO). If verl starts scoring
    every output, this fails: O1 would then score each row twice."""
    import training.verl_ext  # noqa: F401  (our patches)
    from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ

    from training.verl_ext.patches.registry import marks

    assert "O1" in marks(AgentLoopWorkerTQ._agent_loop_postprocess)
    src = inspect.getsource(unpatched(AgentLoopWorkerTQ._agent_loop_postprocess))
    assert src.count("self._compute_teacher_logprobs(") == 1 and "final_output = outputs[-1]" in src


# ---- M2: the teacher's numbers ----

def test_m2_sums_and_finish():
    from training.verl_ext.ops import teacher_stats

    lq = torch.tensor([0.0, -0.5, -1.0])            # the first token's kept set is that token alone
    lt = torch.tensor([-1.0, -0.2, -3.0])
    sums = teacher_stats.sums(lq, lt, torch.tensor([1, 3, 2]), torch.tensor([False, False, True]), clamp=1.5,
                              tau=0.5)                         # lt / tau = [-2, -0.4, -6]: k1_tau = [2, -0.1, 5]
    assert sums == pytest.approx({f"verl_ext/m2/{k}": v for k, v in
                                  {"n": 3, "k1": 2.7, "clamped": 1, "below_half": 2, "one_n": 1, "one_below_half": 1,
                                   "one_k1": 1.0, "shifted": 1, "k1_tau": 6.9, "clamped_tau": 2}.items()})
    out = teacher_stats.finish({f"actor/{k}": [v] for k, v in sums.items()} | {"actor/loss": [0.1]})
    assert out == pytest.approx({"verl_ext/teacher/k1": 0.9, "verl_ext/teacher/clamped_share": 1 / 3,
                                 "verl_ext/teacher/teacher_below_half": 2 / 3,
                                 "verl_ext/teacher/one_token_share": 1 / 3,
                                 "verl_ext/teacher/one_token_teacher_below_half": 1.0,
                                 "verl_ext/teacher/one_token_k1": 1.0, "verl_ext/teacher/multi_token_k1": 0.85,
                                 "verl_ext/teacher/shifted_share": 1 / 3, "verl_ext/teacher/k1_tau": 2.3,
                                 "verl_ext/teacher/clamped_share_tau": 2 / 3})
    assert teacher_stats.finish({"actor/loss": [0.1]}) == {}


# ---- T8 with distillation on ----

def distill_config():
    return config(distillation={"enabled": True, "distillation_loss": {"loss_mode": "k1", "use_policy_gradient": True,
                                                                        "use_task_rewards": False}},
                  actor_rollout_ref__actor__policy_loss__rollout_correction__score_centering=False)


M1 = {"verl_ext/m1/s0/n": [4.0], "verl_ext/m1/s0/k3": [0.0], "verl_ext/m1/s0/capped": [0.0],
      "verl_ext/m1/s0/w": [4.0], "verl_ext/m1/s0/w2": [4.0]}
M2 = {"verl_ext/m2/n": [4.0], "verl_ext/m2/k1": [2.0], "verl_ext/m2/clamped": [0.0], "verl_ext/m2/below_half": [1.0],
      "verl_ext/m2/one_n": [2.0], "verl_ext/m2/one_below_half": [1.0], "verl_ext/m2/one_k1": [1.5],
      "verl_ext/m2/shifted": [0.0], "verl_ext/m2/k1_tau": [3.0], "verl_ext/m2/clamped_tau": [1.0]}


def test_t8_distillation_step(trainer_base):  # noqa: F811
    """A distillation step: verl's worker gets the same call as a task step (one mini-batch, the tries as divisor),
    with the estimator's flags; it runs when tokens are trained even with no task advantage; M2 comes back as
    verl_ext/teacher/*."""
    sent = []

    class Group:
        def update_actor(self, batch):
            sent.append(dict(batch.extra_info))
            return {"metrics": {"mfu": 0.1, "loss": [0.5], "grad_norm": [0.23], **M1, **M2}}

    fake = types.SimpleNamespace(config=distill_config(), actor_rollout_wg=Group(), use_critic=False, global_steps=4)
    metrics = {"verl_ext/signal_tokens": 0, "verl_ext/trained_tokens": 4}
    trainer_base.PPOTrainer._update_actor(fake, kv_batch(["g_0_0", "g_0_1", "g_1_0"]), metrics)
    assert sent[0]["distillation_use_topk"] is False and sent[0]["distillation_only"] is False
    assert sent[0]["score_centering"] is False and sent[0]["global_batch_size"] == 2      # g_0 has two rows
    assert metrics["verl_ext/skipped_no_signal"] == 0 and not any("m2" in k for k in metrics)
    assert metrics["verl_ext/teacher/k1"] == 0.5 and metrics["verl_ext/teacher/one_token_share"] == 0.5
    assert metrics["verl_ext/teacher/one_token_k1"] == 0.75 and metrics["verl_ext/teacher/multi_token_k1"] == 0.25
    assert metrics["verl_ext/teacher/k1_tau"] == 0.75 and metrics["verl_ext/teacher/clamped_share_tau"] == 0.25


def test_t8_distillation_skips_only_without_trained_tokens(trainer_base):  # noqa: F811
    class Group:
        def update_actor(self, batch):
            raise AssertionError("update_actor called on a step with no trained token")

    fake = types.SimpleNamespace(config=distill_config(), actor_rollout_wg=Group(), use_critic=False, global_steps=4)
    metrics = {"verl_ext/signal_tokens": 5, "verl_ext/trained_tokens": 0}
    assert trainer_base.PPOTrainer._update_actor(fake, kv_batch(["g_0_0"]), metrics) is not None
    assert metrics["verl_ext/skipped_no_signal"] == 1
    with pytest.raises(RuntimeError, match="trained_tokens"):
        trainer_base.PPOTrainer._update_actor(fake, kv_batch(["g_0_0"]), {"verl_ext/signal_tokens": 5})


def test_t8_distillation_stops_without_teacher_sums(trainer_base):  # noqa: F811
    class Group:
        def update_actor(self, batch):
            return {"metrics": {"mfu": 0.1, "loss": [0.5], "grad_norm": [0.23], **M1}}

    fake = types.SimpleNamespace(config=distill_config(), actor_rollout_wg=Group(), use_critic=False, global_steps=4)
    with pytest.raises(RuntimeError, match="teacher_logprobs"):
        trainer_base.PPOTrainer._update_actor(fake, kv_batch(["g_0_0"]), {"verl_ext/trained_tokens": 3})


# ---- one step: T4's kept-set log-probs through verl's distillation loss ----

@pytest.fixture(scope="module")
def model(tmp_path_factory):
    m = tiny_gemma.load(tiny_gemma.save(tmp_path_factory.mktemp("tiny")), torch.float32)
    m.train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})    # as T1 sets it
    return m


@pytest.fixture
def on_cpu(monkeypatch, one_rank_group):
    """verl has no CPU platform (its device helpers raise without a GPU): point them at the CPU."""
    import training.verl_ext  # noqa: F401  (applies our patches, as in a worker)
    import verl.utils.device as device
    import verl.workers.engine.fsdp.transformer_impl as impl

    for mod in (device, impl):
        monkeypatch.setattr(mod, "get_device_id", lambda: "cpu")
        monkeypatch.setattr(mod, "get_device_name", lambda: "cpu")


def by_hand(lq, lt, old, G, C, clamp=10.0, eps=0.2, dual=3.0):
    """verl's k1 distillation loss on one row's trained tokens: advantage -clamp(lq - lt), its vanilla PPO loss
    (core_algos.compute_policy_loss_vanilla, dual clip), summed over the row / G rows / C (seq-mean-token-sum-norm)."""
    adv = -(lq - lt).clamp(-clamp, clamp)
    ratio = (lq - old).clamp(-20, 20).exp()
    clipped = torch.maximum(-adv * ratio, -adv * ratio.clamp(1 - eps, 1 + eps))
    return torch.where(adv < 0, torch.minimum(-adv * dual, clipped), clipped).sum() / G / C


def test_distillation_step_matches_by_hand(model, on_cpu):
    """Rows sampled from the tiny model as vLLM samples them (a perturbed sampler, so the ratios are not 1; a tool
    span, untrained), each with a teacher's log-prob per token, some far enough off the student's to hit the clamp.
    verl's loss as the OPD run builds it, on T4's log pi_S, equals the formula; M2's sums are the trained tokens';
    the backward reaches the LoRA."""
    from verl.trainer.distillation import distillation_ppo_loss
    from verl.utils.config import omega_conf_to_dataclass

    from training.verl_ext.ops import kept_step

    cfg = compose(config_name=RUN)
    loss_fn = partial(distillation_ppo_loss, config=omega_conf_to_dataclass(cfg.actor_rollout_ref.actor),
                      distillation_config=omega_conf_to_dataclass(cfg.distillation))
    gen = torch.Generator().manual_seed(1)
    samples = [rollout(model, gen, P=7, R=14, adv=0.0, tool=(5, 6, 7)), rollout(model, gen, P=4, R=9, adv=0.0)]
    for s in samples:
        s["teacher_logprobs"] = -12.0 * torch.rand(s["input_ids"].numel(), 1, generator=gen)
    data = batch(samples, score_centering=False, distillation_use_topk=False, distillation_only=False)
    eng, n_clamped = engine(model), 0
    for mb in micro_batches(data):
        row = kept_step.read_row(mb)
        model.zero_grad(set_to_none=True)
        loss, out = eng.forward_step(mb, loss_fn, False)
        lq = out["model_output"]["log_probs"].values()[row.t].double()
        lt = mb["teacher_logprobs"].values().reshape(-1)[row.t].double()
        old = mb["old_log_probs"].values()[mb["response_mask"].values().bool()].double()
        assert loss.item() == pytest.approx(by_hand(lq, lt, old, G=len(samples), C=4096).item(), rel=1e-5)
        m = out["metrics"]
        assert value(m["verl_ext/m2/n"])[1] == row.t.numel()
        assert value(m["verl_ext/m2/k1"])[1] == pytest.approx(float((lq - lt).sum()), rel=1e-6)
        assert value(m["verl_ext/m2/one_n"])[1] == float((row.in_s.sum(1) == 1).sum())
        tau = kept_step.temperature_of(mb)
        assert tau == 0.7 and value(m["verl_ext/m2/k1_tau"])[1] == pytest.approx(float((lq - lt / tau).sum()), rel=1e-6)
        n_clamped += int(value(m["verl_ext/m2/clamped"])[1])
        loss.backward()
        grads = [p.grad for n, p in model.named_parameters() if p.requires_grad and "lora" in n]
        assert grads and any(g is not None and g.abs().sum() > 0 for g in grads)
    assert n_clamped > 0 and math.isfinite(loss.item())
