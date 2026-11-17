"""On-policy distillation (docs/opd.md): the run file, what check_try_rloo refuses, O1, O2, M2, T8's distillation branch,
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
import yaml
from omegaconf import OmegaConf

from training.verl_ext.tests import tiny_gemma
from training.verl_ext.tests.actor_rows import batch, engine, micro_batches, rollout, unpatched, value
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_advantage import config, kv_batch, trainer_base  # noqa: F401  (fixture)
from training.verl_ext.tests.test_compose import compose, own_leaves

RUN = "e2b_opd_v1"
OWN = {"trainer.experiment_name", "trainer.default_local_dir", "ext.harness.base_agent",
       "ext.reward.outcome"}    # at_cut (standing order for RL runs); the rest as e4b_async_v1


# ---- the run file ----

def test_run_repeats_the_e4b_run_knobs():
    """The OPD run file repeats e4b_async_v1.yaml's run knobs (hydra reads its search path from the file named on the
    command line only, so one cannot include the other); it differs in its name, folder, start agent and reward grading (at the cut) alone."""
    ours, theirs = own_leaves(f"{RUN}.yaml"), own_leaves("e4b_async_v1.yaml")
    assert ours.keys() - theirs.keys() == {"ext.harness.base_agent"} and theirs.keys() <= ours.keys()
    # the cut: e4b_async_v1 moved to the SFT harness's 480 s on 2026-11-17 (4c088f5); the run-1 files keep the 330 s
    # they ran with, and e4b_opd_v3 carries the 480 s (test_e4b_run3_is_run2_with_the_sft_prompt)
    assert ours["ext.harness.kaggle_clock_cut_s"] == 330 and theirs["ext.harness.kaggle_clock_cut_s"] == 480
    assert {k for k in theirs if ours[k] != theirs[k]} | {"ext.harness.base_agent"} == OWN | {"ext.harness.kaggle_clock_cut_s"}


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
    scale = inf.engine_kwargs["vllm"]["hf_overrides"]["text_config"]["logit_scale"]    # O2, as verl's server reads it
    assert scale * rollout_cfg.temperature == pytest.approx(1.0, abs=1e-12)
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
    ("actor_rollout_ref.rollout.temperature=1.0", "logit_scale"),          # O2: the teacher would stay at 0.7
    ("distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.hf_overrides.text_config.logit_scale=1.0",
     "logit_scale"),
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

    from ray.actor import ActorClass

    from training.verl_ext.patches.agent_loop import actor_class
    from training.verl_ext.patches.registry import marks

    assert isinstance(AgentLoopWorkerTQ, ActorClass)         # @ray.remote: the module holds Ray's wrapper
    real = AgentLoopWorkerTQ.__ray_metadata__.modified_class  # the class Ray pickles to build each actor
    assert actor_class(AgentLoopWorkerTQ) is real and "_agent_loop_postprocess" in vars(real)   # its own copy
    assert "O1" in marks(real._agent_loop_postprocess)
    from ray import cloudpickle                              # as Ray ships the class to the actor's process
    assert "O1" in marks(cloudpickle.loads(cloudpickle.dumps(real))._agent_loop_postprocess)
    src = inspect.getsource(unpatched(real._agent_loop_postprocess))
    assert src.count("self._compute_teacher_logprobs(") == 1 and "final_output = outputs[-1]" in src


# ---- O2: the teacher at the rollout temperature ----

def test_o2_teacher_logits_at_the_rollout_temperature():
    """Gemma 4's logits layer takes its scale from the text config's logit_scale (its __init__ is patched): the
    teacher's logits are then softcap(l) / T, what T4 takes for the student's (kept_scorer.py: z = cap * tanh(x /
    cap) / temperature). A config without logit_scale keeps the scale at 1."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.models import gemma4

    from training.verl_ext.patches.registry import marks
    from training.verl_ext.patches.rollout import scale_logits_to_config

    assert "O2" in marks(gemma4.Gemma4ForCausalLM.__init__)
    raw = 40.0 * torch.randn(3, 11, generator=torch.Generator().manual_seed(0))
    with set_current_vllm_config(VllmConfig()):                    # vLLM builds its layers inside one
        teacher, student = (types.SimpleNamespace(config=c, logits_processor=LogitsProcessor(
            11, logits_as_input=True, soft_cap=30.0)) for c in (types.SimpleNamespace(logit_scale=1 / 0.7),
                                                                types.SimpleNamespace()))
    scale_logits_to_config(teacher)
    scale_logits_to_config(student)
    assert torch.allclose(teacher.logits_processor(None, raw.clone()), 30.0 * torch.tanh(raw / 30.0) / 0.7)
    assert student.logits_processor.scale == 1.0
    assert torch.allclose(student.logits_processor(None, raw.clone()), 30.0 * torch.tanh(raw / 30.0))


# ---- M2: the teacher's numbers ----

def test_m2_sums_and_finish():
    from training.verl_ext.ops import teacher_stats

    lq = torch.tensor([0.0, -0.5, -1.0])            # the first token's kept set is that token alone
    lt = torch.tensor([-1.0, -0.2, -3.0])
    sums = teacher_stats.sums(lq, lt, torch.tensor([1, 3, 2]), torch.tensor([False, False, True]), clamp=1.5)
    assert sums == pytest.approx({f"verl_ext/m2/{k}": v for k, v in
                                  {"n": 3, "k1": 2.7, "clamped": 1, "below_half": 2, "one_n": 1, "one_below_half": 1,
                                   "one_k1": 1.0, "shifted": 1}.items()})
    out = teacher_stats.finish({f"actor/{k}": [v] for k, v in sums.items()} | {"actor/loss": [0.1]})
    assert out == pytest.approx({"verl_ext/teacher/k1": 0.9, "verl_ext/teacher/clamped_share": 1 / 3,
                                 "verl_ext/teacher/teacher_below_half": 2 / 3,
                                 "verl_ext/teacher/one_token_share": 1 / 3,
                                 "verl_ext/teacher/one_token_teacher_below_half": 1.0,
                                 "verl_ext/teacher/one_token_k1": 1.0, "verl_ext/teacher/multi_token_k1": 0.85,
                                 "verl_ext/teacher/shifted_share": 1 / 3})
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
      "verl_ext/m2/shifted": [0.0]}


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
        n_clamped += int(value(m["verl_ext/m2/clamped"])[1])
        loss.backward()
        grads = [p.grad for n, p in model.named_parameters() if p.requires_grad and "lora" in n]
        assert grads and any(g is not None and g.abs().sum() > 0 for g in grads)
    assert n_clamped > 0 and math.isfinite(loss.item())


# ---- the A/B's untruncated arm (docs/opd.md 4.5): opd_ab/kept.yaml vs opd_ab/full.yaml ----

AB_DIFF = {"actor_rollout_ref.rollout.top_k", "actor_rollout_ref.rollout.top_p", "actor_rollout_ref.rollout.topk_log_probs",
           "ext.support.source", "ext.harness.base_agent", "actor_rollout_ref.model.lora_adapter_path",
           "trainer.experiment_name", "trainer.default_local_dir", "actor_rollout_ref.rollout.trace.experiment_name"}


def arm(name: str, *overrides):
    return compose([f"+opd_ab={name}", *overrides], config_name=RUN)


def test_ab_arms_differ_in_the_support_only():
    """Both arms pass verl's checks and check_try_rloo and differ in the sampler's cut, the head, the scorer and
    their names alone; both start from the same adapter bytes; each agent samples as its arm's rollout says."""
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    from training.verl_ext import rows
    from training.verl_ext.patches.trainer import check_try_rloo
    from training.verl_ext.tests.test_compose import leaves

    cfgs = {name: arm(name) for name in ("kept", "full")}
    flat = {}
    for name, cfg in cfgs.items():
        validate_config(config=cfg, use_reference_policy=need_reference_policy(cfg), use_critic=need_critic(cfg))
        check_try_rloo(cfg)
        flat[name] = dict(leaves(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))))
    assert {k for k in flat["kept"].keys() | flat["full"].keys() if flat["kept"].get(k) != flat["full"].get(k)} == AB_DIFF
    for name, want in (("kept", (1.0, 64, 0.95, 65)), ("full", (1.0, -1, 1.0, 0))):
        ro = cfgs[name].actor_rollout_ref.rollout
        assert (ro.temperature, ro.top_k, ro.top_p, ro.topk_log_probs) == want
        assert (ro.n, cfgs[name].data.train_batch_size, cfgs[name].trainer.total_training_steps) == (1, 64, 40)
        assert rows.agent_sampling(ROOT / cfgs[name].ext.harness.base_agent) == dict(zip(
            ("temperature", "top_k", "top_p"), want[:3]))
    adapters = [ROOT / cfgs[name].actor_rollout_ref.model.lora_adapter_path / "adapter_model.safetensors"
                for name in ("kept", "full")]
    if not all(a.exists() for a in adapters):
        pytest.skip("the start adapters are not on this machine (gitignored)")
    assert adapters[0].read_bytes() == adapters[1].read_bytes()


E4B_DIFF = {"actor_rollout_ref.model.path", "actor_rollout_ref.rollout.prometheus.served_model_name",
            "actor_rollout_ref.model.lora_adapter_path", "ext.harness.base_agent",
            "trainer.experiment_name", "trainer.default_local_dir", "actor_rollout_ref.rollout.trace.experiment_name",
            "trainer.n_gpus_per_node", "distillation.n_gpus_per_node",
            "ext.sandbox.image_keep_s", "ext.sandbox.prefetch"}   # separate_1p2_t1: 2 trainer GPUs, 1 teacher


def test_e4b_run_is_the_kept_arm_on_e4b():
    """e4b_opd_v1.yaml (the real run, 2026-11-14) is the A/B's kept arm with the E4B student, its start agent at
    temperature 1.0, the reward graded at the cut, two trainer GPUs and one teacher replica (E4B needs the
    memory, 2026-11-14), and its own names; it passes verl's checks and check_try_rloo."""
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    from training.verl_ext import rows
    from training.verl_ext.patches.trainer import check_try_rloo
    from training.verl_ext.tests.test_compose import leaves

    e4b = compose(config_name="e4b_opd_v1")
    validate_config(config=e4b, use_reference_policy=need_reference_policy(e4b), use_critic=need_critic(e4b))
    check_try_rloo(e4b)
    a, b = (dict(leaves(OmegaConf.create(OmegaConf.to_container(c, resolve=True)))) for c in (arm("kept"), e4b))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == E4B_DIFF
    assert "e4b" in e4b.actor_rollout_ref.model.path and e4b.ext.reward.outcome == "at_cut"
    assert rows.agent_sampling(ROOT / e4b.ext.harness.base_agent) == {"temperature": 1.0, "top_k": 64, "top_p": 0.95}


def test_e4b_run2_is_run1_with_the_merged_prompt_on_a_vast_dock():
    """e4b_opd_v2.yaml (2026-11-15) is e4b_opd_v1 with only the start agent (the Kaggle-merged prompt at temperature
    1.0), the Docker host (sandbox vast_dock, 64 slots, prefetch 32) and its own names changed."""
    from training.verl_ext import rows
    from training.verl_ext.tests.test_compose import leaves

    v1, v2 = (dict(leaves(OmegaConf.create(OmegaConf.to_container(compose(config_name=n), resolve=True))))
              for n in ("e4b_opd_v1", "e4b_opd_v2"))
    changed = {k for k in v1.keys() | v2.keys() if v1.get(k) != v2.get(k)}
    sandbox = {k for k in changed if k.startswith("ext.sandbox.")}
    assert changed - sandbox == {"trainer.experiment_name", "trainer.default_local_dir",
                                 "actor_rollout_ref.rollout.trace.experiment_name", "ext.harness.base_agent",
                                 "actor_rollout_ref.model.lora_adapter_path"}   # the new agent's copy, same bytes
    assert v2["ext.sandbox.host"] == "gm-dock" and v2["ext.sandbox.slots"] == 64 and v2["ext.sandbox.prefetch"] == 32
    agent = ROOT / v2["ext.harness.base_agent"]
    assert rows.agent_sampling(agent) == {"temperature": 1.0, "top_k": 64, "top_p": 0.95}
    assert "Call plan" in (agent / "prompts/system.md").read_text()          # the merged prompt, not pe05's


def test_e4b_run3_is_run2_with_the_sft_prompt():
    """e4b_opd_v3.yaml (2026-11-17) is e4b_opd_v2 with the SFT prompt and harness limits RL has since 4c088f5: start agent
    rl_start_e4b_sft50_t1 (rl_start_e4b_sft50 at temperature 1.0), the cut at 480 Kaggle-s, the tasks train_v4 (as
    e4b_async_v1), and its own names. The teacher still scores at the rollout temperature (O2)."""
    from training.verl_ext import rows
    from training.verl_ext.tests.test_compose import leaves

    v2, v3, rl = (dict(leaves(OmegaConf.create(OmegaConf.to_container(compose(config_name=n), resolve=True))))
                  for n in ("e4b_opd_v2", "e4b_opd_v3", "e4b_async_v1"))
    tasks = {"data.deck.outside_jsonl", "data.train_files", "data.val_files", "ext.tasks.outside_jsonl"}
    changed = {k for k in v2.keys() | v3.keys() if v2.get(k) != v3.get(k)}
    assert changed == tasks | {"trainer.experiment_name", "trainer.default_local_dir",
                               "actor_rollout_ref.rollout.trace.experiment_name", "ext.harness.base_agent",
                               "actor_rollout_ref.model.lora_adapter_path", "ext.harness.kaggle_clock_cut_s"}
    assert all(v3[k] == rl[k] for k in tasks) and v3["ext.harness.kaggle_clock_cut_s"] == rl["ext.harness.kaggle_clock_cut_s"]

    agent, rl_agent = ROOT / v3["ext.harness.base_agent"], ROOT / rl["ext.harness.base_agent"]
    assert agent.name == "rl_start_e4b_sft50_t1" and rl_agent.name == "rl_start_e4b_sft50"
    for f in ("agent.yaml", "eval_config.yaml", "prompts/system.md", "adapters/main_lora/adapter_config.json"):
        assert (agent / f).read_bytes() == (rl_agent / f).read_bytes(), f
    limits = yaml.safe_load((agent / "eval_config.yaml").read_text())["evaluation"]
    assert v3["ext.harness.kaggle_clock_cut_s"] == 60 * limits["max_time_minutes"] == 480 and limits["max_tool_calls"] == 50
    sampling = rows.agent_sampling(agent)
    assert sampling == {"temperature": 1.0, "top_k": 64, "top_p": 0.95}
    assert {k: v for k, v in rows.agent_sampling(rl_agent).items() if k != "temperature"} == \
        {k: v for k, v in sampling.items() if k != "temperature"}
    assert v3["actor_rollout_ref.rollout.temperature"] == sampling["temperature"]
    assert v3["distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.hf_overrides.text_config.logit_scale"] \
        == 1.0 / sampling["temperature"]


@pytest.mark.parametrize("name, overrides, match", [
    ("kept", ["ext.support.source=full"], "keep every token"),                      # a cut sampler, scored as uncut
    ("full", ["actor_rollout_ref.rollout.topk_log_probs=65"], "no head is read"),
    ("kept", ["ext.support.source=trainer"], "sampler .the kept set"),
])
def test_rules_refuse(name, overrides, match):
    """rows.Rules.from_verl_config stops at start on a support the sampler does not give (before it needs the
    tokenizer)."""
    from training.verl_ext import rows

    with pytest.raises(ValueError, match=match):
        rows.Rules.from_verl_config(arm(name, *overrides), None, ROOT)


def test_rules_full_arm():
    from transformers import AutoTokenizer

    from training.verl_ext import rows

    cfg = arm("full")
    model = ROOT / cfg.actor_rollout_ref.model.path
    if not model.exists():
        pytest.skip(f"{model} is not on this machine")
    r = rows.Rules.from_verl_config(cfg, AutoTokenizer.from_pretrained(model), ROOT)
    assert (r.k, r.full_vocab, r.sampling) == (0, True, {"temperature": 1.0, "top_k": -1, "top_p": 1.0})


def test_full_arm_refuses_score_centering():
    from training.verl_ext.patches.trainer import check_try_rloo

    with pytest.raises(ValueError, match="score_centering with ext.support.source full"):
        check_try_rloo(arm("full", "algorithm.rollout_correction.score_centering=true"))


def full_rows(model, gen):
    """Rows as the untruncated arm captures them: no head (topk_log_probs 0), a teacher log-prob per token."""
    samples = [rollout(model, gen, P=7, R=14, adv=0.0, tool=(5, 6, 7)), rollout(model, gen, P=4, R=9, adv=0.0)]
    for s in samples:
        for key in ("rollout_topk_ids", "rollout_topk_log_probs", "rollout_support_complete"):
            del s[key]
        s["teacher_logprobs"] = -12.0 * torch.rand(s["input_ids"].numel(), 1, generator=gen)
    return samples


def full_batch(samples, **flags):
    return batch(samples, **{"score_centering": False, "distillation_use_topk": False, "distillation_only": False,
                             "verl_ext_support": "full", **flags})


def opd_loss(cfg):
    from verl.trainer.distillation import distillation_ppo_loss
    from verl.utils.config import omega_conf_to_dataclass

    return partial(distillation_ppo_loss, config=omega_conf_to_dataclass(cfg.actor_rollout_ref.actor),
                   distillation_config=omega_conf_to_dataclass(cfg.distillation))


def test_full_vocab_step_matches_by_hand(model, on_cpu):
    """Rows without a head, scored over the whole vocabulary: each trained token's log-prob is log softmax(soft-capped
    logits / T) of the tiny model's own forward; verl's loss on them equals the formula; M2 counts no one-token kept
    set; the backward reaches the LoRA."""
    from training.verl_ext.ops import kept_step
    from training.verl_ext.tests.actor_rows import T

    loss_fn, samples = opd_loss(arm("full")), full_rows(model, torch.Generator().manual_seed(2))
    eng = engine(model)
    for mb in micro_batches(full_batch(samples)):
        row = kept_step.read_row(mb, full_vocab=True)
        ids = mb["input_ids"].values()
        with torch.no_grad():
            z = model(input_ids=ids[None], use_cache=False).logits[0].double()      # soft-capped by Gemma's head
        want = (z / T).log_softmax(-1)[row.t, ids[row.t + 1]]
        model.zero_grad(set_to_none=True)
        loss, out = eng.forward_step(mb, loss_fn, False)
        lq = out["model_output"]["log_probs"].values()[row.t].double()
        torch.testing.assert_close(lq, want, rtol=0, atol=2e-5)
        lt = mb["teacher_logprobs"].values().reshape(-1)[row.t].double()
        old = mb["old_log_probs"].values()[mb["response_mask"].values().bool()].double()
        assert loss.item() == pytest.approx(by_hand(lq, lt, old, G=len(samples), C=4096).item(), rel=1e-5)
        m = out["metrics"]
        assert value(m["verl_ext/m2/n"])[1] == row.t.numel()
        assert value(m["verl_ext/m2/k1"])[1] == pytest.approx(float((lq - lt).sum()), rel=1e-6)
        assert value(m["verl_ext/m2/one_n"])[1] == 0.0
        loss.backward()
        grads = [p.grad for n, p in model.named_parameters() if p.requires_grad and "lora" in n]
        assert grads and any(g is not None and g.abs().sum() > 0 for g in grads)


def test_full_vocab_step_refuses(model, on_cpu):
    """A full-vocabulary batch stops on: rows that carry a head (topk_log_probs left on), score centering on, a
    support T4 does not know, a trained token whose sampled log-prob is vLLM's -9999."""
    loss_fn, gen, eng = opd_loss(arm("full")), torch.Generator().manual_seed(3), engine(model)
    headed = rollout(model, gen, P=4, R=6, adv=0.0)
    headed["teacher_logprobs"] = torch.zeros(headed["input_ids"].numel(), 1)
    plain = full_rows(model, gen)[1]
    sentinel = {**plain, "old_log_probs": plain["old_log_probs"].clone().index_fill(0, torch.tensor([2]), -9999.0)}
    for sample, flags, err, match in (
            (headed, {}, ValueError, "carries the sampler's head"),
            (plain, {"score_centering": True}, NotImplementedError, "score centering"),
            (plain, {"verl_ext_support": "trainer"}, ValueError, "sampler or full"),
            (sentinel, {}, ValueError, "-9999")):
        mb, = micro_batches(full_batch([sample], **flags))
        with pytest.raises(err, match=match):
            eng.forward_step(mb, loss_fn, False)
