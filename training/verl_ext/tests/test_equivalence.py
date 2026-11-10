"""Phase 4, block E (docs/async_rl.md section 9): one verl training step on run 9's frozen step-14 batch updates the
adapter as run 9's trainer did.

    VERL_GPU_TESTS=1 VERL_GPU_TESTS_MB=30000 envs/verl/bin/python -m pytest -s training/verl_ext/tests/test_equivalence.py

~17 min on an RTX 5090, longer than a tool call: run it detached (setsid + tools/run_with_watchdog.py + a marker).
The actor is test_actor_parity's (verl's FSDP engine on E4B with the slice's start adapter, adapter_out_full_step)
with run 9's loss: REINFORCE on the kept-set log-probs, without token IS and score centering (recipe sc_tis turns both
on; run 9 had neither). The 61 trained segments of runs/rl/ref/e4b_v9_s0014_g4:
1. go through run 9's own step on the actor's module (pass 1): its scorer, bitwise equal to
   replays/verl_a_out/logprobs.pt as in test_actor_parity, and its loss and backward (train_step.train_batch's
   lines for one epoch), which gives run 9's gradients computed on verl's module; run 9's kept sets are rebuilt from
   the final hidden states (run9_heads);
2. become verl rows keyed `{task}_{try}_{row}`, their advantages from T7's function (ops/advantage.py
   try_advantages), which must equal run 9's (train_step.target_adv) on every trained token;
3. go through verl's own update twice: T8's PPOTrainer._update_actor, TrainingWorker.train_mini_batch (one
   mini-batch, the loss divided by the 32 tries), train_batch, the engine's forward_backward_batch with T4, its
   gradient clip and its AdamW step. Stand-ins replace the transport only: the worker group (TransferQueue's fetch of
   the rows, T8's extra_info as non-tensor fields, ActorRolloutRefWorker.update_actor's call of train_mini_batch) and
   the worker's __init__ (Ray and the process group: conftest's one_gpu_group).
   a. With T4's head rounding x = h . W to bf16 as run 9's scorer does (run9_rounding), no optimizer step: the same
      numbers in as run 9's trainer.
   b. T4 as built (x summed in fp32: up to 0.0997 from run 9's log-prob on one target, test_actor_parity), with the
      optimizer step.
The gradients the clip sees must meet the bars from the measured noise (replays/grads/noise.json: run 9's trainer
twice in one env; docs/async_rl.md, block E status), norm gap at most 4e-3 and 1 - cos at most 9.1e-5: pass 1's
against replays/grads/venv_a_out (verl's module computes run 9's gradients), (a)'s against both. The adapter after
(b)'s step must be within 10% of the update from that run's adapter_out. (b)'s gradient gaps are printed: what T4's
fp32 head changes, the rest of the step being the same.
The first run (2026-11-10) compared only (b) with run 9's run: norm 0.92% above, 1 - cos 8.2e-5, adapter 9.0%; the
loss matched run 9's log-probs (-0.0611859 against -0.0611803) and a toy put the fp32 head's effect on the norm at
0.02%, hence pass 1's gradients, which tell verl's module apart from verl's update path.
The second run failed on (a) alone: norm 0.95% from venv_a_out, nearly all of it in layers 0-16. Cause: T4's head
gathered h in bf16 and cast after, so its backward rounded each kept entry's term to bf16 and summed in bf16 (run 9's
sums in fp32); fixed in ops/kept_scorer.py and run9_rounding. The third run passes: pass 1 3.4e-3 / 4.5e-5, (a)
2.2e-3 / 4.4e-5, pass 1 against (a) 1.2e-3 / 6.2e-5, adapter 9.1%; (b) printed 4.3e-3 / 8.3e-5.
The three gradients are saved to runs/logs/equivalence/ (558 MB each) for a per-tensor look.

The second test turns the recipe's token IS and score centering on and compares T4 with verl's own step, the method
T4 replaces, on two windows of real rows (test_actor_wiring does it on the tiny model).
"""
from __future__ import annotations

import copy
import gzip
import json
import time
import types
from contextlib import ExitStack, contextmanager

import pytest
import torch

from training.verl_ext.tests.actor_rows import batch, fsdp_actor, nested, unpatched
from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_actor_parity import REF, run9, run9_heads, start_adapter, verl_row  # noqa: F401

GRADS = REF / "replays/grads"
OUT = ROOT / "runs/logs/equivalence"
RUN9_LOSS = ["algorithm.rollout_correction.rollout_is=null", "algorithm.rollout_correction.score_centering=false"]
NORM_GAP, ONE_MINUS_COS, UPDATE_SHARE = 4e-3, 9.1e-5, 0.10
WINDOW = 2048               # test 2: tokens per row, from 256 before the first trained token; verl's step builds
                            # fp32 logits over the full vocabulary (262,144) at every position
pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def actor(one_gpu_group):
    """test_actor_parity's actor with run 9's loss (no token IS, no score centering), the TrainingWorker around it and
    the composed config T8 reads."""
    return fsdp_actor([f"actor_rollout_ref.model.lora_adapter_path={start_adapter()}", *RUN9_LOSS])


def full(t: torch.Tensor) -> torch.Tensor:
    """A parameter or gradient, gathered if FSDP2 shards it, as fp32 on the CPU."""
    from torch.distributed.tensor import DTensor

    t = t.detach()
    return (t.full_tensor() if isinstance(t, DTensor) else t).float().cpu()


def peft_name(name: str) -> str:
    """The module's parameter name -> the saved adapter's key (PEFT drops the adapter name, `default`)."""
    return name.replace(".default.weight", ".weight")


def l2(x: dict, y: dict, key=lambda n: n) -> float:
    return sum(float(((x[n].double() - y[key(n)].double()) ** 2).sum()) for n in x) ** 0.5


def score(eng, cfg, seg, scorer, loss=None):
    """test_actor_parity's pass 1 on one segment: run 9's scorer on the actor's module, forward and backward as in its
    trainer's step, then run 9's kept sets on the final hidden states. loss(lp) -> the segment's loss, whose gradients
    add up on the module's parameters (None: 0, which only frees the graph, test_actor_parity docstring). -> log-probs
    (L - 1,), t, head_ids, head_lp on the CPU."""
    from training import gemma_lora
    from training.rl import train_step

    model = eng.module
    with eng.train_mode(zero_grad_on_exit=False), gemma_lora.sdpa_ctx(), gemma_lora.final_hidden(model) as grab:
        lp, _ = scorer(seg["ids"], seg["mask"], cfg.temperature, **train_step.score_kw(seg))
        h = grab.pop("h")[0].detach()
        t, _, head_ids, head_lp = run9_heads(h, gemma_lora.lm_head_weight(model), seg, cfg)
        (lp.sum() * 0.0 if loss is None else loss(lp)).backward()
    return lp.detach().float().cpu(), t.cpu(), head_ids.cpu(), head_lp.cpu()


def run9_loss(seg, algo, lcfg):
    """Run 9's loss on one segment at its epoch 0 (train_step.train_batch): old = lp itself."""
    from training.rl import losses, train_step

    def loss(lp):
        resp = torch.tensor(seg["mask"][1:], device=lp.device)
        return losses.segment_loss(algo.policy_loss, lp, lp.detach(), train_step.target_adv(seg, lp.device), resp,
                                   lcfg)[0]
    return loss


def run9_rounding(h, W, head_ids, in_s, cap: float, temperature: float):
    """T4's head (ops/kept_scorer.py kept_head_logp, the same lines) with run 9's rounding: x = h . W rounded to the
    LM head's dtype (bf16) in the forward, as run 9's full GEMM gives it (training/rl/logprob.py _SupportLogp), the
    gradient passed straight through in fp32, as run 9's analytic backward takes it."""
    n, K = head_ids.shape
    r, c = in_s.nonzero(as_tuple=True)
    ids = head_ids[r, c].long()
    x = (h.float()[r] * W[ids].detach().float()).sum(-1)
    x = x + (x.to(W.dtype).float() - x).detach()
    z = cap * torch.tanh(x / cap) / temperature
    table = torch.full((n, K), float("-inf"), device=h.device)
    table[~in_s.any(-1), 0] = 0.0
    table = table.index_put((r, c), z)
    return (table - table.logsumexp(-1, keepdim=True)).masked_fill(~in_s, float("-inf"))


def update(eng, worker, cfg, keys: list[str], by_key: dict, step: bool, signal: int) -> tuple[dict, dict]:
    """T8's PPOTrainer._update_actor over the rows, the transport stood in (module docstring). -> (the gradients the
    clip gets, fp32 on the CPU; verl's metrics). step=False: the optimizer does not step, so the weights and Adam's
    state stay as they were. signal: T7's count of tokens with a nonzero advantage, which T8 reads from the step's
    metrics (it skips a step with none)."""
    from transfer_queue import KVBatchMeta
    from verl.trainer.ppo.v1 import trainer_base
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine_workers import TrainingWorker

    class Group:
        """The actor's worker group as T8 calls it."""

        def update_actor(self, meta):
            data = nested([by_key[key] for key in meta.keys])
            tu.assign_non_tensor(data, **copy.deepcopy(meta.extra_info))
            return TrainingWorker.train_mini_batch(worker, data).cpu()

    lora = {n: p for n, p in eng.module.named_parameters() if p.requires_grad}
    seen, real_step = {}, eng.optimizer_step

    def optimizer_step():
        seen["grads"] = {n: full(p.grad) for n, p in lora.items()}
        if step:
            return real_step()
        return sum(float((g.double() ** 2).sum()) for g in seen["grads"].values()) ** 0.5

    eng.optimizer_step, metrics = optimizer_step, {"verl_ext/signal_tokens": signal}
    try:
        trainer_base.PPOTrainer._update_actor(
            types.SimpleNamespace(config=cfg, actor_rollout_wg=Group(), use_critic=False, global_steps=1),
            KVBatchMeta(keys=keys, tags=[{"is_padding": False}] * len(keys), partition_id="train"), metrics)
    finally:
        del eng.optimizer_step
    return seen["grads"], metrics


def test_one_step_like_run9(actor, run9, monkeypatch):
    from safetensors.torch import load_file
    from verl.trainer.ppo.v1 import trainer_base

    from training.rl import logprob, losses, train_step
    from training.verl_ext.ops import kept_step
    from training.verl_ext.ops.advantage import try_advantages
    from training.verl_ext.patches.registry import marks
    from training.verl_ext.patches.trainer import MIN_GROUP_SIZE
    from training.verl_ext.ref.replay import grad_diff

    eng, loss_fn, worker, cfg = actor
    r9, segments, ref = run9
    o, rw = r9.optim, cfg.ext.reward
    # run 9's optimizer and loss, as verl's engine and worker hold them
    assert (o.lr, tuple(o.betas), o.eps, o.weight_decay, o.warmup_steps) == (2e-5, (0.9, 0.999), 1e-8, 0.0, 0)
    assert all((g["lr"], tuple(g["betas"]), g["eps"], g["weight_decay"]) == (o.lr, tuple(o.betas), o.eps,
                                                                             o.weight_decay)
               for g in eng.optimizer.param_groups)
    assert eng.optimizer_config.clip_grad == o.max_grad_norm
    assert loss_fn.func.__name__ == "ppo_loss" and "T8" in marks(trainer_base.PPOTrainer._update_actor)
    assert rw.nudge_penalty == r9.rollout.nudge_penalty

    # 1-2: pass 1 (run 9's step on verl's module), the rows and their keys, T7's advantages
    slice_ = json.load(gzip.open(REF / "step/batch.json.gz", "rt"))
    tries = {t["rollout_id"]: t for t in slice_["tries"]}
    session = {rid: i for i, rid in enumerate(tries)}
    scorer = logprob.Scorer.from_config(eng.module, r9)
    whole = train_step.read_batch(REF / "step/batch.json.gz")
    assert r9.algo.ppo_epochs == 1 and r9.algo.policy_loss == "vanilla" and not r9.algo.use_kl_loss
    lcfg = losses.make_config(r9.algo, whole.n_tries, whole.n_tokens)
    lora = {n: p for n, p in eng.module.named_parameters() if p.requires_grad}
    eng.optimizer_zero_grad()
    keys, rewards, solved, rows, n_row = [], [], [], [], {}
    pass1, t0 = 0, time.time()
    for k, seg in enumerate(segments):
        lp, t, head_ids, head_lp = score(eng, r9, seg, scorer, run9_loss(seg, r9.algo, lcfg))
        pass1 += torch.equal(lp, ref[k])
        rid = seg["rollout_id"]
        n_row[rid] = n_row.get(rid, -1) + 1
        keys.append(f"{tries[rid]['task']}_{session[rid]}_{n_row[rid]}")
        rewards.append(tries[rid]["reward"])
        solved.append(tries[rid]["kind"] == "solved")
        rows.append(verl_row(seg, t, head_ids, head_lp))
        print(f"PASS1 {k} tokens={len(seg['ids'])} bitwise={torch.equal(lp, ref[k])} s={time.time() - t0:.0f}",
              flush=True)
    pass1_s = time.time() - t0
    grads_r9 = {n: full(p.grad) for n, p in lora.items()}
    eng.optimizer_zero_grad()
    torch.cuda.empty_cache()
    assert pass1 == len(segments) == 61
    L = max(len(s["ids"]) for s in segments)
    floors = torch.full((len(segments), L), float("nan"))
    masks = torch.zeros(len(segments), L, dtype=torch.long)
    for n, s in enumerate(segments):
        masks[n, :len(s["mask"])] = torch.tensor(s["mask"])
        for a, e, _ in s.get("adv_spans") or []:
            floors[n, a:e] = -rw.nudge_penalty
    adv, counts = try_advantages(keys, rewards, solved, floors, masks, min_group_size=MIN_GROUP_SIZE,
                                 outcome_mixed_only=rw.think_cap_penalty > 0 or rw.mask_forced_think_close)
    assert counts["tries"] == slice_["n_tries"] == 32
    for n, (s, row) in enumerate(zip(segments, rows)):
        a, m = adv[n, len(row["prompts"]):len(s["ids"])], row["loss_mask"].bool()
        assert torch.equal(a[m], row["advantages"][m]), n          # run 9's train_step.target_adv
        row["advantages"] = a
        row["token_versions"] = torch.zeros_like(row["responses"])  # H4: sampled by the policy before step 1
    by_key = dict(zip(keys, rows))

    # 3: verl's update, (a) with run 9's rounding and no step, then (b) as built with the step
    start = {n: full(p) for n, p in lora.items()}
    on_disk = load_file(str(start_adapter() / "adapter_model.safetensors"))
    assert len(start) == len(on_disk) == 516 and all(torch.equal(start[n], on_disk[peft_name(n)]) for n in start)
    t1 = time.time()
    with monkeypatch.context() as m:
        m.setattr(kept_step, "kept_head_logp", run9_rounding)
        grads_a, metrics_a = update(eng, worker, cfg, keys, by_key, step=False, signal=counts["signal_tokens"])
    assert all(torch.equal(full(p), start[n]) for n, p in lora.items())       # no step: the start weights
    t2 = time.time()
    grads, metrics = update(eng, worker, cfg, keys, by_key, step=True, signal=counts["signal_tokens"])
    assert counts["signal_tokens"] > 0 and metrics["verl_ext/skipped_no_signal"] == 0
    assert metrics["verl_ext/staleness/s0/token_share"] == 1.0                  # M1: all on-policy
    step_s = [round(t2 - t1, 1), round(time.time() - t2, 1)]

    after = {n: full(p) for n, p in lora.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(grads_r9, OUT / "grads_pass1_run9.pt")
    torch.save(grads_a, OUT / "grads_run9_rounding.pt")
    torch.save(grads, OUT / "grads_t4.pt")
    mine = {"pass1": grads_r9, "a": grads_a, "b": grads}
    vs = {}                          # run 9's runs (replays/grads) against this test's three gradients
    for name in ("venv_a_out", "venv_b_out", "verl_a_out"):
        g = torch.load(GRADS / f"{name}/grads.pt")
        assert g.keys() == grads.keys() == grads_a.keys() == grads_r9.keys()
        vs[name] = {k: grad_diff(g, x) for k, x in mine.items()}
        del g
    gd_r9, gd_a, gd = (vs["venv_a_out"][k] for k in ("pass1", "a", "b"))
    here = {"pass1_vs_a": grad_diff(grads_r9, grads_a), "pass1_vs_b": grad_diff(grads_r9, grads),
            "a_vs_b": grad_diff(grads_a, grads)}
    run9_after = load_file(str(GRADS / "venv_a_out/adapter_out/adapter_model.safetensors"))
    noise = json.loads((GRADS / "noise.json").read_text())
    r9m = json.loads((GRADS / "venv_a_out/train_metrics.json").read_text())["epochs"][0]
    diff = l2(after, run9_after, peft_name)
    got = {"segments": len(rows), "tries": counts["tries"], "mixed_groups": counts["mixed_groups"],
           "floored_tokens": counts["floored_tokens"], "pass1_s": round(pass1_s, 1), "step_s": step_s,
           "loss": [r9m["loss"], metrics_a["actor/loss"], metrics["actor/loss"]],
           "grad_norm": [r9m["grad_norm"], metrics_a["actor/grad_norm"], metrics["actor/grad_norm"]],
           "lr": metrics.get("actor/lr"), "grads_vs": vs, "grads_here": here,
           "adapter_diff_l2": diff, "update_l2": [noise["update_size"]["l2"], l2(after, start)],
           "update_share": diff / noise["update_size"]["l2"],
           "noise_update_share": noise["same_env"]["adapter_out"]["l2"] / noise["update_size"]["l2"],
           "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    print("\nEQUIV " + json.dumps(got), flush=True)
    assert abs(metrics["actor/grad_norm"] - gd["norm"][1]) <= 1e-4 * gd["norm"][1]      # the clip saw these
    for d in (gd_r9, gd_a, here["pass1_vs_a"]):
        assert d["norm_rel_gap"] <= NORM_GAP and d["one_minus_cos"] <= ONE_MINUS_COS, (d, got)
    assert got["update_share"] <= UPDATE_SHARE, got


@contextmanager
def fp32_head(model):
    """The LM head (the tied embedding, T16) as an fp32 copy, its input cast to fp32, outside autocast: verl's step
    then sees fp32 logits, as T4 scores, instead of bf16 ones (which alone move a log-prob by up to ~0.1)."""
    from training import gemma_lora

    lm = gemma_lora.base_of(model).get_output_embeddings()
    w32 = gemma_lora.lm_head_weight(model).detach().float()

    def forward(x):
        with torch.autocast("cuda", enabled=False):
            return torch.nn.functional.linear(x.float(), w32)

    lm.forward = forward
    try:
        yield
    finally:
        del lm.forward


@contextmanager
def t4_masks(model):
    """verl's own step calls the model with attention_mask=None. transformers builds no masks for an attention it
    does not know (masking_utils: custom attention "without equivalent mask creation"), and flex_swa_f32full then
    runs every layer as full causal attention, without the sliding layers' 512-token window (measured 2026-11-10:
    up to 10.8 nats on a 2048-token window). Training never runs verl's own forward (T4 replaces it and refuses the
    forward-only passes); this gives verl's step here the masks T4 passes, so the two differ only in what T4
    replaces."""
    from training import gemma_lora

    def hook(mod, args, kwargs):
        if kwargs.get("attention_mask") is None:
            masks = gemma_lora.attention_masks(model, kwargs["input_ids"].shape[-1])
            if masks:
                kwargs = {**kwargs, "attention_mask": masks}
        return args, kwargs

    handle = model.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def window(seg) -> tuple[int, dict]:
    """WINDOW tokens of a segment from 256 before its first trained token -> (its start a, a shorter row of the same
    fields). Its prompt starts mid-context, so the sampler's old log-probs and kept sets, which come from the full
    segment, no longer match the policy on it: the IS weights and the centering term move."""
    a = max(0, seg["mask"].index(1) - 256)
    return a, {**seg, "ids": seg["ids"][a:a + WINDOW], "mask": seg["mask"][a:a + WINDOW],
               "old_logp": seg["old_logp"][a:a + WINDOW], "back": None}


def test_tis_and_centering_match_verls_step(actor, run9):
    """The recipe's loss (token IS at threshold 2, score centering) on the real model: T4 against verl's own step on
    the windows of two segments with tool output inside (one positive, one negative advantage), segments without
    `back` (verl's step cannot shift a target) or nudge spans. The sampler's kept sets come from the full segment
    (window). Both under the actor's attention with T4's masks (t4_masks) and without autocast (T4 runs the model as
    run 9 did, the LoRA in fp32; verl's step would put it under bf16 autocast), verl's with fp32_head. Per row: the
    sampled token's log pi_S (verl: log p(y) - sc_log_support_mass) and the centering term within 1e-4, the loss
    within 1e-4 relative, the LoRA gradients within the gradient bars. Runs after the step of the test above. The
    per-token values of both paths are saved to runs/logs/equivalence/tis_sc_rows.pt.
    First full run (2026-11-10): the windows' kept sets were rebuilt on the windows themselves (so the centering term
    was ~0) and verl's step ran without masks: up to 10.8 nats apart, the cause in t4_masks."""
    from functools import partial

    from verl.trainer.ppo.score_centering import score_centering_ppo_loss
    from verl.utils.config import omega_conf_to_dataclass

    from training import gemma_lora
    from training.rl import logprob, train_step
    from training.verl_ext.ref.replay import grad_diff
    from training.verl_ext.tests.test_compose import compose

    eng, _, _, _ = actor
    r9, segments, _ = run9
    recipe = compose()
    rc = recipe.algorithm.rollout_correction
    assert rc.rollout_is == "token" and rc.rollout_is_threshold == 2.0 and rc.score_centering
    loss_fn = partial(score_centering_ppo_loss, config=omega_conf_to_dataclass(recipe.actor_rollout_ref.actor))
    picks = [k for k, s in enumerate(segments) if not train_step.score_kw(s) and not s.get("adv_spans")]
    picks = [max((k for k in picks if segments[k]["adv"] * sign > 0),
                 key=lambda k: (sum(1 for a, b in zip(window(segments[k])[1]["mask"], window(segments[k])[1]["mask"][1:])
                                    if a > b), sum(window(segments[k])[1]["mask"])))
             for sign in (1, -1)]
    scorer = logprob.Scorer.from_config(eng.module, r9)
    lora = {n: p for n, p in eng.module.named_parameters() if p.requires_grad}
    verl_step = types.MethodType(unpatched(type(eng).forward_step), eng)

    def at(nt, t):
        v = nt.values()
        return v[t.to(v.device)].float().cpu()

    found, rows = [], []
    for k in picks:
        a, seg = window(segments[k])
        # the sampler's kept sets, as at sampling time: from the full segment, at the window's trained positions
        _, t_full, ids_full, lp_full = score(eng, r9, segments[k], scorer)
        keep = (t_full >= a) & (t_full <= a + len(seg["ids"]) - 2)
        t, head_ids, head_lp = t_full[keep] - a, ids_full[keep], lp_full[keep]
        assert t.tolist() == [j for j in range(len(seg["mask"]) - 1) if seg["mask"][j + 1]]
        res = {}
        for name in ("t4", "verl"):
            eng.optimizer_zero_grad()
            torch.cuda.reset_peak_memory_stats()
            with ExitStack() as stack:
                stack.enter_context(eng.train_mode(zero_grad_on_exit=False))     # verl zeroes them on exit
                stack.enter_context(gemma_lora.sdpa_ctx())
                if name == "verl":
                    stack.callback(setattr, eng, "_autocast_dtype", eng._autocast_dtype)
                    stack.callback(delattr, eng, "forward_step")
                    eng.forward_step, eng._autocast_dtype = verl_step, torch.float32
                    stack.enter_context(fp32_head(eng.module))
                    stack.enter_context(t4_masks(eng.module))
                out = eng.forward_backward_batch(
                    batch([verl_row(seg, t, head_ids, head_lp)], return_model_output=True), loss_fn)
            mo = out["model_output"]
            raw = at(mo["log_probs"], t)
            mass = at(mo["sc_log_support_mass"], t) if name == "verl" else torch.zeros_like(raw)
            res[name] = {"loss": float(sum(out["loss"])), "lp": raw - mass, "raw": raw, "mass": mass,
                         "corr": at(mo["sc_correction"], t),
                         "grads": {n: full(p.grad) for n, p in lora.items()},
                         "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            del out, mo
        a, b = res["t4"], res["verl"]
        found.append({"k": k, "adv": segments[k]["adv"], "tokens": len(seg["ids"]), "targets": t.numel(),
                      "loss": [b["loss"], a["loss"]], "lp_max": float((a["lp"] - b["lp"]).abs().max()),
                      "corr_max": float((a["corr"] - b["corr"]).abs().max()),
                      "corr_scale": float(b["corr"].abs().max()), "grads": grad_diff(b["grads"], a["grads"]),
                      "peak_gb": [b["peak_gb"], a["peak_gb"]]})
        print("TIS_SC " + json.dumps(found[-1]), flush=True)
        rows.append({"k": k, "t": t, "y": torch.tensor(seg["ids"])[t + 1], "head_ids": head_ids, "head_lp": head_lp,
                     **{f"{n}_{f}": res[n][f] for n in res for f in ("lp", "raw", "mass", "corr")}})
    eng.optimizer_zero_grad()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(rows, OUT / "tis_sc_rows.pt")        # per trained token, both paths: for a failure's diagnosis
    for f in found:
        assert f["lp_max"] <= 1e-4 and f["corr_max"] <= 1e-4 and f["corr_scale"] > 1e-3, f
        assert f["loss"][1] == pytest.approx(f["loss"][0], rel=1e-4), f
        assert f["grads"]["norm_rel_gap"] <= NORM_GAP and f["grads"]["one_minus_cos"] <= ONE_MINUS_COS, f
