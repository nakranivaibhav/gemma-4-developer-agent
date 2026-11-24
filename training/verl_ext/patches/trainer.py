"""Patches on verl's PPO trainer: the batches it builds carry our fields in the shapes T4 reads (docs/async_rl.md 6).
Each patch wraps a trainer function and marks it (registry.mark)."""
from __future__ import annotations

import json
import logging
import math
import threading
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from training.verl_ext.patches.registry import mark, patch, when_imported

log = logging.getLogger(__name__)


@patch("T19")
def padding_rows_carry_back() -> None:
    """verl fills a batch with padding rows built from a real row (padding_utils.construct_minimal_padding_template):
    it rebuilds the fields it knows for a 128-token row and copies the rest. T6's `back` would keep the real row's
    length, and T4 raises on that row (block B review, 2026-11-09). The wrapper rebuilds `back` as zeros, one per
    token: every token of a padding row is predicted from the position before it, as without T6; T20's
    `turn_floor` as nan, one per response token (T7 gives padding rows advantage 0 anyway); and H4's
    `token_versions` as -1, one per response token (nothing trained). Test: test_actor_wiring.py.
    """
    def apply(mod: ModuleType) -> None:
        orig = mod.construct_minimal_padding_template

        def construct_minimal_padding_template(source_td, source_tag, eos_token_id):
            import torch

            sample, tag = orig(source_td, source_tag, eos_token_id)
            if "back" in sample:
                sample["back"] = torch.zeros(sample["input_ids"].size(0), dtype=sample["back"].dtype)
            if "turn_floor" in sample:                                  # T20: no floor
                sample["turn_floor"] = torch.full((sample["responses"].size(0),), float("nan"))
            if "token_versions" in sample:                              # H4: nothing trained
                sample["token_versions"] = torch.full((sample["responses"].size(0),), -1, dtype=torch.long)
            return sample, tag

        mod.construct_minimal_padding_template = mark(construct_minimal_padding_template, orig, "T19")

    when_imported("verl.trainer.ppo.padding_utils", apply)


EMPTY_GROUP = -1.0           # T21: the filter value of a finished group with no rows (no solved value can be -1)
RUBRIC_NO_SIGNAL = -2.0      # T21: the filter value of a no-pass group the rubric leaves without signal
RUBRIC_OVER_CAP = -3.0       # T21: a ranked no-pass rubric group evicted past sampler_kwargs.max_rubric_groups


def rubric_no_signal(mod: ModuleType, buf, partition_id: str, cache: dict) -> None:
    """T21's rubric part: classify newly finished no-pass groups that the trainer's rubric rule
    (ops/advantage.rubric_group) leaves without signal as RUBRIC_NO_SIGNAL, and when
    sampler_kwargs.max_rubric_groups is set, cap the number of live ranked no-pass rubric groups in the buffer to
    that limit (evicting oldest excess with RUBRIC_OVER_CAP so refill_fn immediately replaces them with fresh prompts
    and every batch guarantees at least batch_size - max_rubric_groups real pass/fail MIX groups)."""
    from training.verl_ext.ops.advantage import rubric_group, try_of

    rub_uids = buf.__dict__.setdefault("_verl_ext_rubric_uids", {}).setdefault(partition_id, set())
    rub_uids &= buf.finished_keys[partition_id]
    new = buf.finished_keys[partition_id] - cache.keys()
    keys = [k for k in buf.partitions[partition_id] if k.split("_")[0] in new]
    if keys:
        data = mod.tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["extra_fields"])
        tries: dict[str, dict[str, dict]] = {}                       # group -> try -> its reward_extra_info
        for key, value in zip(keys, data["extra_fields"], strict=True):
            extra = getattr(value, "data", value)
            info = extra.get("reward_extra_info", {}) if isinstance(extra, dict) else {}
            group, t = try_of(key)
            tries.setdefault(group, {})[t] = info
        for group, by_try in tries.items():
            infos = list(by_try.values())
            if not all("rubric_ok" in x and "solved" in x for x in infos):
                continue
            kind, _ = rubric_group([(bool(x["solved"]), x.get("rubric") if x.get("rubric_ok") else None,
                                     x.get("diff_id")) for x in infos], MIN_GROUP_SIZE)
            if kind in ("unscored", "flat"):
                log.info("verl_ext: group %s has no pass and the rubric leaves it %s: dropped and refilled (T21)",
                         group, kind)
                cache[group] = RUBRIC_NO_SIGNAL
            elif kind == "taken":
                rub_uids.add(group)
    cap = (getattr(buf, "sampler_kwargs", None) or {}).get("max_rubric_groups")
    if cap is not None:
        cap = int(cap)
        if cap < 0:
            raise ValueError(f"max_rubric_groups must be >= 0, got {cap}")
        steps = buf.prompt_global_steps[partition_id]
        live_rub = sorted((u for u in rub_uids if cache.get(u) is None), key=lambda u: (steps.get(u, 0), u))
        if len(live_rub) > cap:
            keep = set(live_rub[-cap:]) if cap > 0 else set()
            for u in live_rub:
                if u not in keep:
                    cache[u] = RUBRIC_OVER_CAP
                    rub_uids.discard(u)
                    log.info("verl_ext: rubric group %s evicted over max_rubric_groups=%d (T21)", u, cap)


@patch("T21")
def empty_groups_filtered() -> None:
    """A finished group with no rows (every try left out, e.g. all 8 harnesses crashed: agent_loop returns [] for
    each) has nothing to train. verl's group filter reads `solved` from a group's rows and raises on a finished group
    with none ("Finished groups are missing DAPO metric", replay_buffer._dapo_filtered_keys): blockf_async3d stopped
    on it at step 1, 2026-11-10. The wrapper classifies such a group as filtered with the value EMPTY_GROUP before
    verl looks, so it is evicted and refilled as an all-pass or all-fail group is (verl's matrix: 1 prompt in async,
    2 in sync), counted in filter_groups/evicted_samples and logged as a warning (verl's per-value counter goes to
    wandb only). Only with the filter on, as the recipe has it (T10). Test: test_filter_groups.py.

    With the failed-group rubric (filter metric `signal`, agent_loop.rubric_info), a group with no pass is also
    classified here, by ops/advantage.rubric_group, the rule the trainer's rubric_rewards (T7) applies: a group the
    trainer would leave without signal ("unscored": a judge call failed for one try; "flat": same-diff tries share
    one score and all scores end equal) is evicted and refilled as a flat group, with the value RUBRIC_NO_SIGNAL. The
    signal values alone let such a group in (an unscored try has signal 0 next to scored siblings), and it then took a
    batch slot with zero advantage: 33 of 1,792 groups in e4b_rubric1b's first 56 steps, 31 of them around a judge
    outage (2026-11-21).
    """
    def apply(mod: ModuleType) -> None:
        orig = mod.ReplayBuffer._dapo_filtered_keys

        def _dapo_filtered_keys(self, partition_id):
            if partition_id != "val" and self.filter_groups_metric is not None:
                cache = self._dapo_classification_cache[partition_id]
                with_rows = {key.split("_")[0] for key in self.partitions[partition_id]}
                for uid in self.finished_keys[partition_id] - cache.keys() - with_rows:
                    log.warning("verl_ext: group %s finished with no rows: dropped and refilled (T21)", uid)
                    cache[uid] = EMPTY_GROUP
                if self.filter_groups_metric == "signal":
                    rubric_no_signal(mod, self, partition_id, cache)
            return orig(self, partition_id)

        mod.ReplayBuffer._dapo_filtered_keys = mark(_dapo_filtered_keys, orig, "T21")

    when_imported("verl.trainer.ppo.v1.replay_buffer", apply)


BAD_GROUPS_IN_A_ROW = 64     # T22: failed or rowless groups with no group with rows between them. Above what one
                             # tunnel drop can leave rowless: every try in a slot, 200 slots / 8 = 25 groups on EC2


@patch("T22")
def stop_on_bad_groups() -> None:
    """Stop the run when BAD_GROUPS_IN_A_ROW groups end failed (a try raised: a dead engine behind the replica, the
    Docker host unreachable) or with no rows (T21: every try left out, e.g. no image could be pulled), with no group
    that finished with rows between them. verl's async buffer refills a failed group for ever (replay_buffer.py
    _terminal_eviction_reasons, wait_for_sampleable), so a dead dependency turns into a storm of tries failing at once:
    blockf_async3c ran 1,168 of them in 13 minutes, each with a container, before the machine hard-reset
    (2026-11-10). main.watch_actors catches a dead actor, not a dead engine process or Docker host (block F review).
    The raise comes back through run_ppo's ray.get; main's finally clears the run. Counted where verl evicts groups
    (_evict_terminal_groups); with the group filter on (T10), which classifies every finished group. Sync mode
    counts rowless groups only (verl fills failed_uids there only with sync_refill_failed_groups, which no topology
    sets, and sync does not refill them). Groups with rows and bad groups seen in the same poll leave the bad ones
    counted. Test: test_filter_groups.py.
    """
    def apply(mod: ModuleType) -> None:
        orig = mod.ReplayBuffer._evict_terminal_groups

        def _evict_terminal_groups(self, global_steps, partition_id, eviction_reasons):
            if partition_id != "val" and self.filter_groups_metric is not None:
                seen, run = self.__dict__.setdefault("_verl_ext_groups", (set(), [0]))
                seen &= self.finished_keys[partition_id] | self.failure_keys[partition_id]   # evicted uids go
                cache = self._dapo_classification_cache[partition_id]
                with_rows = {u for u, v in cache.items() if v != EMPTY_GROUP} - seen
                bad = (eviction_reasons[2] | {u for u in eviction_reasons[1] if cache.get(u) == EMPTY_GROUP}) - seen
                seen |= with_rows | bad
                run[0] = len(bad) if with_rows else run[0] + len(bad)
                if run[0] >= BAD_GROUPS_IN_A_ROW:
                    raise RuntimeError(f"verl_ext: {run[0]} groups in a row failed or had no rows (T22): the "
                                       f"replica's engine, the Docker host or the images are down; see the tries' "
                                       f"rows.json")
            return orig(self, global_steps, partition_id, eviction_reasons)

        mod.ReplayBuffer._evict_terminal_groups = mark(_evict_terminal_groups, orig, "T22")

    when_imported("verl.trainer.ppo.v1.replay_buffer", apply)


@patch("T23")
def rows_longest_first_on_every_rank() -> None:
    """verl deals a step's rows to the trainer GPUs so that every GPU gets the same number of rows and about the same
    tokens (`_balance_batch`), and each GPU then runs its rows in index order, one row per forward. The GPUs wait for
    each other at every forward (FSDP gathers the weights), so the i-th forward lasts as long as the longest of the
    i-th rows: on fs1's step 1 (178 rows over 4 GPUs) the sum of those is 1.29 times one GPU's own tokens. With each
    GPU's rows ordered longest first the i-th rows are alike and the sum is 1.01 times (docs/fast_step.md,
    2026-11-15). Which rows a GPU gets does not change, and the step is one optimizer step over all rows (T8), so the
    gradient is the same sum in another order. Test: test_row_order.py.
    """
    def apply(mod: ModuleType) -> None:
        orig = mod.get_seqlen_balanced_partitions

        def get_seqlen_balanced_partitions(seqlen_list, k_partitions, equal_size):
            load = [float(x) for x in seqlen_list]
            parts = orig(seqlen_list, k_partitions=k_partitions, equal_size=equal_size)
            return [sorted(part, key=lambda j: (-load[j], j)) for part in parts]

        mod.get_seqlen_balanced_partitions = mark(get_seqlen_balanced_partitions, orig, "T23")

    when_imported("verl.trainer.ppo.v1.trainer_base", apply)


TRY_RLOO = "try_rloo"        # algorithm.adv_estimator: run 9's advantage per try (T7)
MIN_GROUP_SIZE = 2           # run 9's algo.min_group_size


def rubric_size(config) -> float:
    """ext.reward.rubric_size: the failed-group rubric's size next to a pass (training/rl/rubric); 0 = off."""
    return float(config.ext.reward.get("rubric_size", 0.0) or 0.0)


def check_try_rloo(config) -> None:
    """The settings under which T7 and T8 give run 9's step; anything else raises (main.py at launch, T7 every step).
    verl would accept each of these and train something else: a KL term (in the reward or the loss), the old-log-prob
    pass and PPO's clip outside bypass mode, PPO-clip on vLLM's log-probs when loss_mode is not bypass_mode, more than
    one pass over the batch or update per push, another loss aggregation (its divisor is not the tries), a rejection-sampling veto on
    tokens. With distillation on (docs/opd.md): only verl's per-token estimator, as the advantage, without the task
    loss, and every teacher at the rollout temperature (O2)."""
    algo, actor = config.algorithm, config.actor_rollout_ref.actor
    rc = algo.get("rollout_correction", None) or {}
    mode = config.trainer.v1.trainer_mode
    wrong = {
        "algorithm.use_kl_in_reward": (algo.use_kl_in_reward, False),
        "actor.use_kl_loss": (actor.use_kl_loss, False),
        "algorithm.rollout_correction.bypass_mode": (rc.get("bypass_mode", False), True),
        "algorithm.rollout_correction.loss_type": (rc.get("loss_type"), "reinforce"),
        "algorithm.rollout_correction.rollout_rs": (rc.get("rollout_rs"), None),
        "actor.policy_loss.loss_mode": (actor.policy_loss.loss_mode, "bypass_mode"),
        "actor.ppo_epochs": (actor.ppo_epochs, 1),
        # one T7/T8 update per push: M1's staleness and trained.jsonl count pushes (verl's _step_once runs
        # parameter_sync_step updates per step)
        f"trainer.v1.{mode}.parameter_sync_step": (config.trainer.v1.get(mode, {}).get("parameter_sync_step", 1), 1),
        "actor.loss_agg_mode": (actor.loss_agg_mode, "seq-mean-token-sum-norm"),
    }
    filt = algo.get("filter_groups", None) or {}
    if rubric_size(config) > 0 and filt.get("enable", False):
        # the group filter drops a group whose tries all have the same value of its metric: with `solved` every
        # group without a pass is dropped before T7 and the rubric would score tries that never train
        wrong["algorithm.filter_groups.metric"] = (filt.get("metric"), "signal")
    rw = (config.get("ext") or {}).get("reward") or {}
    mix_est = str(rw.get("mix_estimator", "rloo"))
    if mix_est not in ("rloo", "maxrl"):
        wrong["ext.reward.mix_estimator"] = (mix_est, "rloo | maxrl")
    if mix_est == "maxrl":
        sc = float(rw.get("maxrl_scale", 0.25))
        if not (0.0 < sc < math.inf):
            wrong["ext.reward.maxrl_scale"] = (sc, "> 0")
    max_rub = rw.get("max_rubric_groups", None)
    if max_rub is not None:
        sk = (config.trainer.v1.get("sampler") or {}).get("sampler_kwargs") or {}
        wrong["trainer.v1.sampler.sampler_kwargs.max_rubric_groups"] = (sk.get("max_rubric_groups"), int(max_rub))
    distill = config.get("distillation") or {}
    if distill.get("enabled", False):
        # On-policy distillation (docs/opd.md): verl's per-token estimator as the advantage, with the same divisor.
        # Not its top-k losses (they need the full logits, which T4 never builds), not the estimator as a direct
        # loss, not the task loss alongside (verl trains it with ppo_loss: no score centering, which it refuses
        # with distillation anyway).
        from verl.trainer.distillation.losses import get_distillation_loss_settings

        loss = distill.distillation_loss
        wrong.update({
            "distillation.distillation_loss.loss_mode estimator": (
                get_distillation_loss_settings(loss.loss_mode).use_estimator, True),
            "distillation.distillation_loss.use_policy_gradient": (loss.use_policy_gradient, True),
            "distillation.distillation_loss.use_task_rewards": (loss.use_task_rewards, False),
        })
        # O2: each teacher scores at the rollout temperature, its logits scaled by 1 / T through hf_overrides
        temp = config.actor_rollout_ref.rollout.temperature
        for name, teacher in distill.teacher_models.items():
            kw = (teacher.inference.get("engine_kwargs") or {}).get("vllm") or {}
            scale = ((kw.get("hf_overrides") or {}).get("text_config") or {}).get("logit_scale", 1.0)
            wrong[f"distillation.teacher_models.{name} logit_scale x rollout temperature (O2)"] = (
                round(scale * temp, 9), 1.0)
    if support_source(config) == "full":
        # the untruncated arm (docs/opd.md 4.5): no head, so nothing for score centering's support correction
        wrong["algorithm.rollout_correction.score_centering with ext.support.source full"] = (
            rc.get("score_centering", False), False)
    wrong = {k: got for k, (got, want) in wrong.items() if got != want}
    if wrong:
        raise ValueError(f"verl_ext T7/T8: try_rloo gives run 9's step only with run 9's loss; these differ: {wrong}")


def support_source(config) -> str:
    """ext.support.source: "sampler" (score over the sampler's kept set, T4) or "full" (no top-k / top-p, score over
    the whole vocabulary; rows.Rules.from_verl_config checks the sampler)."""
    return str(((config.get("ext") or {}).get("support") or {}).get("source", "sampler"))


def tries_in(batch) -> int:
    """The tries a batch holds: the loss's divisor (T8), run 9's n_tries with count_zero_adv_tries."""
    from training.verl_ext.ops.advantage import try_of

    return len({try_of(k)[1] for k, tag in zip(batch.keys, batch.tags) if not tag.get("is_padding", False)})


@patch("T7")
def advantage_per_try() -> None:
    """adv_estimator `try_rloo`: run 9's advantage, once per try, in place of verl's _compute_advantage
    (ops/advantage.py: RLOO with min_group_size, the outcome-mixed rule when the thinking cap is on, T20's turn floor
    from each row's `turn_floor`). verl's GRPO is exact only for groups of 8 and gives a lone try its reward (block D
    review). Refuses any setting under which T7 and T8 would not give run 9's step (check_try_rloo). Counts the tokens
    with a nonzero advantage (verl_ext/signal_tokens) and the trained tokens (verl_ext/trained_tokens), which T8
    reads. Appends the step's groups (verl's uids) to
    <default_local_dir>/trained.jsonl, so a run's files show what each step took for training (test_resume.py; a
    step with no signal or killed before its update has a line too). The file is on the trainer's node: the
    driver's on one box. The name is registered with verl's estimators so
    its config checks accept it; verl never calls it. Test: test_advantage.py.
    """
    def apply(mod: ModuleType) -> None:
        from verl.trainer.ppo import core_algos

        if TRY_RLOO not in core_algos.ADV_ESTIMATOR_REGISTRY:
            def never(*args, **kwargs):
                raise RuntimeError("verl_ext T7: try_rloo is computed per try in PPOTrainer._compute_advantage")

            core_algos.register_adv_est(TRY_RLOO)(never)
        cls = mod.PPOTrainer
        orig = cls._compute_advantage

        def _compute_advantage(self, batch, metrics):
            if self.config.algorithm.adv_estimator != TRY_RLOO:
                return orig(self, batch, metrics)
            return try_rloo(self, mod, batch, metrics)

        cls._compute_advantage = mark(_compute_advantage, orig, "T7")

    when_imported("verl.trainer.ppo.v1.trainer_base", apply)


TEACHER_FIELDS = ("teacher_ids", "teacher_logprobs")


def check_teacher_fields(mod: ModuleType, batch) -> None:
    """With distillation on, every row of the step must hold the teacher's fields (O1). TransferQueue hands the actor
    only the fields all of a batch's rows have (controller.py kv_retrieve_meta, "must fetch fields that the
    requested samples all have"), so one row without them drops them for every row, and the actor fails far away
    with a KeyError (smoke B, 2026-11-14). Here the step fails at once and names the rows."""
    def has(keys) -> bool:
        try:
            got = mod.tq.kv_batch_get(keys=keys, partition_id=batch.partition_id, select_fields=list(TEACHER_FIELDS))
        except (ValueError, KeyError, RuntimeError):
            return False
        return all(f in got.keys() for f in TEACHER_FIELDS)

    if has(list(batch.keys)):
        return
    missing = [key for key in batch.keys if not has([key])]
    raise RuntimeError(f"verl_ext T7/O1: the step's rows do not all hold the teacher's log-probs: {len(missing)} of "
                       f"{len(batch.keys)} rows lack them, e.g. {missing[:6]}; the teacher scores every row in the "
                       "agent loop (O1)")


def try_rloo(trainer, mod: ModuleType, batch, metrics: dict):
    """T7's _compute_advantage: advantages and returns (= advantages, as verl's GRPO path) written back per row."""
    import torch
    from tensordict import TensorDict

    from training.verl_ext.ops.advantage import rubric_rewards, try_advantages, try_of

    reward = trainer.config.ext.reward
    check_try_rloo(trainer.config)
    if mod.is_distillation_enabled(trainer.config.get("distillation")):
        check_teacher_fields(mod, batch)
    real = [i for i, tag in enumerate(batch.tags) if not tag.get("is_padding", False)]
    data = mod.tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                               select_fields=["response_mask", "rm_scores", "turn_floor"])
    nested_mask = data["response_mask"]
    td = data.to_padded_tensor()
    extra = mod.tq.kv_batch_get(keys=[batch.keys[i] for i in real], partition_id=batch.partition_id,
                                select_fields=["extra_fields"])["extra_fields"]
    info = [getattr(e, "data", e)["reward_extra_info"] for e in extra]
    rewards = [float(x["reward"]) for x in info]            # the float64 reward; rm_scores holds it as float32
    if not torch.equal(torch.tensor(rewards, dtype=torch.float32), td["rm_scores"][real].sum(-1)):
        raise ValueError("verl_ext T7: rm_scores and reward_extra_info disagree on a reward")
    keys, solved = [batch.keys[i] for i in real], [bool(x["solved"]) for x in info]
    rubric_groups, rubric = set(), {}
    if rubric_size(trainer.config) > 0:     # rm_scores keeps the stored reward; only the advantage sees the rubric
        rewards, rubric_groups, rubric = rubric_rewards(
            keys, rewards, solved, [x.get("rubric") if x.get("rubric_ok") else None for x in info],
            [x.get("diff_id") for x in info], rubric_size(trainer.config), min_group_size=MIN_GROUP_SIZE)
    adv = torch.zeros(td["response_mask"].shape, dtype=torch.float32)
    adv[real], counts = try_advantages(
        keys, rewards, solved, td["turn_floor"][real],
        td["response_mask"][real], min_group_size=MIN_GROUP_SIZE,
        outcome_mixed_only=reward.think_cap_penalty > 0 or reward.mask_forced_think_close,
        rubric_groups=rubric_groups,
        mix_estimator=str(reward.get("mix_estimator", "rloo")),
        maxrl_scale=float(reward.get("maxrl_scale", 0.25)))
    out = mod.response_to_nested(adv, nested_mask)
    metrics.update({f"verl_ext/{k}": v for k, v in {**counts, **rubric}.items()})
    metrics["verl_ext/trained_tokens"] = int(td["response_mask"][real].sum())    # what a distillation step trains
    groups = sorted({try_of(k)[0] for k in keys})
    with open(Path(trainer.config.trainer.default_local_dir) / "trained.jsonl", "a") as f:
        f.write(json.dumps({"step": int(trainer.global_steps), "groups": groups, "tries": counts["tries"],
                            **rubric}) + "\n")
    return mod.tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id,
                               fields=TensorDict({"advantages": out, "returns": out.clone()}, batch_size=len(batch)))


@patch("T8")
def one_step_per_batch() -> None:
    """With try_rloo: one optimizer step over every row of the step, the loss divided by the tries in it, as run 9's
    train_step (losses.make_config: global_batch_size = n_tries). verl pads the batch to a multiple of
    ppo_mini_batch_size x n (256 rows: 486 rows became 512 and 2 optimizer steps) and divides by those 256 rows
    (core_algos.agg_loss). Here the batch pads only to a multiple of the data-parallel size, and _update_actor sends
    verl's worker the same call with mini_batch_size = all rows and global_batch_size = tries.
    A step where no token has a nonzero advantage (T7's signal_tokens 0: no mixed group, no nudged call) makes no
    update, as run 9's loop.py:292 carries the policy and the optimizer over: verl would still step, and Adam's moments
    would move every weight (a toy at lr 2e-5: 67% of the last step's size, block E review). The LR schedule does not
    step either (constant in our recipe).
    A non-finite gradient norm stops the run, as run 9's train_step.py:171: verl's engine has already skipped the
    optimizer step (transformer_impl.py:827, weights unchanged) and would go on with a warning. Test:
    test_advantage.py.
    M1: the batch carries the step (`verl_ext_step`), from which T4 counts each trained token's staleness, and the
    per-bucket sums it reports become verl_ext/staleness/s<b>/* here (ops/staleness.py). A step that trains tokens
    and gets no sums raises: the rows' token_versions (H4) did not reach T4, which then reports nothing (block F
    review). Our agent loop gives every row token_versions. Test: test_staleness.py (the numbers), test_advantage.py.
    With distillation on (docs/opd.md, config group distill): the same step with verl's distillation loss, which its
    engine picks in place of the task loss (engine_workers.py:679); check_try_rloo admits only the per-token estimator
    as the advantage. Every trained token has the teacher's signal, so a step is skipped only when it trains no token
    (T7's trained_tokens 0). M2: the teacher's numbers over the trained tokens (ops/teacher_stats.py) become
    verl_ext/teacher/*; a distillation step without them raises (its rows had no teacher log-probs, O1). Test:
    test_opd.py.
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.PPOTrainer
        orig_multiple, orig_update = cls._get_required_batch_multiple, cls._update_actor

        def _get_required_batch_multiple(self, dp_size):
            if self.config.algorithm.adv_estimator != TRY_RLOO:
                return orig_multiple(self, dp_size)
            if self.use_critic:
                raise ValueError("verl_ext T8: try_rloo trains no critic")
            return dp_size

        def _update_actor(self, batch, metrics):
            from training.verl_ext.ops import entropy_stats, staleness, teacher_stats

            if self.config.algorithm.adv_estimator != TRY_RLOO:
                return orig_update(self, batch, metrics)
            ar = self.config.actor_rollout_ref
            distill = mod.is_distillation_enabled(self.config.get("distillation"))
            key = "verl_ext/trained_tokens" if distill else "verl_ext/signal_tokens"
            signal = metrics.get(key)
            if signal is None:
                raise RuntimeError(f"verl_ext T8: no {key} from T7 in this step's metrics")
            metrics["verl_ext/skipped_no_signal"] = int(signal == 0)
            if signal == 0:
                log.warning("verl_ext T8: step %s has no %s: no update", getattr(self, "global_steps", "?"),
                            "trained token" if distill else "token with a nonzero advantage")
                return batch
            tok = getattr(self, "tokenizer", None)
            thought_ids = None
            if tok is not None and hasattr(tok, "convert_tokens_to_ids"):
                o_id = tok.convert_tokens_to_ids("<|channel>")
                c_id = tok.convert_tokens_to_ids("<channel|>")
                e_id = tok.convert_tokens_to_ids("<turn|>")
                if isinstance(o_id, int) and isinstance(c_id, int) and o_id >= 0 and c_id >= 0:
                    thought_ids = (o_id, c_id, e_id if isinstance(e_id, int) and e_id >= 0 else None)
            batch.extra_info.update({
                "calculate_entropy": bool(ar.actor.calculate_entropy or ar.actor.entropy_coeff != 0.0),
                "distillation_use_topk": False,
                "distillation_only": False,
                "score_centering": bool(ar.actor.policy_loss.get("rollout_correction", {}).get("score_centering",
                                                                                               False)),
                "global_batch_size": tries_in(batch),
                "mini_batch_size": len(batch.keys),
                "epochs": ar.actor.ppo_epochs,
                "seed": ar.actor.data_loader_seed,
                "dataloader_kwargs": {"shuffle": False},
                "temperature": ar.rollout.temperature,
                "verl_ext_step": int(self.global_steps),
                "verl_ext_support": support_source(self.config),     # T4: the kept set or the whole vocabulary
                **({"verl_ext_thought_ids": thought_ids} if thought_ids is not None else {}),
            })
            output = self.actor_rollout_wg.update_actor(batch)
            output = mod.rename_dict(output["metrics"], "actor/")
            norms = [float(x) for x in output.get("actor/grad_norm") or []]
            if not norms or not all(math.isfinite(x) for x in norms):
                raise FloatingPointError(f"verl_ext T8: grad norm {norms or 'missing'}; verl skipped the step")
            m1 = staleness.finish(output)
            if not m1:
                raise RuntimeError("verl_ext T8/M1: the step trained tokens and the actor sent no per-staleness sums: "
                                   "the rows' token_versions (H4) did not reach T4")
            metrics.update(m1)
            m2 = teacher_stats.finish(output)
            if distill and not m2:
                raise RuntimeError("verl_ext T8/M2: a distillation step trained tokens and the actor sent no teacher "
                                   "sums: the rows have no teacher_logprobs (O1)")
            metrics.update(m2)
            metrics.update(entropy_stats.finish(output))
            output["perf/mfu/actor"] = output.pop("actor/mfu")
            metrics.update(mod.reduce_metrics(output))
            return batch

        cls._get_required_batch_multiple = mark(_get_required_batch_multiple, orig_multiple, "T8")
        cls._update_actor = mark(_update_actor, orig_update, "T8")

    when_imported("verl.trainer.ppo.v1.trainer_base", apply)


REFILL_EVERY_S = 5.0         # T24: how often dropped groups are replaced while the update runs


@contextmanager
def refilling(trainer, metrics: dict, every_s: float):
    """While the block runs, a thread drops the finished groups verl's filter rejects (all-fail, all-pass, failed, too
    stale) and asks for one new prompt each, every `every_s` seconds: the same pass as verl's own wait
    (ReplayBufferAsync.wait_for_sampleable), with the step the trainer is on. On exit the thread is joined, its
    counts are added to `metrics` as verl adds its own, and an error it met (T22's stop) is raised here."""
    from verl.trainer.ppo.v1.replay_buffer import _accumulate_eviction_metrics

    rb, stop, seen, failed = trainer.replay_buffer, threading.Event(), {}, []

    def loop() -> None:
        try:
            while not stop.wait(every_s):
                rb._sync_metadata_from_transfer_queue()
                reasons = rb._terminal_eviction_reasons(trainer.global_steps, "train")
                uids, stale, _, m = rb._evict_terminal_groups(trainer.global_steps, "train", reasons)
                if uids:
                    _accumulate_eviction_metrics(seen, m, stale)
                    seen["verl_ext/refill/groups_in_update"] = seen.get("verl_ext/refill/groups_in_update", 0) + len(uids)
                    rb.refill_fn(len(uids))
        except BaseException as e:                                   # noqa: BLE001  (raised in the trainer below)
            failed.append(e)

    thread = threading.Thread(target=loop, name="verl_ext_refill", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
    stale = next((v for k, v in seen.items() if k.endswith("/off_policy/evicted_samples")), 0)
    _accumulate_eviction_metrics(metrics, seen, stale)
    if failed:
        raise failed[0]


@patch("T24")
def refill_during_the_update() -> None:
    """verl drops the groups its filter rejects, and asks for new prompts in their place, only while the trainer waits
    for its next batch. With the update as long as the step, that is one burst of new tries per step: in run fs1 the
    rollout GPUs ran dry between bursts (4 containers on the host at 18:57Z, 330 two minutes later) and step 3 waited
    373 s for tries (docs/fast_step.md, 2026-11-15). Here the same pass also runs every REFILL_EVERY_S seconds while
    the actor update runs, in a thread of the trainer process: the trainer itself waits on the workers then and does
    not touch the replay buffer. A prompt queued during the update of step s carries step s, as one queued in the
    wait of step s. Async modes only (sync has no tries in flight during an update). Test: test_refill.py.
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.PPOTrainer
        orig = cls._update_actor

        def _update_actor(self, batch, metrics):
            rb = getattr(self, "replay_buffer", None)       # None: a test's stand-in trainer (test_advantage, test_opd)
            if getattr(rb, "refill_fn", None) is None or self.trainer_mode == "sync":
                return orig(self, batch, metrics)
            with refilling(self, metrics, REFILL_EVERY_S):
                return orig(self, batch, metrics)

        cls._update_actor = mark(_update_actor, orig, "T24")

    when_imported("verl.trainer.ppo.v1.trainer_base", apply)
