<!-- async_rl.md contract
WHAT: the design and build plan for moving RL from the sync loop (training/rl/loop.py) to async RL on verl's v1
trainer: the decisions the user made, the recipe, the architecture, the YAML layout, the verl patches, the risks and
the phased build plan. A plan, not a record of runs: section 9 marks what is built. Update in place when a decision changes; date
every update and mark who decided (user / proposed). Numbers carry their source. Section 9 is the single home of the
build order and of each phase's done-when: close a phase only with a dated line naming the test that passed. The
journal stays the event history.
-->
# Async RL: design and build plan

Started 2026-11-07. Status: **phase 0 closed 2026-11-08 (untracked): verl serves E4B int4 on vLLM 0.19.1 with patches V1 + V2; noise
floor in `runs/rl/ref/e4b_v9_s0014_g4/replays/noise.json`.** Phase 1 passes on one GPU (2026-11-09, block B; open:
FSDP2 on 2 GPUs, and the max-row memory test on a GPU without a desktop). Phases 2-7 are design only. Reason (user): "2.5 days is too long for real signal to
come in" for a long no-penalty run on the sync loop.

Changes:
- 2026-11-07: first version: run 9 phase times, algorithm decisions, trainer / rollout / Docker roles, review gaps.
- 2026-11-08: rewritten. User: move to verl's trainer; decisions in YAML; topology and Docker placement as YAML
  switches; keep a sync mode that takes turns; filter the token set between sampler and trainer; a start-to-finish
  build plan for pair programming. Proposed: the recipe form (2.5), the architecture (3), the patches (6), the phases
  (9). The first version's queue-directory design is now fallback (ii) in section 10.
- 2026-11-08 (phase 0, proposed): env, patches V1, run files and the frozen reference built. Findings folded in:
  transformers is Kaggle's 5.13.1 (E0); verl's quantized-refit patches crash vLLM 0.19.1 workers (new patch V1);
  score centering needs an actor-side mirror (5.2); verl's rollout defaults differ from the served values (5.2).
- 2026-11-08 (user): phase 4 bars set from the phase 0 noise (grad norm 1e-3 relative, adapter diff <= 10% of the
  update, gradient cosine vs a measured floor) instead of 1e-4; option (b), a deterministic backward, not taken.
- 2026-11-09 (block B, proposed): patches T16 (the token embedding stays out of FSDP2) and T17 (expandable segments in
  the actor); risk 16 (the actor's extra GPU memory on one GPU); the T1 line under phase 1 corrected (compressed-tensors
  takes no distributed path for our load); the max-row memory test needs a GPU without a desktop.

## 0. In short

- **One box, one process tree.** verl's v1 trainer drives the loop. Our harness plugs in as a custom agent loop
  (`SweAgentLoop`); the ADK harness, the log proxy, `segments.py` and `reward.py` stay ours.
- **The loss:** REINFORCE with per-token TIS (cap 2) and score centering, scored over vLLM's kept token set, RLOO
  advantages, no KL, our reward, one optimizer step per batch.
- **One YAML key picks the mode:** `sync` (take turns), `colocate_async` (take turns, and tries still running carry
  over to the next step), `separate_async` (some GPUs generate while the others train).
- **Docker placement is a YAML group:** this box's socket, a remote host over ssh, or both.
- **First gate (phase 0):** verl is built against vLLM 0.29.0; Kaggle runs 0.19.1. If verl cannot run on 0.19.1,
  section 10 has the two fallbacks.

## 1. Decisions

| # | decision | value | who, when |
|---|---|---|---|
| 1 | Move RL to async | yes | user, 2026-11-07 |
| 2 | Trainer | verl v1 trainer, FSDP engine on HF transformers; our harness as a custom agent loop | user, 2026-11-08 ("we can move to the verl trainer") |
| 3 | Importance correction | TIS per token, cap 2.0 | user (TIS), 2026-11-07; cap 2.0 proposed (verl default) |
| 4 | Score centering | on (verl's `score_centering`, arXiv 2609.20807) | user, 2026-11-08 |
| 5 | PPO | off: one optimizer step per batch makes it a no-op; decoupled PPO kept as a YAML recipe for later | user, 2026-11-07; the REINFORCE form is proposed 2026-11-08 (2.5) |
| 6 | KL | none | user, 2026-11-07 |
| 7 | Reward | `training/rl/reward.py` unchanged; its penalty knobs are YAML keys | user, 2026-11-08 |
| 8 | Token set | the trainer scores over the sampler's kept set | user, 2026-11-08 |
| 9 | Staleness | at most 4 versions (verl threshold 5) | user, 2026-11-07; the threshold mapping is proposed, tested in phase 5 |
| 10 | Advantage | RLOO, no std division | kept from the sync loop |
| 11 | Config | every decision is a YAML key; topology, sandbox, model, recipe and tasks are YAML groups | user, 2026-11-08 |
| 12 | Sync mode | stays available: rollout and training take turns | user, 2026-11-08 |
| 13 | Topologies | any GPU split by YAML (e.g. 4 GPUs: 2 generate, 2 train, Docker remote); on-the-fly edits OK for odd ones | user, 2026-11-08 |
| 14 | Serving | rollouts serve exactly as Kaggle: int4 QAT base + LoRA, vLLM 0.19.1, no numeric changes | standing rule (serve like prod) |

## 2. The recipe in simple words

### 2.1 One step, start to end

1. **Rollout.** vLLM samples tries with the current LoRA. For every generated token the proxy records the token, its
   log-prob and the kept set (2.2). Docker runs the tools and the tests.
2. **Reward.** `reward.py`, unchanged. A group (8 tries of one task) is kept only if it is mixed: some solved, some not.
3. **Advantage.** RLOO: a try's reward minus the mean reward of the other 7 tries. No division by the std.
4. **Loss per sampled token.** advantage x TIS weight x trainer log-prob over the kept set, plus the score-centering
   term. Summed over a try's tokens, divided by 4096, averaged over the tries.
5. **Update.** One AdamW step (lr 2e-5, grad clip 1.0). Push the new LoRA to vLLM. Repeat.

In the async modes step 1 never stops. A group sampled by a LoRA up to 4 versions old is still trained on; TIS and
score centering correct for the gap.

### 2.2 Kept-set filtering, sampler to trainer

**What vLLM does.** It does not sample from the full softmax. For each token it divides the logits by 0.7, keeps the
64 most likely tokens (top-k), keeps the smallest group of those whose probabilities reach 0.95 (top-p), renormalises,
and samples. Call that group the **kept set S**. With `--logprobs-mode processed_logprobs`, the log-prob vLLM returns
is over S.

**What the trainer must do.** Score the sampled token over the same S at the same temperature:
`log p_S(token) = z_token/0.7 - logsumexp over S of z/0.7`. With the full softmax instead, the trainer's probability
is always smaller by the mass outside S, every TIS weight is biased low, and the cap hides it.

**Numbers** (run 9, last step, training metrics): 1,991,587 scored positions; S holds 1.865 tokens on average; 67.9%
of positions keep exactly one token. Those positions carry no gradient (the probability over a one-token S is 1
whatever the weights), which is right: the sampler had no choice there.

**Two ways to know S:**

| | (a) trainer rebuilds S | (b) sampler ships S (proposed default) |
|---|---|---|
| how | apply top-k 64 and top-p 0.95 to the trainer's own logits (today: `score_support: topk_topp`) | vLLM returns its top 65 processed log-probs per token; the proxy keeps the finite ones |
| same S as the sampler? | no: where trainer and vLLM logits differ, a boundary token can flip; the sampled token fell outside the rebuilt S at 0.11% of positions (run 9, last step) and is added back. On the frozen slice about 59% of the outside tokens are the `<channel\|>` targets of risk 14, not numerics | yes, by construction |
| data per step | none | 31.7 MB kept-only (1.04 GB if all 65 heads were stored) |
| score centering | no: it needs vLLM's probabilities over S, (a) has them for the sampled token only | yes |
| cost | trainer compute | vLLM's HTTP layer sends 65 top log-probs per token as JSON: measure in phase 2 |

**The set is exact, the values are not.** vLLM does the same math in the same order: softcap, temperature, top-k and
top-p, then log_softmax over S (`vllm/v1/sample/ops/topk_topp_sampler.py:106-111`). But it rounds x = h·W and the
softcap output to bf16. On the same h and W its processed log-probs are up to 0.13-0.14 off float64 (mean 0.02-0.035
at |x| of 10-18), while our scorer (`training/verl_ext/ops/kept_scorer.py`, fp32) is about 5e-6 off (review
2026-11-09). So even on identical weights a TIS ratio can sit about 0.15 from 1 in log space, and every bar that
compares vLLM's numbers with the trainer's must allow that.

**Why K = 65.** top-k is 64, so S has at most 64 tokens and the 65th entry, outside S, proves the record is complete.
Two exceptions. Logits tied at the 64th place all stay in S (vLLM's top-k keeps ties, `topk_topp_sampler.py:281-283`),
so a position counts as complete only when verl's per-position `complete` flag says so: the agent loop masks and
counts an incomplete one (phase 3), and the trainer raises if one reaches it. And vLLM's server writes an off-S
log-prob as -9999, not -inf (`serving.py:1672,1726`), so the proxy reads any value at or below -9999 as outside S
(in-S log-probs stay above about -90). If 65 costs too much throughput, use K = 20 with verl's auto mode: the exact
formula where the record is complete, an approximation elsewhere (`verl/trainer/ppo/score_centering.py:262`).

YAML: `actor_rollout_ref.rollout.topk_log_probs: 65` and `ext.support.source: sampler | trainer`. The same kept set
feeds both the filtering and score centering.

### 2.3 TIS (truncated importance sampling)

Each sampled token gets the weight `w = min(p_S,trainer(token) / q_S,vllm(token), 2)`, with no gradient through `w`.
The token was drawn by vLLM (int4 kernels, and in async a LoRA up to 4 versions old), but we update the trainer's
policy; `w` reweights the token toward what the trainer would have sampled. The cap bounds the variance from rare
tokens. verl keys: `rollout_is: token`, `rollout_is_threshold: 2.0`.

### 2.4 Score centering

- For one token, the gradient pushes the sampled token up and the other kept tokens down, scaled by the advantage.
- When every try has the same advantage (no information), these pushes should cancel on average. That is what makes a
  baseline such as RLOO's harmless.
- They cancel only if the token was sampled from the distribution the trainer computes. Ours differ: int4 vLLM vs bf16
  trainer, plus staleness in async. So the pushes do not cancel, and the model drifts toward vLLM's distribution even
  when the reward says nothing.
- TIS removes that drift on average only without a cap. The cap at 2 leaves part of it.
- **Score centering subtracts the average push**, computed from vLLM's probabilities over S, from every token's
  gradient. The no-information pushes then cancel exactly, and only the advantage moves the model.

Toy (`analysis/async_rl_toys.py`): one position, S = {t0, t1}, vLLM q = (0.95, 0.05), trainer p = (0.85, 0.15), cap 2.
Expected push on t0's logit, averaged over what vLLM samples:

| case | plain policy gradient | TIS (cap 2) | TIS + score centering |
|---|---|---|---|
| no signal: every try has advantage +1 | +0.100 | +0.042 | 0.000 |
| signal: tries that picked t0 won (+1), t1 lost (-1) | +0.185 | +0.212 | +0.174 |

Score centering removes the drift and keeps the signal.

For the build, per token with advantage A (verl's support formula, `score_centering.py:221`, added to the loss in
`core_algos.py:2396`):
`loss = -A * w(a) * log p_S(a) + A * sum over b in S of sg[q(b) w(b) - (sum over S of q w) * p_S(b)] * log p_S(b)`.
It needs the trainer's log-probs at the kept-set ids (at most 64 per position, 1.865 on average) and vLLM's q on S.
verl allows it only with `bypass_mode: true` and `loss_type: reinforce`.

### 2.5 The old log-prob, and why the PPO clip goes

**What the first version's line meant** ("Old log-prob = the detached log-prob of the same forward pass ... No
separate old-log-prob forward"):

- PPO compares the policy now with the policy before this update: `r = p_now(token) / p_old(token)`. The clip stops `r`
  leaving [0.8, 1.28] while one batch is reused for several optimizer steps.
- To know `p_old`, the usual way is an extra forward pass without gradient over every token of the batch (1.65 M on
  average in run 9): about 7-8 min per E4B step (e2b_v3 measured 294.6 s for that pass against a 1,857.9 s train step;
  scaled to run 9's 2,614-3,155 s).
- With **one optimizer step per batch**, the weights during the forward pass are `p_old`. So the code copies the
  current log-prob and cuts its gradient: `old = lp.detach()`. Then `r = 1` exactly, but its gradient equals the
  gradient of `lp`. The clip never fires and the loss is plain policy gradient. That saves the extra pass.
- Today's code does exactly this (`training/rl/train_step.py:142`, `ppo_epochs: 1`): "PPO in place, a no-op at one
  step" is today's state.

Toy (`analysis/async_rl_toys.py`): vLLM gave the token q = 0.25, advantage +1, clip 0.2 / 0.28, TIS cap 2. Push on the
token's logit:

| optimizer step on this batch | trainer's p(token) | PPO, extra pass | PPO, detach | REINFORCE + TIS |
|---|---|---|---|---|
| 1st (weights = batch start) | 0.30 | +0.840 | +0.840 | +0.840 |
| 2nd (token already raised) | 0.40 | 0.000 (clipped) | +0.960 | +0.960 |

At one step per batch, all three give the same gradient. Only a 2nd step on the same batch tells them apart, and then
only the extra-pass PPO protects.

**In verl:** score centering requires `bypass_mode: true` + `loss_type: reinforce`. Bypass sets the old log-prob to
vLLM's log-prob, so verl's PPO ratio would be p/q, the mismatch itself, and its clip would cut on the mismatch, not on
the update size. So the verl recipe is **REINFORCE + TIS + score centering**, which is row 1 of the toy. If we ever
want several optimizer steps per batch: `recipe=ppo_decoupled` (extra old-log-prob pass, clip on p_now/p_old, TIS
from p_old/q, score centering off because verl does not combine them), about +7-8 min per step.

### 2.6 Checklist: your list, and what it was missing

Your list (user, 2026-11-08):

| item | in the plan | where |
|---|---|---|
| Score centering | yes | `rollout_correction.score_centering: true` |
| TIS | yes, per token, cap 2 | `rollout_is: token`, `rollout_is_threshold: 2.0` |
| No KL | yes | `actor.use_kl_loss: false`, `algorithm.use_kl_in_reward: false` |
| Same reward | yes, `reward.py` unchanged; the no-penalty run sets the penalty knobs to 0 | `ext.reward` |
| Kept-set filtering | yes, the sampler ships S | `rollout.topk_log_probs: 65`, `ext.support.source: sampler` |
| PPO in place, a no-op at step 1 | becomes REINFORCE + TIS + score centering: the same gradient at one step (2.5); decoupled PPO is a recipe switch | `recipe` group |

Missing from the list. All exist in the sync loop today and must carry over:

| item | value today | in the verl plan |
|---|---|---|
| RLOO, no std | 8 tries, baseline = mean of the other 7 | GRPO without std and `loss_scale_factor: 3584`: RLOO = (r - group mean) x 8/7, so 4096 x 7/8 gives the same loss with no patch (T7). Holds for full groups of 8 only: a crashed try must stay in its group as a failed try |
| Mixed groups only | 32 mixed groups per step, up to 80 launched | `filter_groups` on `solved` (T10) |
| Segments | a try can be several rows: run 9 last step had 256 tries, 486 rows | one optimizer step over all rows (T8) |
| Loss divisor | tries, not rows or tokens; zero-advantage tries count | T8 |
| Same sampling settings on both sides | T 0.7, top-k 64, top-p 0.95, processed log-probs; trainer divides logits by 0.7 | `rollout.*` keys; the actor reads the same temperature |
| Masks | tool output and harness text, nudge turns, forced think close | `SweAgentLoop`'s `response_mask` |
| Joins | newline runs, template newline, eos swap, channel shift | `SweAgentLoop` + T6 |
| Long rows | rows over 28,672 tokens dropped, their try still counted | `SweAgentLoop` + T8 |
| LoRA | r 64, alpha 128, q/k/v/o/gate/up/down of the language model only; dropout forced to 0 | `model` group + T11 |
| Optimizer | AdamW lr 2e-5, betas (0.9, 0.999), eps 1e-8, no weight decay, clip 1.0, state kept across steps | `actor.optim`; verl's checkpoint holds the state |
| Harness settings | 330 Kaggle-s clock cut on, `search_similar_code` off, wall guard 30 min, nudge mode turn | `ext.harness` in the run file |
| Staleness metrics | not built | M1: k3, share of TIS weights at the cap, ESS, per staleness bucket 0-4 |
| Evals | test_v4 on a saved adapter loaded at startup, as on Kaggle | outside the training run |
| Resume | `optim.pt` + run dir | verl checkpoint + our deck state (phase 7) |
| Equivalence test | none | phase 4 |
| Remote cleanup | `kits/swe-agent/outside/remote_cleanup.sh` after every remote run | `ext.sandbox.cleanup: run_label` (this run's containers only); the EC2 host is terminated after the run |

No longer needed: pinning one LoRA version per try (gap 1 of the first version). Each token keeps the log-prob of the
version that sampled it, and staleness counts from the group's start.

### 2.7 verl defaults that differ from ours

Each row is a silent off-by-one if missed. `test_config_defaults.py` (phase 4) asserts every row on the composed
config; a row that is behaviour rather than a key is checked by the test of the patch or phase it names.

| key | verl default | ours |
|---|---|---|
| `trainer.use_v1` | false | true |
| `algorithm.adv_estimator` / `norm_adv_by_std_in_grpo` | gae / true | grpo / false (= RLOO with 3584) |
| `actor.optim.lr` / `weight_decay` | 1e-6 / 0.01 | 2e-5 / 0.0 |
| `actor.loss_agg_mode` / `loss_scale_factor` | token-mean / null | seq-mean-token-sum-norm / 3584 |
| `actor.ppo_mini_batch_size` | 256 | 32 (= `data.train_batch_size`) |
| `actor.optim.clip_grad` | 1.0 | 1.0: the engine clips with it (`transformer_impl.py:799-815`); `actor.grad_clip` is read only by verl's older actor, so we leave it unset |
| `actor.use_dynamic_bsz` / `ppo_micro_batch_size_per_gpu` / `rollout.log_prob_micro_batch_size_per_gpu` | false / null / null | false / 1 / 1: one row per forward, as today (true packs rows up to a token budget into one forward) |
| `actor.use_torch_compile` and `actor.fsdp_config.use_torch_compile` | true and true | false and false: it compiles only verl's entropy (`transformer_impl.py:185`), which the T4 hook refuses |
| `actor.fsdp_config.mixed_precision` | unset: FSDP2 casts every parameter to bf16 and a bf16 autocast wraps each forward, so the fp32 LoRA computes in bf16 | the bf16 base and the fp32 LoRA compute in their own dtypes, as `training/rl/dist.py:95` (T12) |
| `actor.fsdp_config.model_dtype` | fp32 | bf16 |
| `model.target_modules` | all-linear (would hit the vision and audio towers) | language-model projections only |
| LoRA dropout | the init adapter's 0.05 | 0 (T11) |
| `rollout.temperature` / `top_k` / `top_p` | 1.0 / -1 / 1 | 0.7 / 64 / 0.95 |
| `rollout.n` / `topk_log_probs` | 1 / 0 | 8 / 65 |
| `rollout.load_format` | dummy | auto |
| `rollout.tensor_model_parallel_size` | 2 | 1 (one replica per GPU, as today) |
| `data.train_batch_size` | 1024 | 32 |
| `data.max_prompt_length` / `max_response_length` | 512 / 512 | 28,672 / 28,672; the deck drops rows over 28,672 tokens in total (`ext.max_train_tokens`): with one row per forward nothing in verl checks it |
| `algorithm.filter_groups.enable` / `metric` | false / reward | true / solved |
| `algorithm.rollout_correction` | off, ppo_clip | bypass, reinforce, token, 2.0, score centering on |
| `trainer.v1.sampler.max_off_policy_threshold` | 8 | 5 |
| `trainer.v1.separate_async.parameter_sync_step` | 4 | 1 |
| `rollout.checkpoint_engine.backend` | naive | nccl in separate_async |
| `trainer.save_freq` / `logger` | -1 / console, wandb | 1 / console, file |
| `actor.checkpoint.save_lora_only` / `trainer.max_actor_ckpt_to_keep` | false / null (keep all) | true / 3: verl's default saves the unpacked base too, about 17 GB a step for E4B, about 1 TB over 60 steps |
| `data.val_files` / `trainer.val_before_train` / `test_freq` | a gsm8k file / true / -1 | the train pool / false / -1: v1 builds the val set at start even when validation never runs (`v1/trainer_base.py:719`) |
| `actor.fsdp_config.seed` / `rollout.seed` | 42 / 42 | 42 / 42. Each vLLM replica seeds with replica_rank + 42 (`vllm_async_server.py:363`); our servers use vLLM's default 0. The seed picks which samples are drawn, not their distribution |
| `data.gen_batch_size` | null | 1, forced by v1 when `filter_groups` is on (`v1/trainer_base.py:728-736`): the deck serves one group per fetch |
| `trainer.balance_batch` | true | not read by the v1 trainer, which always pads the batch to a multiple of lcm(dp, `ppo_mini_batch_size` x n) = 256 rows with 128-token rows that train no token (`v1/trainer_base.py:1590-1634`, `padding_utils.py:153`). verl's loss raises on a micro-batch without a trained token (`rollout_corr_helper.py:441`), so the T4 hook gives such a row a zero loss and still runs its backward |
| non-finite gradient norm | warn and skip the optimizer step (`transformer_impl.py:827`) | ours raises (`training/rl/train_step.py:171`); decide in block E: a patch that raises, or skip with a counted metric |
| our sampler's knobs: `ext.tasks.retire_window`, `retire_lanes`, `order`, `sort_seed`, `max_groups_per_step` | no verl counterpart | the deck (D1) |

Source: `envs/verl/lib/python3.12/site-packages/verl/trainer/config/_generated_ppo_trainer.yaml` (verl 0.10.0.dev at
3c6d9b43) and the code paths named in the rows (review 2026-11-09).

## 3. Architecture

### 3.1 Picture

```
 one YAML run file (Hydra groups: recipe, model, topology, sandbox, tasks)
        |
        v
 verl v1 driver (Ray, one box)   trainer_mode: sync | colocate_async | separate_async
        |
        +--> actor workers (trainer GPUs)
        |      Gemma 4 + LoRA r64 under FSDP2; our scorer: kept set, TIS, score centering
        |      after each optimizer step: push the LoRA (~558 MB) to every replica
        |
        +--> rollout replicas (rollout GPUs, or the same GPUs in sync / colocate)
        |      vLLM 0.19.1: int4 QAT base from disk + the pushed LoRA, OpenAI HTTP API
        |
        +--> agent-loop workers (CPU), SweAgentLoop, one try each:
        |      ADK harness subprocess --> log_proxy --> one replica's HTTP address
        |      tool calls and tests   --> Docker (this box's socket or a remote host)
        |      capture --> segments.py --> reward.py --> one row per segment
        |
        +--> replay buffer (TransferQueue): staleness <= 4, mixed groups only
               --> batches of 32 groups x 8 tries --> actor
```

### 3.2 The pieces

| piece | from | job | runs on |
|---|---|---|---|
| driver, replay buffer, staleness, weight push | verl v1 | the loop and the three modes | CPU (Ray) |
| actor | verl's FSDP engine on HF transformers, plus T1-T5, T11 | scoring, loss, AdamW | trainer GPUs |
| rollout replicas | verl's vLLM server, plus H1, H4 | serve int4 + LoRA over HTTP | rollout GPUs |
| `SweAgentLoop` | new, ours | run one try, turn its capture into rows | agent-loop workers (CPU) |
| ADK harness, `run_tasks` | ours, unchanged | the agent, as on Kaggle | one subprocess per try |
| `log_proxy` | ours, extended (H2, H3) | token-exact capture, kept set, resend after an abort | one per agent-loop worker |
| `segments.py`, `reward.py` | ours, unchanged | rows, masks, joins; reward | inside `SweAgentLoop` |
| sandbox | ours, moved out of `sampler.py` | Docker hosts, slots, image prefetch, RAM and disk gates, cleanup | CPU; containers local or remote |
| task deck | ours, moved out of `sampler.py` (D1) | which task next, retire, lanes | a Ray actor behind verl's dataset |

New code lives in `training/verl_ext/`, loaded into every verl process with `VERL_USE_EXTERNAL_MODULES=training.verl_ext`
(`verl/__init__.py:49`). verl's FSDP engine runs the HF transformers model, so Gemma 4 loads as in our trainer; three
open verl PRs show Gemma 4 gaps (head_dim 512 in FA2, KV sharing under FSDP2, softcap in the fused path), which T2, T3
and T4 cover. Patches register on import; verl itself stays unmodified in the venv. Every Ray worker must
get that variable (runtime_env); phase 0 checks a patch is live inside a worker.

### 3.3 One try's data path

1. The deck hands verl a task; verl asks `SweAgentLoop` for 8 tries of it (`rollout.n`).
2. `SweAgentLoop` takes a free Docker slot and pins the try to one replica (keeps that replica's prefix cache warm),
   then starts the harness as a subprocess pointed at the proxy.
3. The proxy adds `logprobs` and `top_logprobs: 65` to each call, forwards it, strips them from the reply, and writes
   the capture: prompt ids, sampled ids, sampled log-probs, the kept set per token, the policy version per call.
4. The harness ends, the verifier runs in the container, `reward.py` gives the reward.
5. `segments.py` turns the capture into rows. `SweAgentLoop` returns one `AgentLoopOutput` per row (response_mask,
   rollout log-probs, kept set, reward, `solved`, version range); verl's v1 path accepts a list per try.

### 3.4 Weight push and staleness

- After each optimizer step the actor pushes only the LoRA (558,181,856 bytes at r 64, run 9). The base stays as vLLM
  loaded it from disk (`load_format: auto`).
- **sync:** vLLM sleeps while the actor trains and wakes with the new LoRA. Nothing is in flight.
- **colocate_async:** when the batch is full, tries still running are paused, vLLM sleeps, the actor trains, and the
  tries resume on the new LoRA.
- **separate_async:** generation never stops; each push pauses the replicas briefly.
- A push goes through `abort_all_requests`, which clears vLLM's prefix cache by default (`vllm_async_server.py:1096`),
  so each paused try re-reads its context once: up to ~200 tries x 20-30k tokens, a few million prefill tokens per push (estimate; measured in phase 5).
- A try can span two versions. That is fine: each token keeps the log-prob of the version that sampled it, and TIS uses
  it. A group's staleness counts from the version at its start; verl drops a group when
  `global_steps - start_step + 1 > max_off_policy_threshold`, so staleness 4 means threshold 5.

## 4. Topologies

### 4.1 Pick by YAML

| topology file | `trainer_mode` | GPUs | who uses them | step estimate | use it for |
|---|---|---|---|---|---|
| `sync_2gpu` | sync | 2 | both generate, then both train while vLLM sleeps | ~55 min | the equivalence test; default on a 2-GPU box |
| `colocate_2gpu` | colocate_async | 2 | as sync; tries still running carry over | ~45-55 min | a 2-GPU box once sync works |
| `separate_1p1` | separate_async | 2 | 1 generates, 1 trains | ~66 min | testing separate mode cheaply |
| `separate_2p2` | separate_async | 4 | 2 generate, 2 train | ~33 min | the long run, if phase 6 confirms |
| `sync_4gpu` | sync | 4 | all 4 generate, then all 4 train | ~28-36 min | if rollouts scale well with GPUs |

Estimates (proposed 2026-11-08, not measured): from run 9's means (rollout 33.0 min on 2 GPUs, train 43.6 min on 1
GPU); training assumed to scale with trainer GPUs; rollout ~2x on 1 GPU and 0.5-0.75x on 4 (slow tries do not speed
up). Phase 6 replaces them with measurements.

Read: on 2 GPUs, taking turns beats splitting, because both halves get both GPUs. Splitting pays on 4+ GPUs, and only
if rollouts do not scale with GPUs.

A new combination is one small file: the mode, the trainer GPU count, the rollout GPU count. Combinations that need
code edits: tensor parallel > 1 (the 31B), more than one node, mixed GPU types.

### 4.2 Docker on the same VM, or outside

- **Docker uses no GPU.** A container runs the repo's tools and tests: CPU, RAM and disk.
- **Ray hands out the GPUs:** trainer GPUs to the actor, rollout GPUs to vLLM, or the same GPUs in turns. The
  agent-loop workers and the harness processes are CPU only.
- **Same VM** (`sandbox=local`): containers share CPU, RAM and disk with the trainer (CPU RAM for offloaded PLE and
  checkpoints), vLLM (tokenizer, HTTP) and ~200 harness processes. The sandbox stops launching tries when free RAM
  drops below `ram_free_gb` or free disk below `disk_free_gb`; slots cap the container count.
- **Outside** (`sandbox=ec2`): our own EC2 Docker host (`kits/swe-agent/outside/ec2_host.sh up`, ap-south-1, ssh alias
  `gm-aws`; docs/external_infra.md A). The sandbox opens the same ssh tunnel as `kits/swe-agent/outside/pass_pipeline.sh`
  (a local socket forwarded to the host's `/var/run/docker.sock`) and gives the harness `DOCKER_HOST=unix://<socket>`.
  Only tool calls and their output cross the tunnel; the GPU box keeps its RAM for trainer, vLLM and harness. Decided
  2026-11-09 (user): AWS, not revideo. The account's on-demand vCPU quota is 96 in ap-south-1 and 32 or less in the
  other regions checked, so the host is in Mumbai; a GPU box far from it adds the round trip to every tool call.
- After a run: remove this run's containers by label (`cleanup: run_label`), then terminate the EC2 host.

### 4.3 More than one box

- Supported: one GPU box running trainer and rollout, plus any number of Docker hosts over ssh.
- Deferred: trainer on one box and rollout on another. verl wants one Ray cluster, and Vast boxes sit behind NAT with
  random ports; it would need an overlay network. Revisit if one box is too small.

## 5. YAML layout

### 5.1 Files

```
training/verl_ext/config/
  e4b_async_v1.yaml          a run: picks one file from each group + run name, steps, harness and reward knobs
  recipe/   sc_tis.yaml  ppo_decoupled.yaml
  model/    e4b_qat_lora64.yaml  e2b_qat_lora64.yaml
  topology/ sync_2gpu.yaml  colocate_2gpu.yaml  separate_1p1.yaml  separate_2p2.yaml  sync_4gpu.yaml
  sandbox/  local.yaml  ec2.yaml
  tasks/    outside_v3_l12.yaml
```

Launch, and switch any group on the command line:

```bash
bash training/verl_ext/env/build_env.sh          # once: envs/verl from the harness freeze + verl (no GPU)
envs/verl/bin/python -m training.verl_ext.main --config-name e4b_async_v1
# same run on a 2-GPU box, taking turns, Docker on this box:
envs/verl/bin/python -m training.verl_ext.main --config-name e4b_async_v1 topology=sync_2gpu sandbox=local
```

`main.py` gives every Ray worker the repo path and `VERL_USE_EXTERNAL_MODULES=training.verl_ext` through the job's
`runtime_env`, so the patches load even on a Ray cluster started elsewhere (`test_patches_live_in_ray_worker`).

Group files start with `# @package _global_`, so they set verl's own keys directly. Our keys live under `ext:`. The
exact Hydra wiring is checked in phase 0 by a test that composes every run file.

### 5.2 Example files (proposed 2026-11-08)

Built 2026-11-08 in `training/verl_ext/config/`; those files are the source of truth, and `test_compose.py` checks
them. They differ from the examples below in five ways, the first four found by the compose test:
- `recipe/sc_tis.yaml` also sets `actor.policy_loss.loss_mode: bypass_mode` and mirrors `bypass_mode`, `loss_type`,
  `rollout_is`, `rollout_is_threshold`, `score_centering` into `actor.policy_loss.rollout_correction`. Without the
  mirror verl's `validate_config` refuses score centering (`verl/utils/config.py`). The mirror key is not in verl's
  base config; verl's own examples add it with `+`.
- The model files set the served values instead of verl's defaults: `max_model_len` 32768 (verl: prompt + response
  = 57,344), `max_num_seqs` 200 (verl: 256), `max_num_batched_tokens` 2048 (verl: 8192; vLLM 0.19.1's server default
  on a GPU under 70 GB, `arg_utils.py:2053-2067`). Run 9's flags: `runs/rl/e4b_v9/step_0001/rollout_server.json`. The
  parser, reasoning and chat-template flags sit in `ext.model.serve`, wired in phase 2.
- `ext.harness.base_agent` lives in the model files (E4B and E2B start from different agents).
- `separate_2p2` uses `standalone_gpu_memory_utilization` 0.88, the served value.
- Block A review (2026-11-09): `recipe/sc_tis.yaml` trains one row per forward (`use_dynamic_bsz: false`, both
  micro-batch sizes 1, no `ppo_max_token_len_per_gpu`) and drops `actor.grad_clip` (the engine reads
  `optim.clip_grad`); the model files turn `use_torch_compile` off; the run file turns validation off and saves
  LoRA-only checkpoints (keep 3); the tasks file points `val_files` at the train pool. Why: 2.7.

`e4b_async_v1.yaml`, the run:

```yaml
defaults:
  - ppo_trainer                # verl's base config, through hydra.searchpath
  - recipe: sc_tis
  - model: e4b_qat_lora64
  - topology: separate_2p2
  - sandbox: ec2
  - tasks: outside_v3_l12
  - _self_
hydra:
  searchpath: [pkg://verl.trainer.config]
trainer:
  use_v1: true
  project_name: gemma4_rl
  experiment_name: e4b_async_v1
  total_training_steps: 60
  save_freq: 1                 # steps are long: checkpoint every step
  resume_mode: auto
  logger: [console, file]
  default_local_dir: runs/rl/e4b_async_v1
ext:
  harness:
    base_agent: agents/rl_start_e4b_zero
    kaggle_clock_cut_s: 330
    search_similar_code: false
    wall_guard_minutes: 30
  reward:                      # training/rl/reward.py knobs; 0 turns a penalty off
    nudge_penalty: 0.5
    nudge_mode: turn
    think_cap_penalty: 0.2
    think_cap_ramp_start: 3280
    think_cap_budget: 4096
    think_cap_try_max: 0.5
    mask_forced_think_close: true
```

`recipe/sc_tis.yaml`:

```yaml
# @package _global_
# REINFORCE + token TIS + score centering, one optimizer step per batch, no KL.
algorithm:
  adv_estimator: grpo                  # with no std and the 7/8 below, exactly RLOO
  norm_adv_by_std_in_grpo: false
  use_kl_in_reward: false
  filter_groups: {enable: true, metric: solved, max_num_gen_batches: 0}   # check its v1 meaning in phase 5
  rollout_correction:
    bypass_mode: true                  # old log-prob = vLLM's: no extra forward pass
    loss_type: reinforce               # verl allows score centering only with reinforce
    rollout_is: token
    rollout_is_threshold: 2.0
    rollout_is_batch_normalize: false
    score_centering: true
data:
  train_batch_size: 32                 # mixed groups per step
  max_prompt_length: 28672
  max_response_length: 28672
actor_rollout_ref:
  actor:
    ppo_epochs: 1
    ppo_mini_batch_size: 32            # one optimizer step per batch (rows: T8)
    loss_agg_mode: seq-mean-token-sum-norm
    loss_scale_factor: 3584            # 4096 x 7/8: GRPO-no-std x 8/7 = RLOO
    use_kl_loss: false
    use_dynamic_bsz: true
    ppo_max_token_len_per_gpu: 28672   # one long row per forward, as today
    grad_clip: 1.0
    optim: {lr: 2.0e-5, betas: [0.9, 0.999], weight_decay: 0.0, clip_grad: 1.0, lr_scheduler_type: constant}
  rollout:
    n: 8
    temperature: 0.7
    top_k: 64
    top_p: 0.95
    logprobs_mode: processed_logprobs
    calculate_log_probs: true
    topk_log_probs: 65                 # top_k + 1 proves the kept set is complete
trainer:
  v1:
    sampler:
      max_off_policy_threshold: 5      # staleness <= 4: verl drops when steps - start + 1 > threshold
      max_off_policy_strategy: drop
ext:
  support: {source: sampler}           # sampler | trainer (rebuild S with topk_topp)
  divisor: tries                       # T8
  max_train_tokens: 28672
```

`model/e4b_qat_lora64.yaml`:

```yaml
# @package _global_
actor_rollout_ref:
  model:
    path: data/external/models/gemma-4-e4b-it-qat-w4a16-ct      # int4 QAT, compressed-tensors
    lora_rank: 64
    lora_alpha: 128
    target_modules: '.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
    lora_adapter_path: runs/rl/e4b_v8/step_0014/adapter_out     # init adapter
    enable_gradient_checkpointing: true
  actor:
    strategy: fsdp2
    fsdp_config: {model_dtype: bf16}
  rollout:
    name: vllm
    load_format: auto              # vLLM loads the int4 base from disk; only the LoRA is pushed
    max_model_len: null            # copy from kits/swe-agent/serve/serve_fast.sh
ext:
  model:
    trainer_weights: unpack_int4_to_bf16   # run_compressed=False (T1)
    attention: flex_swa_f32full            # T2
    offload_ple: auto                      # on with 1 trainer GPU; off under FSDP2 if it fits (T5)
    chunked_scorer: true                   # T4: never builds [tokens, 262144] logits
    lora_dropout: 0.0                      # T11
    joins: {newline_runs: true, newline_version: template, eos_swap: true, args_splice: false, channel_shift: true}
```

`topology/sync_2gpu.yaml`:

```yaml
# @package _global_
# 2 GPUs, take turns: both generate, then both train while vLLM sleeps.
trainer:
  nnodes: 1
  n_gpus_per_node: 2
  v1: {trainer_mode: sync}
actor_rollout_ref:
  rollout:
    nnodes: 0                      # 0 = on the trainer's GPUs
    tensor_model_parallel_size: 1  # one replica per GPU, as today (ports 8000 and 8002)
    gpu_memory_utilization: 0.85   # while awake; check against the trainer's peak
    free_cache_engine: true        # sleep during training
```

`topology/colocate_2gpu.yaml` is the same with `v1: {trainer_mode: colocate_async, colocate_async:
{num_warmup_batches: 1}}`.

`topology/separate_2p2.yaml`:

```yaml
# @package _global_
# 4 GPUs: 2 generate all the time, 2 train all the time.
trainer:
  nnodes: 1
  n_gpus_per_node: 2               # trainer GPUs
  v1:
    trainer_mode: separate_async
    separate_async: {parameter_sync_step: 1, num_warmup_batches: 1}   # verl asserts 32 = 1 x 32
actor_rollout_ref:
  rollout:
    nnodes: 1
    n_gpus_per_node: 2             # rollout GPUs
    tensor_model_parallel_size: 1
    standalone_gpu_memory_utilization: 0.90
    checkpoint_engine: {backend: nccl}    # separate_async needs nccl, nixl or mooncake
```

`separate_1p1.yaml` sets both GPU counts to 1. `sync_4gpu.yaml` is `sync_2gpu.yaml` with 4.

`sandbox/ec2.yaml`:

```yaml
# @package _global_
ext:
  sandbox:
    host: gm-aws                   # ssh alias of our EC2 Docker host (ec2_host.sh up); null = this machine
    slots: 200                     # containers at once (c6a.16xlarge: 64 vCPU, 128 GB; measure in phase 6)
    prefetch: 40                   # images pulled ahead of the deck
    pull_par: 6                    # parallel image pulls
    ram_free_gb: 8                 # launch no try below this much free RAM on the host
    disk_free_gb: 100              # ... or below this much free disk
    thread_cap: true
    cleanup: run_label             # after a run: remove only containers labelled with this run's id
```

`sandbox/local.yaml` has `host: null` and `ram_free_gb: 40` (8 for Docker + 32 for the trainer, measured in phase 6).
One Docker host per run: a bigger EC2 instance, not a second host, if one is too small.

`tasks/outside_v3_l12.yaml`:

```yaml
# @package _global_
data:
  train_files: training/rl/pools/outside_train_v3_v1_l12.txt   # read by our deck dataset (D1)
  custom_cls: {path: training/verl_ext/deck.py, name: TaskDeck}
  shuffle: false                   # the deck owns the order
ext:
  tasks:
    outside_jsonl: data/outside/train_v3/train_v3.jsonl
    kaggle_frac: 0.0
    retire_window: 3
    retire_lanes: [kaggle]
    order: shuffle
    sort_seed: 0
    max_groups_per_step: 80
```

### 5.3 What stays code

The join rules, the masks, the scorer and the proxy's capture format stay code with tests. Their switches are YAML
keys; their logic is not.

## 6. Patches to verl

All in `training/verl_ext/patches/`, one file per verl part (`rollout.py`: V, H; `actor.py`: T; `registry.py`: the
machinery), registered on import. Plain torch code the patches call lives in `training/verl_ext/ops/`. Size: S under ~100 lines, M ~100-400 (estimates).

| id | change | why | size | phase |
|---|---|---|---|---|
| E0 | one env: verl@3c6d9b43, vLLM 0.19.1 (Kaggle's wheel, `data/external/wheelhouse/`), torch 2.10.0, transformers 5.13.1 (Kaggle's wheel), peft 0.21.2, ray 2.59.0. Built 2026-11-08: `training/verl_ext/env/build_env.sh`, 290 packages, 0 harness pins moved | verl's vllm extra pins vLLM 0.29.0 + torch 2.13.0; serve like prod needs 0.19.1; verl's metadata asks transformers < 5.13, which is only its newest tested version (5.12.1), so verl installs with `--no-deps` | spike | 0 |
| V1 | skip verl's quantized-refit vLLM patches (`apply_vllm_quant_patches`) | our compressed-tensors int4 base counts as quantized, and the patches import an MXFP4 MoE class vLLM 0.19.1 lacks: ImportError in every vLLM worker (`vllm_rollout/utils.py:193`). With `load_format: auto` only the LoRA is pushed (`engine_workers.py:716`), so the refit never runs. Built 2026-11-08, `test_quant_patch_crash_and_v1` | S | 0 |
| V2 | leave vLLM's `linear_backend` / `moe_backend` unset (skip `set_default_vllm_quantization_backends`) | verl sets both to deep_gemm for any non-NVFP4 quantized model; vLLM 0.19.1 has no `--linear-backend`, so the server exits with code 2; the Kaggle server sets neither (`moe_backend` stays `auto`). Built 2026-11-08, `test_quant_backend_flags_and_v2` | S | 0 |
| T1 | load the int4 QAT checkpoint unpacked to bf16 (`run_compressed=False`) | the trainer must hold the served weights | S | 1 |
| T2 | our flex attention (`flex_swa_f32full`) instead of FA2: load with sdpa, then switch, as `gemma_lora.load_base`; one row per micro-batch, so no packing and no document mask | FA2 has no head_dim 512 (verl PR #7131); verl's model config defaults `attn_implementation` to flash_attention_2 | S | 1 |
| T3 | FSDP2 with Gemma 4's KV sharing | KeyError (verl PR #7657). No change needed on transformers 5.13.1: it passes the shared K/V in a UserDict, which FSDP2 does not rebuild (`modeling_gemma4.py:1715-1719`); the tiny 2-rank test reuses K/V in its last 2 layers | none | 1 |
| T4 | kept-set scorer in place of verl's `forward_step`: the model runs with `logits_to_keep=1`; the final hidden states of response targets go to `kept_head_logp`, which gives log pi_S of every S entry in verl's (n, K) head layout (score centering reads the table, the sampled token's entry is the log-prob), fp32 from the S rows of the LM head only and repeatable bit for bit (`ops/kept_scorer.py`); never emits `sc_log_support_mass` (log p(S) is 0 over S); raises if entropy is asked for or a scored position is incomplete; a row with no trained token gets a zero loss that still runs its backward | full logits are 15.0 GB for 28,672 tokens (28,672 x 262,144 x 2 bytes); the fused path drops softcap (verl PR #7991); verl's loss raises on a micro-batch without a trained token | M | 1 |
| T5 | the per-layer embedding table (PLE) stays out of FSDP2 and on the CPU, looked up there (`gemma_lora.ple_on_cpu`, as our trainer); the vision and audio towers are dropped (T13) | 5.6 GB less on each GPU, the same values. With T16 and T17 a mid-run step at 28,672 tokens fits one 5090 (phase 1 status) | S | 1 |
| T11 | LoRA dropout 0 after loading the init adapter | the adapter carries 0.05; vLLM has none (`train_step.py:238-246` does this today) | S | 1 |
| T12 | the actor computes in our dtypes: FSDP2 `MixedPrecisionPolicy(param_dtype=None, reduce_dtype=fp32)` and no autocast | verl casts every parameter to bf16 and wraps each forward in a bf16 autocast (`transformer_impl.py:396-404, 457-459, 1580-1586`), so the fp32 LoRA computes in bf16; ours does not (`training/rl/dist.py:95`). Not `param_dtype=fp32`: that would upcast the bf16 base | S | 1 |
| T13 | `gemma_lora.fsdp_ready` before FSDP2 wraps the model: vision and audio towers dropped, int64 parameters made buffers | after T1 every quantized Linear keeps an int64 `weight_shape` parameter, and `fully_shard` raises "only Tensors of floating point dtype can require gradients" | S | 1 |
| T14 | the rotary inverse frequencies stay fp32 | verl's builder ends with `module.to(bf16)` (`transformer_impl.py:333`), which rounds every fp32 buffer: 0.0316228 becomes 0.0317383 on a sliding layer, a phase error of 1.15 rad at position 10,000 (vLLM and our trainer keep fp32). Test: `test_actor_load.py` compares buffers too | S | 1 |
| T15 | the FSDP2 root unit (final norm, per-layer projection and its norm: 57 MB on E4B once T5 and T16 keep the embeddings out) stays gathered from the forward to the backward; the decoder layers keep verl's setting | verl sets `reshard_after_forward=True` everywhere, so the root is freed after the forward and gathered again only when the gradient reaches the model's output. T4 takes the final hidden state from a hook, so the backward found freed weights (`setStorage ... storage of size 0`, 2-rank test). FSDP2's own default for a root is to keep it | S | 1 |
| T16 | the token embedding, which is also the LM head (tied), stays out of FSDP2: one frozen bf16 copy on each GPU, never gathered | sharded, FSDP2 gathered it at the start of the forward and kept it to the end of the backward: a second 1.34 GB copy (262,144 x 2,560 bf16) next to the shard. verl's actor peaked 1.62 GB above our trainer at every row length from 12,288 to 26,624 tokens, and the 28,672-token row did not fit (GPU memory snapshot, 2026-11-09). On N GPUs the replicated copy costs 1.34 x (1 - 1/N) GB at rest and saves 1.34 / N GB at the peak | S | 1 |
| T17 | expandable segments in the actor's CUDA allocator, switched on when `FSDPEngine.initialize` starts | `train_step.py` runs with them. Without them the 28,672-token row still ran out of memory after T16 (29.08 GB allocated at the failure). verl switches them on only after a colocated weight sync (`engine_workers.py:881`), and a job-wide `PYTORCH_CUDA_ALLOC_CONF` would trip vLLM's sleep-mode allocator (`cumem.py:132`). The nccl checkpoint engine copies into cupy buffers, outside torch's allocator; the colocated path switches the setting off around its CUDA IPC buffers itself (`engine_workers.py:822`) | S | 1 |
| H1 | make the pushed LoRA reachable over HTTP | verl attaches it only inside its own `generate()` | S | 2 |
| H3 | proxy asks for 65 processed top log-probs; a value at or below -9999 is outside S | kept set and score centering; vLLM's server writes -inf as -9999 (`serving.py:1672,1726`) | S + measure | 2 |
| W1 | the weight push sends the LoRA only, with its peft_config, on every checkpoint-engine backend | the nccl path calls `get_per_tensor_param()` with `base_sync_done=False` (`engine_workers.py:809-817`, `transformer_impl.py:981`): it sends the bf16 base without the LoRA, and no peft_config, into the int4 server. Only the naive path pushes the LoRA. Test: the pushed keys are LoRA-only for every backend | S | 2 (naive), 5 (nccl) |
| T6 | `channel_shift` targets: T4 reads the hidden state `back` positions before the target (`src = i - back[i+1]`, as `training/rl/logprob.py`), from a per-row field the agent loop fills | verl scores target i+1 from position i only | S | 1 (scorer), 3 (the field) |
| T9 | kept-set heads in multi-turn rows | verl raises ValueError when a row with heads has `num_turns > 2` (`agent_loop.py:168`, "supports the single-turn agent loop only"); our tries have many turns | S | 3 |
| D1 | task deck: a verl dataset + a Ray actor for retire, lanes and prefetch hints | verl's prompt sampler is random or sequential only (`verl/trainer/ppo/utils.py:140`) | M | 3 |
| T7 | RLOO for multi-row tries | verl broadcasts a try's advantage to all its rows for GRPO only | none: GRPO without std + `loss_scale_factor: 3584` | 4 |
| T8 | one optimizer step over all rows; divisor = tries | verl counts the mini-batch as 32 groups x n = 256 rows: 486 rows are padded to 512 and make 2 optimizer steps, and `seq-mean-token-sum-norm` divides by a fixed 256 rows (`core_algos.py:1140-1206`) | S | 4 |
| H2 | resend a call the weight push aborted, as exact token ids, and stitch the reply | the push aborts in-flight HTTP calls; verl's own resume covers only its `generate()` | M | 5 |
| H4 | policy version per call in the capture | staleness metrics | S | 5 |
| T10 | `filter_groups` on `solved` | mixed groups only; check it in the async modes | config + S | 5 |
| M1 | metrics per staleness bucket 0-4: k3, share of TIS weights at the cap, ESS | not in verl | S | 5 |

## 7. Where the time goes

Run 9 (`rl_e4b_v9`, 2x RTX 5090, E4B, 32 mixed groups x 8 tries), from `runs/rl/e4b_v9/metrics.jsonl` (15 steps):

| phase | per step | runs on |
|---|---|---|
| rollout | 23.0-46.4 min (mean 33.0) | both GPUs (one vLLM per GPU) + the box's Docker |
| batch build | ~13 s | CPU |
| train | 34.8-52.6 min (mean 43.6) | 1 GPU (`trainer.num_processes: 1`) |
| **step** | **~77 min** | one phase after the other |

The trainer is the slower half: 1.65 M tokens per step on average in 2,614 s, about 630 tokens/s. The PLE offload and
the full-logit kept-set scoring are part of that. Training on 2 GPUs (FSDP2) and the chunked scorer (T4) are the two
levers; both help sync and async alike. Topology estimates are in 4.1.

## 8. Risks and checks

1. **Version skew.** verl is built against vLLM 0.29.0; we need 0.19.1. Phase 0 is go/no-go. 2026-11-08: on CPU it
   holds with one patch (V1); of the 90 vLLM names verl imports, the 11 missing in 0.19.1 sit in MoE, FP4/FP8, ROCm
   and delta-sharded paths our runs do not take. The GPU check (a replica serving 16 tokens) is still open.
2. **vLLM-vs-trainer drift grows with the adapter.** k3 went 0.0026 to 0.0109 over run 8, 0.0111 to 0.0356 over run 9,
   0.0119-0.0176 over run 9c (`metrics.jsonl` `train.mismatch.k3_kl`). TIS and score centering correct a mismatch;
   they do not explain a growing one. Phase 2 scores one batch both ways on one adapter and finds where they differ.
   These k3 values include the `<channel|>` targets of risk 14, which carry 98% of the frozen slice's k3: recompute
   them without those targets before reading a trend.
3. **Length bias.** Groups with short tries finish first; long, hard groups arrive staler and are dropped first. Log
   staleness against try length and solve rate, watch the label-2 share, and switch `max_off_policy_strategy` to
   `wait` if it shows.
4. **Re-prefill after each push** (3.4). Measure it in phase 5. If it is large, one option is to keep the KV cache
   across pushes and let TIS correct the small mismatch (PipelineRL does this); proposed, not decided.
5. **Aborted HTTP calls.** A stitched call must stay token-exact (phase 5 test).
6. **Silent defaults.** About 30 verl defaults and behaviours differ from ours (2.7). A config test asserts every one.
7. **Equivalence.** verl's sync mode on the frozen batch must reproduce our loop's gradient (phase 4).
8. **Resume.** verl saves the actor, the optimizer and the dataloader state (`data.pt`); the deck and sandbox state
   must be saved next to it.
9. **Back-pressure.** The staleness drop and the replay buffer bound how far rollout runs ahead; captures on disk need
   `disk_floor_gb`.
10. **Serve like prod.** A pushed LoRA must give the same log-probs as the same adapter loaded at startup (phase 2).
11. **Shared-box resources.** Gates in 4.2; the trainer's RAM reserve is measured in phase 6.
12. **One-token positions.** 67.9% of scored positions keep one token and carry no gradient. Correct, and the divisor
    counts tries, so nothing changes; worth knowing when reading per-token metrics.
13. **-inf in JSON.** Answered 2026-11-09: vLLM's server writes -inf as -9999 (`serving.py:1672,1726`), so a proxy
    that kept the finite values would keep all 65 and no position would ever be complete. H3 reads values at or below
    -9999 as outside S.
14. **`<channel|>` scored after a newline vLLM never showed.** When the model samples `\n` then `<channel|>` and the
    next prompt shows the template's `\n\n`, `segments.py` scores `<channel|>` after `\n\n` (`channel_shift` covers
    only the case with no sampled newline). The frozen slice has 215 such targets: trainer vs vLLM mean |d| 57 nats,
    max 77.9. They carry 98% of its k3 (0.0517, 0.00094 without them), 76% of mean |d| and about 59% of
    `outside_frac`; three `<|tool_call>` targets after a forced close are the same class. Run 9's gradient from them
    was mostly 0: its loss (verl's vanilla PPO loss) clamps the log-ratio at -20 and the clip holds the rest, so this
    is mainly a metrics problem. Fix: mask them (mask 0, as forced closes) in `segments.py` and in `SweAgentLoop`
    (phase 3); the `segments.py` change is main's (asked 2026-11-09).
15. **A forward with gradients and no backward never frees its graph (Gemma 4).** Every decoder layer gets the same
    `shared_kv_states` dict, the K/V-storing layers put their K and V in it, and non-reentrant checkpointing (verl's
    setting and ours) keeps each layer's non-tensor arguments on an autograd node: a loop through C++ that Python's GC
    cannot see. Measured on verl's actor 2026-11-09: 1.35 GB more per forward of ~6,800 tokens, every leaked block a
    saved tensor of that graph, `gc.collect()` frees none of it; with reentrant checkpointing memory stays flat, and
    plain torch checkpointing does not leak. A backward releases the saved tensors and breaks the loop. verl's runs are
    not exposed: training forwards always run their backward, and `infer_batch` and forward-only calls run under
    `torch.no_grad()` (`base.py:147`, `transformer_impl.py:747`). A diagnostic that scores with gradients must run a
    backward (`(lp.sum() * 0.0).backward()`, as `train_step.py:134`) or use `torch.no_grad()`.
16. **verl's actor needs about 0.8 GB more GPU memory than our one-GPU trainer.** FSDP2's own copies, 0.28 GB at the
    peak (one decoder layer gathered for its backward, and the root unit), and a one-rank NCCL communicator our trainer
    never creates: 544 MiB outside PyTorch, the CUDA driver's memory for NCCL 2.27.5's kernels (NCCL's own buffers
    are 1.2 MiB; measured 2026-11-09). A mid-run step at max_train_tokens 28,672 fits our trainer on this box's RTX
    5090 next to the desktop's 1.8 GB, but not verl's actor; a GPU without a desktop has that 1.8 GB free. Checks:
    blocks E and F on this box cap rows below 28,672 in local tests (a colocated run also keeps vLLM's sleeping
    process on the GPU); block G runs `test_memory_at_max_train_tokens` and measures the actor with the NCCL weight
    sync on (its cupy buffers, and whatever NCCL copy cupy loads).

## 9. Build plan

For pair programming with a language model. Rules for every phase:
- Write the test first, see it fail, then write the code.
- Compare against the frozen reference from phase 0, never against a fresh run of the code under test.
- Never change a numeric setting to make a test pass; find the cause.
- Keep the sync loop (`training/rl/loop.py`) runnable until phase 4 passes: it is the reference.
- Close a phase with a dated line under it naming the test that passed.
- GPU work runs on this machine's RTX 5090 (free for this build as long as needed, user 2026-11-09); multi-GPU work on
  a rented Vast box, Docker outside the box on our EC2 host. Both are pre-approved (2026-11-09); state the offer and
  price in chat when renting, destroy when done. The long run starts only on the user's go.
- Every test must bite: plant the typical subtle bug (a label shifted by one, the wrong divisor, a flipped mask, the
  sampled token missing from its kept set, staleness off by one) and see the test fail before trusting it.
- Each block closes with three Opus reviewers at high effort, each with its own scope (numerics and alignment; verl
  wiring and silent defaults; async, Docker and resume). Every finding is rechecked at the source before acting.

### Order of work (agreed 2026-11-09)

Blocks A to F run on this machine; G is the rented box.

| block | what | phases | done when |
|---|---|---|---|
| A | fix and review what exists: sandbox configs (EC2, not revideo), the test-task guard, the folder layout, three reviewers over phase 0 and phase 1 so far | 0, 1 | `test_tasks.py` passes; review findings fixed or answered |
| B | finish phase 1 on one GPU: T12 and T13 (dtypes, the FSDP2 wrap), T2 flex attention one row per micro-batch, T4 hook on response rows only, T6 exact through T4's positions, T5, T3 on 2 CPU ranks over gloo (with T1 under a live process group) | 1 | `test_actor_parity.py` on the frozen slice |
| C | serving: run 9's serve flags, H1, H3, W1 and its every-backend key test, sleep/wake with a pushed LoRA, throughput at K 0, 20, 65 | 2 | `test_serve_parity.py` (a), (b) and (d) |
| D | the agent loop: `SweAgentLoop`, proxy, sandbox, deck (test guard at load); replay of at least 50 recorded tries; one live task x 8 tries with Docker on the EC2 host | 3 | `test_agent_loop_replay.py`; the live group's rows on disk |
| E | equivalence: T8, `test_config_defaults.py`, gradient dumps for the cosine floor, `test_equivalence.py`, 3 live sync steps on one GPU, a saved adapter scored by the Kaggle serving path | 4 | the phase 4 bars |
| F | async parts that fit one GPU: staleness, `filter_groups`, abort/resend (H2), H4, M1, 3 `colocate_async` steps, resume | 5, 7 | `test_staleness.py`, `test_abort_resend.py`, `test_filter_groups.py`, `test_resume.py` |
| G | the rented 4x RTX 5090 box: scripted setup; trainer on 2 GPUs sharded vs replicated; `separate_2p2` with Docker on EC2; `sync_2gpu`, `colocate_2gpu` and `separate_1p1` on GPU pairs; `sync_4gpu`; step times at 1, 2, 4 GPUs; resume again; final review | 1, 4, 5, 6, 7 | phase 6 done; the long run waits for the user's go |

### Phase 0. Environment spike and frozen reference (go/no-go)

- **Goal:** one env runs verl with vLLM 0.19.1; a frozen batch to compare against.
- **Files:** `training/verl_ext/env/` (build script, requirements, lock; the venv itself is `envs/verl/`, local);
  `training/verl_ext/{__init__.py, patches/, main.py, config/}`; `training/verl_ext/tests/test_env.py`,
  `test_compose.py`; `training/verl_ext/ref/{freeze.py, replay.py}`; `runs/rl/ref/` (local).
- **Test first:** `test_env.py`: versions are vllm 0.19.1, torch 2.10.0, transformers 5.13.1; a patch registered by
  `training.verl_ext` is live inside a Ray worker; one verl rollout replica serves the E4B int4 base and returns 16
  tokens. `test_compose.py`: every run file composes.
- **Also:** our trainer's tests (`training/rl/tests`) pass in this env on torch 2.10.
- **Reference:** one step of the sync loop on a small batch (4 mixed groups), or a saved run 9 step if its captures
  and adapters are on disk, saved with sha256s: captures, rows, rewards, advantages, per-token log-probs, loss,
  gradient norm, the adapter after the step. Run our loop twice on it: the spread between the two runs is the noise
  tolerance for phase 4.
- **Done when:** all of the above pass. If vLLM 0.19.1 does not run under verl after about a day of small patches,
  stop and take the fallback decision (section 10, question 1).
- **Status 2026-11-08:**
  - Passed: `test_compose.py` 75/75 (every run file, 60 group combinations, verl's `validate_config`).
  - Passed: `test_env.py` 5/5 CPU tests: versions, harness pins, verl's vLLM imports, patch V1, patches live in a
    Ray worker.
  - `training/rl/tests` in envs/verl: 368 passed, 15 skipped, 1 failed. The main .venv gives the same result. The
    failure is data, not the env: `test_sampler_sorted.py::test_run7_inputs_dry_run` finds 42 test tasks among the
    outside train candidates.
  - Reference frozen: `runs/rl/ref/e4b_v9_s0014_g4/` from run 9 step 14 (`freeze.py`; `--check` re-hashes). 4 mixed
    groups by seed 0, 32 tries, 61 trained segments, 237,482 target tokens, longest segment 21,114 tokens. The
    slice's n_tries (32) and n_tokens (237,885) are recounted with the loop's rules, which first reproduce the full
    step exactly (256 and 1,998,201). Its loss is not comparable to the full step's 0.3823: the divisor differs.
  - Passed 2026-11-08 (GPU): `test_rollout_replica_serves_e4b`, 16 tokens + log-probs in 156 s, after patch V2.
  - Passed 2026-11-08 (GPU): `replay.py`, three runs of `train_step.py` on the frozen slice from run 9's step-13
    adapter, `runs/rl/ref/e4b_v9_s0014_g4/replays/noise.json`. Trainer log-probs (732,188 positions) are bitwise equal
    run to run and across torch 2.11 (.venv) vs 2.10 (envs/verl); loss 0.23020 equal. Gradient norm 0.10666: spread
    4.5e-5 same env (4.3e-4 relative), 3.7e-5 across envs (3.4e-4). Adapter after the step: diff l2 0.0144 same env,
    0.0135 across, vs the update's own l2 0.225 (6.4%, 6.0%); max diff 4.0e-5 = 2 x lr. Run 9 deleted step 13's
    optim.pt (`loop.py:355`), so the replay starts Adam fresh: its first update is about lr x sign(g) per weight, and a
    weight whose gradient is near 0 can flip sign between runs (hence 2 x lr). Phase 4 must start Adam fresh too.
  - Review 2026-11-09: of the 732,188 bitwise-equal positions, 494,706 are not targets and 147,247 have a one-token
    S (both 0 by construction), so 90,235 carry information. The loss is model-free here (the ratio is exactly 1, so
    0.23020 = -sum(A x mask) / 4096 / 32 straight from `batch.json.gz`) and says nothing about numerics. With fresh
    Adam the update is about lr x sign(g), so the adapter diff is blind to gradient scale (a wrong divisor would pass
    it); the gradient norm is the scale check.
  - Finding for phase 4: its gradient-norm bar (1e-4 relative) sits below this noise floor (3.4-4.3e-4); our own loop
    fails it against itself. Decided 2026-11-08 (user): option (a), bars from the measured noise plus a gradient
    direction check; see phase 4.
  - The replay first stopped under the watchdog (no output for 900 s: the child runs logged only to their own files);
    `replay.py` now streams them and has `--resume`.
  - Closed 2026-11-08: test_env.py 6 passed + `test_rollout_replica_serves_e4b`, test_compose.py 75/75, replay done.

### Phase 1. verl's actor scores like our trainer

- **Goal:** verl's FSDP actor loads Gemma 4 E4B (int4 unpacked to bf16) + the LoRA and reproduces our log-probs.
- **Patches:** T1, T2, T3, T4, T5, T6 (scorer side), T11, T12, T13, T14, T15, T16, T17.
- **Test first:** `test_actor_parity.py` (GPU), on the frozen slice with run 9's step-13 adapter, two passes:
  1. verl's engine runs the forward (T1, T2, T11, T12, T13); run 9's own scorer (`training/rl/logprob.py`, with
     `back`) on the final hidden states it gives must reproduce `replays/verl_a/logprobs.pt` bitwise: same weights,
     kernels and order, so any gap is a finding to explain, not a tolerance.
  2. Kept sets rebuilt from those hidden states with run 9's rule (`select_support`); the T4 hook's log-probs equal
     `kept_head_logp` called directly, bitwise; the gaps to `logprobs.pt` (run 9 rounds h·Wᵀ to bf16, ours is fp32) and to
     float64 are reported, not barred.
  A bar of max |diff| <= 1e-2 against run 9's log-probs cannot hold: on the same h, W and S its bf16 path is up to
  0.095 off ours (mean 0.034, 420 of 512 rows over 1e-2; review 2026-11-09). Also: LoRA dropout 0; peak memory fits
  the GPU at 28,672 tokens.
- **Also:** T1 with the process group already up (verl starts torch.distributed before loading; our loader loads
  first, `training/rl/dist.py`): checked in the 2-rank gloo test. Corrected 2026-11-09 (measured): compressed-tensors
  0.15 takes no distributed path for this load. Its distributed loader runs only inside its own `load_offloaded_model`
  context, which transformers and verl never enter, so each rank loads its own copy.
- **Done when:** it passes on 1 GPU and under FSDP2 on 2 GPUs.
- **Status 2026-11-09:**
  - Step 1a passed (CPU): `test_actor_load.py` (marker `big`, `VERL_BIG_TESTS=1`, ~35 GB RAM): verl's
    `_build_module` + `_build_lora_module` with patches T1 + T11 vs `load_policy`: 2,308 parameters, names, dtypes and
    values bitwise equal, 516 trainable, every Dropout p 0. Before the patches (notebook): the base stayed compressed
    (no `.weight`, PEFT AttributeError), then dropout 0.05. Full suite 81 passed, 2 skipped.
  - Step 1b, scorer part passed (CPU): `training/verl_ext/ops/kept_scorer.py` `kept_logp`, S given flat (pos, id),
    only the S rows of the LM head, fp32. `test_kept_scorer.py` 7/7 vs DeepSeek's Keep Sampling Mask done literally in
    float64: value 5.4e-6, gradient into h 1.1e-6 relative; 1-token S and y = -100 give 0 and zero gradient; W no
    gradient. Run 9's full bf16 GEMM is 0.099 off the same truth on the toy: the phase 1 parity bar vs run 9's
    log-probs must allow bf16 rounding (user, 2026-11-09: fp32 path B; B vs bf16 path C vs vLLM measured in 1e).
    Open: wiring it into verl's actor forward.
  - Step 1b-ii passed (CPU): `kept_head_logp`, every S entry in verl's (n, K) head layout (S-only rows of W, -inf off
    S), one core shared with `kept_logp`. Fed to verl's own `score_centering_support_correction` it matches the same
    function fed float64 full-vocabulary logits: value 5.4e-7, gradient into h 1.04e-7 absolute (all fp32 rounding of
    the head; verl's own fp32 floor 1.9e-8; bar 5e-7 absolute, because the centering gradient is a cancellation
    peaking at 2.8e-3 and a bar relative to it magnifies fp32 noise), log p(S) ~0 so verl's subtraction at
    `score_centering.py:399` is a no-op. `test_kept_scorer.py` 11/11, suite 92 passed 2 skipped.
  - Found for the hook (1b-iii): verl marks prompt rows complete with dummy head ids 0..K-1 and finite log-probs
    (`agent_loop.py:186`), so in_s must also require a response row, or every prompt row gathers 65 W rows (~13 GB at
    20k prompt tokens). The metric `sc_train_head_mass` reads ~1 on our path (it needs the full vocabulary, like
    `log_z`).
  - Found for T2: verl's model config defaults `attn_implementation` to flash_attention_2 (not installed, no head_dim
    512); the test forces sdpa until T2 lands.
  - Block A closed 2026-11-09 (three reviewers: numerics, verl wiring, env and tests). Fixed: kept-set ids checked
    against [0, V) and int32 indices accepted; the no-gradient-into-W test can now fail; the test-task guard test
    covers each rule on its own; patches reach Ray workers through the job's `runtime_env`; the replay's children
    never import our patches (our trainer imports verl's losses); the env adds cupy (verl's nccl weight sync), pins
    the loose packages and rebuilds from its lock. New for block B: T12, T13, one row per micro-batch, a zero loss for
    rows with no trained token. For later blocks: W1, H3's -9999, risk 14. Suite: 85 passed, 2 skipped (GPU, big);
    92 at step 1b-ii, because the sandbox group then had 3 files (local, revideo, split), now 2 (local, ec2): 20
    fewer config combinations.
  - Block B on one GPU, 2026-11-09. Open for "done when": FSDP2 on 2 GPUs (the 2-rank tests run on CPU over gloo),
    and the memory test on a GPU without a desktop; both go to the block G box or an earlier Vast path test.
    - Parity passed (`test_actor_parity.py::test_scores_like_run9`, runs/logs/parity_full3.log, 710 s): the frozen
      slice's 61 trained segments, 732,249 tokens (longest 21,114), 237,482 targets, 90,235 of them with more than one
      kept token. Pass 1 (run 9's scorer on the actor's module), pass 2's final hidden states, and T4's log-probs
      against `kept_head_logp` called directly: 61/61 bitwise. T4 against float64: at most 1.14e-5 (bar 1e-4). Run
      9's bf16 head is up to 0.0997 off float64, its own rounding.
    - The kept-set scorer is deterministic. Its first normaliser summed with index_add, whose CUDA atomic adds changed
      70,026 of 649,961 log-probs between identical calls (up to 1.9e-6); it takes a row logsumexp over the (n, K)
      table now, and the flat `kept_logp` is gone (`test_kept_scorer.py`).
    - No memory growth across segments (risk 15's fix, a backward after each pass-1 forward): peak = 10.81 GB +
      0.638 GB per 1k tokens over the 61 segments, residual drift 0.42 MB per segment, mean residual 0.002 GB over
      the first 10 and 0.007 over the last 10. The intercept was 12.19 GB before T16.
    - Found: verl's transfer queue stores every non-scalar field nested (transfer_queue/storage/managers/
      base.py:666-672), so the actor gets jagged rows. T4 takes one nested row per micro-batch; the tests build them so.
    - Memory, PyTorch's peak allocation for one row after a warm-up row, before AdamW's states exist: ours 18.47,
      21.07, 23.67, 26.26, 27.56 and 28.85 GB at 12,288, 16,384, 20,480, 24,576, 26,624 and 28,672 tokens
      (runs/logs/mem_compare.log); verl's actor 0.27 to 0.29 GB above at every length with T16 and T17
      (mem_compare_verl4.log). Before them it was 1.6 GB above, and the 28,672-token row ran out of memory
      (mem_compare_verl2.log). The 0.28 GB is FSDP2's own copies (GPU snapshot, mem_snap_verl_t16.log): one decoder
      layer gathered for its backward, 0.234 GB, and the root unit, 0.057 GB (T15). Gradients: 0.558 GB on both sides.
    - The mid-run step at max_train_tokens (AdamW's states and gradients present, `ref/trainer_memory.py`): our
      trainer peaks at 29.97 GB allocated, 30.56 GB reserved, and fits this box next to the desktop with about
      0.15 GiB spare. verl's actor ran out of memory there, with 27.80 GiB allocated and 1.49 GiB outside PyTorch (risk
      16). `test_memory_at_max_train_tokens` now declares 31,000 MB free (`@pytest.mark.gpu(mb=...)`, checked at
      collection, so on this box it stops the run unless deselected); a headless 5090 has about 32,069 MiB.
    - Refused with a clear error, each under test (`test_actor_wiring.py`): `rollout_is_batch_normalize` (it runs a
      collective inside verl's loss, which T4 skips for a row with nothing to train); the old-log-prob pass with
      entropy (bypass off, `ppo_decoupled`: the entropy needs the full vocabulary; a phase 4 decision); flags that need
      the full logits; a trainable embedding (T16 keeps it out of FSDP2, so it would miss the gradient sync). verl's
      loss raises on a row with nothing to train (rollout_corr_helper.py:838) and its v1 trainer adds such rows
      (padding_utils.py); T4 gives them loss 0 and no metrics.
    - T1 on 2 ranks with the process group up (`test_actor_load.py::test_t1_two_ranks`, 87 s, 19 GB of RAM): 3,299
      parameters and buffers equal on both ranks and to our trainer's load, byte for byte; no offload cache, nothing
      in shared memory. The worker's mesh is on the CPU: verl finds the GPU through nvidia-smi even with CUDA hidden.
    - Suites: CPU 93 passed, 7 skipped (GPU, big). GPU: `test_actor_as_built` (43 FSDP units, 516 trainable tensors,
      the embedding unsharded bf16 on the GPU and tied, every allocator segment expandable) and `test_scores_like_run9`
      passed. Mutation checks: without T16 the 2-rank embedding assert fails; with T17's switch stubbed the expandable
      assert fails; without T16's guard `test_trainable_embedding_refused` fails.

### Phase 2. verl's vLLM serves like Kaggle

- **Goal:** verl's replicas serve int4 + LoRA over HTTP, with the kept set.
- **Patches:** H1, H3, W1 (naive backend; nccl in phase 5).
- **Test first:** `test_serve_parity.py`: (a) the same prompts, one request at a time, greedy, 256 tokens: the LoRA
  pushed by verl gives the same ids and log-probs as `serve_fast.sh` with the adapter loaded at startup; (b) with
  `top_logprobs: 65` in processed mode: the 65th entry is outside S, the sampled token is inside, the kept
  probabilities sum to 1 within 1e-3; (c) one frozen batch scored by vLLM and by the phase 1 actor on one adapter:
  k3, and where it grows (risk 2); per-token bars allow about 0.15, vLLM's own bf16 rounding (2.2); (d) a push sends
  LoRA tensors only, with the adapter's peft_config (W1).
- **Measure:** tokens/s at concurrency 200 on one GPU with `top_logprobs` 0, 20 and 65.
- **Done when:** (a) and (b) pass; K is set in `recipe/sc_tis.yaml` with the measured cost next to it.

### Phase 3. `SweAgentLoop` replays recorded tries

- **Goal:** our harness runs inside verl's agent loop and yields the same rows as our sampler.
- **Files:** `training/verl_ext/agent_loop.py`, `proxy.py` (wraps `kits/swe-agent/experiments/log_proxy.py`),
  `sandbox.py`, `deck.py`.
- **Patches:** T6, T9, D1.
- **Test first:** `test_agent_loop_replay.py`: at least 50 recorded run 9 tries (with nudges, dropped replies,
  channel shifts and long rows) through `SweAgentLoop`'s post-processing: rows equal `segments.py`'s output in ids,
  masks, rollout log-probs, kept sets and reward.
- **Asserts in the loop** (review 2026-11-09): every row it emits trains at least one token (verl's loss raises on a
  micro-batch without one); a try's last row trains a token and carries the reward (verl reads a try's advantage from
  its last row at the first trained position, `v1/utils.py:149-216`, so a fully masked last row zeroes the whole try);
  `<channel|>` targets after a template newline are masked on both sides of the replay (risk 14); an incomplete kept
  set is masked and counted (2.2); no row over 28,672 tokens reaches the batch.
- **Then live:** one task x 8 tries through a verl replica and local Docker.
- **Done when:** replay equality holds on every case; the live group finishes with captures and rows on disk.

### Phase 4. Sync mode end to end equals our loop

- **Goal:** verl's sync mode on 2 GPUs reproduces a step of our loop.
- **Patches:** T7 (config only), T8.
- **Test first:** `test_config_defaults.py` (every row of 2.7 on the composed config). `test_equivalence.py`: the
  frozen batch through verl's update with TIS and score centering off, Adam started fresh (as the phase 0 replay):
  - gradient norm within **1e-3 relative** (phase 0 floor: 4.3e-4 same env, 3.4e-4 across envs);
  - gradient **direction**: cosine between verl's and our full LoRA gradient vectors, cosine distance (1 - cos) at most
    2x the same-env floor. Two gradients can share a norm and point different ways; the norm alone misses that;
  - adapter after the step: diff l2 at most **10% of the update's own l2** (phase 0: 6.4% same env, 6.0% across).
  Bars set 2026-11-08 (user, option (a)): from the measured noise, about 1.5-2x it, in place of the unmeasured 1e-4.
  The cosine floor is not measured yet: the phase 0 replay saved no gradient vectors, so `replay.py` must first dump
  each run's LoRA gradient and record the same-env and across-env cosine in `noise.json` (one GPU rerun, ~20 min).
  Compare gradients, not loss values: PPO's ratio form and
  REINFORCE have different loss values but the same gradient at one step (2.5). Then with TIS and score centering on:
  equal to verl's own functions called on our tensors.
- **Then:** 3 live sync steps on a small pool (8 groups per step).
- **Done when:** both tests pass; the 3 steps run; metrics land in the run dir.

### Phase 5. Async on 2 GPUs

- **Goal:** `colocate_async` and `separate_async` 1+1 run; staleness, filters and metrics are right.
- **Patches:** H2, H4, T10, M1; retire in D1.
- **Test first:** `test_staleness.py` (threshold 5 keeps staleness 4 and drops 5, on verl's replay buffer with fake
  steps); `test_abort_resend.py` (an aborted call stitched from exact ids equals prefix + continuation, and the capture
  stays token-exact); `test_filter_groups.py` (all-pass and all-fail groups never reach the actor).
- **Then:** 3 steps in each async mode.
- **Done when:** the tests pass; the staleness histogram holds only 0-4; per-bucket metrics are logged; the re-prefill
  time after a push is measured and written into section 7.

### Phase 6. External Docker and 4 GPUs

- **Goal:** Docker on our EC2 host; the 2+2 layout on a 4-GPU box; the long-run topology chosen from numbers.
- **Test first:** `test_sandbox_host.py`: slots are respected; the RAM and disk gates stop launches; the tunnel
  reopens after a drop; cleanup leaves no containers of this run and touches nothing else.
- **Measure:** rollout and train minutes per step at 1, 2 and 4 GPUs; the trainer's RAM reserve.
- **Done when:** a 3-step `separate_2p2` run with Docker on the EC2 host; cleanup by run label leaves no containers; measured
  times replace the estimates in 4.1.
- **Needs:** a rented 4-GPU box and the EC2 Docker host (both pre-approved 2026-11-09; price stated when renting).

### Phase 7. Resume, evals, the long run

- **Test first:** `test_resume.py`: kill the driver mid-step and restart with `resume_mode: auto`: same step counter
  and deck position, optimizer state restored (sha256), no group trained twice.
- **Evals:** test_v4 on saved adapters, loaded at startup as on Kaggle, outside the training run.
- **Done when:** resume passes; an eval of a saved adapter matches the startup-LoRA path; the long run starts on the
  user's go.

## 10. Open questions (recommended default first)

1. **If verl cannot run on vLLM 0.19.1 (phase 0):** (ii) our own loop with verl's loss functions: the first version's
   design (a queue directory, an adapter directory, vLLM runtime LoRA loading, no Ray, multi-box by rsync), keeping
   serving identical to Kaggle. Or (i): move rollouts and the Kaggle notebook to vLLM 0.29, which needs a new Kaggle
   wheelhouse and a re-check of Kaggle scores. User's call; (ii) is recommended because of serve like prod.
2. **K for the kept set:** 65, unless phase 2 shows a throughput cost above ~5%; then 20 with verl's auto mode.
3. **TIS cap:** 2.0 (verl's default) to start; revisit from the phase 5 per-bucket metrics.
4. **Staleness strategy:** `drop`; `wait` if the length bias (risk 3) shows.
5. **Hardware for the long run:** chosen from the phase 6 measurements; price quote before renting.
6. **Trainer box + rollout box on different machines:** deferred (4.3).
