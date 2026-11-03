<!-- training/rl/README.md contract
WHAT: how the RL code is laid out, the file contracts between stages, and how to run, test and extend it.
Facts and paths only; measured numbers carry their date. Results of runs go to journal.md and docs/, not here.
-->
# RL for the Gemma 4 agent (`training/rl/`)

On-policy RL with a LoRA adapter, rolled out on our own harness and the prod serving stack (vLLM 0.19.1, int4
base + adapter, gemma4 parsers, Kaggle clock). The RL maths (advantage estimators, policy losses, loss aggregation)
comes from verl (`verl/trainer/ppo/core_algos.py`, pinned commit in `pyproject.toml`); we write the plumbing.

## One step

| phase | module | reads | writes |
|---|---|---|---|
| agent | `publish.py` | base agent folder, policy adapter vk | `step_k/agent/` (adapter vk as `main_lora`), its sha |
| eval (every `eval.every`) | `rollout.py` | holdout tasks | ledger rows `rl_<name>_e<k>_p*` |
| rollout | `rollout.py` -> `hist.sh` | pool tasks x `tries` | TITO capture `runs/rl_<name>_s<k>/requests.jsonl.gz`, ledger rows |
| batch | `rollouts.py`, `reward.py`, `advantage.py`, `segments.py`, `batch.py` | capture + ledger | `step_k/batch.json.gz` |
| train | `train_step.py` (own process) | batch, vk, optimizer state | `step_k/adapter_out/` = v(k+1), `optim.pt`, `train_metrics.json` |

`loop.py` runs the phases; each one writes its artifacts and then `step_k/<phase>.done`, so a killed loop resumes
at the first missing marker. Run folder: `runs/rl/<name>/` (`config.yaml`, `ledger.jsonl`, `metrics.jsonl`, steps).

## The pieces and their rules

- **Capture (token in, token out).** `kits/swe-agent/experiments/log_proxy.py` with `LOG_PROXY_TITO=1` asks vLLM
  for `return_token_ids` + `logprobs` and keeps the exact prompt ids, sampled ids (stop token included) and vLLM's
  raw log-probs (temperature 1) under `"tito"`; the harness gets the same reply as without it. Nothing is
  re-tokenized.
- **Try tag.** `run_tasks.py` with `ROLLOUT_TAG=1` sends `X-Rollout-Id: <run_id>/<task>` on every model call
  (`kits/swe-agent/run/rollout_tag.py`); the proxy records it and does not forward it.
- **Reward** (`reward.py`): 1 if solved inside the Kaggle clock, 0 for a fail, cut or policy ending (no submit,
  budgets, context overflow); infra endings and unknown error texts are excluded and counted.
- **Advantage** (`advantage.py`): verl estimators that give one number per try: `rloo`, `grpo` (+ `_vectorized`).
  A group with fewer than `min_group_size` valid tries gets 0.
- **Segments** (`segments.py`): a try is cut where the history really changed (nudge: template drops old thoughts).
  The template's extra newline before `<channel|>` is spliced (sampled id kept). Measured on tito_smoke1
  (2026-10-26): trainer vs vLLM mean |dlogp| 0.018 on the first call, 0.006 on later calls with 9 spliced newlines.
- **Loss** (`losses.py`, `train_step.py`): verl policy loss per segment with the step's global counts
  (`global_batch_info`), gradient accumulation, one optimizer step per epoch. B counts tries, not segments.
  `logprob.py` gets log pi from the final hidden state with liger (softcap 30, temperature folded in), or over
  the sampling support only with `model.score_support: topk_topp` (below).
- **On-policy guard**: every ledger row pins the served adapter's sha; the batch refuses rows from another adapter,
  and `train_step` refuses a batch whose sha is not the adapter it loads.
- **GPU sharing** (`gpu.py`): the loop touches `/tmp/gpu_hold` (the screen pipelines wait on it) and, before
  starting a server, waits until no vLLM runs and memory is free (`hist.sh` kills any server on port 8000).

## Switching algorithm (config only)

| want | set |
|---|---|
| GRPO advantages | `algo.adv_estimator: grpo`, `algo.norm_adv_by_std: true/false` |
| reuse each batch (PPO) | `algo.ppo_epochs: 2-4`; old log-probs come from the first pass, clipping now bites |
| GSPO / other verl losses | `algo.policy_loss: gspo` (sequence ratio is per segment) |
| token-mean aggregation | `algo.loss_agg_mode: token-mean` (seq-mean-token-mean is refused: segments are not tries) |

Not built yet: mini-batches inside an epoch, async rollouts / truncated IS against vLLM log-probs (they are raw,
temperature 1; vLLM's processed mode would switch its top-k/top-p sampler from FlashInfer to PyTorch), runtime
adapter reload instead of a server restart per step, prefix sharing across segments.

## Machines

The loop, vLLM and the trainer share one GPU machine and take turns (the server stops after each rollout).
Sandboxes go wherever `rollout.docker_host` points, e.g. an SSH-tunnelled Docker socket on a sandbox VM; that host
needs the sandbox image `swebench-sandbox-local` and the task snapshots the tune tasks use.

## Run and test

```bash
uv run python -m training.rl.loop --config training/configs/rl_e2b_v1.yaml [--set k=v ...] [--max-steps N]
touch runs/rl/<name>/STOP                     # stop after the current step
uv run pytest -q training/rl/tests            # CPU: reward, advantage, segments, batch, losses, train core, loop
RL_GPU_TESTS=1 uv run pytest -q training/rl/tests/test_gpu.py   # liger grads, scorer vs fp32, drift, 32k memory
```
CPU tests use synthetic ids and fake ledger rows only. `test_harness_tag.py` runs the real ADK client and proxy
(envs/harness) against a fake vLLM.

## Parked: common industry additions (noted 2026-10-27; decision: run vanilla first)

The core (group tries, RLOO/GRPO baseline, binary test reward, collect-then-update, Dr. GRPO token normalisation,
loss on model tokens only) is the standard recipe. Not built, kept for later, in rough value order:

| addition | what | why later |
|---|---|---|
| pool by pass rate (curriculum) | keep tasks solved sometimes (0 < p < 1), refresh as the model improves | needs a multi-try screen; pass 1 is 1 try/task |
| sample tasks per step | draw e.g. 32 tasks x 8 tries per step from a large pool (today: whole pool every step) | needed once the pool is >> 24 tasks |
| dynamic sampling (DAPO) | drop all-0 / all-1 groups and resample to keep the batch full | today they get advantage 0: wasted compute, no harm |
| PPO mini-batches | 2-4 updates per batch with clipping (`algo.ppo_epochs` exists; mini-batches inside an epoch do not) | sample efficiency |
| async rollouts + truncated IS | generate and train at the same time on separate GPUs | one GPU today |
| runtime adapter reload | push the new LoRA into the running vLLM instead of a restart per step | saves minutes per step |
| KL penalty to a reference | BUILT 2026-10-30, off by default (`algo.use_kl_loss`; details below) | tests are the reward (hard to game); LoRA + lr 5e-6 + 20 steps; holdout eval every 5 steps watches drift |
| trainer-vs-vLLM correction | weight each token by capped p_vLLM / p_trainer (truncated IS); today only logged (`model.log_mismatch`) | add if the logged gap is large |

### KL penalty (built 2026-10-30, off by default)

Config (`algo`): `use_kl_loss: true`, `kl_coef` (GRPO used 0.04; 0.001-0.01 is common for agents), `kl_type`
(default `"k3+"`), `kl_ref` (`"init"`: `init_adapter` loaded as a second, frozen adapter `"ref"`; `"base"`: the
adapter disabled). Loss per trained segment: `policy_loss + kl_coef * kl_loss`, where
`losses.kl_segment_loss` = verl `agg_loss(kl_penalty(lp, ref_lp, kl_type), mask, same mode, same global counts)`,
so per-segment pieces add up to the full-batch KL loss and `kl_coef` means the same as in a padded-batch trainer.
Metrics per epoch: `kl` (mean per-token k3 at that epoch's start weights), `kl_loss`, `kl_coef`; `ref_seconds`.
- Reference pass: `train_step.RefScorer`, one no-grad forward per trained segment before epoch 1, kept for all
  epochs. Same model, same liger path as the policy (no second copy of the base weights; the ref adapter is ~0.2 GB).
- Only trained segments (advantage != 0) carry KL: zero-advantage tries are not forwarded at all (KL on them would
  double the forward + backward work).
- KL in the loss, not in the reward: our advantages are computed at batch build, before the trainer runs, so a
  reward-side KL would need a scoring pass before advantages.
- Estimator: as a loss on tokens sampled from the policy, k3's expected value is KL(pi || ref) but its expected
  gradient is the gradient of the forward KL(ref || pi) (= pi - ref per logit); k2's expected gradient is the exact
  reverse-KL gradient and k1's is 0 (checked with autograd on a 6-token example, 2026-10-28). verl's
  `kl_penalty(..., "k3+")` returns the k3 value with k2's gradient: use it, so the logged KL and the trained KL match.
- PEFT traps (PEFT 0.21, found in the notebook 2026-10-30), both handled and tested in `RefScorer`:
  `load_adapter(..., is_trainable=False)` ends with `model.eval()`, and HF only checkpoints in train mode, so
  checkpointing silently switches off (2.4k-token segment: 25.6 GB peak vs 11.8 GB); `set_adapter(name)` freezes every
  other adapter, so the exact trainable set is restored and checked after each reference pass.
- Tests: `tests/test_kl.py` (CPU: hand-formula gradient, zero at the reference, pulls back to the reference, PPO
  epochs clip only after the first update, RefScorer on a tiny real PEFT model); `tests/test_gpu.py` (real policy).

### Support scoring (built 2026-11-03, off by default)

`model.score_support: topk_topp` scores each sampled token over vLLM's sampling support S instead of the full
262k softmax: log pi_S(y) = z_y - logsumexp over S, z = softcapped logits / T, S = top-k (ties at the k-th logit
kept), then top-p on the probabilities renormalised over those (vLLM 0.19.1's order). k, p and T come from the agent's
`configs/sampling.yaml` (`cfg.top_k`, `cfg.top_p`, `cfg.temperature`), so trainer and server share one source; at
batch time the step's own `agent/configs/sampling.yaml` must match the trainer's (else the step is refused), and every
trained call's request params are checked (topk_topp: a call with other params is an error naming it; full: it is
dropped and counted as `sampling_mismatch_dropped`). Why: with the full softmax, tokens vLLM can never sample still
get pushed up by every negative-advantage token (rl_notes 7.4-7.5).
- Trainer (`logprob.support_logp`): per chunk x = bf16(h W^T) once. S is chosen on vLLM's own numeric chain
  (`vllm_logits`: bf16 x / 30, tanh, * 30 as vLLM's LogitsProcessor, then fp32 / T as its Sampler), top k + 16 (widened
  to the whole tie group when more than k + 16 values reach the k-th one; `tie_overflow` counts the rows where that
  group is in S). The value and the analytic gradient (one-hot(y) - pi_S) x softcap' use the fp32 path
  (cap/T) tanh(fp32(x)/cap) on the rows of W in S (+ y); the gradient is returned in h's dtype. A sampled y outside the
  trainer's S is added to S and counted. When the top-p cut falls inside a group of exactly tied logits the whole
  group is kept. `full` keeps the liger path untouched; RefScorer uses the same mode (`Scorer.from_config`);
  `decision_probe` always scores the full softmax (it measures where full-vocab mass goes).
- Containment: on identical logits, S is a superset of what vLLM keeps (its PyTorch path keeps an order-dependent
  part of a tie group at the cut; its Triton kernel normalises over exactly k, never splits a tie group, and cuts whole
  groups early on k-th ties: 172/172 synthetic rows follow that rule, QA1 `triton_rule.py`). vLLM picks
  `apply_top_k_top_p` by batch size, so the path changes with server load: Triton for >= 8 rows, PyTorch below.
- Rollout: only the training rollout server (`rollout.hist_env(train_rollout=True)`, from `sampler.run` and
  `Loop._rollout`; not eval, scan or Kaggle serving) gets `--logprobs-mode processed_logprobs` through `MODEL_EXTRA`,
  so `old_logp` = log mu_S(y) at T. That changes what vLLM reports, not how it samples: our sampler path is
  `forward_native`; `hist_env` refuses `VLLM_USE_FLASHINFER_SAMPLER=1` with processed logprobs. `sampler.run` records
  the serve log's size before starting the server and writes `step_NNNN/rollout_server.json` (`logprobs_mode`, the
  CMD line of this start only, `serve_log`, `offset`, `started_utc`); the batch stamp reads that record, then the
  whole serve log (older steps, the non-sampled path), then the config (logged). `train_step` refuses a batch of the
  other mode (`--allow-logprobs-mode-mismatch`: offline comparisons only).
- Metrics: `mismatch` (lp - old_logp, both over S at T: mean |d|, p99, k3, ratio band; `basis`), plus
  `trivial_zero_frac` (old_logp == 0.0 exactly: vLLM's S held only y, the trainer reads 0 too) and `nontrivial` (the
  same stats on old_logp < 0). The trivial zeros dilute the headline: on the real step (32,765 targets) mean |d| 0.0179
  over all, 0.0499 on the 10,839 nontrivial ones; k3 0.0033 vs 0.0073. `support`: `outside_frac`,
  `support_size1_frac`, `log_z_mean` / `log_z_p1` (log of the full-vocab mass of S), `ent_s_mean`, `ent_full_mean`,
  `size_mean` (|S|), `tie_overflow`; all token-weighted and gathered on every rank. No extra temperature-1 pass.
- Measured on 70,196 targets of e2b_v5 step 0 (3 groups, its own adapter; 2026-11-03, rerun after the vLLM-chain
  change): support - full log-prob of the same logits mean 0.0089, p99 0.051, max 0.063, min 0; |S| = 1 on 72.5%; y
  outside S 0.07%; grad norm 0.0509 vs 0.0519 full; 1.76 vs 2.00 s per segment. Liger rounds bf16((h/T) W^T) while
  support mode rounds bf16(h W^T) (vLLM's), so support - liger at T 0.7 can be negative (min -0.118 here); at T 1
  the two agree to 3e-6 (`test_gpu.py`).
- Against vLLM's own masks at full width (262,144 columns) on the 32,765 trained rows of a real step
  (`support_smoke2`, QA1's hidden-state dump), all on the same logits: the trainer's S differs from Triton's on 7 rows
  (0.021%, max |d lp| 0.025) and from PyTorch's on 593 (1.8%, mean |d| 0.017 on those, max 0.048); vLLM never kept a
  token the trainer dropped, and the trainer's lp is at most vLLM's on every row (Triton and PyTorch themselves
  differ on 596 rows). Before S was chosen on vLLM's chain (S from bf16((h/T) W^T)), the trainer's S differed from
  Triton's on 1,246 rows (3.8%): it dropped a vLLM token on 810 and kept an extra on 436.
- Remaining disagreement: mean |old_logp - lp| 0.0179 (0.0137 if the value were also computed on vLLM's bf16 chain).
  It comes from vLLM's own hidden states (W4A16 Marlin kernels, batch-dependent), which the trainer cannot reproduce or
  measure. The server is not run-to-run repeatable either (QA): the first-token lp differs in 20/20 repeated requests; of
  2,783 shared-prefix tokens only 111 are bitwise equal (max |d lp| 0.22); seeds fix only the exponential noise
  (`topk_topp_sampler.py:344-345`), and RL requests send no seed. processed_logprobs only looks more repeatable because
  67% of its logprobs are exactly 0.
- |S| = 1 (QA, 2026-11-03): 72.5% of targets offline, 67.0% in the real step (66.9% have old_logp == 0), 63% in the step-0 probe. These
  carry 1.5% of the full mode's logit-gradient mass. Their gradient is exactly zero, including the KL term
  (`losses.py:73` scores KL with the same lp) and negative advantages. Open decision, not implemented: score the KL
  with the full softmax, or keep it on S and log it separately.
- `<channel|>` (token 101) outliers in the real step (QA): 85 targets (0.26% of rows) carry 76% of k3 (0.00334 overall,
  0.00080 without them); they are the 10 worst rows and 10 of the 26 outside-S rows. 60 of them follow a
  template-inserted newline, so they are scored with context vLLM never saw (e.g. k1/fastapi_14301 position 2934,
  old_logp -1.356). Follow-up, not fixed.
- Memory (flex_swa_f32full, E2B, one GPU): a 27,885-token segment peaks 13.77 GB full vs 13.76 GB support; a
  32,700-token segment 27.62 GB in both modes, 18.4 s full vs 17.7 s support. The LM head adds a 1.88 GB transient
  (liger 0.47 GB) that does not raise the peak. (The 28.0 GB in `test_gpu.py` uses the SDPA fixture.)
- Not verified: under FSDP2 `save_for_backward(W)` may keep a gathered copy of W (~0.8 GB E2B, 2.8 GB 31B);
  speculative decoding with processed_logprobs (`rejection_sampler.py` lines 111/124/158) is neither refused nor
  checked.
- Tests: `tests/test_support.py` (CPU: keep mask vs vLLM's rule and vLLM itself via `tests/vllm_keep_check.py` in
  envs/harness, incl. the whole `Sampler.forward` raw vs processed seeded/unseeded at batch 4-48 on CUDA; value and
  gradient vs dense autograd incl. k-th ties, a tie group at the top-p cut, tie overflow, chunk 1, a masked chunk;
  |S| = 1 exact zero; bf16 vs a straight-through reference; plumbing: server record, batch stamp, sampling-param
  checks, FlashInfer refusal, train_rollout wiring); `tests/test_gpu.py` (real segment vs dense < 1e-4 and >= full of
  the same logits, k = V vs liger < 1e-4 at T 1, d/dh vs fp32 autograd < 1e-3, LoRA-gradient cosine > 0.999, 32.7k
  update fits, vLLM sampler/masks on CUDA); `tests/test_rollouts_batch.py` (mode round trip, refusal).
