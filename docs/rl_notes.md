<!-- rl_notes.md contract
WHAT: the plain-language picture of our RL runs on E2B: what happened, why we think it happened, what we changed,
and the ideas from published RL work we may adopt later. Simple words, numbers with their source. Update in place
when a number or decision changes; date every update. The journal stays the event history.
-->
# RL notes: runs 2-5 and ideas to revisit

Last updated 2026-11-03 (section 7: the run-5 collapse; 7.5 item 2, support scoring, built the same day).

## 1. Run 2: what happened

Setup: E2B (the smallest Gemma 4) from the base model, 30 steps. A pool of 25 training tasks that E2B solves at least
sometimes, 8 tries per task per step. Reward 1 if the task is solved inside the Kaggle clock, else 0. RLOO from verl,
one update per step, no KL penalty.

Solved, before → after:

| set | before | after |
|---|---|---|
| the 25 pool tasks (in-distribution) | 47 / 200 (step 0) | 54 / 200 (step 29), peak 78 / 200 at step 18 |
| the other 52 training tasks | 0 / 2080 | 0 / 104 (step 20 check) |
| held-out test tasks | 10 / 268 | 8 / 272 |

On solving, nothing moved beyond noise. Do not read learning into these numbers.

What did move: behaviour. By the end the model often stopped calling tools and answered in plain text, sometimes
with a made-up tool result. About a third of test tries ended without submitting a patch (the base model: none).

## 2. Why we think it happened

- When the agent answers in text, the harness sends a nudge ("continue, or call submit_patch").
- Often the agent then submits, passes, and the whole try gets reward 1, including the text answer that caused the
  nudge. RL was paying for the bad habit.
- By step 29, 29 of the 54 solved tries had been nudged at least once.
- A probe of every saved checkpoint showed the slide was smooth from step 0, so it was not caused by the mid-run
  change to how training segments are joined.

## 3. Run 3: what changed (started 2026-10-31, 08:48 IST)

1. **Nudge penalty:** every nudge costs 0.2 reward. A clean solve beats a rescued one; quitting (3 nudges, no
   submit) scores -0.6.
2. **KL penalty, coefficient 0.05:** a leash that pulls the model back toward the base model (see section 4).
3. **Start again from the base model**, since the drift was there from step 0.
4. The faster segment joining is on from step 0 (it was switched on at step 17 in run 2).

Check at step 10: if KL per token stayed tiny, the leash never engaged and the credit goes to the nudge penalty;
then consider dropping KL in run 4.

## 4. How we sized the KL coefficient

- Each update **pushes** the model toward what got rewarded. KL **pulls** it back toward where it started.
- On one fixed batch from run 2 (around step 15, where the drift had built up), we measured both:
  - push (the reward gradient): about 0.023
  - pull at coefficient 1: about 0.18 (measured at coefficient 10, divided by 10)
- The pull is coefficient × 0.18:

| coefficient | pull compared with the push |
|---|---|
| 0.005 | about 4%: does nothing |
| **0.05** | **about 40%: a real brake (chosen)** |
| 0.1 | about 80%: nearly stops learning |

- The pull grows with drift, so it is zero at step 0 and only bites as the model wanders.
- Caveat: one small batch (36 tries), one drift level. Run 3's logged KL is the real check.
- *Update 2026-11-01, run 3 (kl_coef 0.05, k3+, reference = base E2B):* mean per-token KL to the reference rose
  steadily with no plateau: 0.000 (step 0), 0.011 (step 10), 0.015 (step 20), 0.024 (step 29); flat-ish between steps
  13 and 22 (0.013-0.016). Scaled KL loss (0.05 x kl_loss) was ~0.0007 at step 29 against a total loss of 0.027.
  Run 2 logged no KL, so the drift with and without the brake cannot be compared directly, and run 3 changed the
  nudge penalty at the same time, so its stability is not attributable to KL alone.

## 5. What published work sets for KL (checked 2026-10-31)

| source | KL coefficient |
|---|---|
| DeepSeekMath (introduced GRPO) | 0.04 |
| DeepSeek-R1 (R1-Zero run on Qwen-32B) | 0.001 |
| verl default | 0.001, KL off by default |
| TRL GRPO default | 0 |
| Dr. GRPO, DAPO, DeepSWE | 0 (removed) |

Why the recent ones removed it: KL was meant to stop the model fooling a learned reward judge. With a pass/fail
check (tests pass or not) there is no judge to fool; the model is meant to change a lot; and the reference model
costs memory and time. Their numbers do not carry over directly: GRPO scales its rewards so each token is pushed at
about size 1, while our RLOO push is several times smaller, so the same coefficient is a stronger leash for us.

Why we still use it: our reward had a hole anyway (the nudge rescue), and we train on the same 25 tasks every step.

## 6. Ideas from published RL work, to revisit

| idea | what it is | for us |
|---|---|---|
| **Dynamic sampling** (DAPO) | drop task groups where all 8 tries fail or all pass (they teach nothing), refill the batch with useful ones | **Most useful now.** About half of each step teaches nothing (run 3 step 3: 96 of 200 tries; run 2 step 16: 111 of 199), so half the rollout time is spent for no signal. Those tries also count in the loss divisor (200 instead of 104), which halves the gradient; Adam mostly cancels a steady shrink, so the remaining effect is only that steps with many dead groups weigh less than steps with few. Our pool is 25 tasks, so "refill" means more tries or more tasks |
| **More and fresher tasks** | DeepSWE trained on thousands of tasks | **Biggest gap.** We reuse 25; the 52 hard ones give nothing. Add outside (SWE-rebench) tasks E2B can sometimes solve |
| **Watch entropy** | how spread out the model's next-token choice is: high = several options it might pick, low = almost always the same one. If it collapses, all 8 tries look alike, they all pass or all fail, and learning stops | Not logged today; cheap to add (mean entropy over trained tokens per step) |
| **Soft time penalty** (DAPO, for length) | penalise gently as the limit nears instead of a hard cut | Possible with the Kaggle clock, e.g. a ramp from 270 s to the 330 s cut. Run 2 solved tries are fast (median 36 s, 2 of 1951 at or above 270 s, none at 300 s), so today it would change almost nothing |
| **Mask overlong tries** (DAPO; DeepSWE "compact filtering") | a try cut by context, time or step limit is not punished, its loss is masked | Partly: a Kaggle clock cut is a real failure, so keep punishing it; context overflow could be masked |
| Clip-higher (DAPO) | let rare tokens rise more than common ones fall in one update | No effect for us: it only acts with more than one update per batch, we do one |
| Leave-one-out advantage | compare each try with the mean of the other 7 | Already have (RLOO) |
| No division by the reward spread (Dr. GRPO) | GRPO divides each advantage by the group's standard deviation; a group with 1 success in 8 then gets +2.65 / -0.38 instead of +1 / -0.14, so near-all-fail and near-all-pass tasks get pushed hardest | Already have (RLOO: reward minus the mean of the other tries, nothing else) |
| No per-try length averaging (Dr. GRPO) | averaging each try over its own length favours long wrong answers | Already have (sum per try, divided by a fixed constant) |

**Mask the nudged text answer (from a reader's comment, 2026-10-31).** The 0.2 penalty alone leaves a hole: if the
nudged try is the only solve in its group (rewards [0.8, 0, 0, ...]) its advantage is still positive, so the text
answer that drew the nudge is still pushed up. Fix: in nudged tries with **positive advantage**, take the text answer
out of the loss; keep it in tries with negative advantage (there it is pushed down, which we want). Mask only the
part after `<channel|>` (the answer), so the thinking in that turn still trains; if nudged solves keep climbing,
mask the whole turn. Decide after run 3 from the per-step count of nudged solved tries.

*Update 2026-11-01, run 3 numbers, PARKED (user: no change for now).* With the 0.2 penalty, nudged tries stayed flat
at 1-9 per step of 200 (151 over 30 steps, from the trace's `continuation_nudge` events); nudged *solved* tries were
0-2 per step (about 20 of ~1,900 solves); 1 no-submit ending in the whole run. The penalty was active from step 0: it
made 76 all-fail groups (10% of group-steps) trainable on its own, and ranked 65 nudged solves below clean ones.
Options on the table, simplest first:
1. **Penalty + mask (suggested):** keep the 0.2 penalty; in tries with advantage > 0, zero the per-token mask on the
   nudged reply. Only `training/rl/batch.py` changes, no new knob; log masked tokens per step.
2. **Turn-level credit:** outcome reward without the penalty for RLOO; the nudged reply's tokens get their own
   advantage -c (c ~0.5, near a typical |advantage|); the rest of the try keeps the try advantage. Cleaner (the good
   tool-call turns of a nudged try stop being penalised, siblings in all-fail groups stop getting a +0.029 push), but
   needs either a per-token advantage in `losses.py`/`train_step.py` (user-owned) or a duplicate segment masked to the
   reply. New knob c.
Size of the effect: small in run 3 (~1% of solves). The bigger run-4 question is generalisation (pool 26% -> 34%,
remaining train 0/104 at steps 10, 20 and 30, test 12/272 vs base 10/268).

Suggested order after run 3: dynamic sampling (or at least stop counting zero-advantage tries), then a bigger pool,
then entropy logging.

## 7. Runs 4 and 5: the collapse (2026-11-03)

Numbers from `runs/rl/e2b_v5` (and `e2b_v3`, `e2b_v4`), re-derived with `analysis/rl_run_probe.py` (`metrics`,
`launched`, `tokens`); held-out scores from the journal's `SCORE test_v3_*` lines.

**Setup.** Run 5 (`rl_e2b_v5`, 2026-11-02, 30 steps on a rented 2-GPU box, DDP): base E2B, dynamic sampling to 32
mixed groups of 8 tries per step (Kaggle pool of 25 tasks + 641 outside candidates), RLOO, `seq-mean-token-sum-norm`,
lr 2e-5, **no KL**, turn-mode nudge penalty 0.5. Run 4 was the same without turn mode (0.2 per nudge, try level) and
ran 16 steps (0-15). Run 3 had the 25-task pool only, no dynamic sampling, 0.2 per nudge and **KL 0.05**.

### 7.1 What happened

| what | run 5 by step |
|---|---|
| held-out test_v3 (120 tasks x 2), solved in the clock | base 22/238 → s5 **25/240** → s10 16/240 → s15 15/240 → s24 **0/240** |
| Kaggle lane, solved / launched (120-200 tries per step, all from the same 25-task pool) | 24% s0, 35% s5, 35% s10, 28% s13, 28% s15, 17% s19, 14% s20, 9% s23, 3.5% s24, 0 s27 |
| outside lane, mixed groups / launched: first pass over the 641 tasks (s0-19) vs the second pass (s20-29) | 23/31, 27/34, 25/28, 25/34 … → 26/49, 22/38, 25/44, 24/55, 28/55, 20/55, 11/55, 6/55, 3/55, 0/55 |
| nudged tries of the 256 trained | 8 s0, 16 s10, 32 s12, 49 s13, 104 s15, 136 s24 |
| no-submit endings of the 256 trained | 0 → 7 s14 → 14 s15 → 53 s20 → 83 s23 |
| median tool calls, Kaggle lane | 7 (s0-6) → 5 (s11) → 4 (s14) → 3 (s17) → 2 (s20) → 1 (s24) → 0 (s27) |
| median output tokens, Kaggle lane | 4.2k s0 → 5.9k s16 → 8.4k s20 → 11.8k s22 → 15.2k s29 |
| pre-clip grad norm | 0.02-0.03 (s0-11) → 0.05 s15 → 0.13 s19 → 0.51 s22 → 0.92 s23 → 1.13 s25 → 2.8 → 7.2 → **12.2 s28** |
| tries the loss divides by | 256 → 184 s25 → 112 → 48 → 32 s28 |

Three things the batch stats hid: (1) "solved among trained tries" read 111-148 of 256 through step 19 and 84-93 through step 24 because the
sampler keeps only mixed groups; solved / *launched* fell from step 13 and the second pass over the *same* outside
tasks went from ~75% mixed to 20%. (2) Held-out fell from step 10 while the Kaggle pool still read 35%: 21 of the 25 pool tasks
were kept at least once, ten of them 10-23 times (requests_6589 and requests_7433 in 23 of the 28 trained steps), and
223 of the 843 kept groups were Kaggle groups, so its rate is partly memorisation. (3) The last four updates were made from 184, 112, 48 and 32 tries; the loss divides by
that count, so each try's weight rose up to 8x, and 12.2 / 8 ≈ 1.5: most of the final grad-norm explosion is the
shrinking denominator. By then test_v3 was already 0/240 (the step-24 policy), so those steps finished the collapse
rather than causing it. The step-24 policy's replies are incoherent prose with no tool call (journal SCORE
test_v3_e2b_v5s24, 2026-11-03T07:03Z).

### 7.2 The distribution flattened from step 0 (entropy proxy)

`batch.json.gz` keeps vLLM's log-prob of every sampled token. Their mean, per channel, is the model's own samples
under its own distribution: lower = flatter (an entropy proxy; vLLM's log-probs are raw, temperature 1, so the level
is biased but the trend is not). `p<e^-5` = share of sampled tokens with probability below 0.7%.

| step | run 5 thought | run 5 answer | run 5 `<\|tool_call>` token | run 5 p<e^-5 | run 4 thought / answer (KL off) | run 3 thought / answer (KL 0.05) |
|---|---|---|---|---|---|---|
| 0 | -0.35 | -0.055 | -0.021 (p 0.98) | 0 | -0.36 / -0.056 | -0.38 / -0.051 |
| 5 | -0.39 | -0.045 | -0.020 | 0 | -0.41 / -0.067 | |
| 10 | -0.54 | -0.14 | -0.058 | 0 | -0.55 / -0.32 | -0.45 / -0.086 |
| 13 | -0.58 | -0.34 | -0.14 | 0 | | |
| 15 | -0.71 | -0.64 | -0.20 (p 0.82) | 0.001 | -0.81 / -0.65 | |
| 19 | -1.11 | -1.08 | -0.35 | 0.003 | | |
| 20 | -1.37 | -1.52 | -0.47 | 0.007 | | -0.50 / -0.063 |
| 22 | -1.91 | -1.74 | -0.53 | 0.026 | | |
| 24 | -2.54 | -2.52 | -0.63 | 0.09-0.11 | | |
| 26 | -3.38 | -2.80 | -0.72 | 0.29-0.32 | | |
| 28 | -4.86 | -5.13 | -0.74 | 0.69-0.75 | | -0.58 / -0.085 (s29) |

Reading: in both KL-off runs the distribution flattens from step 0 at a steady rate, long before any behaviour
changes (at step 10 the answer channel's mean sampled log-prob has already fallen 2.5x, -0.055 to -0.14; the run-2 checkpoint probe in
section 2 saw the same smooth slide). Turn mode changed nothing about the rate: run 5 tracks run 4 two to four steps
later. Run 3, the one run with the KL leash, held through step 29 (caveat: it also had fewer mixed groups per step, so
it is not a clean A/B). This is an entropy *explosion*, the opposite of the entropy collapse the reasoning-RL papers
guard against; the rare-token share rising from 0 to 10% (s24) to 70% (s28) is the tail receiving the mass.

### 7.3 Where the gradient went

- **Thinking tokens are 78-83% of the trained tokens** (every model call opens with `<|channel>thought`; 749k of
  965k target tokens at step 0, 1.33M of 1.60M at step 24), and their net advantage is negative at every step
  (-56k at s0, -76k s15, -127k s17, -252k s22; -0.075 to -0.14 per token).
- **The `<|tool_call>` token got a net negative push every step from 0 to 17**: the sum of the advantages it was
  trained with was -128 (s0), -132 (s5), -93 (s10), -61 (s13), -37 (s15), -18 (s17) over 1.8k → 1.0k occurrences,
  and turned positive only from step 19, when tool calls had become rare. Its sampled probability fell 0.98 → 0.94
  (s10) → 0.82 (s15) → 0.70 (s19) → 0.53 (s24). Once it dips, text answers after a thought appear, get nudged, and
  the -0.5 spans add more negative mass to the answer channel.
- **The "stop thinking" token got the same treatment, and that is why the longer losing tries made the model longer,
  not shorter.** The loss never sees length; it sees token choices. A pushed-down "continue" token only discourages
  that one word out of 262k, but `<channel|>` (end of thought) is one token, and failed tries contain more of them
  (9.5 vs 6.3 thoughts per try at s0, one per call). Its net advantage: -120 s0, -128 s5, -91 s10, -88 s15, -33 s20.
  Its sampled probability: 0.57 s0, 0.43 s10, 0.35 s15, 0.08 s20: by then a thought ends only when sampling happens to
  pick a token the model gives 8%, so thoughts run to the budget (mean 435 tokens s10, 1.6k s22). `<turn|>` (end of a
  text reply) turned net negative from s15 (-79, -115 s20, -140 s24) once text replies were the failing kind. Run 4,
  without turn mode, lengthened the same way, slower (Kaggle-lane median output 4.1k to 5.5k tokens by s14, median
  calls 7 to 3). `rl_run_probe.py tokens` prints these as the "stop tokens" line.
- **Why negative: failed tries are longer and call more tools.** Positive-advantage tries: 2.6k trained tokens,
  6.4 calls; negative: 4.8k tokens, 9.7 calls (s0); 3.5k / 5.8 vs 6.3k / 7.3 (s15); 3.6k / 4.8 vs 8.1k / 4.9 (s24).
  RLOO advantages sum to zero per group over *tries*; summed over *tokens* (`seq-mean-token-sum-norm`) they do not:
  the token-weighted mean advantage was -0.09 (s0), -0.06 (s10), -0.10 (s15), -0.14 (s19-22), -0.13 (s24). Run 4:
  -0.09 to -0.18; run 3: -0.08 to -0.04.
- Failed tries are **not** sampled more confidently than solved ones (thought tokens -0.38 vs -0.30 at s0, -0.78 vs
  -0.59 at s15), so this is not the "confident failures" mechanism of the entropy papers.
- The nudge spans (-0.5) were 0.06% of trained tokens at s0, 1.2% s13, 2.1% s15, 3.6% s20, 13% s26, 31% s28: not
  the driver (the flattening is there before them), but they add to the negative mass at the end. From step 10,
  76-88% of the penalised replies open with a thought, and from step 12 those thoughts are longer than average
  (745 vs 532 tokens s14, 1.9k vs 1.0k s19, 2.4k vs 1.6k s22): the prose moved into the thinking channel, which
  turn mode does not penalise.

### 7.4 Why it flattens (hypothesis, with two cheap checks)

Every trained token is pushed with its try's advantage, and the token-weighted mean is negative. At one position,
pushing the sampled token down and every other token up is zero-mean *if the samples come from the distribution the
trainer scores*. They do not: vLLM samples at top-k 64 / top-p 0.95, the trainer scores the full 262k softmax
(`logprob.py`). Each negative-weighted token therefore moves a little mass onto the never-sampled tail; with about a
million such tokens per step and nothing pulling back, the push is the same at every step, which is what the proxy
shows. A second candidate: 80% of the gradient comes from thinking text the environment never sees, so most of it
is zero-mean noise, and Adam turns noise into full-size steps (weight damage). Either way the leash in run 3 is what opposed it.

Checks (GPU, ~1 h): (a) score one fixed neutral text (a README) under the step 0/5/10/15/20/24 adapters with
`training/rl/decision_probe.py`'s adapter loader: if its log-prob falls too, the damage is global sharpness, not task behaviour;
(b) on one saved batch, compute Σ adv × (z_sampled − E[z]) under the full softmax and under the top-k/top-p
renormalised one: the size of the "flatten" push and how much of it the truncation explains.

### 7.5 Mitigations, in the order we would try them

1. **A leash.** KL to the base (`use_kl_loss`, `kl_coef` 0.02-0.05, k3+): the one knob that differs in
   the run that held. Needs the multi-GPU path (`config.py` and `train_step.py` refuse it with more than one process; the
   reference pass per rank is one no-grad forward over that rank's own segments, so the guard is the main work). Cheapest alternative without a reference model: a
   **stop rule on the proxy**: log the per-channel mean sampled log-prob each step (free, from `old_logp`) and stop
   or roll back when the thought channel falls 50% below its step-0 value (run 5 crossed that at step 10, where
   held-out had already fallen).
2. **Score what was sampled.** In `logprob.py` compute the log-probs over the sampler's support (top-k 64, then
   top-p 0.95, renormalised) instead of the full softmax, so the score function is zero-mean again; sampling stays
   as it is (serve like prod). The worked plan is in the ccnb notebook, Chat 1 of 2026-11-01 (local; `.ccnb/` is
   gitignored): vLLM returns the post-cut log-prob with `--logprobs-mode processed_logprobs`, which on our PyTorch
   sampling path changes nothing about sampling (FlashInfer sampling is opt-in via `VLLM_USE_FLASHINFER_SAMPLER`,
   never set; the old `train_step.py` docstring saying otherwise was wrong and is fixed); the trainer picks vLLM's
   kept set with a no-grad chunked full-vocab pass and scores `z_y − logsumexp over the set` with gradient on at
   most 65 rows of `W`; the mismatch metric moves to `log π_S − log μ_S` at 0.7 plus the share of sampled tokens
   outside the trainer's set, log Z and entropy. **Built 2026-11-03** as `model.score_support: topk_topp` (off by
   default; write-up and numbers in `training/rl/README.md`, "Support scoring"), one real step run on the local
   5090 (`runs/rl/support_smoke2`), three adversarial reviews and a fix round. What the measurements say: the kept
   set holds a single token at 67-73% of trained positions, and those positions now get exactly zero gradient (in
   full mode they carried 1.5% of the gradient mass, the slow push described in 7.4); the trainer's kept set is
   built on vLLM's own bf16 logit chain and matches vLLM's set on all but 7 of 32,765 real rows; sampling itself
   is unchanged (vLLM's sampler drew 1,680 of 1,680 identical ids with and without the flag); grad norm 0.0509 vs
   0.0519 full, 1.76 vs 2.00 s per segment, no change in peak memory. Two things to know before pairing it with
   other knobs: a KL term also gets zero gradient at one-token positions, so KL plus support scoring needs the KL
   scored over the full vocabulary (not built); and in both modes the 85 `<channel|>` targets that follow a
   template-inserted newline carry 76% of the trainer-vs-vLLM mismatch, a join-rule follow-up.
3. **Shrink the thinking channel's share of the gradient.** Weight thought tokens by 0.1-0.25, or mask them in
   negative-advantage tries and keep them in solved ones (`batch.make` can emit them as `adv_spans`, the machinery
   turn mode uses). Nudged prose can then no longer hide in the thought.
4. **Make "did not submit" worse than "submitted and failed".** `reward.py`: `no_submit` → -0.5 (a cut stays 0);
   drop or halve the turn-mode penalty. Today a wrong patch and no patch score the same, and the only thing holding
   tool calls up is the few solved tries.
5. **Per-try length normalisation.** Scale each try's advantage by L̄_group / L_try (what `seq-mean-token-mean`
   would do; `losses.py` refuses that mode only because tries are split into segments, and the scaling in
   `batch.make` needs no loss change). Then Σ adv × L = 0 per group. Trade-off: DAPO and Dr. GRPO argue for
   token-sum on long reasoning; our failure mode is the opposite of theirs.
6. **Step-size guards.** A fixed loss denominator (`global_batch_size` = groups × tries = 256, not the counted
   tries), skip the update below 16 mixed groups, and a grad-norm breaker (skip when above 4x the median of the
   last 5 steps). Would have cut steps 26-28's updates 2-8x. Protects the tail, not the cause.
7. **Health metrics the sampler cannot fool.** Per step: solved / launched per lane, the proxy per channel, the
   `<|tool_call>` token's log-prob, nudged tries, median calls; test_v3 every 5 steps *during* the run; pick the
   checkpoint by held-out, never the last step.
8. **Data.** Retire saturated Kaggle tasks (built for run 6, `retire_window` 3) and fill from train_v1 (6,229
   tasks) so no task is kept 20 times; `kaggle_frac` ≤ 0.3.
9. Cheap brakes: lr 1e-5; a rollout thinking budget of 1-2k only after a base-model measurement on test_v3.
10. **Positive-only control** (RAFT-style: train on the solved tries only, advantage 1/n_solved per group). Removes
   the negative push outright at the cost of the "not this" signal; one cheap run tells whether the negative
   half of RLOO is worth keeping on this model.

Suggested run 6: **run 5 + KL 0.03 to the base** (the one knob the run that held had), plus the guards and logging in
6, 7 and 8, which change nothing in a healthy batch. That needs the DDP KL path. In parallel, the two GPU checks in
7.4 (about an hour). If (b) confirms the truncation push, run 7 = 2 + 3 + 4 with KL off; if KL only slows the
drift, the same. "KL off" (decided 2026-11-01) is reopened on this evidence: tried in runs 4 and 5, both flattened
from step 0 and run 5 collapsed; reopen-if the truncated-support scoring (2) alone holds the proxy flat. Checkpoint
to keep from run 5: `step_0004/adapter_out` (the step-5 policy, test_v3 25/240, within noise of the base's 22/238);
nothing later is worth keeping.

## Sources

- DeepSeekMath: https://arxiv.org/pdf/2402.03300
- DeepSeek-R1: https://arxiv.org/pdf/2501.12948
- Dr. GRPO (Understanding R1-Zero-Like Training): https://arxiv.org/pdf/2503.20783
- DAPO: https://arxiv.org/html/2503.14476
- TRL GRPO trainer docs: https://huggingface.co/docs/trl/main/en/grpo_trainer
- DeepSWE: https://www.together.ai/blog/deepswe
