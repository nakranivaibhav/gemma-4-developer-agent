<!-- rl_notes.md contract
WHAT: the plain-language picture of our RL runs on E2B: what happened, why we think it happened, what we changed,
and the ideas from published RL work we may adopt later. Simple words, numbers with their source. Update in place
when a number or decision changes; date every update. The journal stays the event history.
-->
# RL notes: run 2, run 3, and ideas to revisit

Last updated 2026-10-31.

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

Suggested order after run 3: dynamic sampling (or at least stop counting zero-advantage tries), then a bigger pool,
then entropy logging.

## Sources

- DeepSeekMath: https://arxiv.org/pdf/2402.03300
- DeepSeek-R1: https://arxiv.org/pdf/2501.12948
- Dr. GRPO (Understanding R1-Zero-Like Training): https://arxiv.org/pdf/2503.20783
- DAPO: https://arxiv.org/html/2503.14476
- TRL GRPO trainer docs: https://huggingface.co/docs/trl/main/en/grpo_trainer
- DeepSWE: https://www.together.ai/blog/deepswe
