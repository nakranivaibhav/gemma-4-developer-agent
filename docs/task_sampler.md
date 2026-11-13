<!-- docs/task_sampler.md contract
WHAT: the short, easy-to-read plan for the next RL task sampler (the "deck" that hands tasks to the trainer):
the user's class-mix idea, what the long run's data says about it, the other ideas ranked, and the first version
to build. Proposals only until a line says "built". The full study with every table is docs/task_sampler_study.md;
numbers here come from it (scripts in analysis/task_sampler/). Update in place and date the change.
-->
# The next RL task sampler

Last updated 2026-11-13. Status: **proposals, nothing built.** Source: a Fable study agent (max effort) over the
`e4b_long1` ledgers, 2026-11-13; key numbers rechecked (step time, the replay).

## Words

- **Deal**: the sampler hands one task to the trainer, which runs 8 tries of it (a **group**).
- **Mixed group**: some of the 8 tries pass and some fail. Only mixed groups teach the model; all-pass and all-fail
  groups are thrown away.
- **P(mixed)**: the chance that a task's next group comes back mixed.

## 1. The problem in one table

What the long run (`e4b_long1`, 60 steps, 8 trained groups a step) spent its tries on:

| group came back | groups | share of output tokens |
|---|---|---|
| mixed (trained) | 485 | 44% |
| all fail (thrown away) | 457 | 52% |
| all pass (thrown away) | 57 | 3% |

- 2.06 deals for every trained group. A step took 47.8 min: 36.2 min of generation, 11.4 min of training.
- Half the GPU time went to tasks that taught nothing, mostly hard tasks the model always fails (their tries are
  also the longest).
- Every E4B run so far dealt the same first ~1,000 tasks (the pool is shuffled with the same seed). 3,725 of the
  4,885 pool tasks have never been tried.

## 2. Your idea: split by class, sort, deal by Kaggle's class mix

**Verdict: keep the dealing-by-mix part, but the class that matters is difficulty, not task type, and the sort that
pays is "likely to be mixed", not Kaggle similarity.**

### 2.1 Task type (bug_fix, feature, ...) is already near Kaggle's mix

| task type | trained in long1 | Kaggle (119 tasks) |
|---|---|---|
| bug_fix | 62.5% | 68.1% |
| feature + enhancement | 32.8% | 21.8% |
| other (deprecation, perf, docs, refactor, tooling, compat) | 4.7% | 10.1% |

Matching Kaggle exactly is free and moves ~5 points. Merge the tiny types into "other": docs, refactor and tooling
have 1, 4 and 2 pool tasks, so a separate quota would deal the same 7 tasks again and again.

### 2.2 The real gap with Kaggle is difficulty

| | Kaggle | trained in long1 |
|---|---|---|
| difficulty 3-5 | 61% | 0% (the pool has none) |
| location of the bug not given | 63% | 24% |
| vague fix spec | 45% | 1.4% |

So if classes are to pull training toward Kaggle, **difficulty is the first class to use**.

### 2.3 Sorting: difficulty or similarity as the sort key does not work well

- **Sort by difficulty**: the run only ever reaches difficulty 1 (enough of them to fill all 60 steps).
- **Sort by Kaggle similarity**: it says nothing about whether a task will be mixed (mixed rate 46-54% in every
  similarity quarter), and its ranking is unstable (two halves of the Kaggle tasks give rank correlation 0.43).
  It also tunes training toward the exact 119 tasks that are the Kaggle half of test_v4, which makes that half a
  softer measure. Not leakage, but keep it out of the first version and test it alone later.
- **What predicts a mixed group**: a task's past E4B tries. AUC 0.87, against 0.69 for the difficulty label and no
  gain from similarity. Example: a task with 1 solve in 8 past tries came back mixed 55% of the time; with 3 solves,
  89%; with 0 solves in 24 tries, 11%.

### 2.4 Dealing to a target mix: count the *trained* groups, not the deals

The trainer keeps only mixed groups, and hard tasks come back mixed less often (difficulty 1: 70%, difficulty 2:
32%). So if you deal 50/50, training ends up about 69/31. Toy: aim for 50/50 in training, 8 groups a step:

| | dealt easy / hard per step | trained easy / hard | hard share after 4 steps |
|---|---|---|---|
| target on the deals (deal 50/50) | ~9 / ~9 | 5 / 3 | 34% |
| target on the trained groups (a counter) | ~6 / ~15 | 4 / 4 | 50% |

**The counter**: each class keeps a count of the mixed groups it has produced; the next deal goes to the class
furthest below its target share. It cannot make every step exact (8 groups a step), but it carries the remainder,
so it settles: about 2-3 points off target over any 5 steps, under 1 point over the run. This is your "over time it
would settle", and the numbers back it.

## 3. All ideas, ranked by value for cost

| # | idea | what the numbers say | cost |
|---|---|---|---|
| 1 | **Deal likely-mixed tasks first** (score each task from its past E4B tries) | replayed on long1's real outcomes: 400 trained groups in 513 deals instead of 827, 56% of the tokens | small: one offline script |
| 2 | **Counter on the trained difficulty mix** (needed with 1, which alone slides training to 75% easy) | hold long1's 64/36: 55% of the tokens; 50/50: 70% | none beyond 1 |
| 3 | **25% of deals to never-tried tasks** | nearly free; ~200 new tasks tried a run, so the next run has fresh scores | none beyond 1 |
| 4 | Let a mixed task come back 2-3 times, 10+ steps apart | at 32 groups a step: 47% of the tokens instead of 80% | small; effect on learning unmeasured |
| 5 | Task type at Kaggle's shares (your idea, by type) | free, bug_fix 62% to 68% | none beyond 1 |
| 6 | Tasks failed every time in past runs go to the end | part of 1 | none |
| 7 | New supply closer to Kaggle: 976 difficulty-3 tasks, PR-text rows | Kaggle is 61% difficulty 3-5, 100% PR text; E4B's mixed rate there is unmeasured | 5-10% of deals as a probe |
| 8 | Target on "location not given" (63% on Kaggle) | 56% of the tokens alone, 77% with 50/50 difficulty | none beyond 1 |
| 9 | Live counter at deal time (later: Thompson sampling) | tighter mix; needs a deal log for resume and prefetch | medium |
| 10 | 4 tries first, 4 more only after a solve | -12% tries per mixed group; clashes with 1 | medium to large |
| 11 | Kaggle similarity to order the never-tried tasks | benefit unmeasured, ranking unstable | small; its own experiment |
| 12 | No repo twice within 8 deals | no problem seen; cheap insurance | trivial |

Rejected: an easy-to-hard curriculum (the pool's solve rate did not move over the 60 steps: 27.2%, 27.4%, 28.4% by
thirds, so there is nothing to follow), and fresh screening tries (past tries are free; a 4-try screen costs more
than it saves). The tool-call drift cannot be fixed by task choice: in every class the solved tries used fewer calls
than the failed ones, so it is a reward question.

## 4. The first version to build

One offline script writes a fixed deal order; the deck reads it. No verl change, resume and image prefetch work as
today.

1. **Score** every pool task: P(mixed) from its past E4B tries (a Beta posterior; never-tried tasks get the
   average of their difficulty and label group).
2. **Classes**: difficulty (1, 2) x task type (bug_fix, feature + enhancement, other).
3. **Targets on the trained mix**: difficulty 64/36 (as long1, so the order is the only change), task type
   68/22/10 (Kaggle's).
4. **Order**: the counter picks the class; inside it, the best-scored task, except 25% of deals go to never-tried
   tasks; tasks that always failed go last; no repo twice within 8 deals.
5. Files: `training/verl_ext/make_order.py` writes `<name>.order.txt` (+ a `.jsonl` saying why each task sits
   where it does); a deck mode `order: file` deals it as written. The deck and the image prefetch must read the same
   order.

**Expected (modelled, 60 steps x 8 groups):**

| | long1 (measured) | first version |
|---|---|---|
| deals per trained group | 2.06 | ~1.4 |
| run length | 47.8 h | ~28-30 h |
| trained difficulty 1 / 2 | 64 / 36 | 64 / 36 (target) |
| trained task type | 62 / 33 / 5 | 68 / 22 / 10 (target) |
| never-tried tasks dealt | 0 | ~240 |

**How to tell it worked**: deals per trained group 1.5 or less after 10 steps (above 1.8 means the past scores do
not carry over); top-scored tasks come back mixed 85%+; the mix within 4 points of target; step time 32 min or less;
test probes paired against long1's at the same steps.

## 5. Risks

- **Easier groups inside each class.** Groups with a single solve fall from 24% to ~17%. Whether those rare-solve
  groups matter more for Kaggle is unmeasured.
- **A narrower core.** ~3/4 of trained groups come from ~500 known-mixed tasks; the 25% to never-tried tasks is the
  counterweight.
- **Scores come from 4 runs, 2 start adapters.** A new prompt or model size needs its own tries (E2B tries did not
  help for E4B).
- **At 32 groups a step one run uses nearly the whole pool**, so the saving drops to ~20% unless mixed tasks may
  repeat (idea 4).

## 6. Decisions for the user

1. Trained difficulty target for the first run: **64/36** (order is the only change; recommended) or 50/50.
2. May a mixed task be dealt again in a run (idea 4)? Matters once we go to 16-32 groups a step.
3. Relatives of the test repos are in the pool today: encode/starlette 21 tasks (fastapi is built on it),
   Textualize/textual 34 (same organisation as rich), getsentry/responses 11, uvicorn 4, urllib3 3, httpcore 2.
   long1 trained on 5 groups from them. They pass the train-only guard as written; whether they count as
   holdout-like is your call.
