<!-- docs/task_sampler.md contract
WHAT: the short, easy-to-read plan for the next RL task sampler (the "deck" that hands tasks to the trainer):
the user's class-mix idea, what the long run's data says about it, the other ideas ranked, and the first version
to build. Proposals only until a line says "built". The full study with every table is docs/task_sampler_study.md;
numbers here come from it (scripts in analysis/task_sampler/). Update in place and date the change.
-->
# The next RL task sampler

Last updated 2026-11-13. Status: **proposals, nothing built.** Source: a Fable study agent (max effort) over the
`e4b_long1` ledgers, 2026-11-13; key numbers rechecked (step time, the replay). Sections 7 and 8 were added the same
day after the user's review (task text and notes; a schedule for repeats), and section 6 holds the user's answers.
The user then asked for a smaller, Kaggle-shaped train set dealt in full: that proposal is
`docs/train_set_relevant.md`. If it is taken, every task of the set is dealt, so the P(mixed) order of section 4 is
not needed for that run.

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

## 6. Decisions

Said by the user on 2026-11-13:

- **Difficulty**: "difficulty part we will have to do something about it." The gap with Kaggle's 61% difficulty 3-5 is
  to be closed, not left for later. The supply is in section 7; what E4B solves at each difficulty, and what could
  close the gap, is in `docs/train_set_relevant.md` sections 2.2 and 6.
- **Repeats**: "we could do repeats but we need a good schedule to not over do it." Then, on the six-rule draft:
  "we need a simpler schedule its too much maybe 1., 2. and 3. is enough." Then, on dealing only the mixed tasks
  again: "if we do not do the mixed filter we will have the probe on learning and also the task set growth
  naturally." Section 8 holds the result: no rules, start again from the beginning.
- **A relevant train set**: filter the train set to what is most like Kaggle (difficulty, task type, maybe
  similarity), train on all of it, add from the left-out tasks if needed. Proposal: `docs/train_set_relevant.md`.

Still open:

1. The next pool: the decisions of `docs/train_set_relevant.md` section 8 (difficulty-3 share, similarity, size, go
   to build). That proposal is PR text, no note, difficulty 1 / 2 / 3 at 30 / 55 / 15, fixes of 200 tokens or less
   plus Kaggle's 10% of mid-size fixes at difficulty 2.
2. Relatives of the test repos are in the pool today: encode/starlette 21 tasks (fastapi is built on it),
   Textualize/textual 34 (same organisation as rich), getsentry/responses 11, uvicorn 4, urllib3 3, httpcore 2.
   long1 trained on 5 groups from them. They pass the train-only guard as written; whether they count as
   holdout-like is the user's call.

## 7. Task text and notes (added 2026-11-13)

Numbers: `uv run --no-project python analysis/task_sampler/notes_check.py`.

**The RL pool is 100% issue text; Kaggle is 100% PR text.** `tasks/train_v3.csv` holds a PR-text row for 5,835 of
the same tasks, but the pool file (`outside_train_v3_v1_l12.txt`) takes the issue rows only. A **note** is the short
"Requirements:" block we add when the judge found the text not enough to pass the hidden tests; 1,695 of the 4,885
pool tasks (35%) carry one (median 36 words).

| | location not given | vague spec | exact spec |
|---|---|---|---|
| Kaggle (119 test tasks) | 63% | 45% | 17% |
| pool (issue text, difficulty 1-2), no note | 37% | 3.5% | 17% |
| pool, with a note | 23% | 0.1% | 54% |
| PR rows, difficulty 1-2, no note (4,360) | 51% | 14% | 22% |
| PR rows, difficulty 1-2, with a note (2,159) | 25% | 0.3% | 42% |
| PR rows, difficulty 3-5, no note (782) | 59% | 51% | 1% |
| PR rows, difficulty 3-5, with a note (805) | 29% | 10% | 4% |

- **PR text says less than issue text.** Same 5,835 tasks: location not given in 35.4% of the issue rows and 45.1% of
  the PR rows.
- **What a note adds.** 83% of the names a note adds to the issue text are names the hidden tests use; 6% appear only
  in the gold fix; 3.5% of notes name a fixed file the issue did not. So a note mostly states what the tests demand,
  and rarely points at the place to edit.
- **But a noted task ends up more spelled-out than a Kaggle task**: exact spec 54% against 17%, vague 0.1% against
  45%. On Kaggle the hidden tests also ask for things the PR text does not say, and no note is shown.
- **Notes tilt what gets trained.** In long1, difficulty-1 groups came back mixed 81% with a note and 65% without;
  at difficulty 2 there is no difference (31% and 32%).
- **Closest supply to Kaggle: PR-text rows with no note.** The 782 at difficulty 3-5 match Kaggle on location (59%
  against 63%) and vague spec (51% against 45%); the 4,360 at difficulty 1-2 are closer than the pool on both. One
  change of supply moves difficulty, location and spec together.
- **Costs of that change.** The P(mixed) scores come from issue-text tries, so for a PR row they are a guess until the
  row has tries of its own (the saving in section 4 will be smaller at first). The issue row and the PR row of one
  task count as one task: never both in a run. E4B's mixed rate on no-note PR rows has a first measurement from 59
  dev tasks and the Kaggle test tasks (`docs/train_set_relevant.md` section 2.2: difficulty 1 43-63%, difficulty 2
  20-42%, difficulty 3 0-6%); difficulty 3 with a small fix is still nearly unmeasured on our rows.
- **Side finding on the test set.** 35 of the 119 Kaggle test tasks in `test_v4` are shown with a note; the real
  Kaggle run shows none. sub09 solves them at the same rate as the other 84 (16 of 70 tries, 22.9%, against 39 of
  168, 23.2%), so the local Kaggle number may read a little higher than the leaderboard would. Paired comparisons
  between our own models are not affected (both sides see the same text).

## 8. The schedule for repeats (2026-11-13: no rules, start again from the beginning)

When the list ends, the deck starts again from the beginning: same order, every task, no filter.

How it got there, all on 2026-11-13: a first draft had six rules; the user cut it to three (only mixed tasks
repeat, 10 steps between two deals, at most 3 deals a task); then the user dropped the filter too, for two reasons:

- **A probe on learning.** An all-fail task gave no update, so the model was never trained on it. If it comes back
  mixed in the second pass, that is learning, not memorising. Baseline with no training in between: 12-21%.
- **The trained set grows by itself**, as tasks the model could not solve start to come back mixed.

What it costs and what still holds:

- A task dealt again comes back mixed 74-81% of the time if it was mixed, 66% if all-pass, 12-21% if all-fail
  (older E4B runs against `e4b_long1`, issue text). So most of a second pass is all-fail tasks with a low chance.
- For the set of `docs/train_set_relevant.md` (first pass expected at 234-419 mixed groups of 1,000 deals), a 60-step
  run needs about 1,135-1,770 deals; skipping the all-fail tasks would need about 1,080-1,320. The probe costs 2-16 h
  of a 52-76 h run.
- The gap and the cap need no check: two deals of a task are a whole pass apart (1,000 deals, 30 steps or more), and a 60-step run
  ends inside the second pass.
- No code change was needed: verl's trainer re-reads its dataloader when the list ends, in the deck's fixed order
  (tested in `training/verl_ext/tests/test_tasks.py`, with resume). `read_pool` still refuses an id listed twice.
- With today's issue-text pool a 60-step run at 8 groups a step never reaches the end of the list (4,885 tasks,
  about 1,000 dealt), so this only matters for a small set.
