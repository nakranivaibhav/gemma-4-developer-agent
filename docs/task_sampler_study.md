<!-- docs/task_sampler_study.md contract
WHAT: a study for the next RL task sampler (the deck) after the E4B long run e4b_long1: what the run's ledgers say,
the class-quota idea weighed with numbers, other sampler ideas ranked by value and cost, and a recommended first
version for training/verl_ext/deck.py. Proposals only: no repo file was changed, nothing ran on a GPU or in Docker.
NUMBERS: every table names its source. The scripts that produced them are in analysis/task_sampler/ (outputs in
runs/analysis/task_sampler/, local only). The short version for reading is docs/task_sampler.md.
STATUS WORDS used below: measured (read from ledgers), replayed (an order walked over long1's real outcomes),
modelled (Monte-Carlo on a task model fitted to the ledgers), unmeasured (needs a run).
Written 2026-11-13 (UTC) by a Fable study agent; numbers spot-checked by the refactor session (step time from
the metrics files, the replay rerun from the repo).
-->
# The next RL task sampler: measurements and proposals

## 0. Short answer

Words used: a **deal** is one task handed out for 8 tries (a **group**). A group is **mixed** when some tries solve
the task and some do not; only mixed groups train (the DAPO filter). **P(mixed)** is the chance that a task's next
group is mixed.

1. **The category mix is already close to Kaggle's.** Trained groups in `e4b_long1`: bug_fix 62.5%, feature + enhancement
   32.8%, other 4.7%. Kaggle: 68.1 / 21.8 / 10.1. Matching it exactly costs nothing and changes little.
2. **The large, cheap gain is the order, not the class.** 514 of 999 dealt groups gave the trainer no signal and took
   55.5% of the output tokens. Past E4B tries of a task predict a mixed group well (AUC 0.87; labels alone 0.71).
   Replayed on long1's real outcomes, ordering the deck by P(mixed) collects the first 240 trained groups in 269 deals
   instead of 495, with 48% of the tokens.
3. **The four E4B runs on this pool walked the same first ~1,000 tasks** of the seed-0 shuffle. 1,160 tasks carry
   8-32 tries each (905 of them 32); 3,725 of the 4,885 pool tasks were never tried.
4. **Ordering by P(mixed) alone makes training easier**: difficulty 1 rises from 64% to 75% of trained groups. A counter
   on the *trained* mix fixes that. Holding long1's 64/36 costs 55% of the shuffle's tokens (58% with Kaggle's
   category shares on top); 50/50 costs 70%.
5. **The labels where training is far from Kaggle are difficulty, location and fix spec, not category.** Kaggle:
   61% difficulty 3-5, 63% location not given, 45% vague spec. Trained: 0%, 24%, 1.4%.
6. **Similarity to Kaggle tasks** has no relation to mixed rate, its ranking changes a lot with the Kaggle tasks
   used, and its benefit is unmeasured. Keep it out of the first version; test it alone, as a tie-break.
7. **First version: a fixed order file built offline.** No verl hook, no change to resume or image prefetch.
8. **At 32 groups a step one run uses nearly the whole pool** (modelled): 60 steps need 1,920 mixed groups; one pass
   over the pool gives about 2,100-2,400. The order then saves 20%, not 50%, and a 50% difficulty-2 target lands at
   41%. Repeats of mixed tasks, or more tasks, bring the saving back (47% of the shuffle's tokens with up to 3 deals
   per task).

## 1. What the ledgers say

### 1.1 Where the tries went (measured)

| group outcome | groups | tries | share of tries | output tokens | share of tokens | tokens per try |
|---|---|---|---|---|---|---|
| mixed (can train) | 485 | 3,879 | 48.6% | 24.4 M | 44.5% | 6,299 |
| all fail | 457 | 3,651 | 45.7% | 28.7 M | 52.4% | 7,868 |
| all pass | 57 | 455 | 5.7% | 1.7 M | 3.1% | 3,757 |

Source: `runs/rl/e4b_long1_box/run/tries/step_*/*/ledger.jsonl`, scored with `training/rl/reward.py` (strict);
step times from `runs/rl/e4b_long1_box/run/metrics_*.jsonl`.
Recounted straight from the raw ledgers: 7,985 rows, 7,961 scored, 2,201 solved, 999 groups with 8 tries judged,
480 trained (`trained.jsonl`; the tries of one of them, group 674b6299 of step 51, are not in the local copy, so
tables over trained groups count 479).

- 2.06 deals per mixed group. All-fail groups are the cost: their tries are the longest.
- Step time: 47.8 min = 36.2 waiting for mixed groups + 11.4 update (mean of the 60 steps; median step 45.5 min).
  54.9 M output tokens in 47.8 h = 319 tokens/s. Step seconds follow the tries dealt (24.9 s per try queued in the
  step, correlation 0.86). So the tokens dealt set the run's length until the wait falls to the update time.
  (`docs/rl_improvement.md` section 2 says ~24 of ~34 minutes; the metrics files do not give that for any third of
  the run: 30.4 of 41.7, 41.0 of 52.6, 37.3 of 49.1.)

### 1.2 The mix: pool, dealt, trained, Kaggle (measured)

| category | pool tasks | dealt | mixed rate (n dealt) | trained | Kaggle (119 tasks) |
|---|---|---|---|---|---|
| bug_fix | 3,218 | 63.0% | 48.2% (629) | 62.5% | 68.1% |
| feature | 824 | 17.6% | 43.8% (176) | 15.9% | 10.9% |
| enhancement | 668 | 15.8% | 51.9% (158) | 16.9% | 10.9% |
| deprecation_removal | 60 | 0.9% | 77.8% (9) | 1.4% | 3.4% |
| docs | 1 | 0 | - | 0 | 2.5% |
| perf | 26 | 0.4% | 50.0% (4) | 0.4% | 1.7% |
| refactor | 4 | 0.2% | 0 of 2 | 0 | 1.7% |
| tooling_ci | 2 | 0 | - | 0 | 0.8% |
| compat_deps | 82 | 2.1% | 66.7% (21) | 2.9% | 0 |

| other label | Kaggle | pool | dealt | mixed rate | trained |
|---|---|---|---|---|---|
| difficulty 1 | 13.4% | 45.2% | 44.1% | 70.1% | 63.7% |
| difficulty 2 | 26.1% | 54.8% | 55.9% | 31.5% | 36.3% |
| difficulty 3-5 | 60.5% | 0 | 0 | unmeasured | 0 |
| location given (symbol or file) | 37.0% | 67.8% | 67.5% | 54.6% | 75.9% |
| location not given | 63.0% | 32.2% | 32.5% | 36.0% | 24.1% |
| fix spec exact | 16.8% | 29.6% | 29.8% | 64.4% | 39.6% |
| fix spec vague | 45.4% | 2.3% | 3.6% | 19.4% | 1.4% |
| task text | PR text 100% | issue text 100% | | | |

Sources: `tasks/train_v3.csv`, `results/task_map/labels.jsonl` (Kaggle labels), `tasks/test_v4.csv`,
`training/rl/pools/outside_train_v3_v1_l12.txt`. Both sides were labelled by the same triage agent (docs/test_v3.md).

- The mixed-only filter moves the mix to the easy side: difficulty 1 is 44% of the deals and 64% of the trained
  groups; location given 68% to 76%; exact spec 30% to 40%.
- Category is hardly moved: the three large categories have mixed rates of 44-52%.

### 1.3 What predicts a mixed group (measured, cross-validated on the 999 groups)

| what the predictor sees | AUC | mixed rate in its top 25% | top 50% |
|---|---|---|---|
| difficulty label only | 0.690 | 70.2% | 66.0% |
| all labels | 0.709 | 72.5% | 66.2% |
| labels + task stats (tests, gold patch size, text length) | 0.713 | 72.8% | 66.2% |
| labels + task stats + Kaggle similarity | 0.712 | 73.1% | 65.9% |
| labels + task stats + E2B tries (19,324 on file) | 0.715 | 72.3% | 66.3% |
| **E4B tries of the 3 older runs only** (e4b_v9, v9c, v9h) | 0.866 | 89.1% | 77.9% |
| labels + task stats + E2B tries + E4B tries | 0.873 | 89.1% | 78.5% |

Source: `analysis/task_sampler/predict.py` (5 x 5-fold, logistic and LightGBM; base rate 48.5%).

- A task's result in one older run (8 tries) against its long1 group: 0 solved 20% mixed, 1 solved 55%, 2 71%,
  3 89%, 4 96%, 5 94%, 6 86%, 7 72%, 8 solved 66%.
- Over the 3 older runs (24 tries): 0 solved 11% mixed (n=346); mixed in 0 / 1 / 2 / 3 of the runs: 16 / 53 / 72 / 87%.
- More past tries help: 4 tries AUC 0.71, 8 tries 0.78, 16 tries 0.85, 24 tries 0.86.
- Between two runs, a task mixed in one is mixed in the other 74-81% of the time; all-fail in one, mixed in the
  other 12-21%.
- E2B tries and Kaggle similarity add nothing for an E4B deck.

**The score used below.** A Beta posterior over the task's pass rate p, then P(mixed) for 8 tries:

```
a = 0.5 * mu + sum over runs of w_run * solved        mu = 0.48 (difficulty 1), 0.12 (difficulty 2)
b = 0.5 * (1 - mu) + sum over runs of w_run * failed  w_run = 0.5 same start adapter, 0.3 another start adapter
P(mixed) = 1 - B(a + 8, b) / B(a, b) - B(a, b + 8) / B(a, b)
```

The weights are fitted on held-out runs (`analysis/task_sampler/fit_post.py`): 8 tries from another run are worth 4 tries inside
the v9 family and 2.4 tries from the v9 family to long1 (different start adapter and prompt). Calibration, leave one
run out, 4,177 predictions, with the best single weight for all runs (0.35): score >= 0.9 predicted 0.934, real 0.938
(n=583); score 0.1-0.3 predicted 0.197, real 0.246. The bottom is too low: tasks with 0 solved in 24 older tries
score ~0.04 and were mixed 11% of the time. The 0.5 for long1's own tries rests on the v9 family; no second run from
long1's start adapter exists to check it.
A never-tried task gets the mean score of the tried tasks in its cell (difficulty x location given x exact spec):
difficulty 1 0.56-0.63, difficulty 2 0.22-0.38.

### 1.4 Every run walked the same first 1,000 tasks (measured)

`deck.deal_order` shuffles the pool file once with seed 0. e4b_v9 dealt positions 1-1,160, v9h 1-1,140, v9c 1-927,
long1 1-1,002. 905 tasks were dealt by all four runs (32 tries), 89 by three, 145 by two, 21 by one. With the same
pool file the next run deals those tasks again; 3,725 tasks stay untried.
Any change to the pool file reshuffles everything: `training/verl_ext/pools/outside_train_v3_d1.txt` (2,183 tasks)
holds 494 tried tasks, and its first 500 deals contain 105 of them.

Stock for the next run (score from all 4 runs):

| | score >= 0.7 | 0.5-0.7 | 0.15-0.5 | < 0.15 | never tried |
|---|---|---|---|---|---|
| difficulty 1 | 242 | 96 | 117 | 63 | 1,689 |
| difficulty 2 | 125 | 51 | 108 | 358 | 2,036 |

The 514 tasks with score >= 0.5 give about 408 mixed groups; the whole pool dealt once about 2,100 (modelled) to
2,400 (at long1's rates of 70% and 32%). Source: `analysis/task_sampler/sim_next.py`.

### 1.5 The pool's solve rate did not move during the run (measured)

Solve rate by thirds of the run: 27.2%, 27.4%, 28.4% (each +-1.8). Mixed rate by 10-step window: difficulty 1
65-79%, difficulty 2 27-34%, no trend. Two consequences:
- a task's outcome does not depend on when it is dealt, so scores from past runs stay valid through a run;
- a curriculum that follows the policy has nothing to follow at this run length.

### 1.6 Similarity to Kaggle tasks (measured)

Score: mean of the top-3 cosines to the 119 Kaggle tasks, Qwen3-Embedding-8B vectors in
`runs/task_similarity_qwen8b_pr`.
- Narrow range: p10 / p50 / p90 = 0.476 / 0.539 / 0.615.
- No relation to mixed rate (correlation -0.016; mixed rate 46-54% in every similarity quartile).
- The ranking depends on which Kaggle tasks define it: scores against the 77 block-T tasks and against the 42 block-A
  tasks have Spearman 0.43; their top-500 lists share 86 tasks.
- The 500 most similar tasks: 330 repos (a random 500: 344), bug_fix 78% (pool 66%), feature 7% (pool 17%),
  location given 61% (pool 68%).
- Repos it promotes: pyupgrade 13, jsonargparse 9, starlette 8, textual 7, tox 7, responses 6. starlette is the
  framework fastapi is built on; textual comes from the organisation that owns rich. Both pass the train-only guard
  as written (`training/rl/sampler.py:396` matches the names fastapi, rich, requests, httpx only).
- These relatives of the test repos are in the pool today, whatever the sampler: encode/starlette 21 tasks,
  Textualize/textual 34, getsentry/responses 11, encode/uvicorn 4, urllib3 3, encode/httpcore 2. long1 trained on
  5 groups from them (starlette 2, textual 3). Whether they count as holdout-like is the user's call; a similarity
  order would deal them first.
- Whether training on the more similar tasks carries over better to Kaggle: unmeasured.

### 1.7 Tool-call drift and task class (measured)

Inside the same trained group, solved tries used fewer tool calls than failed ones in every class: all -3.6 calls,
-1.8 reads, -1,520 output tokens; difficulty 1 -3.9, difficulty 2 -3.2; negative for every category, location, fix
spec and size. Only 32% of trained groups had solved tries with more calls. Calls per try still rose over the run
(15.3, 20.1, 22.2 by thirds). No class rewards extra calls, so no choice of classes turns the drift through the
reward. Levels differ by class: difficulty 1 with location given 17.5 calls and 2.2% clock cuts per try; difficulty 2
with location not given 25.2 calls and 7.9% cuts.

A working guess, not proven: failed tries carry more edits, so the negative advantage lands hardest on edit calls
(solved against failed tries in one group: edits -36% of their rate, reads -22%, run_command -13%) and the policy
moves toward searching and reading. That is a reward-shape question, outside the sampler.

## 2. The class-quota idea, piece by piece

### 2.1 Split by class label

- **Category alone changes little** (table 1.2). Merged to three classes the trained mix is 62.5 / 32.8 / 4.7 against
  Kaggle's 68.1 / 21.8 / 10.1.
- **Tiny classes.** docs, refactor and tooling_ci have 1, 4 and 2 pool tasks (3, 12 and 6 in all of train_v3) for
  Kaggle shares of 2.5, 1.7 and 0.8%. A quota per label would deal the same 7 tasks again and again. Merge every
  class under ~3% into one class "other" (deprecation_removal, perf, refactor, tooling_ci, docs).
- **The zero-share class compat_deps.** Kaggle shows 0 of 119. With 119 tasks a true share of 2.5% still shows 0
  one time in 20, so 0 is not proof of absence. It has 82 pool tasks and the highest mixed rate (66.7%, n=21). Put it
  inside "other": without it "other" has 93 pool tasks for a 10.1% target; with it 175.
- **Kaggle's shares carry sampling error**: +-4.3 points on bug_fix, +-1.7 on a 3.4% class (one standard error, 119
  tasks). Shares under ~3% cannot be told from 0.
- **Cap by stock.** "other" at 10.1% needs 48 trained groups in a 60 x 8 run (175 tasks give ~96) and 194 in a
  60 x 32 run. When a class runs dry its share goes to the others.
- **The labels with the large gap are difficulty, location and fix spec.** If classes are to pull training toward
  Kaggle, difficulty is the class that matters first (2.5).

### 2.2 Sort by difficulty and by similarity, combined into one order

- **Difficulty as a sort key trains on difficulty 1 only.** 480 mixed groups need ~690 difficulty-1 deals; the pool
  has 2,207. The run never reaches difficulty 2. That equals the d1 pool: 59% of the tokens, trained mix 100%
  difficulty 1 against Kaggle's 13%.
- **Use difficulty as a class with a share**, and order inside a class by P(mixed). That is the measured version of
  "sort by difficulty": the label gives AUC 0.69, past tries 0.87.
- **Similarity as a weighted sum has no weight to set**: its benefit is unmeasured. Use bands instead, so one order
  comes out with a clear priority:
  1. the class is chosen by the counter (2.3);
  2. inside the class, tried tasks by score, best first, with a fixed share of deals going to never-tried tasks;
  3. never-tried tasks of one cell all have the same score, so their order is free: random in the first version,
     by similarity in a later experiment;
  4. tried tasks with score < 0.15 go last (421 tasks).
- In a 60 x 8 run about 200-320 never-tried tasks are dealt out of 3,725. A similarity order there picks the top
  5-9%: a strong selection, on the one signal whose benefit is unmeasured.

### 2.3 Dispatch to Kaggle's shares with 8 groups a step

The deck does not build a step. The replay buffer trains on the oldest 8 mixed groups, whatever their class. The deck
controls the stream, so the mix can be matched over a few steps, not inside each step.

**The counter.** For each class keep `got[c]`, the mixed groups it has produced (plus the expected yield of deals
still running). Deal next from the class with the largest `target[c] * (total + 1) - got[c]`.

Toy: Kaggle's three shares, 8 groups a step, every deal mixed to show the carry-over only (`analysis/task_sampler/toy_counter.py`):

| step | bug_fix | feature + enhancement | other | running share of "other" |
|---|---|---|---|---|
| 1 | 5 | 2 | 1 | 12.5% |
| 2 | 6 | 1 | 1 | 12.5% |
| 3 | 5 | 2 | 1 | 12.5% |
| 4 | 6 | 2 | 0 | 9.4% |
| 5 | 5 | 2 | 1 | 10.0% |
| 6 | 6 | 1 | 1 | 10.4% |

The ideal per step is 5.45 / 1.74 / 0.81 groups; the counter deals whole groups and carries the remainder. With
random dealing a 10.1% class gets 0 groups in 43% of the steps.

"Over time it settles": yes. Modelled on a 60 x 8 run, the gap between the trained share and its target is 2-3
points per 5-step window and 0.1-0.2 points over the run with a live counter; 3.0-3.5 and 0.8-1.1 with a fixed
order that only uses expected yields.

### 2.4 Put the target on the trained mix, not on the deals

Toy: two classes, "easy" comes back mixed 70% of the time and "hard" 32% (long1's difficulty 1 and 2). Goal: 50/50
in training. Fixed seed, 4 steps of 8 groups (`analysis/task_sampler/toy_counter.py`).

Before, the 50/50 target is on the deals:

| step | dealt easy | dealt hard | trained easy | trained hard | hard share of all trained so far |
|---|---|---|---|---|---|
| 1 | 8 | 7 | 6 | 2 | 25% |
| 2 | 9 | 9 | 5 | 3 | 31% |
| 3 | 7 | 7 | 5 | 3 | 33% |
| 4 | 11 | 11 | 5 | 3 | 34% |

After, a counter on the trained groups:

| step | dealt easy | dealt hard | trained easy | trained hard | hard share of all trained so far |
|---|---|---|---|---|---|
| 1 | 4 | 18 | 4 | 4 | 50% |
| 2 | 6 | 16 | 4 | 4 | 50% |
| 3 | 8 | 17 | 4 | 4 | 50% |
| 4 | 6 | 10 | 4 | 4 | 50% |

- Expected values: target on deals gives 31% hard in training at 1.96 deals per trained group; counter on trained
  gives 50% at 2.28 deals, with 69% of the deals going to hard tasks.
- Rule: class c gets deals in proportion to `target[c] / mixed_rate[c]`; deals per trained group =
  sum of `target[c] / mixed_rate[c]`.
- For category it hardly matters: dealing Kaggle's shares would train 66 / 21 / 13 (mixed rates 48.2 / 47.6 / 63.9%).
  For difficulty it matters: dealing 50/50 trains 69/31.

### 2.5 Which target

Modelled cost of a difficulty target with the P(mixed) order, 60 x 8 run (`analysis/task_sampler/sim_next.py`):

| trained mix | deals per trained group | output tokens | against the shuffle |
|---|---|---|---|
| no target (ends at 75% difficulty 1) | 1.28 | 29.4 M | 50% |
| 64% / 36%, as long1 | 1.35 | 32.8 M | 55% |
| 50% / 50% | 1.59 | 41.3 M | 70% |
| 30% / 70% | 1.95 | 53.8 M | 91% |
| shuffle, as long1 (63% / 37%) | 2.26 | 59.1 M | 100% |

- Kaggle's own difficulty shares (13 / 26 / 61) cannot be met from this pool: it has no difficulty 3-5. train_v3 has
  976 issue-text rows at difficulty 3; E4B's mixed rate there is unmeasured.
- A difficulty-2 trained group costs 2.1-4.4 times the tokens of a difficulty-1 group under a shuffle (160-279 k
  against 63-76 k, by location given or not) and carries less signal (43% of its mixed groups have a single solve).
- **From the test probe, aggregate only**: sub09 on the Kaggle tasks solves 72% of difficulty-1 tries, 26% of
  difficulty 2, 6.5% of 3, 18% of 4, 9% of 5; 81 of 119 tasks are 0 of 2 (`runs/rl/pe_05_gate/ledger.jsonl`). This
  says the open ground is difficulty 2 and up. Using it to set the training mix puts selection pressure on the test
  set; the same direction already follows from the label shares alone (Kaggle 13% difficulty 1, pool 45%).
- No run has measured which trained mix carries over best. **Proposal: the first run with the new deck holds long1's
  64 / 36, so the deck is the only change; 50 / 50 is the next experiment.**

### 2.6 Kaggle's shares or embeddings as a selector: the weighing

- **It is not leakage.** No test task, test repo or holdout-like repo enters training; the guard is unchanged.
- **What it does**: it tunes the choice of training tasks toward the 119 tasks that are also the Kaggle half of
  test_v4 (238 of the 400 probe tries).
- **Class shares: weak pressure.** Three numbers (68 / 22 / 10) with +-4 points of sampling error. Any sample of
  Kaggle-like tasks would give about the same three numbers. They move 5 points of the trained mix.
- **Embeddings: stronger pressure.** The selection is per task, by nearest neighbours of those exact 119 tasks; it
  picks 5-9% of the never-tried tasks; the ranking changes with the Kaggle subset used (Spearman 0.43). It fits the
  tasks on file, not only their kind.
- **Consequence**: after such a selection, a gain on the Kaggle half cannot be read at face value as a gain on unseen
  Kaggle tasks. The outside half (81 tasks) stays a clean measure. The leaderboard is the last word.
- **Proposal**: class shares in the first version; embeddings as their own experiment, scored against the 77 block-T
  tasks only, with block A (42 tasks, all rich) and the outside half read as the checks.

## 3. Candidate decks: replay and model

### 3.1 Replay on long1's real outcomes

Each order uses only what was on file before long1 started (labels, tries of e4b_v9 / v9c / v9h). The task's real
long1 group and its real tokens are read off. First 240 trained groups = 30 steps (`analysis/task_sampler/replay.py`):

| deck order | deals | deals per mixed | output tokens | vs shuffle | trained difficulty 1 | groups with 1 solve | reward variance per M tokens |
|---|---|---|---|---|---|---|---|
| shuffle (as run) | 495 | 2.06 | 28.8 M | 100% | 63% | 22% | 1.53 |
| difficulty 1 only, shuffled | 340 | 1.42 | 16.1 M | 56% | 100% | 13% | 2.80 |
| drop tasks uniform in e4b_v9, shuffled | 314 | 1.31 | 16.8 M | 58% | 62% | 17% | 2.75 |
| by P(mixed) | 269 | 1.12 | 13.8 M | 48% | 66% | 12% | 3.45 |
| by P(mixed) + trained 50% difficulty 2 | 285 | 1.19 | 15.2 M | 53% | 50% | 18% | 3.04 |
| by P(mixed) + Kaggle's category shares | 286 | 1.19 | 14.6 M | 51% | 66% | 14% | 3.25 |

- First 400 trained groups: shuffle 827 deals (46.4 M tokens), by P(mixed) 513 deals (25.8 M, 56%).
- Cross-check with rules that have no fitted number, recounted from the raw ledgers: "mixed in the most older runs
  first" needs 275 deals for 240 mixed groups and 532 for 400; "pooled solve share nearest 0.5 first" 268 and 532;
  a random order 491. The result does not hang on the score's weights.
- The first 100 deals of the P(mixed) order gave 95 mixed groups, the first 300 gave 262.
- Reward variance of a group is k(8-k)/64 for k solved; the group's summed squared leave-one-out advantage is
  proportional to it. Per token the P(mixed) order carries 2.0-2.3 times the shuffle's.
- Repo spread is unchanged: 201 repos in the 240 groups in both.
- The replay holds 999 tasks only. Targets of 70% difficulty 2 or 63% location not given run out of stock in it;
  the model below covers them.

### 3.2 The next run over the whole pool (modelled)

Model: a task has a fixed pass rate p; a group solves Binomial(8, p). Tried tasks draw p from their Beta posterior
(1.3); a never-tried task copies a random tried task of its cell. The tried tasks are a random sample of the pool
(1.4). 12 seeds per row. The model's shuffle needs 2.26 deals per mixed group; long1 needed 2.06. Read the columns as
ratios (`analysis/task_sampler/sim_next.py`).

60 steps x 8 groups (480 trained groups):

| deck | deals | per mixed | tokens | vs A | hours at 319 tok/s | trained d1 | location given | 1-solve groups | newly tried tasks |
|---|---|---|---|---|---|---|---|---|---|
| A shuffle of the whole pool | 1,087 | 2.26 | 59.1 M | 100% | 51.5 | 63% | 75% | 23% | 825 |
| B d1 pool on file, shuffled | 773 | 1.61 | 35.0 M | 59% | 30.5 | 100% | 78% | 16% | 628 |
| C d1 + d2 minus long1's uniform tasks, shuffled | 1,019 | 2.12 | 54.9 M | 93% | 47.8 | 64% | 75% | 22% | 865 |
| E by P(mixed), 25% of deals to never-tried | 615 | 1.28 | 29.4 M | 50% | 25.6 | 75% | 83% | 14% | 197 |
| **R = E + trained 64 / 36 (as long1)** | 649 | 1.35 | 32.8 M | 55% | 28.6 | 64% | 77% | 17% | 183 |
| G = E + trained 50 / 50 | 761 | 1.59 | 41.3 M | 70% | 36.0 | 50% | 77% | 19% | 327 |
| I = E + trained 30 / 70 | 934 | 1.95 | 53.8 M | 91% | 46.8 | 30% | 81% | 22% | 592 |
| J = E + Kaggle's category shares | 623 | 1.30 | 29.5 M | 50% | 25.7 | 77% | 84% | 12% | 242 |
| L = E + location as Kaggle (63% not given) | 690 | 1.44 | 33.4 M | 56% | 29.1 | 83% | 37% | 16% | 427 |
| Q = E + 50% d2 and 45% not given | 826 | 1.72 | 45.4 M | 77% | 39.5 | 50% | 55% | 22% | 420 |
| O = E, a mixed task may be dealt 3 times | 563 | 1.17 | 26.4 M | 45% | 23.0 | 83% | 88% | 8% | 144 |

- **C is change 3 of docs/rl_improvement.md as `make_pool.py` builds it.** Dropping the known-uniform tasks and
  reshuffling saves ~7%: 79% of its trained groups still come from never-tried tasks. The saving comes from putting
  the known-mixed tasks first, not from dropping the known-uniform ones.
- A share of deals to never-tried tasks is nearly free while they are difficulty 1 (56-63% mixed).
- The location target is cheap by itself (56%) but fills up with difficulty-1 tasks (83%); with a difficulty target
  it costs 77%.
- O trains on 201 distinct tasks instead of 480.

60 steps x 32 groups (1,920 trained groups):

| deck | deals | per mixed | tokens | vs A | hours at 319 tok/s | trained d1 | distinct tasks trained |
|---|---|---|---|---|---|---|---|
| A shuffle | 4,398 | 2.29 | 239.8 M | 100% | 209 | 63% | 1,920 |
| E by P(mixed) | 3,682 | 1.92 | 191.7 M | 80% | 167 | 69% | 1,920 |
| O = E, mixed tasks up to 3 times, 10 steps apart | 2,418 | 1.26 | 113.1 M | 47% | 99 | 83% | 833 |
| P = O + trained 50 / 50 | 2,834 | 1.48 | 152.0 M | 63% | 132 | 50% | 825 |

- A shuffle deals 4,398 of the 4,885 tasks: one such run uses up the pool.
- Without repeats a 50% difficulty-2 target ends at 41%: it needs 960 mixed difficulty-2 groups, one pass gives
  about 770-850.

### 3.3 What if the next run's policy differs from the past tries (modelled)

Target 50% difficulty 2, 60 x 8 (`analysis/task_sampler/sens.py`):

| the next run against the past tries | counter | trained difficulty-2 share | 5-step gap |
|---|---|---|---|
| as the tries say | live / fixed order | 50.1% / 49.7% | 2.2 / 3.0 points |
| difficulty-2 pass rates 30% lower | live / fixed | 50.0% / 48.6% | 2.6 / 3.4 |
| difficulty-1 pass rates 20% higher | live / fixed | 50.2% / 54.1% | 3.1 / 4.9 |
| all pass rates 30% lower | live / fixed | 49.9% / 47.3% | 2.1 / 3.8 |

A fixed order lands within 4 points of its target under these shifts. The token saving of the P(mixed) order stays
at 50-51% of the shuffle in each case.

## 4. Other improvements, ranked by value for cost

| # | change | what the numbers say | cost | note |
|---|---|---|---|---|
| 1 | Order the deck by P(mixed) from past E4B tries (Beta posterior per task) | replay 48-56% of the tokens; model 50% | small: one offline script, one order file | makes the trained set easier unless paired with 2 |
| 2 | Counter on the trained difficulty mix | holds difficulty 2 at 36% (55% of tokens) or 50% (70%) instead of sliding to 25% | none beyond 1 | target is the user's call (2.5) |
| 3 | A fixed share of deals to never-tried tasks | cost near zero at difficulty 1; 180-330 newly tried tasks a run | none beyond 1 | without it every run trains the same ~500 tasks |
| 4 | Repeat mixed tasks 2-3 times, 10+ steps apart | 60 x 32: 47% of the tokens against 80% without | small in a fixed order | effect on generalisation unmeasured; `read_pool` refuses an id listed twice today |
| 5 | Category target at Kaggle's shares | free (1.30 against 1.28 deals); bug_fix 62 to 68% | none beyond 1 | compat_deps inside "other" |
| 6 | Tried tasks with score < 0.15 to the end of the order (retire) | part of 1; alone with a reshuffle ~7% | none beyond 1 | re-check a sample when the pool solve rate has moved by 5 points |
| 7 | New supply for Kaggle-like classes: difficulty-3 issue rows (976), PR-text rows at difficulty 1-2 (6,519) | Kaggle is 100% PR text, 61% difficulty 3-5, 45% vague; E4B's mixed rate on these rows is unmeasured | a probe share of 5-10% of deals in a run | the two rows of one task count as one task for repeats |
| 8 | Location target (63% not given) | 56% of tokens alone, 77% with 50% difficulty 2 | none beyond 1 | decide after 7: PR-text rows hold the supply (35-48% not given) |
| 9 | Live counter in the deck, later Thompson sampling on the posterior | 5-step gap 3.0 to 2.2 points, run gap 1.0 to 0.2; removes the 4-point miss of 3.3 | medium: deal log, ledger reader, prefetch plan | worth it once repeats or long runs are in |
| 10 | Two-stage group: 4 tries first, 4 more only after a solve | tries per mixed group -12% (difficulty 2 -16%, difficulty 1 -3%); loses half of the 1-solve groups | medium to large: tries of one group run in 2 worker processes | pairs badly with 1, which already avoids most all-fail groups |
| 11 | Similarity to Kaggle as the order of never-tried tasks | benefit unmeasured; ranking unstable (1.6) | small | its own experiment; score against block T only |
| 12 | Repo guard (no repo twice within 8 deals) | no problem seen: 349 repos in 479 trained groups, 4 of 60 steps with a repeated repo | trivial | cheap insurance for the P(mixed) order |
| 13 | Curriculum, easy to hard over the run | no support: pool solve rate flat (1.5); trained mix would be 100% difficulty 1 | - | use fixed shares instead |
| 14 | Retire all-pass tasks (ScaleRL's no-positive resampling) | all-pass groups are 5.7% of tries, 3.1% of tokens | - | covered by 6 |
| 15 | Graded-at-cut reward | 10 of 7,985 tries change; 2 tasks mixed to all-pass, 2 all-fail to mixed | none | build the scores with the run's own rule (`classify(row, outcome)`) |
| 16 | Tool-call drift | the sampler has no lever through the reward (1.7) | - | report calls per try by class each step |
| 17 | Dev set (on hold) | not a sampler change | - | when built: carve it before the order, by class and score band |

Fresh screening tries do not pay. A 4-try screen of a never-tried task, then 8 new tries if it solved once, costs
about 21-22 tries per mixed group against 16.2 with no screen. Past tries are free; that is why 1 ranks first.

## 5. Recommended first version

### 5.1 What to build

One offline script (suggested `training/verl_ext/make_order.py`) and one new deck mode. No verl change.

```
score(task)      = P(mixed) of section 1.3 (tries scored by training.rl.reward.classify with the run's outcome rule)
class(task)      = difficulty (1 | 2)  x  category (bug_fix | feature+enhancement | other)
target           = trained difficulty 64 / 36 (long1's)  x  Kaggle's category shares 68.1 / 21.8 / 10.1

build_order(pool, target, explore = 0.25, seed):
    tried[c]  = the class's tried tasks with score >= 0.15, best first
    fresh[c]  = the class's never-tried tasks, shuffled with the seed
    tail      = tried tasks with score < 0.15, shuffled
    expected[c] = 0
    while tasks are left:
        c    = the class with the largest target[c] * (sum(expected) + 1) - expected[c]
        task = next of fresh[c] if random() < explore or its score beats the next tried task, else next of tried[c]
        if the task's repo was dealt in the last 8 deals: take the next one instead
        order.append(task);  expected[c] += score(task)
    return order + tail
```

- Output: `<name>.order.txt` (ids in deal order, every pool task once) and `<name>.order.jsonl` (position, id, class,
  score, solved and tries per run, why it was placed there) so the order can be read and checked.
- Deck: a mode `order: file` in which `deal_order` returns the file's lines as they are. `TaskDeck.__init__`
  (`deck.py:59`) and the prefetch in `agent_loop.shared()` (`agent_loop.py:73`) must call the same function with the
  same setting, or prefetch pulls images for the wrong tasks.
- The order file passes `read_pool` unchanged: same train-only checks, no id twice.

### 5.2 What fits verl's Dataset and what needs a hook

| piece | fits the sequential-sampler Dataset | needs |
|---|---|---|
| any fixed order: P(mixed) order, class targets by expected yield, share to never-tried tasks, repo guard | yes, as a file | nothing; resume and prefetch work as today |
| repeats planned in the file | yes | `read_pool` to allow an id twice in this mode |
| a choice made at deal time (live counter, Thompson sampling) | yes: `__getitem__` runs in the driver, one item at a time (`dataloader_num_workers: 0`, generation batch 1) | our code only: a deal log so index i always returns the same task after a resume; a reader of the run's try ledgers; a length long enough for the run |
| image prefetch for a live deck | no | `images.ahead(index)` reads a fixed order in each worker; the driver must publish its next 40 tasks |
| two-stage group | no | group-level coordination across the 2 agent-loop workers, plus stand-in rows for the skipped tries |
| a chosen class mix inside each step | no | verl's replay buffer picks the oldest mixed groups; a change there |
| a different number of tries per task | no | verl's `rollout.n` is one value |

The live counter sees a group's outcome about one step late: 8 prompts go out at warm-up, 8 more each step, 1 per
evicted group. The counter must add the expected yield of running deals, as in 2.3.

### 5.3 Expected effect (60 steps x 8 groups)

| | long1 (measured) | first version (modelled; replay in brackets) |
|---|---|---|
| deals per trained group | 2.06 | 1.41 (1.12-1.19 on the first 240 groups) |
| output tokens | 54.9 M | 58% of the shuffle's: 32-35 M |
| wall time | 47.8 h | about 28-30 h |
| step time | 47.8 min | about 28-30 min; the update is 11.4 min, so generation still sets the pace |
| trained difficulty 1 / 2 | 63.7 / 36.3 | 64 / 36 by target |
| trained category | 62.5 / 32.8 / 4.7 | 68 / 22 / 10 by target |
| trained groups with 1 solve | 24% | about 17% |
| never-tried tasks dealt | 0 with the same pool file | about 240 |

With the fixed order, the worst of the six class shares is 4.5 points off its target in an average 5-step window
(40 groups) and 1.2 points off over the run (modelled).

Larger runs (modelled, the same first version):

| run | shuffle | first version | first version, a mixed task may be dealt twice |
|---|---|---|---|
| 60 x 8 | 59.1 M tokens, 51.5 h | 34.4 M, 30.0 h | 29.9 M, 26.0 h (272 distinct tasks trained) |
| 60 x 16, or 120 x 8 | 119.5 M, 104 h | 87.6 M, 76 h | 67.3 M, 59 h (552 distinct tasks trained) |

Beyond 400-500 trained groups the known-mixed stock is used up and the saving shrinks from 42% to 27%; repeats
bring it back to 44%.

### 5.4 How to tell it worked

1. Deals per trained group after 10 steps: 1.5 or less. Above 1.8, the scores do not carry over to this run.
2. Calibration every 10 steps: tasks with score >= 0.9 come back mixed at least 85% of the time (past runs: 94%).
3. Trained difficulty mix within 4 points of the target over the run; category within 3.
4. Output tokens per step 0.6 M or less (long1 0.92 M); step time 32 min or less.
5. Report the share of 1-solve groups and the reward variance per trained group (expected about 17% and 0.186
   against 24% and 0.179), so the easier-set risk is seen, not guessed.
6. Test probes at the same steps as long1's, paired. The deck changes cost, and the trained mix only as targeted; a
   test change inside the probe's noise is not the deck's doing.
7. At least 180 newly tried tasks in the run's ledgers, ready for the next order.

## 6. Risks and open points

1. **An easier trained set inside each class.** The P(mixed) order prefers tasks with middle pass rates. 1-solve
   groups fall from 24% to 12-17%. Those groups are the hard tasks with one lucky solve. Published work says middle
   pass rates give the most signal per rollout (section 7), but nothing here measures which carries over to Kaggle.
   A later option with the same counter: a target on the share of trained groups from low-pass-rate tasks
   (posterior mean under 0.2).
2. **A narrower core.** About three quarters of the trained groups come from the ~500 known-mixed tasks, in every
   run that uses the order. The share to never-tried tasks is the counterweight.
3. **Scores come from 4 runs and 2 start adapters.** The run weights (0.5, 0.3) rest on that. A new prompt or model
   size needs its own tries; E2B tries did not help for E4B.
4. **The bottom of the score is too low** (0.04 predicted, 11% real). It does not change the order, but a class
   target met from low-score tasks would overshoot its cost.
5. **The model's shuffle is 10% less efficient than long1** (2.26 against 2.06 deals per mixed group): long1's
   adapter gave more mixed groups on difficulty 1 than the older runs (70% against 54-59%). Use the ratios.
6. **Replay assumption**: a task's outcome does not depend on when it is dealt. Supported by 1.5 for one run.
7. **If the next run starts from a long1 checkpoint**, the head of the order is tasks that adapter already trained
   on. Treat that as a repeat pass.
8. **Selection pressure on the test set.** Category shares: mild, 5 points of mix moved by aggregate label counts
   of the 119 tasks. Similarity: strong, it picks the top 5-9% of never-tried tasks and promotes sibling repos of
   the test repos. Neither puts a test task into training. Both make the Kaggle half of test_v4 a softer measure of
   what was tuned toward it. If similarity is tried, score it against the 77 block-T tasks only and read block A
   (42 tasks) and the outside half as the cleaner checks.
9. **Repeats**: the model treats a repeated task as a fresh draw with the same pass rate. Memorising a task is
   not in the model and is unmeasured.
10. **The step's own composition is not controlled** (2.3). With 8 groups a step it moves by a group or two.

## 7. Prior art

Checked on the web on 2026-11-13 (search summaries; the ScaleRL page was read in part):
- **DAPO** (arXiv 2503.14476): dynamic sampling over-samples and drops prompts whose answers are all right or all
  wrong until the batch is full. This is the filter the run already uses.
- **ScaleRL**, "The Art of Scaling Reinforcement Learning Compute for LLMs" (arXiv 2510.13786): removes for good any
  prompt with pass rate >= 0.9 ("no-positive resampling"); drops zero-variance prompts from the loss; 48 prompts x 16
  generations a step, several epochs over the prompts. Its ablation reports that going back to uniform resampling
  costs the most efficiency. Its filter targets all-pass prompts; here all-fail groups are the cost (52% of tokens
  against 3%).
- **MoPPS** (arXiv 2507.04632): a Beta posterior per prompt over its success rate and Thompson sampling toward a
  rate near 0.5, with a decay so old evidence fades. The closest published form of items 1 and 9.
- **SPEED-RL** (arXiv 2506.09016): a few screening rollouts first, full rollouts only for prompts of middle
  difficulty. The published form of item 10. One arXiv version carries a notice that an issue is under review.
- **Online difficulty filtering** (arXiv 2504.03380): keeps prompts whose pass rate lies in a band, for example
  0.25-0.75, and ties the learning signal to reward variance.
- **Prompt Curriculum Learning** (arXiv 2510.01135): a value model picks prompts with pass rate near 0.5; the
  authors leave asynchronous pipelines for later work.
- **Self-Evolving Curriculum** (arXiv 2505.14970): a bandit over problem categories, rewarded by the absolute
  advantage. The published form of a learned class mix.
- **DeepSWE** (Agentica and Together blog, 2025): Qwen3-32B trained with RL on about 4.5K R2E-Gym tasks, leave-one-out
  advantage, no KL, tasks from the benchmark's repos removed. Read from search summaries only.

Not checked: exact numbers inside these papers beyond the lines above, and any published result on repeats of a
task in agentic software RL.

## 8. Files

Read (repo, nothing written): `runs/rl/e4b_long1_box/run/{tries,trained.jsonl}`, `runs/rl/{e4b_v8,e4b_v9,e4b_v9c,e4b_v9h}/ledger.jsonl`,
`runs/rl/pe_05_gate/ledger.jsonl`, `tasks/train_v3.csv`, `tasks/test_v4.csv`, `results/task_map/labels.jsonl`,
`results/outside_task_runs.jsonl`, `runs/task_similarity_qwen8b_pr`, `runs/task_similarity_qwen8b_issue`,
`training/rl/pools/outside_train_v3_v1_l12.txt`, `training/verl_ext/pools/outside_train_v3_d1.txt`,
`training/verl_ext/{deck.py,agent_loop.py,images.py,make_pool.py}`, `training/verl_ext/config/`, `training/rl/{reward.py,sampler.py}`,
`docs/rl_improvement.md`.

Scripts in `analysis/task_sampler/`, their outputs in `runs/analysis/task_sampler/` (local only):

| script | what it makes |
|---|---|
| `load_tries.py`, `common.py` | `tries.jsonl`: one row per try of long1; one record per dealt group |
| `features.py`, `sim.py` | `features.json`, `sim.json`: labels, task stats, past tries, Kaggle similarity per task |
| `predict.py` | the predictor table of 1.3 |
| `posterior.py`, `fit_post.py` | the P(mixed) score, its weights and calibration |
| `replay.py` (`replay.out`) | table 3.1 |
| `sim_next.py` (`sim_next.out`) | tables 2.5 and 3.2, the stock table of 1.4 |
| `sens.py` | table 3.3 |
| `toy_counter.py` | the toys of 2.3 and 2.4 |
