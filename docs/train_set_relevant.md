<!-- docs/train_set_relevant.md contract
WHAT: a proposal for a smaller RL train set made of the training tasks that look most like Kaggle's, to be dealt in
full in one run and grown later from the tasks left out. Asked for by the user on 2026-11-13 (filter by difficulty,
task type and maybe similarity; train on all of it; add from the left-out ones if needed). The pool file and its
config were built on 2026-11-13 on the user's go (section 10); no training run on it has been launched. Numbers come from analysis/task_sampler/relevant_evidence.py and relevant_set.py (commands in section 9).
On 2026-11-14 an Opus judge audited the 1,000 and picked the rest of the set (section 11: 978 + 362 similar + 443
hard = 1,783 tasks, one set for every model; commands in 11.10). 61 of them carry a PR text written for a task that
had an issue row only (section 12).
Later on 2026-11-14 a third round judged every task left in the pool, with and without a "Requirements:" note, and
the notes were worked into the PR texts (section 13). The set is now 978 + 690 similar + 889 hard = 2,557 tasks.
Sections 11 and 12 are the record of the first two rounds; their set numbers are the 1,783-task set of that time.
Update in place and date the change. Related: docs/task_sampler.md (the deck), and the similarity pool idea parked
on 2026-11-06 (docs/kaggle_sim_pool.md, the main session's page, local and not committed as of 2026-11-13).
-->
# A Kaggle-shaped train set for the next RL run

Last updated 2026-11-14. Status: **first 1,000 built (section 10); audited and extended by an Opus judge to one
set of 2,557 tasks: 978 + 690 similar + 889 hard (sections 11 to 13; the set was 1,783 before the third round);
no training run launched.**

Changed later on 2026-11-13, after the user asked why the set cut every task at 200 tokens: fix size is now split by
difficulty (section 2.2). The first version said the size of the fix matters as much as the difficulty label; split
by difficulty, that does not hold. The proposed set now follows Kaggle's share of mid-size fixes at difficulty 2
(55 of the 1,000 tasks), and sections 3-5, 7 and 8 carry that set's numbers. Also that day the user dropped the
repeat rules: after the first pass the run starts again from the beginning with no filter (section 4).

## Words

- **Deal**: the trainer runs 8 tries of one task (a **group**). A **mixed** group has both solved and failed tries;
  only mixed groups train the model.
- **Note**: the short "Requirements:" block we add to a task text when the hidden tests ask for something the text
  does not say. Kaggle shows no note.
- **PR text / issue text**: the same task can be shown as the pull request's title and body (what Kaggle shows) or as
  the bug report. `tasks/train_v3.csv` has both rows for most tasks.

## 1. The idea

Today the RL pool is 4,885 issue-text tasks and a run reaches about 1,000 of them in a fixed shuffle. The idea: pick
the tasks that look most like Kaggle's, deal **all** of them in one run, and add more from the left-out ones when
needed.

## 2. What "like Kaggle" means, measured

### 2.1 Kaggle's tasks next to what the long run trained on

| | Kaggle (119 test tasks) | `e4b_long1` trained groups |
|---|---|---|
| task text | PR text | issue text |
| note shown | none | 37% of groups |
| difficulty 1 / 2 / 3-5 | 13 / 26 / 61 | 64 / 36 / 0 |
| task type: bug fix / feature / other | 68 / 22 / 10 | 63 / 33 / 5 |
| place of the bug not given | 63% | 24% |
| vague fix spec | 45% | 1% |
| words in the text (median) | 59 | 94 |
| text has a code block | 15% | 61% of issue rows |
| fix of 200 tokens or less | 68% | 79% |

Task type was never the gap. The gaps are the **text** (PR, short, no note, place of the bug not given) and the
**difficulty**. Our PR rows already read like Kaggle's: median 32 words, 8% with a code block.

### 2.2 What E4B solves today, by difficulty

This decides how much of Kaggle's difficulty mix can go into training: a task E4B never solves gives an all-fail
group, which trains nothing.

| difficulty | share of Kaggle | Kaggle tasks shown without a note: solved per try | same, fastapi and rich only | our PR rows (59 dev tasks): solved per try |
|---|---|---|---|---|
| 1 | 13% | 61% | 56% | 37% (25% without a note) |
| 2 | 26% | 19% | 9% | 5% (4% without a note) |
| 3 | 26% | 6% | 1% | 0 of 144 tries |
| 4-5 | 34% | 2% | 2% | 0 of 16 tries |

- Tries: sub09 and the long run's checkpoints on the Kaggle tasks (14 a task); 8 prompt variants x 2 tries on the dev
  tasks. "fastapi and rich only" leaves out `psf/requests`, where E4B solves 61% of tries (a very well known repo;
  the hidden test uses private repos).
- Our local copy of 35 of the 119 Kaggle tasks carries a note; Kaggle itself shows none. So the columns "without a
  note" (84 tasks) are the ones that count here.
- **Chance that a first group of 8 comes back mixed**: difficulty 1 43-63%, difficulty 2 20-42%, difficulty 3 0-6%,
  difficulty 4-5 13% (low end: our PR rows without a note, which hold only 3 tasks at difficulty 3 and none above;
  high end: Kaggle tasks without a note, fastapi and rich).
- **Fix size is mostly a difficulty effect.** Over all tasks, fixes of 200 tokens or less are solved 27.5% of the
  time on Kaggle tasks and 23% on our PR rows, larger fixes 3.2% and 1.0%. But the larger fixes are the harder
  tasks: 35 of Kaggle's 38 fixes above 200 tokens are difficulty 3-5. Inside one difficulty the gap is small and the
  samples are tiny (table below).
- **A note changes hard tasks a lot**: Kaggle difficulty 3 is solved 6% without a note and 21% with one.
- The dev set's difficulty 3-4 tasks are 10, and 8 of them have a fix above 200 tokens. So difficulty 3 with a small
  fix is almost unmeasured on our PR rows.
- Even 31B (same prompt, one run) solves 6 of 44 tries at difficulty 3 and 1 of 38 at difficulty 4-5 on the Kaggle
  tasks without a note.

On these numbers E4B gets mixed groups at difficulty 1 and 2, and few beyond. Check against the leaderboard:
Kaggle's mix times the "fastapi and rich" column gives about 11%; sub09 scored 0.06.

**Fix size inside each difficulty** (E4B columns: solved per try on tasks without a note, small fix / larger fix):

| difficulty | Kaggle fixes of 200 tokens or less | our PR rows without a note | E4B on Kaggle tasks | E4B on our dev rows |
|---|---|---|---|---|
| 1 | 16 of 16 | 94% | 61% / no such task | 26% / 6% (11 and 1 tasks) |
| 2 | 28 of 31 | 76% | 19% / 14% (26 and 1 tasks) | 4.2% / 2.1% (15 and 6 tasks) |
| 3 | 24 of 31 | 43% | 7% / 0% (20 and 2 tasks) | 0% / 0% (1 and 2 tasks) |
| 4-5 | 13 of 41 | 17% | 1.4% / 2.0% (5 and 14 tasks) | no such task |

- Kaggle is not all small fixes: 68% are 200 tokens or less, 24% are 201-1k, 8% are above 1k. At difficulty 1-2 it
  nearly is (44 of 47); most of the larger fixes (28 of 38) sit at difficulty 4-5.
- Our stock holds more larger fixes than Kaggle at the same difficulty (24% against 10% at difficulty 2), so a random
  pick by difficulty alone would overshoot. Some control on size is needed either way.

### 2.3 Similarity to the Kaggle tasks

Score: a training task's 3 highest cosines to the 119 Kaggle test tasks, averaged (Qwen3-Embedding-8B, PR text).

| fifth of the score (1 = least like Kaggle) | bug fix | place not given | vague | fix of 200 tokens or less | difficulty 3-5 | median words |
|---|---|---|---|---|---|---|
| 1 | 49% | 33% | 8% | 52% | 25% | 40 |
| 3 | 67% | 44% | 14% | 70% | 19% | 29 |
| 5 | 75% | 52% | 20% | 76% | 18% | 22 |

- **What it knows is mostly in the labels already**: more bug fixes, shorter texts, smaller fixes, place not given.
  It says nothing about difficulty.
- **The top of the ranking depends on the repo compared with**: the score against fastapi tasks and the score against
  rich tasks have a rank correlation of 0.43. The hidden test is from private repos, so the topic of fastapi or rich
  is not the thing to copy; the shape of the task is.
- **No measured link between closeness and gain.** In `e4b_long1`, the change on a test task (steps 30-60 minus
  sub09) for the half closest to the trained tasks against the far half: Kaggle half -1.6 points [-9.2, +4.8],
  outside half +7.4 [-2.8, +14.4], both +0.3 [-5.5, +5.1]. The intervals are wide; this neither proves nor rules out
  an effect.
- **It makes our local test softer.** Tasks picked for being close to the 119 Kaggle test tasks tune training toward
  those exact tasks, and block B of test_v4 was picked with the same score. Local tests are our main judge.

## 3. The proposed set

**Filters** (every task must pass; counts are tasks left):

| filter | tasks left | difficulty 1 / 2 / 3 |
|---|---|---|
| PR text | 8,106 | 2,776 / 3,743 / 1,359 |
| no note | 5,142 | 1,922 / 2,438 / 695 |
| fix of 200 tokens or less | 3,966 | 1,805 / 1,846 / 300 |
| difficulty 1-3 | 3,951 | 1,805 / 1,846 / 300 |
| not a relative of a test repo (starlette, textual, responses, uvicorn, urllib3, httpcore) | 3,892 | 1,772 / 1,821 / 299 |
| not failed 16 or more times by E4B on the easier issue text | 3,709 | 1,722 / 1,700 / 287 |

The same filters with a fix of 201-1k tokens instead leave 962 more tasks (difficulty 1 / 2 / 3: 109 / 517 / 336).
Fixes above 1k tokens are left out.

**Then take 1,000:**

| difficulty | tasks | fix of 200 tokens or less | fix of 201-1k tokens |
|---|---|---|---|
| 1 | 300 | 300 | 0 |
| 2 | 550 | 495 | 55 |
| 3 | 150 | 150 | 0 |

- difficulty 1 / 2 / 3 at **30 / 55 / 15**: close to Kaggle's 1-to-2 ratio between difficulty 1 and 2, plus a
  difficulty-3 slice that is a measurement more than training (section 6);
- fix size at **Kaggle's share inside each difficulty** (section 2.2): all small at difficulty 1 (Kaggle 16 of 16),
  10% mid-size at difficulty 2 (Kaggle 3 of 31). Difficulty 3 stays on small fixes: Kaggle has 7 of 31 mid-size
  there, but none of the 13 such tasks we have tries on (7 Kaggle, 6 dev) was ever solved;
- task type at Kaggle's **68 / 22 / 10** inside each difficulty;
- at most **5 tasks per repo**, so no repo dominates (sqlglot alone has 198 no-note PR rows at difficulty 1-3);
- inside a class, a fixed random pick. Similarity is not used (section 2.3; options in section 8).

**The set next to Kaggle:**

| | Kaggle | long run trained | proposed set |
|---|---|---|---|
| tasks | 119 | 479 | 1,000 |
| text / note | PR / none | issue / 37% | PR / none |
| difficulty 1 / 2 / 3-5 | 13 / 26 / 61 | 64 / 36 / 0 | 30 / 55 / 15 |
| bug fix / feature / other | 68 / 22 / 10 | 63 / 33 / 5 | 69 / 22 / 9 |
| place of the bug not given | 63% | 24% | 57% |
| vague fix spec | 45% | 1% | 26% |
| words in the text (median) | 59 | 94 | 28 |
| fix of 200 tokens or less | 68% | 79% | 94% |
| repos | 4 public (hidden: private) | 349 | 676 |

- "other" ends at 9%: only 47 difficulty-2 and 7 difficulty-3 small-fix tasks of that type pass the filters. The
  missing ones go to bug fixes.
- 261 of the 1,000 are SWE-rebench V2 tasks. No pool file in `training/rl/pools/` holds a PR row or a V2 task, so
  the RL sandbox path has run neither yet: smoke-test 5 of each first. 105 of the 1,000 have past E4B tries on their
  issue row.
- The script also drops rows whose labels have low confidence; none is left by that point.
- All 4,671 candidates (3,709 + 962) pass the train-only guard (`sampler.check_outside_train_only`), and none is a
  Kaggle test task.

## 4. How a run uses it

1. **Pass 1**: deal all 1,000 once, in a fixed shuffled order.
2. **Then start again from the beginning**, same order, every task, no filter (the user's call on 2026-11-13;
   `docs/task_sampler.md` section 8).
3. No scores, no counters and no repeat rules: the set fixes the mix.

Why no filter on the second pass:

- **It is a probe on learning.** A task that came back all-fail gave no update, so the model was never trained on
  it. If it comes back mixed in pass 2, that is learning carried over from other tasks, not memorising. The
  baseline to beat is 12-21%: how often an all-fail task comes back mixed between two runs with no training in
  between (issue text).
- **The trained set grows by itself.** Tasks the model could not solve in pass 1 join the training as soon as it
  solves them sometimes.

Expected for a 60-step run (8 trained groups a step = 480):

| | first pass: mixed of 1,000 | trained difficulty 1 / 2 / 3 | deals for 480 trained groups | if all-fail tasks were skipped in pass 2 |
|---|---|---|---|---|
| proposed set, low case | 234 | 55 / 45 / 0 | about 1,770 | about 1,320 |
| proposed set, high case | 419 | 45 / 53 / 2 | about 1,135 | about 1,080 |
| same size at Kaggle's own 13 / 26 / 61, low case | 108 | 52 / 48 / 0 | about 2,460 | run not filled: 271 trained groups |
| same size at Kaggle's own 13 / 26 / 61, high case | 228 | 36 / 48 / 16 | about 1,800 | about 1,330 |
| `e4b_long1`, measured | 485 of 999 | 64 / 36 / 0 | 999 (no second pass) | |

- Low and high are the two ends of the mixed chances in section 2.2. A mid-size fix is counted at 0.57 of a small
  fix's chance (dev rows at difficulty 2: 13% mixed against 23%, 6 and 15 tasks).
- Pass 2 uses the chance that a task dealt again comes back mixed, by its last result: mixed 78%, all-pass 66%,
  all-fail 16% (older E4B runs against `e4b_long1`, issue text). These hold the model fixed; if it learns, pass 2
  gives more.
- **Cost**: about 52-76 h against 47.8 h for the long run, if a deal costs what it did there (36.2 h of generation
  for 999 deals, plus 11.4 h of training for 60 steps). Skipping the all-fail tasks in pass 2 would make it 50-59 h:
  the probe costs 2-16 h.
- The run ends inside pass 2 in both cases, so no task is dealt a third time in 60 steps.
- **After pass 1** the run shows its own mixed rate per difficulty. Below the low case, switch the second pass to
  the difficulty 1-2 part of the reserve.

## 5. Growing the set from the left-out tasks

In this order, each step a little less like Kaggle:

| reserve | tasks | when |
|---|---|---|
| same filters, fix of 200 tokens or less, not picked | 2,764 (1,422 / 1,205 / 137) | first choice: more of the same |
| same filters, fix of 201-1k tokens, not picked | 907 (109 / 462 / 336) | by how the 55 in the set come out |
| PR text with a note, fix of 200 tokens or less | 1,386 | when harder tasks need the note to be solvable (section 6) |
| other PR rows with a fix above 200 tokens | 1,548 | when the model starts solving them |
| difficulty 4-5 | 227 | same |
| issue-text rows (today's pool) | 4,885 | last: not what Kaggle shows |

## 6. What the set does not fix: difficulty 3-5

61% of Kaggle is difficulty 3-5, and E4B solves 1-6% of those tries without a note. A set at Kaggle's own mix would
spend most deals on all-fail groups (table in section 4). Picking tasks cannot close this gap alone. What could, each
needing its own go:

1. **The 15% slice in this set** gives the first real number for difficulty 3 with a small fix on our PR rows (150
   tasks; the run is about 2-3 h longer than with a 35 / 65 / 0 set).
2. **Notes as a bridge**: deal difficulty-3 tasks with their note. On Kaggle tasks with a fix of 200 tokens or less,
   a note lifts difficulty 3-5 from 6% solved (25 tasks) to 44% (12 tasks), and the chance of a mixed group from
   19% to 72%. Stock: 116 difficulty-3 PR rows with a note and a small fix.
3. **Partial credit** for groups where every try fails (a reward change, not a set change).
4. **A bigger model for the hard part**: 31B solves 14% at difficulty 3 on the same tasks; its leaderboard score is
   0.10 against 0.06 for E4B.

## 7. Risks

- **Mixed rates are from small samples**: 33 dev tasks at difficulty 1-2 without a note, 84 Kaggle tasks, and 6 dev
  tasks for the mid-size factor. The first 10 steps replace them.
- **Harder text, fewer mixed groups**: 2.4-3.7 deals per trained group against 2.06, so a longer run.
- **Nearly everything is a small fix**: 94% of the set against 68% of Kaggle. Kaggle's larger fixes sit mostly at
  difficulty 3-5 (35 of 38), which the set holds back because E4B solves so few of them.
- **Labels are a model's reading of each task.** Difficulty, place and spec use the same fields on both sides, which
  lets the sets be compared, but a label is not exact.
- **A second deal can memorise a task.** A 60-step run deals no task more than twice. Read pass 2 in two groups:
  tasks that were mixed in pass 1 (trained on, so a gain may be memorising) and tasks that were all-fail (not trained
  on, so a gain is learning).

## 8. Decisions for the user

1. **Difficulty-3 share**: 15% (recommended, as a measurement), 0% (a run about 2-3 h shorter; vague specs drop
   from 26% to 20% of the set), or more.
2. **Fix size**: Kaggle's share at difficulty 2, 10% of fixes of 201-1k tokens (recommended, and what sections 3-5
   show: 55 tasks). Other choices: a cut at 200 tokens for every task (`--mid 0,0,0`: first pass 239-429 mixed
   instead of 234-419, a run 15-30 minutes shorter), or Kaggle's share at difficulty 3 as well (`--mid 0,10,23`: 34
   of the 150 difficulty-3 tasks become mid-size fixes, expected to come back all-fail).
3. **Similarity**: not used (recommended). Mild option: drop the fifth least like Kaggle (565 of the 3,709). Strong
   option: most similar first inside each class (moves place-not-given 57% to 63% and vague 26% to 32%), as its own
   run. For that run the score should be computed against test_v4 block T only (77 Kaggle tasks that some models
   have already seen) and the run judged on block A (42 Kaggle holdout tasks) and the outside tasks.
4. **Size**: 1,000 (recommended; a 60-step run ends inside the second pass) or 800.
5. **Relatives of the test repos**: left out here (59 tasks). Say if they should stay in.
6. **Go to build**: the pool file from `relevant_set.py`, and the deck change that starts again from the beginning
   when the list ends.

## 9. Rebuild the numbers

```
uv run --no-project --with numpy python analysis/task_sampler/relevant_evidence.py   # section 2
uv run --no-project --with numpy python analysis/task_sampler/relevant_set.py        # sections 3-5
```

Options of `relevant_set.py` (defaults shown): `--n 1000`, `--cap 5`, `--mix 30,55,15`, `--mid 0,10,0` (percent of
each difficulty taken from fixes of 201-1k tokens), and the switches `--drop-far-fifth` and `--prefer-similar`. Inputs:
`tasks/train_v3.csv`, `results/task_map/labels.jsonl`, `tasks/test_v4.csv`, the test and long-run ledgers under
`runs/rl/`, the vectors in `runs/task_similarity_qwen8b_pr_test` and `runs/analysis/task_sampler/posterior.json`
(`runs/` is local only). The picked ids land in `runs/analysis/train_relevant/` (local only).

## 10. Built (2026-11-13, on the user's go)

| what | where |
|---|---|
| the pool, 1,000 ids | `training/verl_ext/pools/outside_train_v3_pr_relevant_1000.txt` |
| its config group | `training/verl_ext/config/tasks/relevant_pr_1000.yaml` (a run takes it with `tasks=relevant_pr_1000`) |
| tests | `training/verl_ext/tests/test_tasks.py`: the pool is the documented set and train-only, a run longer than the list starts again from its beginning, a resumed run goes on where it was, the epoch guard |
| smoke pool, 10 ids | `training/verl_ext/pools/relevant_smoke.txt` (5 V1 PR rows, 5 V2 tasks, difficulty 1) |

- **No manifest change.** Every id is already a row of `tasks/train_v3.csv` and of
  `data/outside/train_v3/train_v3.jsonl` with its image.
- **No deck change.** verl's trainer re-reads its dataloader when the list ends (v1 `trainer_base.py`,
  `_fetch_one_gen_batch`), and the deck's order is fixed, so the second pass is the first pass again. A deal's run
  folder is named by its own uid and step, so two deals of a task do not share a folder. The image prefetch already
  wraps around (`images.py`, `ahead`).
- verl ends a run at `total_epochs` (30), counted as steps // (tasks // groups a step): 125 steps an epoch here, so a
  60-step run is not cut.

### Smoke run (`relevant_smoke1`, 2026-11-13 13:09-13:22Z): passed

One step of 2 mixed groups on the local GPU (`topology=colocate_2gpu`, one GPU), task containers on revideo, the
10-task smoke pool, reward `strict`. Files: `runs/rl/relevant_smoke1/` (local only), log `runs/logs/relevant_smoke1.log`.

| task | kind | tries finished | solved | group |
|---|---|---|---|---|
| silx-kit__silx-4090 | V2 | 8 | 3 | mixed, trained |
| serge-sans-paille__beniget-80_pr | V1 PR row | 8 | 1 | mixed, trained |
| sqlfluff__sqlfluff-637_pr | V1 PR row | 5 | 2 | step was full before it ended |
| databricks__dbt-databricks-1008 | V2 | 8 | 0 | all fail |
| scikit-hep__hist-521 | V2 | 8 | 0 | all fail |

- 40 tries started on 5 tasks, 37 finished, 0 excluded, 0 cut by the Kaggle clock, no traceback. The 3 unfinished
  tries were in flight when the step filled; their containers were removed.
- The step trained 2 groups (16 tries): grad norm 0.074, step time 711 s, checkpoint saved.
- Each try got its row's text from the jsonl: the PR text for the `_pr` row (it differs from the issue row's), no note.
- A V1 PR row and a V2 task both went the whole way: image pull, harness, verifier, rows, trainer.
- After the run: the 10 pulled images removed, revideo back to 561 GB free and no container of ours.
- Not exercised live: the restart from the beginning (5 of the 10 tasks were enough for 2 mixed groups). It is
  covered by the test through verl's own fetch only.


## 11. The judged set: an Opus judge audits the first 1,000 and picks the rest (2026-11-14, on the user's go)

The user asked for another block of tasks close to Kaggle's, picked by an Opus judge for quality, with the harder
tasks included, and an audit of the first 1,000. The same day the user took three follow-ups (a second round of
judging, PR texts written for tasks that had an issue row only, every matching task kept) and asked for **one set
for every model**, since the plan is on-policy distillation. Result:

| file (under `training/verl_ext/pools/`) | tasks | repos | difficulty 1 / 2 / 3 / 4 / 5 | what it is |
|---|---|---|---|---|
| `outside_train_v3_pr_relevant_fair.txt` | 978 | 663 | 299 / 542 / 137 / 0 / 0 | block 1: the first 1,000 minus 22 unfair tasks |
| `outside_train_v3_pr_similar.txt` | 362 | 271 | 195 / 161 / 6 / 0 / 0 | fair, and the same kind of change as a Kaggle task |
| `outside_train_v3_pr_hard.txt` | 443 | 315 | 0 / 0 / 358 / 80 / 5 | fair; difficulty 3 with a fix over 200 tokens, and difficulty 4-5 |
| all three (`tasks=relevant_judged`) | 1,783 | 957 | 494 / 703 / 501 / 80 / 5 | the set |

| | block 1 | similar | hard | all |
|---|---|---|---|---|
| fix of 50 tokens or less / 51-200 / 201-1k / over 1k | 384 / 539 / 55 / 0 | 156 / 149 / 54 / 3 | 0 / 12 / 360 / 71 | 540 / 700 / 469 / 74 |
| bug fix / feature / enhancement / other | 679 / 124 / 86 / 89 | 276 / 28 / 40 / 18 | 272 / 118 / 35 / 18 | 1,227 / 270 / 161 / 125 |
| the judge calls it the same kind as a Kaggle task | 119 | 362 | 35 | 516 |
| PR text written for it (section 12) | 0 | 9 | 52 | 61 |
| V1 / V2 tasks | 727 / 251 | 266 / 96 | 332 / 111 | 1,325 / 458 |

- **One set.** A run takes all three files with `tasks=relevant_judged` (11.8). The first version of this section
  had an E4B set without the hard file and a 31B set with it; the user dropped that on 2026-11-14.
- **The similar part is 362**: 285 from the first round of judging, 68 from the second (11.7) and 9 with a written
  PR text (section 12). The plan was 600. About 1 candidate in 4 near a Kaggle task is the same kind of change,
  and far fewer further out; nothing was padded.
- **Every task has a PR text without a note**: its real one (1,722 tasks), or one written from the issue and its
  note when the task had an issue row only (61 tasks, section 12).
- A new task is not in block 1, and its repo gives at most 5 tasks to the new block. A repo can have 5 more in
  block 1, so 10 at most over the set.
- One row per judged task, with the judge's answers and why a task was kept or left out:
  `results/second_block_judge.csv` (3,861 rows).

### 11.1 Who was judged

| set | tasks | rule |
|---|---|---|
| similar | 1,251 | among the 50 nearest tasks of any of the 77 Kaggle tasks compared with (cosine, section 2.3's vectors) |
| hard | 537 | difficulty 3 with a fix over 200 tokens, and difficulty 4-5 |
| current | 1,000 | the first 1,000 (the audit) |
| similar2 | 1,000 | second round (11.7): the 1,000 closest of the 2,505 candidates that no Kaggle task listed |
| written | 73 | PR texts written for tasks of the sets above that have an issue row only (section 12) |

- **The 77 Kaggle tasks** are the fastapi (64), requests (12) and httpx (1) tasks of test_v4. The 42 rich tasks are
  test_v4's Kaggle holdout: they were not shown to the judge and nothing was picked for being close to them.
- A candidate is not in the first 1,000, is not from a repo related to Kaggle's, has a triage confidence that is not
  low, and is shown as its PR row without a note. A task without a PR row is shown as its issue row (105 tasks in
  the first round, 36 in the second).
- The similar candidates come from 3,756 such tasks that are not hard; 2,505 of them were on no Kaggle task's list
  and were not judged in the first round. The second round judged the 1,000 closest of them (11.7).

### 11.2 The judge

One Opus call per task (`claude-opus-5-5`, effort medium, no tools), prompt `training/judge/fair_match_prompt.md`,
runner `training/judge/run_fair_match.py`. Two yes/no questions, each with a line of evidence written first:

- **Fair**: would a developer who reads the text and the repository, and makes the code do what the text asks, pass
  the hidden tests? A `no` must quote the test line that needs the missing piece and name the gap: a name, exact
  text, extra behaviour, or a text that points nowhere.
- **Same kind of change**: for each Kaggle task shown, does one sentence describe both changes and still say
  something specific (what the code is there to do, and what has to change in it)? A shared topic, library or class
  of change is a `no`. A different library or mechanism is not a reason for `no`.

The judge sees the task text, the reference fix, the hidden tests and the Kaggle **texts**. It never sees a Kaggle
fix or test, and it has no repository. A task is shown its 3 nearest Kaggle tasks, then every other Kaggle task that
had it on its list, closest first, 10 at most (750 of the 1,251 similar candidates were shown 3; 75 were shown 10).

### 11.3 Calibration, three rounds before production

Checks fixed before the first round: tasks known to be fair are called fair; tasks known to be unfair are called
unfair; the candidates match Kaggle tasks at least 15 points more often than the first 1,000; 40 match answers read
by hand; 100 tasks judged twice.

- **Known fair**: tasks of the first 1,000 that a teacher model solved from the same text.
- **Known unfair**: 100 PR rows that carry a "Requirements:" note for a name the tests use, the fix introduces and
  the text lacks, shown without the note.

| round | wording | known fair called fair | known unfair called unfair | similar tasks with a match | gap to the first 1,000 on the 3 nearest |
|---|---|---|---|---|---|
| 1 | first | 93/100 | 96/100 | 14/60 (23%) | +14 points |
| 2 | fairness rule narrowed: a short text is not a gap | 99/100 | 93/100 | 10/60 (17%) | +7 |
| 3 | match rule reworded (the final prompt) | 98/100 | 95/100 | 17/60 (28%) | +13 |

- **Round 1 found the judge too strict on short texts**: its 7 misses were all "the text points nowhere" on texts
  like `Fix date parsing in the config loader`, which a teacher had solved. Round 2 fixed that.
- **Round 1 also found answers that changed between two reads**: of 15 pairs called a match in either read, 6 were
  a match in only one. The judge sometimes took a different library or protocol as a reason for `no`. Round 3's
  wording says it is not. On 200 candidates judged twice with the final prompt: 48 pairs a match in both reads, 9
  in one only; at task level 38 in both, 5 in one only. The fair answer changed on 0 of 100 tasks.
- **The 15-point rule failed in every round (+14, +7, +13) and in production (+8).** Measured cause: the first
  1,000 already sit almost as close to the Kaggle tasks as the candidates do (median cosine to the nearest Kaggle
  task 0.52 against 0.58), so they match almost as often. The rule assumed a gap that the data does not have. The
  judge was sent to production on the other checks.
- **Hand checks, blind (the reader does not see the judge's answer).** First sheet, 40 pairs, first wording: agree
  on 35; all 14 of the judge's matches are matches by hand; of its 26 `no`, 5 are a match by hand. Second sheet, 36
  pairs from 140 tasks no wording was tuned on, final prompt: agree on 33; of the judge's 18 matches, 17 are
  matches by hand; of its 18 `no`, 2 are a match by hand. The judge errs toward `no`: what it calls a match is one.
- **Cost**: round 1 cost $0.123 a task because 32 of 260 calls carried the account's connector tool list (64k
  tokens). `strict_mcp_config=True` in the runner removed it: $0.06 a task since.

Ten pairs from the second sheet, picked to show the border (the two reads are the judge's; cosine is between the
two task texts):

| training task | Kaggle task | read 1 / read 2 | by hand | cosine |
|---|---|---|---|---|
| picobox: keep an async function marker when `@pass_` is used | fastapi_14448: fix functools wraps and partial combined, async and regular | yes / yes | yes | 0.72 |
| pydicom: changed hash for `PersonName3` to behave as expected | fastapi_14372: make the result of `Depends()` and `Security()` hashable | yes / yes | yes | 0.56 |
| smbprotocol: show the low-level OS error on TCP connection errors | fastapi_14306: improve tracebacks by adding endpoint metadata | yes / yes | yes | 0.57 |
| gpxpy: correctly escape xml characters in extensions | fastapi_14986: refactor OpenAPI and Swagger UI escaping | yes / yes | yes | 0.60 |
| librosa: deprecate `set_fftlib` | fastapi_14964: deprecate `ORJSONResponse` and `UJSONResponse` | yes / yes | yes | 0.50 |
| webargs: add support for the `is_multiple` field attribute | fastapi_14356: fix parsing extra non-body parameter list | yes / no | yes | 0.62 |
| sqlglot: allow the `SELECT` keyword as a JSON path key | fastapi_14349: fix JSON Schema attributes named `$ref` | yes / no | yes | 0.56 |
| MasoniteFramework/core: fix uploading and redirecting (doubled slashes) | requests_7315: preserve leading slashes in `path_url` | yes / yes | no at first | 0.61 |
| mashumaro: fix JSON Schema for third-party types with a default | fastapi_13207: fix OpenAPI schema for computed fields | no / no | yes | 0.58 |
| tornado: return HTTP 400 on bad request lines | requests_7309: fix malformed value parsing for Content-Type | no / no | no | 0.58 |

### 11.4 Production (`prod1`, 2026-11-14 06:52-06:59Z)

2,788 tasks, one read each, 96 calls in parallel, no failed call, no answer missing or malformed. 300 answers were
carried over from round 3 (same prompt). Cost at API prices $167.65 ($0.06 a task); the weekly usage of the Claude
login went from 12% to 22%.

| set | tasks | fair | same kind as a Kaggle task | fair and same kind |
|---|---|---|---|---|
| similar | 1,251 | 1,235 (99%) | 295 (24%) | 290 |
| hard | 537 | 506 (94%) | 36 (7%) | 35 |
| current | 1,000 | 971 (97%) | 121 (12%) | 117 |

**A match follows closeness, steeply.** Share of tasks that are fair and match one of their 3 nearest Kaggle tasks,
by the cosine to the nearest one (similar and current together, 2,251 tasks):

| cosine to the nearest Kaggle task | under 0.45 | 0.45-0.50 | 0.50-0.55 | 0.55-0.60 | 0.60-0.65 | 0.65-0.70 | 0.70+ |
|---|---|---|---|---|---|---|---|
| tasks | 83 | 317 | 597 | 668 | 374 | 146 | 66 |
| fair and a match | 2% | 4% | 10% | 16% | 22% | 44% | 56% |

So the vectors find where the matches are, and the judge is needed to say which ones: even at 0.70+ only half are.

**What "unfair" means, checked against the teacher.** The judge has no repository and is told to answer `no` when
it finds a gap it cannot see filled. A teacher model had tried 1,042 of the judged tasks from the same text:

| the judge said | tasks the teacher tried | solved |
|---|---|---|
| fair | 1,006 | 740 (74%) |
| unfair | 36 | 14 (39%) |

- An unfair call halves the solve rate, so it carries signal. It is not proof: 14 of 36 were solved.
- **A task the teacher solved from the same text counts as fair**, whatever the judge says. That is the yardstick
  the judge was calibrated against. It applies to 7 tasks of the first 1,000, 3 similar candidates and 4 hard ones.
- The first 1,000 lose 22 tasks: the 29 called unfair minus those 7. The teacher had tried 6 of the 22 and solved
  none. Gaps named: exact text 8, a name 7, extra behaviour 5, text points nowhere 2.

### 11.5 The pick (`analysis/task_sampler/second_block_pick.py`)

Over the three judge runs (`prod1`, `prod2`, `prod_pr`):

| part | judged | kept | left out |
|---|---|---|---|
| block 1 | 1,000 | 978 | unfair 22 |
| similar | 2,263 | 362 | no match 1,864, unfair 24, issue text only 13 |
| hard | 598 | 443 | repo cap 65, issue text only 61, unfair 29 |

- The 74 tasks left out as "issue text only" got a written PR text (section 12). A written text is judged as a row
  of its own and counted in its task's part: 12 rows in similar, 61 in hard (the text of one task failed its check,
  12.4). So such a task is counted twice under "judged".
- **Similar**: fair, and a match with at least one Kaggle task shown. The Kaggle tasks take turns, each taking its
  closest matching task not yet taken. Every matching task is kept, with no limit per Kaggle task (the user's call
  on 2026-11-14), so the turns only decide which Kaggle task a task is filed under (`picked_for` in the csv).
- **Hard**: fair. The repo cap counts the similar part first, then hard tasks that also match a Kaggle task (35
  kept), then the rest in a seeded order over all hard candidates. Against the first pick of 402, the hard file
  gained the 52 written texts and 4 other tasks and lost 15 to the repo cap.
- "Fair" includes 11.4's teacher rule: a task the judge called unfair that a teacher solved from the same text. That
  holds for 7 tasks of block 1, 3 similar and 4 hard.
- **Spread over the Kaggle tasks is uneven.** 61 of the 77 have at least one kept similar task (fastapi 49 of 64,
  requests 12 of 12, httpx 0 of 1); the median Kaggle task has 4. requests_6629 (an exception that does not survive
  pickling) has 42, because fixes to pickling and serialization round trips are common in Python repos; next are
  fastapi_14479 with 25 and fastapi_14786 with 23. The 16 with none are mostly changes with no outside twin
  (`app.frontend(...)`, a docs fix, release automation, dropping `pydantic.v1`).
- **Tasks the judge calls the same kind as a Kaggle task, over the whole set: 516** (119 in block 1, 362 similar,
  35 hard).
- The new block is 805 tasks in 529 repos: 235 of the repos already have tasks in block 1, 294 are new.

### 11.6 Tasks with an issue row only

74 candidates pass the judge but exist only as issue text, which is not what Kaggle shows: 61 hard, 7 similar and 6
from the second round. The first version of this section left them out. On the user's go (2026-11-14) a PR text
was written for each: section 12. 61 of them are in the set.

### 11.7 The second round of judging (`prod2`, 2026-11-14 07:34-07:36Z)

The first round judged the 1,251 tasks that some Kaggle task had among its 50 nearest. 2,505 candidates of the
same pool (11.1: not hard, not in block 1) were on no such list. The second round judged the 1,000 closest of them,
each shown its 3 nearest Kaggle tasks: same prompt, 96 calls in parallel, no failed call, $52.77.

| cosine to the nearest Kaggle task | tasks | fair and a match | the first round's rate in that band (table in 11.4) |
|---|---|---|---|
| 0.50-0.55 | 791 | 52 (7%) | 10% |
| 0.55-0.60 | 206 | 21 (10%) | 16% |
| 0.60 and up | 3 | 0 | |
| all | 1,000 | 73 | |

- **73 came out, against about 110 expected** from the first round's rates. Measured difference between the two
  groups: at the same cosine, a first-round task was among some Kaggle task's 50 nearest, and a second-round task
  was not.
- Fair: 985 of 1,000 (98%). Of the 73, 6 are issue text (section 12) and 67 are in the set. One more is in by 11.4's
  teacher rule (the judge called it unfair, a teacher had solved it from the same text, and it matches a Kaggle
  task), so the round adds 68.
- **Not judged: the 1,505 tasks further out** (cosine under 0.50). The first round found 2% under 0.45 and 4% at
  0.45-0.50, and the second round came in at about two thirds of the first round's rates. That points to roughly 30
  to 60 more similar tasks for about $80. An estimate, not a measurement.
- Other sources, not measured: the 2,261 not-hard tasks whose PR row carries a note (a note is not what Kaggle
  shows), and a second read of the 1,864 non-matching candidates (in calibration 5 of 43 matching tasks matched in
  only one of two reads).

### 11.8 How a run uses the set

One config for every model: `training/verl_ext/config/tasks/relevant_judged.yaml`, taken with `tasks=relevant_judged`.

| key | value | what it does |
|---|---|---|
| `data.train_files` | the three pool files | 1,783 tasks |
| `ext.tasks.order` | `shuffle` | the three files as one list, shuffled once; after the last task the list starts again from its beginning (section 4) |
| `ext.tasks.outside_jsonl` | `data/outside/relevant_judged/relevant_judged.jsonl` | the set's own task file (12.5) |

- **Why one list.** With one set for every model there is no order of parts to keep: the similar and the hard tasks
  are spread over the whole deal. `ext.tasks.order=blocks` on the command line deals block 1 first (exactly as a run
  on block 1 alone), then the similar part, then the hard part.
- **The user's reason for one set** (2026-11-14): the plan is on-policy distillation, where a stronger model's
  token probabilities train the smaller one on every try, so a hard task is not a wasted deal. Not measured yet.
- **Under plain RL, for E4B.** By section 4's chances the first pass over the 1,783 tasks gives 342 to 606 mixed
  groups: block 1 232-414, similar 110-180, hard 0-12. A 60-step run needs 480. High case: reached at about deal
  1,410, inside the first pass. Low case: the first pass gives 342 and the run fills a quarter of the way into the
  second pass, at about deal 2,260. A quarter of the deals are hard tasks, which train E4B almost nothing this way.
- **Run length under plain RL**: about 63-93 h for 60 steps at the long run's cost per deal (section 4), against
  52-76 h for the first 1,000 alone. Not measured: what a deal of a hard task costs.
- **Code graphs.** 161 V2 tasks of the set have no code graph on disk (47 in block 1, 4 similar, 110 hard). The
  training agent (`agents/rl_start_e4b_pe05`) lists no code-graph tool, so a try runs the same with or without one
  (12.7 ran such a task). An agent that lists the search tool would not get it on those tasks.
- **A rented box** gets the set's files through `training/verl_ext/env/vast_setup.sh` with `POOL` (the three pool
  files) and `ROWS` (the task file) set; its header has the line. Not run with these values yet.
- `tasks=relevant_pr_1000` (section 10) is unchanged and still deals the first 1,000.

### 11.9 What to keep in mind

- **The 77 Kaggle tasks of test_v4 are now a softer test** (section 2.3): 516 training tasks were picked or marked
  for being the same kind of change as one of them. Their fixes and tests were never shown to the judge, and no
  task from their repos or related repos trains. The 42 rich tasks (holdout) and the 81 outside test tasks were not
  compared with, and are the cleaner read on a run trained on this set.
- **One read per task.** In calibration 5 of 43 matching tasks matched in only one of two reads, so about 1 in 8 of
  the 362 would not have matched on another read, and about as many non-matching candidates would have. Seen again
  with the written texts: 3 of the 12 tasks from the similar parts lost their match when judged on the new text.
  Each had matched one Kaggle task only.
- **The judge has no repository.** A fair answer is a reading of the text, the fix and the tests. The teacher
  check in 11.4 is the measure of how far that goes.
- **Not measured: whether training on tasks the judge calls similar raises the Kaggle score.** Section 2.3 found no
  link between closeness and gain in `e4b_long1`. This set is the way to test it.

### 11.10 Rebuild

```
S=analysis/task_sampler; J=runs/judge/fair_match; RUN="envs/judge/bin/python training/judge"
# round 1: who is judged and what the judge sees, the judge, the rates
uv run --no-project --with numpy python $S/second_block.py
$RUN/run_fair_match.py --run prod1 --concurrency 96 --inputs $J/inputs/similar.jsonl $J/inputs/hard.jsonl $J/inputs/current.jsonl
python3 training/judge/score_fair_match.py --run prod1
# round 2: the 1,000 closest tasks that no Kaggle task listed
uv run --no-project --with numpy python $S/second_block.py --only similar2 --more 1000
$RUN/run_fair_match.py --run prod2 --concurrency 96 --inputs $J/inputs/similar2.jsonl
# section 12: PR texts for the tasks with an issue row only, checked, then judged like any candidate
python3 $S/written_pr.py inputs --run prod1 prod2 --pr-texts <folder of fetched PR texts>
$RUN/run_pr_text.py --run w1 --stage write && $RUN/run_pr_text.py --run w1 --stage check
$RUN/run_pr_text.py --run w2 --stage write --keys-file <ids that failed> && $RUN/run_pr_text.py --run w2 --stage check --keys-file <same>
python3 $S/written_pr.py judge --texts w1 w2
$RUN/run_fair_match.py --run prod_pr --inputs $J/inputs/written.jsonl
# the pick, the written texts it kept, the set's task file
python3 $S/second_block_pick.py --run prod1 prod2 prod_pr --write
python3 $S/written_pr.py freeze
python3 $S/relevant_rows.py
```

The judge's inputs and answers are under `runs/judge/fair_match/` (local only; calibration rounds `cal1`, `cal2`,
`cal3` and their repeats, production `prod1`, `prod2`, `prod_pr`, each with the prompt it ran on). The writer's and
the checker's are under `runs/judge/pr_text/`. The teacher ledger (`results/teacher_traces.jsonl`) is local too; the
csv's `teacher_solved` column carries what the pick used from it. Tests: `training/verl_ext/tests/test_tasks.py`
(`test_judged_pools_are_the_judged_set`, `test_judged_rows_file_holds_every_task`,
`test_judged_config_deals_the_three_files_as_one_list`, `test_blocks_order_deals_each_pool_file_in_turn`). Full
suite on 2026-11-14 (`training/verl_ext/tests`): 607 passed, 29 skipped. That is 72 tests fewer than the run before
the change, because `test_compose.py` runs 73 cases per tasks config and two configs became one.

### 11.11 Smoke run of the first pick (`blocks_smoke1`, 2026-11-14 07:16-07:28Z): passed

One step of 2 mixed groups on the local GPU, task containers on revideo, 5 tasks of the three files in order
`blocks`, on the config of the first pick (`relevant_blocks_hard`, since replaced by `relevant_judged`).

| task | file | tries finished | solved | group |
|---|---|---|---|---|
| silx-kit__silx-4090 | block 1 | 8 | 4 | mixed, trained |
| fsspec__gcsfs-571 | similar | 8 | 2 | mixed, trained |
| daviddrysdale__python-phonenumbers-182_pr | similar | 8 | 0 | all fail |
| cloudpipe__cloudpickle-189 | hard | 8 | 0 | all fail |
| aio-libs__yarl-1026_pr | hard | 0 | | cut when the step closed |

The step trained 2 groups (16 tries): grad norm 0.094, step time 691 s, checkpoint saved. After the run and its
cleanup revideo had 561 GB free and no running container.


## 12. PR texts written for tasks that had an issue row only (2026-11-14, on the user's go)

Kaggle shows a pull request's title and description. 74 tasks that the judge called fair exist in `train_v3` only as
issue text. An Opus writer wrote a PR text for each, a checker and the fair + match judge passed 71 of them, and
61 are in the set (9 similar, 52 hard).

### 12.1 Who, and why they had no PR row

74 tasks: 61 hard candidates, 7 similar, 6 from the second round; 67 V1 and 7 V2. Why the earlier pipeline kept no
PR row for them (`data/outside/train_v2/decisions.tsv`, `training/judge/train_v2_freeze.py`):

| reason | tasks | in the set now |
|---|---|---|
| the real PR text was judged not solvable, and the fixer wrote no note for it | 22 | 18 |
| a note was written for the real PR text, and the blind leak check said that note gives the implementation away | 16 | 16 |
| no PR text on GitHub (the PR number returns 404) | 11 | 10 |
| a note was written for the real PR text and did not make it solvable | 10 | 6 |
| a V2 task that has issue text only | 7 | 6 |
| the earlier judge ran out of turns on the real PR text | 6 | 3 |
| an environment problem flagged on the real PR text | 2 | 2 |

- **Corrected on 2026-11-14**: the first version of 11.6 said for the second row that "the real PR text gives the
  fix away". The leak check was on the note written for the PR text, not on the PR text.
- **Those leaking notes are not in the written texts.** The writer never saw them. It saw the issue row's own note,
  a different note. The 16 leaking notes hold 156 backticked pieces (names, calls, strings); 80 of them are also in
  the written texts, each one through the issue, the issue row's note or the real PR text, and none from anywhere
  else.
- **Every issue-row note the writer used had passed the leak check.** All 54 were traced to the fixer run that wrote
  them (`fix2_all` 47, `v2_fix_issue` 6, `nohint_fix_gem38` 1); each has the Opus leak answer `no`.

### 12.2 The writer

One Opus call per task (`claude-opus-5-5`, effort medium, no tools), prompt `training/judge/pr_text_prompt.md`,
runner `training/judge/run_pr_text.py --stage write`. It is given three things and writes a title and a body:

- the issue, as its reporter wrote it;
- the issue row's "Requirements:" note, when it has one (54 of the 74);
- the real PR title and description from GitHub, when there is one (56 of the 74).

It never sees the fix or the tests. Its rules:

- Only facts from the three inputs. Nothing about how the change is implemented or why the old code failed, unless
  an input says so.
- **Every fact of the note goes in**, as part of what the change does, with the same names, signatures and exact
  strings, and not softened. The judge called these tasks fair on issue text plus note: the note is what the hidden
  tests need beyond the issue, so a text without it would not be fair.
- It reads as the author's description of a change: no "Requirements" heading, nothing about what tests check, no
  mention of the reporter.

### 12.3 The checker, and how it was tested

One Opus call per written text, prompt `training/judge/pr_text_check_prompt.md`, `run_pr_text.py --stage check`.
Three yes/no questions, each with a line of evidence written first:

| question | a text passes on |
|---|---|
| **added**: does the text state something about the code or the change that no source states or plainly implies? | no |
| **lost**: is a fact of the note missing, changed or made weaker? | no |
| **PR form**: does it read as its author's description of a change? | yes |

- **Trial on 10 tasks, read by hand next to their sources.** All 10 texts carried every fact of their note. Two had
  a slip: one gave a cause that no source gives, one spoke of "the reporter's example". The checker flagged both.
  The writer's prompt got two rules from it (nothing about how the change is implemented unless an input says it;
  no "the report"). The same 10 written again: 8 passed, 2 were flagged for an added fact. A third rule went in
  before the full run (say what the change does, not how the code does it); in the full run all 10 passed.
- **Planted errors.** A sentence about a made-up `strict` argument was put into every text: the checker answered
  added = yes on 10 of 10 in the trial and on 74 of 74 in the full run. A made-up requirement line was put into
  every note: lost = yes on 10 of 10 and on 74 of 74. Each time its evidence names the planted piece.
- **The same text read three times.** The 74 first-draw texts got three reads of "added" (two full checks, and the
  planted-requirement run, which leaves the text as it is): the same answer on 73. The one that changed (no, yes,
  no) got a second draw. "Lost" was no on all 74 in both full checks. With the planted `strict` sentence in the
  text, "lost" turned to yes on 4 texts, where that sentence makes a required behaviour optional.
- **A second look at "lost" without a model.** The notes hold 488 backticked pieces (names, calls, messages). All
  but 2 are in their text word for word. Both were read by hand: the same content in another form (a result shown
  inside a code comment; a full SQL line where the note shortens it with `...`).
- **One rule of the checker was changed after the first full check.** It failed 3 texts on PR form only for a line
  like `Adds a regression test`. Real PR texts say that. The rule now allows an author's own line about adding
  tests and still fails a text that says what tests check or rely on. All 74 were checked again with it: 70 passed,
  and the 4 that failed were all on an added fact. The writer's rule got the same wording before the second draw.

### 12.4 Result

| step | tasks |
|---|---|
| tasks with an issue row only | 74 |
| text written | 74 |
| passed the checker's three questions | 73 (70 on the first draw, 3 of the other 4 on a second draw) |
| judged by the fair + match judge, same prompt (`prod_pr`) | 73 |
| fair | 71 |
| in the set after the pick | 61: 9 similar, 52 hard |

- **The one text that failed twice** added the same sentence both times: that the fix keeps working with older
  scikit-learn versions, which no source says (`dirty-cat__dirty_cat-532`). That task stays out.
- **The 2 unfair ones**: the hidden tests need behaviour that none of the three sources states
  (`jackdewinter__pymarkdown-1246`, `movingpandas__movingpandas-447`).
- **Left out by the pick**: 7 over the repo cap, 3 that no longer match a Kaggle task (11.9), the 2 unfair.
- The 61 kept texts are 329 to 3,427 characters long, median 1,051.
- Cost at API prices: writer and checker $12.77 (438 calls with the trials and the planted-error tests), the judge
  $6.85 (73 calls).

### 12.5 Where the texts live

| what | where |
|---|---|
| the 61 texts (id, base_id, part, text) | `results/written_pr_texts.jsonl` |
| the set's task file, 1,783 rows | `data/outside/relevant_judged/relevant_judged.jsonl` (local only; `analysis/task_sampler/relevant_rows.py` builds it, same bytes each time, sha256 `68fbacff6b653e9f...`) |
| the judge's answers on them | `results/second_block_judge.csv`, set `written` |

- A written text's row is its task's issue row with five fields changed: the id is `<task>_pr`, the text is the
  written one, `text_form` is `pr`, `note` is `written`, `repaired` is true. The image, the fix and the tests are
  the task's own.
- **The frozen manifest is untouched.** The 61 rows are not in `tasks/train_v3.csv` or `train_v3.jsonl`; that is
  why the set has its own task file. Their labels (difficulty, fix size, type) are their issue row's.
- Every other row of the task file is `train_v3.jsonl`'s row, byte for byte.
- **One stored text differs from the text the judge read, by one e-mail address.** The issue of
  `pennersr__django-allauth-3447` shows an example sign-up link with a mail address in it, and the written text
  kept it. `written_pr.py freeze` replaces a mail address with `user@example.com`, since the file is public. The
  task's fix and tests do not use that address.

### 12.6 What to keep in mind

- **A written text says more than a typical real PR text.** It carries its note's facts (exact names, messages,
  signatures), since the task is not fair without them. Kaggle's texts carry no note. 44 of the 61 have a note
  folded in.
- **Opus wrote them, not the PR's author.** They read more alike than real PR texts do. They are 61 of 1,783 tasks.
- **The difficulty label is the issue row's**, set on issue text plus note. Other tasks' PR rows were labelled on
  their PR text.
- **No leak check was run on a written text as a whole.** Its parts are the issue, a note that passed the leak
  check, and the author's own PR text, which can describe the implementation, as a Kaggle text can.
- One draw and one check per text (two for 4). No teacher model has tried these texts.

### 12.7 Smoke run of the judged set (`judged_smoke1`, 2026-11-14 07:54-08:11Z): passed

One step of 2 mixed groups on the local GPU, task containers on revideo, `tasks=relevant_judged`, on a slice of 7
tasks of the three files: three written texts, a second-round task, a V2 hard task without a code graph, two tasks
of the earlier smoke run. Six were dealt before the step closed.

| task | what it is | tries finished | solved | group |
|---|---|---|---|---|
| LLNL__hatchet-294_pr | written text, similar | 8 | 1 | mixed, trained |
| cunybpl__isdparser-4_pr | written text, similar | 8 | 3 | mixed, trained |
| dchevell__flask-executor-45_pr | written text, hard | 8 | 0 | all fail |
| pytest-dev__pluggy-545 | V2 hard, no code graph | 8 | 0 | all fail |
| adamchainz__pip-lock-208_pr | second round, similar | 7 | 7 | cut when the step closed |
| silx-kit__silx-4090 | block 1 | 0 | | cut when the step closed |

- The step trained the 2 mixed groups (16 tries): grad norm 0.080, step time 733 s, checkpoint saved. No error line
  in the log.
- **The agent saw the written text.** All 24 task files of the three written tasks hold the written text under the
  id `<task>_pr`. The first model request of each of the three contains the text's title and its last line, and no
  "Requirements:" heading.
- E4B solved 2 of the 3 written tasks at least once (4 of 24 tries).
- The task without a code graph ran its 8 tries like any other.
- After the run revideo had 561 GB free, no running container and the same 6 images as before (the run removed its
  9 containers and its 7 pulled images).

## 13. The third round: every task left in the pool, and the notes worked into the PR texts (2026-11-14, on the user's go)

The user asked to judge what was left, to take in the tasks whose PR text needs its "Requirements:" note (hard
ones too), and to have each note worked into the PR text so that it reads as part of the description and not as a
list in a fixed place. The reason given: the competition staff say every Kaggle test task can be solved from its PR
text with no ambiguity. A training PR text that needs a note to be solvable is, with the note in it, that kind of text.

**This section replaces the set numbers of sections 11 and 12.** The set is 978 + 690 similar + 889 hard = 2,557.

### 13.1 Who was judged (`prod3`, 2026-11-14 08:41-08:56Z, 4,446 calls, 96 at a time, no limit pause, no retry)

| set | what | judged | fair | fair and same kind as a Kaggle task | cost |
|---|---|---|---|---|---|
| `similar3` | the tasks of the no-note pool left after round two (all under cosine 0.55 to their nearest Kaggle task) | 1,505 | 1,482 | 72 | $80.78 |
| `noted` | not-hard tasks whose PR row has a note, shown with the note | 2,261 | 2,243 | 284 | $149.31 |
| `noted_hard` | hard tasks whose PR row has a note, shown with the note | 680 | 651 | 45 | $66.50 |

- Same judge, same prompt (`86a115f0f4c81589`), same model and effort as rounds one and two. All 4,446 answered.
- Each Kaggle task lists its 50 nearest tasks of the `noted` pool, as it did for the first pool: 1,007 of the 2,261
  are on a list and are shown with every Kaggle task that listed them (475 see more than three). The others, and
  every `similar3` and `noted_hard` task, see their three nearest.
- **Every task of train_v3 that can be a candidate is now judged once.** Not candidates, as before: tasks of a repo
  related to Kaggle's, tasks with low triage confidence, tasks without a vector.
- **The judge against the yardstick** (a teacher model solved the task from the same text): `noted` 539 of 540
  called fair, `noted_hard` 146 of 148, `similar3` 359 of 364.
- The far tasks matched at 4.8% (72 of 1,505). Section 11.7 expected 2-4%.
- One `noted` task (`peterbe__hashin-74_pr`) has a text of 25,222 characters: the judge's input is cut at 20,000,
  so the judge did not see its note.
- 7 of the 72 `similar3` matches are tasks with an issue row only. Section 12's writer wrote a PR text for each
  (run `w3`); all 7 passed the checker and were judged fair, 6 still match a Kaggle task. Cost $0.90.

### 13.2 The note worked into the PR text

A with-note PR row is the author's PR text, then `Requirements:` and a list. Half of the author's texts are very
short: 1,503 of the 2,941 are under 200 characters (a title and `Fixes #12`); the median is 190.

**Writer** (`training/judge/pr_fold_prompt.md`, sha `3c0628ff64253373`; `run_pr_text.py --task fold`): it is given
the author's text and the note, never the fix or the tests. It keeps the author's title and text, and puts each
fact of the note where the text talks about the same thing, in the author's voice, as something the change does. No
block, no heading, no copied list. When the author's text is a line or two, it writes a few sentences of description.

**Checker** (`pr_fold_check_prompt.md`, sha `b52438e562822453`), four yes/no questions, evidence before each answer:

| question | a text passes with |
|---|---|
| `added`: does the text state a fact that neither source states | no |
| `lost`: is a fact of the note missing, changed or weaker | no |
| `kept`: is everything the author's text says still there | yes |
| `woven`: are the note's facts part of the description (not a block or list that follows the note line by line) | yes |

A text also fails when one of its lines is a "Requirements" heading (a script check; none had one).

**The checker was tested with planted errors** on the 40 trial texts before the run:

| planted | should answer | did, of 40 |
|---|---|---|
| a made-up sentence at the end of the text | `added` = yes | 40 |
| a made-up line in the note | `lost` = yes | 40 |
| the author's text with the note's list pasted under it | `woven` = no | 40 |

**Result**, all 2,941 with-note rows (not only the ones the pick keeps):

| draw | texts | passed | what failed |
|---|---|---|---|
| `f1` | 2,941 | 2,688 | `woven` 202, `added` 51, `kept` 9, `lost` 1 (a text can fail two) |
| `f2`, the 253 that failed | 253 | 82 | `woven` 152 of the 171 left |
| `f3`, the 171 left, with one more sentence in the request | 171 | 151 | |
| | | **2,921** | 20 have no text: `added` 15, `woven` 4, `kept` 2 |

- `f3`'s extra sentence (in its `run.json`): an earlier draft was turned down because the facts stood in a list
  that followed the note line by line; write them as sentences of the description, with no bullet list of the facts.
- In the 2,921 texts: the title is the author's in all; of the author's lines over 20 characters, the median text
  keeps 100% word for word; the median text grew by 241 characters; no text holds the note copied line for line.
- The notes hold 13,001 backticked pieces; 132 are not in their text word for word. For 106 every word of the piece
  is in the text (a name written without its class, a string given in a code block). The checker passed all of them.
- **A folded text is not judged again.** The judge read the author's text with the note; the checker says the
  folded text says the same. Section 12's written texts were judged again because they were new texts.

Example (`conan-io__conan-15185_pr`). The note:

```
- In `Profile.serialize()`, `tool_requires` must map each pattern to a list where each reference is converted using `repr(ref)`.
- In `conan list --format=compact`, package options must be displayed with the label `options:` rather than `options(diff):` when packages do not share common options.
```

The folded text (the author's lines are the first three, "To check with the team ..." and "Closes #15183"):

```
Fix serialization of tool_requires in `conan profile show --format=json`

Changelog: Bugfix: Fix serialization of tool_requires in `conan profile show --format=json`.
Docs: Omit

`Profile.serialize()` now maps each `tool_requires` pattern to a list of its references, with each reference converted using `repr(ref)`.

To check with the team if we want to fully serialize the reference, or if printing its str representation would be enough

Also, in `conan list --format=compact`, when packages do not share common options, their options are now shown under the label `options:` instead of `options(diff):`.

Closes #15183
```

**Where the texts live**: `results/folded_pr_texts.jsonl`, 2,921 rows `{id, base_id, set, text}`, 2.4 MB. 761 are in
the set; the other 2,160 are tasks the pick left out (no match, the repo limit, unfair), folded for later use.
An e-mail address in a text is replaced by `user@example.com` in 33 texts (authors' sign-off lines); in 2 texts
the address is test data that the task's note and tests use, and it stays.

### 13.3 The set after the third round

`second_block_pick.py --run prod1 prod2 prod_pr prod3 --write`. Same rules as 11.5. A with-note row is kept only with
a folded text.

| | block 1 | similar | hard | all |
|---|---|---|---|---|
| tasks | 978 | 690 | 889 | 2,557 |
| repos | 663 | 463 | 551 | 1,178 |
| difficulty 1 / 2 / 3 / 4 / 5 | 299 / 542 / 137 / 0 / 0 | 370 / 304 / 16 / 0 / 0 | 0 / 0 / 722 / 160 / 7 | 669 / 846 / 875 / 160 / 7 |
| fix <=50 / 51-200 / 201-1k / over 1k tokens | 384 / 539 / 55 / 0 | 246 / 294 / 141 / 9 | 1 / 15 / 648 / 225 | 631 / 848 / 844 / 234 |
| the judge says same kind as a Kaggle task | 119 | 690 | 73 | 882 |
| text: PR text as it is / note folded in / written | 978 / 0 / 0 | 409 / 266 / 15 | 352 / 495 / 42 | 1,739 / 761 / 57 |
| V1 / V2 | 727 / 251 | 492 / 198 | 544 / 345 | 1,763 / 794 |
| V2 tasks without a code graph on disk | 47 | 12 | 337 | 396 |

- **Where the new tasks came from.** Similar: first round 280, second round 67, far tasks 62, with-note 266,
  written 15. Hard: no-note 352, with-note 495, written 42.
- **Kaggle tasks with at least one similar task: 67 of 77** (fastapi 55 of 64, requests 12 of 12, httpx 0 of 1); it
  was 61. The median Kaggle task has 7. The count is uneven: `fastapi_14479` has 106, `requests_6629` 50,
  `fastapi_15588` 45.
- **The repo limit** (5 new tasks a repo) leaves out 287 fair tasks: 26 similar and 261 hard. No repo gives more
  than 10 tasks to the set.
- **59 tasks of the 1,783-task set are no longer in the set** (6 similar, 53 hard), all by the repo limit: a repo's
  five places go to its similar tasks first, and the hard part is drawn in a shuffled order, which more candidates
  change. No training run used the earlier set. Block 1 is unchanged.
- Written texts in the set: 57. It was 61: 10 gave their place to another task of their repo, and 6 of the 7 new ones are kept.
- Left out for other reasons: unfair 137 over all rounds (22 of them in the first 1,000), no folded text 12,
  no match 5,240.

**Files.** The three pool files and `results/second_block_judge.csv` (8,314 rows, one per judged task and round)
are rebuilt. `analysis/task_sampler/relevant_rows.py` writes the task file: a with-note row is its train_v3 row
with the folded text as `problem_statement` and `note: "folded"`, under the same id. 2,557 rows, sha256
`b1c61344082bd84e...`. `tasks=relevant_judged` is unchanged: it names the same three pool files.

**Tests** (`training/verl_ext/tests/test_tasks.py`): the pool files against the judge's table with the new counts;
every with-note row of the new block has a folded text; the task file holds the folded text and no row keeps
`note: note`; no changed text has a line that is a "Requirements" heading.

### 13.4 Cost

| | calls | at API prices |
|---|---|---|
| judge, `prod3` | 4,446 | $296.59 |
| fold-in: trial and the three checker tests | 200 | $4.43 |
| fold-in: three draws, write and check | 6,730 | $115.11 |
| 7 written texts, checked and judged | 21 | $0.90 |
| **third round** | | **$417.03** |
| all three rounds | | $657.07 |

Through the local Claude Code login. Weekly usage read 29% before the round and 49% after (09:10Z), limit 92%.
The quote before the round was about $220; the user then added the hard tasks and the fold-in of the tasks the pick
leaves out, and a hard task's judge call costs about twice a regular one.

### 13.5 What to keep in mind

- **The Kaggle part of test_v4 is softer again**: 882 training tasks are now marked as the same kind of change as
  one of its 77 tasks (it was 516). The 42 rich tasks and the 81 outside test tasks are the cleaner read.
- **A folded text says more than Kaggle's would have to**: it carries exact names and messages that a note added
  because the tests need them. That is the point of the note, and it is what "solvable from the text" asks for.
- **The author's text is kept as it is**, with PR-template checklists and remarks to reviewers. The no-note rows
  have those too.
- **Under plain RL the hard part still trains E4B little** (section 11.9). It is in the set for distillation and
  for larger models.
- **Rebuild.**

```
S=analysis/task_sampler; J=runs/judge/fair_match; RUN="envs/judge/bin/python training/judge"
uv run --no-project --with numpy python $S/second_block.py --only similar3 noted noted_hard
$RUN/run_fair_match.py --run prod3 --concurrency 96 --inputs $J/inputs/noted.jsonl $J/inputs/noted_hard.jsonl $J/inputs/similar3.jsonl
python3 $S/folded_pr.py inputs --run prod1 prod2 prod_pr prod3
$RUN/run_pr_text.py --task fold --run f1 --stage write --concurrency 64     # then --stage check
python3 $S/folded_pr.py texts --texts f1                                    # f2, f3: the failed keys, the same way
python3 $S/folded_pr.py freeze --texts f1 f2 f3
python3 $S/written_pr.py inputs --run prod1 prod2 prod3 --pr-texts <folder>  # the 7 new issue-only tasks: w3, then
python3 $S/written_pr.py judge --texts w1 w2 w3                              # the judge on written.jsonl (prod_pr)
python3 $S/second_block_pick.py --run prod1 prod2 prod_pr prod3 --write
python3 $S/written_pr.py freeze && python3 $S/relevant_rows.py
```

### 13.6 Smoke run of the set after the third round (`folded_smoke1`, 2026-11-14 09:10-09:26Z): passed

One step of 2 mixed groups on the local GPU, task containers on revideo, `tasks=relevant_judged`, on a slice of 7
tasks: four similar tasks and one hard task with a folded note, a PR text written in the third round, a far task of
the third round. Four were dealt before the step closed.

| task | what it is | tries finished | solved | group |
|---|---|---|---|---|
| shapely__shapely-1516_pr | folded note, similar | 8 | 2 | mixed, trained |
| Stewori__pytypes-37_pr | folded note, similar | 8 | 2 | mixed, trained |
| pimutils__todoman-170 | folded note, similar | 8 | 0 | all fail |
| Viatorus__quom-30_pr | folded note, hard | 5 | 0 | cut when the step closed |

- The step trained the 2 mixed groups (16 tries): grad norm 0.155, step time 728 s, checkpoint saved. No error line
  in the log.
- **The agent saw the folded text.** All 32 task files hold the folded text with `note: folded`, and the first model
  request of each try holds the text's last line and no `Requirements:` list.
- The written text and the far task of the slice were not dealt, so this run says nothing about them. Section
  12.7 ran written texts.
- revideo after the run: no running container, the same 6 images, 561 GB free.
- Full test suite after the rebuild (`training/verl_ext/tests`): 607 passed, 29 skipped.

