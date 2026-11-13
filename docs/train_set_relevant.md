<!-- docs/train_set_relevant.md contract
WHAT: a proposal for a smaller RL train set made of the training tasks that look most like Kaggle's, to be dealt in
full in one run and grown later from the tasks left out. Asked for by the user on 2026-11-13 (filter by difficulty,
task type and maybe similarity; train on all of it; add from the left-out ones if needed). The pool file and its
config were built on 2026-11-13 on the user's go (section 10); no training run on it has been launched. Numbers come from analysis/task_sampler/relevant_evidence.py and relevant_set.py (commands in section 9).
Update in place and date the change. Related: docs/task_sampler.md (the deck), and the similarity pool idea parked
on 2026-11-06 (docs/kaggle_sim_pool.md, the main session's page, local and not committed as of 2026-11-13).
-->
# A Kaggle-shaped train set for the next RL run

Last updated 2026-11-13. Status: **pool file and config built (section 10); no training run launched.**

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

