<!-- docs/train_set_relevant.md contract
WHAT: a proposal for a smaller RL train set made of the training tasks that look most like Kaggle's, to be dealt in
full in one run and grown later from the tasks left out. Asked for by the user on 2026-11-13 (filter by difficulty,
task type and maybe similarity; train on all of it; add from the left-out ones if needed). The pool file and its
config were built on 2026-11-13 on the user's go (section 10); no training run on it has been launched. Numbers come from analysis/task_sampler/relevant_evidence.py and relevant_set.py (commands in section 9).
On 2026-11-14 an Opus judge audited the 1,000 and picked a second block (section 11: 978 + 285 similar + 402 hard;
commands in 11.10).
Update in place and date the change. Related: docs/task_sampler.md (the deck), and the similarity pool idea parked
on 2026-11-06 (docs/kaggle_sim_pool.md, the main session's page, local and not committed as of 2026-11-13).
-->
# A Kaggle-shaped train set for the next RL run

Last updated 2026-11-14. Status: **first 1,000 built (section 10); audited and extended by an Opus judge to 978 +
285 similar + 402 hard tasks, in blocks (section 11); no training run launched.**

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


## 11. The second block: an Opus judge picks it (2026-11-14, on the user's go)

The user asked for another block of tasks close to Kaggle's, picked by an Opus judge for quality, with the harder
tasks included for 31B runs, and an audit of the first 1,000. Result:

| file (under `training/verl_ext/pools/`) | tasks | repos | difficulty 1 / 2 / 3 / 4 / 5 | what it is |
|---|---|---|---|---|
| `outside_train_v3_pr_relevant_fair.txt` | 978 | 663 | 299 / 542 / 137 / 0 / 0 | block 1: the first 1,000 minus 22 unfair tasks |
| `outside_train_v3_pr_similar.txt` | 285 | 218 | 151 / 129 / 5 / 0 / 0 | fair, and the same kind of change as a Kaggle task |
| `outside_train_v3_pr_hard.txt` | 402 | 289 | 0 / 0 / 332 / 65 / 5 | fair; difficulty 3 with a fix over 200 tokens, and difficulty 4-5 |

- **E4B runs** take the first two files: 1,263 tasks (`tasks=relevant_blocks`). **31B runs** take all three: 1,665
  tasks in 908 repos (`tasks=relevant_blocks_hard`). E4B has not solved a task of the hard kind (section 6).
- **The similar part is 285, not the 600 planned.** About 1 candidate in 4 is the same kind of change as a Kaggle
  task; nothing was padded. Section 11.7 says what more judging would add.
- Every new task is a PR-text row without a note, is not in block 1, and its repo gives at most 5 tasks to the new
  block (a repo can have 5 more in block 1).
- One row per judged task, with the judge's answers and why a task was kept or left out:
  `results/second_block_judge.csv` (2,788 rows).

### 11.1 Who was judged

| set | tasks | rule |
|---|---|---|
| similar | 1,251 | among the 50 nearest tasks of any of the 77 Kaggle tasks compared with (cosine, section 2.3's vectors) |
| hard | 537 | difficulty 3 with a fix over 200 tokens, and difficulty 4-5 |
| current | 1,000 | the first 1,000 (the audit) |

- **The 77 Kaggle tasks** are the fastapi (64), requests (12) and httpx (1) tasks of test_v4. The 42 rich tasks are
  test_v4's Kaggle holdout: they were not shown to the judge and nothing was picked for being close to them.
- A candidate is not in the first 1,000, is not from a repo related to Kaggle's, has a triage confidence that is not
  low, and is shown as its PR row without a note. A task without a PR row is shown as its issue row (105 tasks).
- The similar candidates come from 3,756 such tasks that are not hard; 2,505 of them were on no Kaggle task's list
  and were not judged.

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

| part | judged | kept | left out |
|---|---|---|---|
| block 1 | 1,000 | 978 | unfair 22 |
| similar | 1,251 | 285 | no match 946, unfair 13, no PR row 7 |
| hard | 537 | 402 | no PR row 61, repo cap 47, unfair 27 |

- **Similar**: fair, and a match with at least one Kaggle task shown. The Kaggle tasks take turns, each taking its
  closest matching task not yet taken; with fewer matches than the 600 planned, every matching task is kept and the
  turns only decide which Kaggle task a task is filed under (`picked_for` in the csv).
- **Hard**: fair. The repo cap counts the similar part first, then hard tasks that also match a Kaggle task (34
  kept), then the rest in a seeded order.
- **Spread over the Kaggle tasks is uneven.** 60 of the 77 have at least one kept similar task (fastapi 48 of 64,
  requests 12 of 12, httpx 0 of 1); the median Kaggle task has 4. One has 33: requests_6629 (an exception that does
  not survive pickling), because fixes to pickling and serialization round trips are common in Python repos. The 17
  with none are mostly changes with no outside twin (`app.frontend(...)`, a docs fix, release automation, dropping
  `pydantic.v1`).
- **Tasks the judge calls the same kind as a Kaggle task, over the whole set: 438** (119 in block 1, 285 similar,
  34 hard).
- 218 of the new block's 463 repos already have tasks in block 1; 245 are new.

### 11.6 Not in yet: 68 tasks without a PR row

7 similar and 61 hard candidates pass the judge but exist only as issue text, which is not what Kaggle shows. Why
they have no PR row (`data/outside/train_v2/decisions.tsv`):

| reason | similar | hard |
|---|---|---|
| the real PR text was judged not solvable, and no note fixed it | 1 | 30 |
| the real PR text gives the fix away | 0 | 15 |
| the earlier judge ran out of turns on it | 2 | 4 |
| no PR text on GitHub, or a V2 task without one | 3 | 11 |
| an environment problem on the PR text | 1 | 1 |

A PR text would have to be written for them (the real one was rejected or is missing), judged again for fairness,
and added as new rows next to the frozen `train_v3.jsonl`. Not done; it needs the user's go on how such a text is
written.

### 11.7 Getting more similar tasks

From the table in 11.4, applied to the 2,505 tasks of the same pool that were not judged (each would be shown its 3
nearest Kaggle tasks):

| judge, closest first | expected new similar tasks | cost at API prices |
|---|---|---|
| the 500 closest (cosine down to 0.53) | about 60 | $28 |
| the 1,000 closest (down to 0.50) | about 110 | $55 |
| all 2,505 | about 170 | $138 |

- Even all of them would bring the similar part to about 455, under the 600 planned. This pool (PR text, no note,
  not hard, not in block 1) does not hold 600 such tasks at the judge's bar.
- Other sources, not measured: the 2,261 not-hard tasks whose PR row carries a note (a note is not what Kaggle
  shows), and a second read of the 946 non-matching candidates (in calibration 5 of 43 matching tasks matched in
  only one of two reads).

### 11.8 How a run uses the blocks

| config (`training/verl_ext/config/tasks/`) | files | tasks | for |
|---|---|---|---|
| `relevant_blocks.yaml` | block 1, similar | 1,263 | E4B |
| `relevant_blocks_hard.yaml` | block 1, similar, hard | 1,665 | 31B |

- Order `blocks` (`training/verl_ext/deck.py`, `deck_order`): each file is shuffled on its own and the files are
  dealt one after the other. Block 1 is dealt exactly as a run on block 1 alone, so the first 978 deals compare with
  such a run; then come the similar tasks, then the hard ones. After the last task the list starts again from its
  beginning (section 4).
- **A 60-step E4B run reaches the similar part.** It needs 480 trained (mixed) groups. With section 4's chances,
  block 1 gives 232 to 414 of them, so the similar part starts at about step 29 (low case) to 52 (high case). The
  similar part gives 86 to 141 more: 30-50% of its tasks against 24-42% in block 1, because it has more
  difficulty-1 tasks. Low case: all 1,263 tasks are dealt by step 40 and the list starts again from its beginning.
  High case: the run ends about 132 tasks into the similar part.
- **The hard part is in the 31B config only.** By the same chances it gives E4B 0 to 11 mixed groups of 402. No
  31B mixed chance is measured on training tasks yet.
- `tasks=relevant_pr_1000` (section 10) is unchanged and still deals the first 1,000.

### 11.9 What to keep in mind

- **The 77 Kaggle tasks of test_v4 are now a softer test** (section 2.3): 438 training tasks were picked or marked
  for being the same kind of change as one of them. Their fixes and tests were never shown to the judge, and no
  task from their repos or related repos trains. The 42 rich tasks (holdout) and the 81 outside test tasks were not
  compared with, and are the cleaner read on a run trained on this set.
- **One read per task.** In calibration 5 of 43 matching tasks matched in only one of two reads, so about 1 in 8 of
  the 285 would not have matched on another read, and about as many non-matching candidates would have.
- **The judge has no repository.** A fair answer is a reading of the text, the fix and the tests. The teacher
  check in 11.4 is the measure of how far that goes.
- **Not measured: whether training on tasks the judge calls similar raises the Kaggle score.** Section 2.3 found no
  link between closeness and gain in `e4b_long1`. This set is the way to test it.

### 11.10 Rebuild

```
uv run --no-project --with numpy python analysis/task_sampler/second_block.py      # who is judged, what the judge sees
envs/judge/bin/python training/judge/run_fair_match.py --run prod1 --concurrency 96 \
    --inputs runs/judge/fair_match/inputs/similar.jsonl runs/judge/fair_match/inputs/hard.jsonl runs/judge/fair_match/inputs/current.jsonl
python3 training/judge/score_fair_match.py --run prod1                            # rates, checks, the cosine table
python3 analysis/task_sampler/second_block_pick.py --run prod1 --write            # the three pool files and the csv
```

The judge's inputs and answers are under `runs/judge/fair_match/` (local only; calibration rounds `cal1`, `cal2`,
`cal3` and their repeats, production `prod1`, each with the prompt it ran on). The teacher ledger
(`results/teacher_traces.jsonl`) is local too; the csv's `teacher_solved` column carries what the pick used from it.
Tests: `training/verl_ext/tests/test_tasks.py` (`test_block_pools_are_the_judged_set`,
`test_blocks_config_deals_block_1_first_and_as_alone`, `test_blocks_order_deals_each_pool_file_in_turn`).
