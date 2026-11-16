<!-- docs/splits.md contract
WHAT: the short version of the current train / test split (frozen 2026-11-16). One page, plain words. The detail and
the reasons live in docs/test_v5.md and analysis/train_cut/README.md; update the numbers here only when a set is
frozen again. Kaggle test tasks appear only as counts.
-->
# The splits, in one page (frozen 2026-11-16)

There is one test set and two train sets. All three are frozen: each folder has a `FROZEN.json` with file hashes,
and the build scripts refuse to run again.

| set | what it is for | tasks | repos | folder |
|---|---|---|---|---|
| `test_v5` | scoring every model and prompt | 199 | 121 (outside part) | `data/outside/test_v5/` |
| `train_v4` | the big train set | 2,935 | 1,220 | `data/outside/train_v4/` |
| `train_small_v4` | the small train set, picked from the big one | 1,100 | 809 | `data/outside/train_small_v4/` |

Names: `train_v1` to `train_v3` are the older, unfiltered task pools and are not train sets to use now. Until
2026-11-16 the two sets here were called `relevant_judged_v3` (now `train_v4`) and `cut_v1` (now
`train_small_v4`); the journal uses the old names before that date. The small set carries the big set's number
because it is cut from it.

## Test: `test_v5`

- 130 outside tasks (public SWE-rebench pull requests, 121 repos) + 69 Kaggle sample tasks.
- The outside tasks were picked to look like Kaggle's: same difficulty mix, small fixes, short and often vague task
  texts, repos the model is unlikely to know well.
- Difficulty of the outside tasks, level 1 to 5: 38 / 43 / 35 / 13 / 1.
- First score (2026-11-16): base E4B with the submitted prompt, no adapter, solves 17.6% (70 of 398 tries): 21.0% on
  the Kaggle tasks, 15.8% on the outside tasks. The same bundle scored 0.06 on the leaderboard. Base 31B
  (leaderboard 0.10) is not run yet. Detail in [test_v5.md](test_v5.md), last section.

## Train: `train_v4` (big) and `train_small_v4` (small)

- Every task was judged fair: the text gives enough to pass the hidden tests.
- Difficulty, level 1 to 5:
  - big: 641 / 984 / 1,092 / 191 / 12 (plus 15 older rows with no level)
  - small: 330 / 385 / 225 / 148 / 12
- The small set is shaped like Kaggle: its difficulty mix is matched to Kaggle's, and it has at most 4 tasks of
  level 1 to 3 per repo. It keeps 148 of the big set's 191 level-4 tasks and all 12 level-5 tasks.
- Level 4 and 5 tasks are exempt from the 4-per-repo limit.
- The question the two sets answer: does a small Kaggle-shaped set train as well as, or better than, the big one?

## The rules that keep them apart

- No train task is a test task.
- No train task comes from a repo that has an outside test task.
- The 50 Kaggle sample tasks that are not in the test set are in neither train set. They are a reserve.

## What a training session has to do

1. Train only from `train_v4` or `train_small_v4`.
2. Remove old rows that are now test tasks or from test repos: `data/outside/test_v5/train_drop.ids` for RL and OPD
   task lists, `data/outside/test_v5/sft_drop.ids` for SFT data (187 tasks).
3. Score on `test_v5`. Do not use test_v4 or dev200 for new decisions.
   `test_v5` is also the dev set for now: checkpoints are picked on it. A separate dev set is built later if needed.
4. Never let test results shape a prompt or the train data.

## Where the lists are in git

`data/` is not in git. Tracked copies of the id lists are in `tasks/test_v5_lists/`:
`train_v4.ids`, `train_small_v4.ids`, `kaggle_to_train.ids` (the reserve) and `train_drop_repos.txt` (the test repos).
`tasks/test_v5.csv` has one row per test task.

More detail: [test_v5.md](test_v5.md) for the test set, `analysis/train_cut/README.md` for the train sets.
