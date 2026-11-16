<!-- docs/test_v5.md contract
WHAT: the test set test_v5 (frozen 2026-11-16 on the user's go), the train lists that go with it, and what the SFT
and RL / OPD runs have to change. A snapshot of the freeze; later events go to journal_opd.md. Kaggle test tasks
appear only as counts. Numbers come from analysis/test_v5/ (build.py, freeze.py, what_predicts.py).
-->
# test_v5: a test set meant to read closer to the leaderboard

## Two labellers, and the refreeze (2026-11-16)
The first freeze (09:56Z) matched the outside lane to a Kaggle difficulty mix of 13% / 26% / 26% / 21% / 13%. That mix
came from an older labelling pass (`results/task_map/labels.jsonl`), not from the labeller of the outside and train
tasks (`training/judge/triage_prompt.md`). That labeller, run on the same 119 Kaggle tasks
(`runs/judge/triage_v2_cal`), gives 29% / 33% / 19% / 14% / 4%: about one level lower (71 tasks lower, 3 higher). The
first lane was 61% difficulty 3-5 against Kaggle's 38% on one scale. No run had scored it, so on the user's go the
lane was picked again on the one-scale mix and the set was frozen again at 12:58Z (88 of the 130 tasks are in both
lanes). Everything below is the second freeze. The Kaggle lane did not change.

## Why a new set
- Every submission scored a quarter to under half of its local number on the public leaderboard (base E4B + prompt:
  about 0.22 locally, 0.06 on the LB).
- Gemma 4's training data stops at January 2025 (Google's model card). 92 of the 119 Kaggle sample tasks are already
  dated after that, and base E4B solves them almost as often as the older ones. Task date is not what makes the LB hard.
- What moves base E4B's solve rate is the difficulty label (8 zero-adapter runs on test_v4, 14 tries a task):

| difficulty | Kaggle sample tasks | outside tasks |
|---|---|---|
| 1 | 43.1% | 57.1% |
| 2 | 17.4% | 17.1% |
| 3 | 14.6% | 4.0% |
| 4 | 11.8% | 8.6% |
| 5 | 0% (5 tasks) | 0% (3 tasks) |

- Both columns use the same labeller. The old outside lane was mostly difficulty 1-2; Kaggle's sample is 38% difficulty
  3-5 and 18% difficulty 4-5.

## What is in it (199 tasks)

| lane | tasks | what |
|---|---|---|
| outside (block O) | 130 in 121 repos | new; rules below |
| Kaggle (block K) | 69 | the 42 rich tasks (never shown to the judge that picked train tasks) + 27 others, at the difficulty mix of the Kaggle sample by the older labels |

Rules of the outside lane:
1. Dated 2025-02 or later (after the training cutoff).
2. Judged fair.
3. Not trained on: difficulty 1-2 tasks are in no run ledger at all; difficulty 3-5 tasks are in no RL or OPD run
   (38 of them were tried in data-collection runs; 13 of those have rows in some SFT training file).
4. At most 2 tasks a repo, only repos with at most 30 train tasks, less-known repos first (72% under 2k stars).
5. Kaggle's difficulty mix as far as the supply goes: 29% / 33% / 27% / 10% / 1% for difficulty 1 to 5 (Kaggle:
   29% / 33% / 19% / 14% / 4%). The pool has 13 difficulty 4 tasks and one difficulty 5 task; all are in, and
   difficulty 3 fills the rest of the hard share.
6. Inside each difficulty, Kaggle's share of small fixes (200 tokens or less): 97% / 77% / 60% / 8% against Kaggle's
   97% / 77% / 61% / 18% for difficulty 1 to 4. Vague texts that give no place are short: 16% / 17% / 15% at
   difficulty 2 / 3 / 4 against Kaggle's 26% / 61% / 59% (the pool has 15 such tasks; all are in).
7. Nothing was picked by how any model scored on it.

Text shown: PR text for 128 of 130 (39 of them with the note folded in or written, the same form as the train rows).
Base E4B on the 69 kept Kaggle tasks, from runs on hand: 22.9% (the same as on all 119). The outside lane has no
score yet.

## Files
- `tasks/test_v5.csv` (tracked): one row per task with block, repo, category, difficulty, text form, earlier use.
- `data/outside/test_v5/` (local): `test_v5_outside.{jsonl,ids,images}`, `test_v5_kaggle.{jsonl,ids}`, `FROZEN.json`.
- `tasks/test_v5_lists/` (tracked copies): `train_drop_repos.txt`, `kaggle_to_train.ids`, `hard_added.ids`.
- `data/outside/test_v5/train_drop.ids`: the 884 train_v3 rows (563 tasks) of the 121 test repos.
- `data/outside/test_v5/sft_drop.ids`: 187 tasks of those repos that have rows in some SFT training file.
- `data/outside/relevant_judged_v2/relevant_judged_v2.{jsonl,ids}`: the judged train set after the change.
- `data/outside/train_v4/` and `data/outside/train_small_v4/`: the two train sets, frozen 2026-11-16T13:21Z on the
  user's word, each with a `FROZEN.json` of file hashes (`analysis/train_cut/freeze.py`). The big set has 2,935 tasks
  in 1,220 repos (difficulty 641 / 984 / 1,092 / 191 / 12, plus 15 older rows kept as they were). The cut has 1,100
  of those tasks in 809 repos (330 / 385 / 225 / 148 / 12). Neither holds a test_v5 task or a task of a test repo.
  The 50 Kaggle tasks listed for train are not in; they stay a reserve. Tracked id lists:
  `tasks/test_v5_lists/train_v4.ids` and `train_small_v4.ids`.

## The train set after

| | tasks | difficulty 1 / 2 / 3 / 4 / 5 |
|---|---|---|
| judged set before | 2,557 | 26% / 33% / 34% / 6% / 0.3% |
| minus the 121 test repos | 2,373 | |
| plus 298 hard fair tasks (cap raised from 10 to 20 a repo) | 2,671 | 24% / 30% / 39% / 7% / 0.4% |
| plus the 50 Kaggle tasks sent to train | 2,721 | |

- Difficulty 4-5 goes from 167 to 198 tasks. Every fair difficulty 3-5 task of train_v3 with a ready text is now in,
  except 155 over the repo cap (113 of them in one repo, sqlglot) and 38 that need a PR text written first
  (`hard_over_cap.ids`, `hard_needs_text.tsv`). More very hard tasks have to come from sources outside train_v3.
- The user decided on 2026-11-16 to keep the train tasks marked "same kind" as a kept Kaggle test task.

## What each pipeline has to change
*Updated 2026-11-16 after the train sets were frozen: the train sets are now `train_v4` and `train_small_v4`, and
the 50 Kaggle tasks are a reserve, in neither set. Where this section says `relevant_judged_v2` plus the 50 Kaggle
tasks, read one of those two sets. The current picture is in [splits.md](splits.md).*

**SFT**
1. Train only on tasks of `relevant_judged_v2` and the 50 Kaggle tasks; no task of a repo in `train_drop_repos.txt`.
2. Before the next training build, drop the rows of the tasks in `sft_drop.ids` from the collected data
   (the E4B round-1 set loses 32 of 693 tasks).
3. Collect teacher tries on the 298 added hard tasks and the 50 Kaggle tasks.
4. Score on test_v5. It is also the dev set for now (user, 2026-11-16: no wait for runs on a separate dev set;
   one is built later if needed), so checkpoints are picked on it.

**RL and OPD**
1. Task pool: the ids of `relevant_judged_v2` plus the 50 Kaggle tasks; take the ids of `train_drop.ids` out of every
   pool and deck file.
2. The pool tests (`training/verl_ext/tests/test_tasks.py`) need the new counts.
3. Score on test_v5.

## Earlier runs against the new set
- **No RL or OPD run trained on a test_v5 task.** They did train on other tasks of the 121 test repos (E4B RL runs
  132 such tasks, OPD run 1 69, E2B runs 26), so their adapters keep a small repo advantage on the outside lane.
- **SFT:** the E4B round-1 and ab2 adapters trained on no test_v5 task (round 1: 25 to 32 tasks of test repos; ab2:
  7 to 13). Older E2B teacher sets hold up to 13 test tasks. Score these adapters without the
  tasks they trained on.
- **Scores on test_v4 stay valid as test_v4 scores** and do not compare with test_v5 scores. A Kaggle-lane score can be
  recomputed on the 69 kept tasks from any old ledger.
- **Once the 50 Kaggle tasks are trained on**, a new adapter can no longer be scored on test_v4's Kaggle lane.
- **Run 2026-11-16:** base E4B on both lanes (numbers in the last section). **Still to run:** base 31B.

## Checking the set against the leaderboard
**First score, 2026-11-16: base E4B with the submitted prompt (`agents/sub09_e4b_pe05`, LB 0.06), no adapter, 2 tries a
task, Kaggle clock** (run `v5_e4b_base_pe05`; `analysis/test_v5/score.py`, `results/test_v5_scores.csv`):

| lane | tasks | solved inside the clock | 90% interval | cut | tasks solved in both tries / one / none |
|---|---|---|---|---|---|
| Kaggle | 69 | 29 of 138 = 21.0% | 13.8 to 28.3% | 6 | 9 / 11 / 49 |
| outside | 130 | 41 of 260 = 15.8% | 11.5 to 20.4% | 3 | 10 / 21 / 99 |
| both | 199 | 70 of 398 = 17.6% | 13.8 to 21.4% | 9 | 19 / 32 / 148 |

Outside lane by difficulty level 1 to 5: 35.5% / 14.0% / 2.9% / 0% / 0% (27 of 76, 12 of 86, 2 of 70, 0 of 26, 0 of 2
tries). Weighted to Kaggle's level mix: 15.6%. Without the level 1 tasks: 14 of 184 = 7.6%. The Kaggle lane's levels
come from the older labeller and do not compare with these: 55.6% / 19.4% / 8.3% / 23.3% / 11.1%.

Read against the check below: the outside lane is 15.8%, above the 6-10% band named for it; the same bundle scored
0.06 on the public LB (58 tasks). It reads lower than the Kaggle lane (21.0%), and the two intervals overlap. Not run
yet: the 31B bundle.

- Without a new submission: run the two bundles whose LB score we know on test_v5 (E4B base + prompt, LB 0.06;
  31B + prompt, LB 0.10). The set does its job if E4B lands near 6-10% and 31B clearly above it.
- With a submission: the first adapter trained on the hard-enriched set, next to its test_v5 score. The public LB is
  58 tasks and one bundle varies by about 1.5 tasks, so only a move of 3 tasks or more can be read.
