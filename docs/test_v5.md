<!-- docs/test_v5.md contract
WHAT: the test set test_v5 (frozen 2026-11-16 on the user's go), the train lists that go with it, and what the SFT
and RL / OPD runs have to change. A snapshot of the freeze; later events go to journal_opd.md. Kaggle test tasks
appear only as counts. Numbers come from analysis/test_v5/ (build.py, freeze.py, what_predicts.py).
-->
# test_v5: a test set meant to read closer to the leaderboard

## Correction (2026-11-16): two labellers
The Kaggle difficulty mix used below (13% / 26% / 26% / 21% / 13%) comes from an older labelling pass
(`results/task_map/labels.jsonl`). The outside and train tasks were labelled by another labeller
(`training/judge/triage_prompt.md`). That labeller, run on the same 119 Kaggle tasks (`runs/judge/triage_v2_cal`),
gives 29% / 33% / 19% / 14% / 4%: about one level lower (71 tasks lower, 3 higher). So on one scale Kaggle is 38% at
difficulty 3-5 and 18% at 4-5, and the outside lane below (61% at 3-5) is harder than Kaggle by label, not equal to it.
The per-difficulty solve rates in the first table also use the older labels for the Kaggle column. Numbers:
`analysis/train_cut/difficulty_profile.py`. The lane has no score yet; its mix is open for a rebalance.

## Why a new set
- Every submission scored a quarter to under half of its local number on the public leaderboard (base E4B + prompt:
  about 0.22 locally, 0.06 on the LB).
- Gemma 4's training data stops at January 2025 (Google's model card). 92 of the 119 Kaggle sample tasks are already
  dated after that, and base E4B solves them almost as often as the older ones. Task date is not what makes the LB hard.
- What moves base E4B's solve rate is the difficulty label (8 zero-adapter runs on test_v4, 14 tries a task):

| difficulty | Kaggle sample tasks | outside tasks |
|---|---|---|
| 1 | 70.5% | 57.1% |
| 2 | 25.6% | 17.1% |
| 3 | 10.4% | 4.0% |
| 4 | 13.7% | 8.6% |
| 5 | 8.5% | 0% (3 tasks) |

- The old outside lane was mostly difficulty 1-2. Kaggle's sample is 61% difficulty 3-5.

## What is in it (199 tasks)

| lane | tasks | what |
|---|---|---|
| outside (block O) | 130 in 115 repos | new; rules below |
| Kaggle (block K) | 69 | the 42 rich tasks (never shown to the judge that picked train tasks) + 27 others, at Kaggle's own difficulty mix |

Rules of the outside lane:
1. Dated 2025-02 or later (after the training cutoff).
2. Judged fair.
3. Not trained on: difficulty 1-2 tasks are in no run ledger at all; difficulty 3-5 tasks are in no RL or OPD run
   (68 of them were tried in data-collection runs; 26 of those have rows in some SFT training file).
4. At most 2 tasks a repo, only repos with at most 30 train tasks, less-known repos first (68% under 2k stars).
5. Kaggle's difficulty mix as far as the supply goes: 13% / 26% / 50% / 10% / 1% for difficulty 1 to 5 (Kaggle:
   13% / 26% / 26% / 21% / 13%). Difficulty 4-5 is short because the pool has few such tasks.
6. Nothing was picked by how any model scored on it.

Text shown: PR text for 128 of 130 (53 of them with the note folded in, the same form as the train rows).
Base E4B on the 69 kept Kaggle tasks, from runs on hand: 22.9% (the same as on all 119). The outside lane has no
score yet.

## Files
- `tasks/test_v5.csv` (tracked): one row per task with block, repo, category, difficulty, text form, earlier use.
- `data/outside/test_v5/` (local): `test_v5_outside.{jsonl,ids,images}`, `test_v5_kaggle.{jsonl,ids}`, `FROZEN.json`.
- `tasks/test_v5_lists/` (tracked copies): `train_drop_repos.txt`, `kaggle_to_train.ids`, `hard_added.ids`.
- `data/outside/test_v5/train_drop.ids`: the 1,003 train_v3 rows (621 tasks) of the 115 test repos.
- `data/outside/test_v5/sft_drop.ids`: 220 tasks of those repos that have rows in some SFT training file.
- `data/outside/relevant_judged_v2/relevant_judged_v2.{jsonl,ids}`: the judged train set after the change.

## The train set after

| | tasks | difficulty 1 / 2 / 3 / 4 / 5 |
|---|---|---|
| judged set before | 2,557 | 26% / 33% / 34% / 6% / 0.3% |
| minus the 115 test repos | 2,316 | |
| plus 286 hard fair tasks (cap raised from 10 to 20 a repo) | 2,602 | 24% / 30% / 38% / 7% / 0.4% |
| plus the 50 Kaggle tasks sent to train | 2,652 | |

- Difficulty 4-5 goes from 167 to 194 tasks. Every fair difficulty 3-5 task of train_v3 with a ready text is now in,
  except 155 over the repo cap (113 of them in one repo, sqlglot) and 33 that need a PR text written first
  (`hard_over_cap.ids`, `hard_needs_text.tsv`). More very hard tasks have to come from sources outside train_v3.
- The user decided on 2026-11-16 to keep the train tasks marked "same kind" as a kept Kaggle test task.

## What each pipeline has to change
**SFT**
1. Train only on tasks of `relevant_judged_v2` and the 50 Kaggle tasks; no task of a repo in `train_drop_repos.txt`.
2. Before the next training build, drop the rows of the tasks in `sft_drop.ids` from the collected data
   (the E4B round-1 set loses 41 of 693 tasks).
3. Collect teacher tries on the 286 added hard tasks and the 50 Kaggle tasks.
4. Score on test_v5. Pick checkpoints on a dev set taken from the train side, not on test_v5.

**RL and OPD**
1. Task pool: the ids of `relevant_judged_v2` plus the 50 Kaggle tasks; take the ids of `train_drop.ids` out of every
   pool and deck file.
2. The pool tests (`training/verl_ext/tests/test_tasks.py`) need the new counts.
3. Score on test_v5.

## Earlier runs against the new set
- **No RL or OPD run trained on a test_v5 task.** They did train on other tasks of the 115 test repos (E4B RL runs
  158 such tasks, OPD run 1 84, E2B runs 41), so their adapters keep a small repo advantage on the outside lane.
- **SFT:** the E4B round-1 adapters trained on 3 test_v5 tasks (41 tasks of test repos); the ab2 adapters on none
  (8 to 16 tasks of test repos). Older E2B teacher sets hold up to 24 test tasks. Score these adapters without the
  tasks they trained on.
- **Scores on test_v4 stay valid as test_v4 scores** and do not compare with test_v5 scores. A Kaggle-lane score can be
  recomputed on the 69 kept tasks from any old ledger.
- **Once the 50 Kaggle tasks are trained on**, a new adapter can no longer be scored on test_v4's Kaggle lane.
- **Still to run:** base E4B and base 31B on the outside lane, for the first numbers and the check against the LB.

## Checking the set against the leaderboard
- Without a new submission: run the two bundles whose LB score we know on test_v5 (E4B base + prompt, LB 0.06;
  31B + prompt, LB 0.10). The set does its job if E4B lands near 6-10% and 31B clearly above it.
- With a submission: the first adapter trained on the hard-enriched set, next to its test_v5 score. The public LB is
  58 tasks and one bundle varies by about 1.5 tasks, so only a move of 3 tasks or more can be read.
