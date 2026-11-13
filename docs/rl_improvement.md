<!-- docs/rl_improvement.md contract
WHAT: the working notes on improving and debugging our RL runs, starting from the E4B long run `e4b_long1`
(2026-11-11 to 2026-11-13): what the run showed, the checks done, the changes proposed for the next run and the
status of each (agreed / proposed / done / dropped). Simple words, numbers with their source. Update in place when a
decision or a number changes, and date the update. The full measurements live in async_rl.md phase 7; the journal
stays the event history.
-->
# Improving and debugging the RL runs

Last updated 2026-11-13.

## 1. What the long run showed

Run `e4b_long1`: Gemma 4 E4B with a LoRA adapter, 60 steps, 8 task groups x 8 tries a step, start adapter
`agents/rl_start_e4b_pe05` (the sub09 prompt), pool `outside_train_v3_v1_l12` (4,885 tasks, difficulty 1-2), reward 1
if the task is solved inside the 330 s Kaggle clock. The comparator is sub09, our best E4B submission (LB 0.06).

Test probes (test_v4, 200 tasks x 2 tries; a monitor only, no checkpoint was picked by them; step 60 is the final
adapter, tested after the run):

| adapter | Kaggle tasks | outside tasks | both |
|---|---|---|---|
| sub09 (step 0) | 55/236 | 25/164 | 80/400 |
| step 10 | 43/238 | 23/162 | 66/400 |
| step 20 | 45/238 | 28/162 | 73/400 |
| step 30 | 53/238 | 26/162 | 79/400 |
| step 40 | 48/238 | 31/162 | 79/400 |
| step 50 | 41/238 | 23/162 | 64/400 |
| step 60 (final) | 44/238 | 30/162 | 74/400 |

- Step 50 against sub09, paired: both halves -4.0 points [-7.2, -1.0], P(step 50 better) = 0.01. Against step 40:
  -3.8 [-7.2, -0.5].
- Step 60 (the final adapter) against sub09, paired: Kaggle tasks -4.6 points [-8.8, -0.8], P(better) = 0.02 (8
  tasks better, 18 worse); outside tasks +3.1 [-1.9, +8.0], P = 0.83; both -1.5 [-4.5, +1.5]. Against step 50: both
  +2.5 [-0.2, +5.5], P = 0.92. So the run made the model a little better on tasks like its training tasks and worse
  on the Kaggle tasks; no checkpoint beats sub09 there, and sub09 stays the E4B submission. (90% intervals, paired
  bootstrap over tasks.)
- The training tries do not show the drop: solved per 5 steps stays 22-33% (25% on steps 57-60), clock cuts ~5%.
- The behaviour drifted. Per test try, sub09 to step 50: tool calls 16.5 to 29.9, read_file 6.9 to 13.7, grep 1.9 to
  6.3, edits 3.3 to 3.7, first edit at call 7.8 to 14.9, the same call repeated 1.3 to 4.2 times, tries ended by the
  clock 10 to 32. The extra calls are searching and reading, not editing.
- Trainer health is clean: rollout-correction KL 0.0004-0.001 a step, ESS 0.999, lag 0-1, grad norm 0.04-0.06.
  Policy entropy was not logged.
- Nudges and the thinking cap are not the problem: nudged tries fell from 28% (steps 16-20) to 2-4% after step 30,
  tries with a thinking penalty ~1%.

Reading: the model learned to take more search and read calls. On the training pool that costs little; on the test
tasks it costs solves and clock time. The run had no held-out signal steering it, so nothing pushed back.

## 2. Checks done

| check | result | source |
|---|---|---|
| Trainer / vLLM mismatch, staleness | clean (numbers above) | async_rl.md phase 7 |
| Token-in token-out (rows built from the sampled ids) | already handled by `rows.py` / `proxy.py` | async_rl.md phase 7 |
| Empty or test-only "solves" | 0 of 2,072 solved tries empty, test-only, or under 200 chars | async_rl.md phase 7 |
| One-test tasks solved by off-target patches | no sign of it (table below) | `analysis/weak_test_recheck.py` |
| What the extra tool calls are | searching and reading; first edit twice as late | async_rl.md phase 7 |
| Pool mix | most tasks give no signal (table below) | the run's try ledgers |

One-test recheck (2026-11-13, all 60 steps, 7,961 scored tries). A task checked by one FAIL_TO_PASS test is solved
more often, so we asked whether those passing patches miss the real fix (the task's gold patch):

| FAIL_TO_PASS tests | scored tries | solved | solved patches that edit a gold file | edit only other files | median lines, model / gold | median gold files |
|---|---|---|---|---|---|---|
| 1 | 4,840 | 31% | 97% | 3% | 4 / 9 | 1 |
| 2-3 | 1,911 | 25% | 99% | 1% | 5 / 12 | 1 |
| 4-10 | 871 | 20% | 98% | 2% | 8 / 14 | 2 |
| >10 | 339 | 18% | 97% | 3% | 7 / 13 | 3 |

The one-test tasks are smaller fixes, and their passing patches hit the gold files as often as the others. This
compares files touched; it does not prove each patch is a complete fix (that needs held-out tests).

Pool mix (934 tasks with 8 tries, through step 56). A group trains only when its 8 tries are mixed:

| difficulty | tasks | mixed | all fail | all pass |
|---|---|---|---|---|
| 1 | 413 | 293 (71%) | 74 | 46 |
| 2 | 521 | 166 (32%) | 348 | 7 |

So 475 of 934 tasks dealt gave no training signal. A step took 47.8 minutes on average, 36.2 of them generation
(waiting for mixed groups) and 11.4 the update (`metrics_*.jsonl`, all 60 steps; corrected 2026-11-13, an earlier
line here said ~24 of ~34).

## 3. Diagnostics still to run

1. **Did the run get better on its own training tasks? No (answered 2026-11-13 from the ledgers, no GPU).** The deck
   deals fresh tasks from one shuffled pool, so each third of the run is a fresh sample of the same task mix.
   Scored tries (strict), by third of the run (steps 1-20 / 21-40 / 41-60):

   | | solved | tool calls per try | clock cuts |
   |---|---|---|---|
   | all | 27.2% / 27.4% / 28.4% (each +-1.8) | 16.2 / 22.1 / 24.7 | 3.6% / 6.0% / 5.5% |
   | difficulty 1 | 46.3% / 49.9% / 48.2% | 14.5 / 18.5 / 22.0 | 1.2% / 2.6% / 3.5% |
   | difficulty 2 | 11.5% / 10.3% / 12.7% | 17.6 / 24.8 / 26.9 | 5.6% / 8.6% / 7.0% |

   Source: the run's try ledgers via `analysis/task_sampler/load_tries.py`, difficulty from `tasks/train_v3.csv`.
   So the policy did not get better on training-like tasks either; it only changed how it works (more calls). The
   fixed probe on the exact tasks it trained on would now measure memorising only; dropped unless that question
   comes up.
2. **Held-out-test recheck (not planned yet).** Run solved patches against tests the task does not ship. Only worth
   doing if the file-overlap check above stops being convincing.

## 4. Changes for the next run

| # | change | why | status |
|---|---|---|---|
| 1 | 32 task groups a step instead of 8 (8 tries each) | 8 groups is a noisy update; the drift may be noise followed for 60 steps | proposed, user's call |
| 2 | A cost on tool calls | the drift is more calls | dropped to "only if needed" after the user's objection (2026-11-13); the narrow option is a small cost on exact repeated calls |
| 3 | Pool: keep difficulty 1 and 2, drop the 475 tasks known all-pass or all-fail, favour the 166 difficulty-2 tasks known mixed | less waiting for mixed groups, tasks nearer test difficulty | proposed, user's call (the pool on file, `training/verl_ext/pools/outside_train_v3_d1.txt`, is difficulty 1 only). The sampler study (2026-11-13) finds dropping the uniform tasks alone saves ~7%; dealing known-mixed tasks first saves ~45%: see `docs/task_sampler.md` |
| 4 | A ~60-task dev set carved out of training, scored on a cadence, used to pick the checkpoint; log policy entropy | the run had no held-out signal; test_v4 stays a monitor | agreed by the user (2026-11-13); on hold, not to be built for now (user, 2026-11-13) |
| 5 | Graded-at-cut reward (`ext.reward.outcome: at_cut`) | Kaggle tests the patch on disk when a task times out; our strict rule scored every cut try 0 | user's go 2026-11-13; built and tested (section 5) |

Task sampler: the class-mix idea and the other sampler changes are in `docs/task_sampler.md` (proposals, 2026-11-13).

Smaller open items:
- Thinking-cap values: the run used run 9's (0.2 at 4,096 tokens, ramp from 3,280, try max 0.5). v9h's harsher ones
  (0.3, ramp from 2,048, try max 0.6) are an option.
- Hardware for later runs: the user's idea is 4x RTX 5090 for generation plus an H100 for the trainer, Docker on
  revideo or EC2.
- Run the end-of-run test on the rented box, after one check that box and local serving give the same score on the
  same adapter. A local test of 400 tries takes ~4.5 h on one 5090.
- Probes stay at 32 sandboxes at once: at 64 the repo uploads through the one ssh tunnel to revideo never finished
  (2026-11-13, 20 minutes with the GPU idle).

## 5. Graded-at-cut reward (built 2026-11-13)

What Kaggle does: when a task hits its time cap, the harness takes the submitted patch, else the edits on disk, and
tests them (swegemma `agent_runner.py`, `evaluate.py`). Our clock stops a try through that same path, so the try's
`resolved` already is that verdict; the strict rule threw it away.

What changed:
- `kits/swe-agent/run/kaggle_clock.py`: every ledger row carries `resolved_at_cut` (resolved, and either not cut or
  the cut did stop the try). `resolved_kaggle` is unchanged.
- `training/rl/reward.py`: `classify(row, outcome)`, `outcome` = `strict` (default, as before) or `at_cut` (a cut try
  whose patch passes is reward 1, kind `cut_solved`). Old rows without the field derive the same value.
- `training/verl_ext`: the run file's `ext.reward.outcome` reaches the reward through `rows.Rules`. A group's
  "mixed" test reads the same reward, so it follows the mode with no extra setting.
- `training/verl_ext/make_pool.py --outcome at_cut` builds the pool with the same rule. It defaults to strict, so an
  at_cut run must pass it.
- Evals print both counts (`solved_in_clock`, `solved_at_cut`). The old sync loop (`training/rl/loop.py`) trains
  strict only.

Replay on the recorded tries of `e4b_long1` (no GPU): 7,985 tries, 401 cut, exactly 10 change (all cut tries whose
patch passed), solved 2,201 to 2,211. Of 977 tasks with 8 or more tries, 2 go from mixed to all-pass and 2 from
all-fail to mixed. The effect is small for E4B at 330 s; for 31B it is large (43 of 156 cut tries pass at the cut,
72 to 115 solved).

Review (an independent Opus pass on the diff): no correctness bug; strict scores as before; in both lanes the patch
tested is the one that existed at the cut, because the clock refuses every edit after it.

What to watch when it is on: under strict, every cut is 0, which pushes the policy to finish inside the clock. Under
at_cut a try with a passing edit on disk loses nothing by running to the cap. Kaggle's 12 h limit covers all tasks
together and an overrun scores nothing, so track the cut rate and the mean Kaggle-seconds per try every step (the
dev set of change 4 is the place).

Smoke run on the rented box (`atcut_smoke1`, 2026-11-13 06:26-06:53Z, one step, 4 groups x 8 tries, 24 tasks the
model mostly solves, clock lowered to 120 s so cuts happen; copies in `runs/rl/atcut_smoke1_box/`): passed.
- 72 tries ran, 0 excluded, no traceback; the step trained 4 groups (32 tries, 1 group evicted), grad norm 0.069,
  step time 981 s, checkpoint saved, the 24 pulled images removed.
- 30 tries were cut: 11 had a passing patch and each reached the trainer with reward 1.0 and solved true; the 19
  failing ones got 0, or -0.2 where the thinking penalty applied.
- The 32 trained tries hold 5 cut-and-solved tries. One trained group (dask__dask-11541: 2 cut-and-solved, 6 fails)
  is mixed only because of at_cut; under strict it would have been all-fail and evicted.

## 6. Order proposed

1. Decide changes 1 and 3 and the sampler's first version (`docs/task_sampler.md`, decisions in its section 6).
2. Dev set and entropy logging (change 4): on hold (user, 2026-11-13).
3. Next run with the new deck, change 5 and, if chosen, change 1.
