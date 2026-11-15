<!-- docs/trace_analysis_15_nov.md contract
WHAT: what the E4B agent's traces show about why tasks go unsolved, as of 2026-11-15: the RL run e4b_m2 (steps 1-26),
the earlier E4B run e4b_long1 (steps 1-60) for comparison, and e4b_m2's test checks (aggregate only). Numbers carry
their source and are regenerated with analysis/trace_failures.py (section 10). A snapshot, not a live page: a later
analysis gets its own dated file. Kaggle test tasks appear only as aggregate shares, never as read examples - they
are our test set and must not shape prompt or data changes.
-->
# E4B trace analysis, 2026-11-15

**Short version.** The agent usually finds the right file: 52% of all tries edit it and still pass none of the target
tests. Those wrong fixes come from never running the new behaviour, half-wired changes and edits that damage the code.
The next biggest losses are edits in the wrong file (17%) and failed `edit_file` calls. As e4b_m2 trains, the agent
reads about 4x more and runs tests about half as often, and more tries hit the clock. The same drift shows on the test
checks, so it is not caused by harder training tasks. Within a group, testing does not separate winners from losers,
so RL gets no push towards it. Connection errors to the Docker host hit most tries at steps 25-26. Tool calls now
retry on those errors, and such tries no longer count in the reward.

## 1. What was analysed

| source | what | tries |
|---|---|---|
| e4b_m2 training, steps 1-26 | `runs/rl/e4b_m2_box/run/tries/step_NNNN/<try>/` (ledger, task, trace, patch, test log). Tasks from the 2,557-task train set (block 1, similar, hard); public repos only | 5,596 scored |
| e4b_m2 test checks, steps 0, 10, 20 | `runs/rl/test_v4_e4b_m2_sNNNN/ledger.jsonl` on the GPU box: 119 Kaggle + 81 outside test tasks x 2 tries. Step 20's outside half was still running (41 scored) and its Kaggle half had not run | 654 scored |
| e4b_long1 training, steps 1-60 | `runs/rl/e4b_long1_box/run/tries/` - the earlier E4B run (2026-11-11) | 7,961 scored |
| read in full | 8 wrong-fix, 8 wrong-file and 8 long cut tries (steps 18-24), plus 12 winner/loser pairs from the same group | 48 |

"Scored" = `training/rl/reward.classify(row, "at_cut")` gives a reward. Excluded tries (runner crash, infra) are left
out. "Clean" below = no connection error in any tool result. Where the table says *clean*, those tries are left out
too, so connection outages do not distort the trends.

## 2. Where tries fail (e4b_m2 training, steps 1-26)

| outcome | all | block 1 | similar | hard |
|---|---|---|---|---|
| solved | 14.0% | 17.6% | 23.8% | 2.1% |
| right file, 0 target tests pass | **52.4%** | 45.6% | 45.4% | 65.5% |
| edited only wrong files | **17.2%** | | | |
| no edit on disk | 7.2% | | | |
| right file, some target tests pass | 6.6% | | | |
| target tests pass, broke old tests | 1.6% | | | |
| other | 0.9% | | | |

23.3% of all tries hit the 330 s clock. "Right file" = the patch touches a source file that the reference fix touches.

### 2.1 Right file, wrong fix (3,258 tries)

What the failing target test reported: assertion 32.6% · reason not shown or truncated 22.9% · TypeError 14.8% ·
AttributeError 11.5% · other 8.2% · SyntaxError/IndentationError 4.8% · NameError 2.7% · ImportError 2.0%. When tests
could not even be collected, the cause was mostly SyntaxError (153) or IndentationError (97) in the agent's patch.

Reading 8 of them in full:
- **8/8 never ran the new behaviour.** 6 only checked that the code compiles.
- **Incomplete wiring, 4/8:** a function added but not called, imported or exported.
- **Edit damage, 3/8:** a duplicated block, a broken indent or a half-replaced function.
- **Misread what the PR asked for, 3/8.**
- Most stopped at about half the clock, so they had time left. A one-line `python -c` that calls the new code would
  have caught 7 of the 8.

### 2.2 Wrong file (17.2%)

Reading 8 in full:
- **5/8 never grepped the names in the PR text.** They guessed a file from `ls` output.
- **4/8 had the target hidden by an output cap:** a truncated `ls`, grep or read.
- **4/8 saw the right file and edited elsewhere.**

### 2.3 Long tries cut by the clock (steps 18-24)

Reading 8 in full:
- **78% of reads were re-reads** of something already read. 42 reads asked for more than 150 lines.
- **14 failed edits, 6 of them identical resends** of an edit that had just failed. In one try, edits stacked on
  their own earlier output and all returned "ok".
- **4/8 left broken code on disk. None called `submit_patch`.** All ignored the call plan in the prompt.
- **Suggested causes:** reads never return an error, and nothing in the reward penalises them before the clock runs out.

### 2.4 Failed edits

The top tool error is `old_string not found` (6,608 times), followed by `old_string occurs N times`. 31.8% of tries
have at least one failed edit, and the share solved falls and the share cut rises with each one:

| failed edits in the try | solved | cut |
|---|---|---|
| 0 | 16.9% | 11% |
| 1-2 | 10.6% | 40.5% |
| 3+ | 6.1% | 56.3% |

### 2.5 Fix size

| reference fix | solved | model edited all its files |
|---|---|---|
| 1 file | 16.2% | - |
| 2 files | 13.5% | 9.8% |
| 3+ files | 8.0% | 0.3% |
| 0-10 changed lines | 27.5% | |
| 81-200 lines | 2.7% | |
| 201+ lines | 2.3% | |

No-edit tries (402) are mostly time-budget stops (253), and 65% of them were cut.

## 3. Behaviour drift during training

Clean tries; per try means, except medians for calls and first edit.

| | solved | right file, 0 pass | wrong file | reads | runs | failed edits | ran a test | calls | first edit at call | cut |
|---|---|---|---|---|---|---|---|---|---|---|
| **e4b_m2 steps 1-8** | 15.0% | 53.3% | 15.1% | 5.7 | 5.5 | 1.51 | 54.7% | 15 | 6 | 15.0% |
| e4b_m2 steps 9-17 | 15.3% | 52.0% | 19.7% | 8.4 | 5.2 | 1.40 | 28.5% | 15 | 7 | 15.2% |
| e4b_m2 steps 18-21 | 15.4% | 54.0% | 17.8% | 17.4 | 4.7 | 1.24 | 11.8% | 23 | 13 | 28.8% |
| **e4b_m2 steps 22-25** | 11.8% | 59.2% | 19.6% | **22.8** | 7.1 | 1.08 | 28.6% | 32 | 15 | **32.9%** |
| **e4b_long1 steps 1-10** | 25.7% | 43.1% | 10.9% | 6.9 | 5.6 | 1.03 | 43.9% | 15 | 7 | 3.5% |
| e4b_long1 steps 21-30 | 30.1% | 42.8% | 11.6% | 9.4 | 8.1 | 0.79 | 70.2% | 19 | 10 | 4.6% |
| **e4b_long1 steps 51-60** | 27.3% | 46.5% | 12.4% | 11.3 | 10.1 | 0.97 | **81.9%** | 22 | 10 | 5.7% |

e4b_m2's reads went up 4x, while its test runs fell and then partly came back. Its cut share doubled and its solve
rate dropped at steps 22-25. `submit_patch` per try fell from 0.92 to 0.55. e4b_long1 also read more (+60%), but it
ran tests more too, its cut share stayed near 5% and its solve rate held.

**The two runs differ in four settings** (`runs/rl/*/run/config_*.yaml`; the loss setup is the same:
`try_rloo`, `seq-mean-token-sum-norm`, no KL, clip 0.2):

| setting | e4b_long1 | e4b_m2 |
|---|---|---|
| learning rate | 2e-5 | **1e-4** |
| reward | strict | at_cut |
| start agent | rl_start_e4b_pe05 | rl_start_e4b_merge2 |
| tasks | train_v3 | relevant_judged (2,557) |

Positives graded at the cut grew in e4b_m2: 2% of its positives at steps 1-10, 4% at 11-20 and 12% at 21-30. In
e4b_long1 the figure stayed at 0-1%. Under at_cut, a try that runs out of clock can still earn 1, so going long
costs less. Which of the four settings drives the drift is not measured. The learning rate and the reward are the
leading candidates; an ablation would settle it.

### 3.1 The same drift on the test checks

Clean tries, aggregate only. Kaggle "right file" counts are left out because the Kaggle test logs also include old
tests.

| test check | n | solved | wrong file | reads | ran a test | calls | first edit | cut |
|---|---|---|---|---|---|---|---|---|
| Kaggle, step 0 | 162 | 21.6% | 24.1% | 4.8 | 77.8% | 12 | 5 | 4.9% |
| Kaggle, step 10 | 241 | 19.9% | 27.8% | 7.3 | 37.3% | 15 | 7 | 19.9% |
| outside, step 0 | 134 | 18.7% | 23.1% | 4.8 | 79.1% | 13 | 6 | 4.5% |
| outside, step 10 | 70 | 14.3% | 24.3% | 6.5 | 37.1% | 14 | 6 | 8.6% |
| outside, step 20 (partial) | 39 | 17.9% | 33.3% | 17.2 | 20.5% | 19 | 14 | 25.6% |

On the same tasks across checkpoints, the agent reads more, runs tests half as often or less, and is cut 4-5x more.
So the drift comes from training, not from task difficulty. Solve rates are noisy at these sizes.

## 4. What the RL signal rewards: winners vs losers of the same task

Learning comes only from mixed groups (some tries solved, some not). e4b_m2 has 199 mixed groups of 640 (steps 1-24,
clean tries). For each group, the winners' mean is compared with the losers' mean:

| per try | winners | losers | groups win > lose | groups win < lose |
|---|---|---|---|---|
| right file (0/1) | 0.96 | 0.77 | 89 | 3 |
| all reference files edited (0/1) | 0.68 | 0.52 | 73 | 4 |
| failed edits | 0.71 | 1.62 | 39 | **130** |
| repeated calls | 1.61 | 3.00 | 53 | 135 |
| tool calls | 17.6 | 20.4 | 71 | 128 |
| reads | 8.5 | 10.1 | 66 | 131 |
| cut (0/1) | 0.05 | 0.16 | 16 | 81 |
| submitted (0/1) | 0.94 | 0.83 | 81 | 20 |
| **ran a test (0/1)** | 0.43 | 0.40 | 73 | 68 |
| ran `python -c` (0/1) | 0.02 | 0.02 | 9 | 13 |

Losers in mixed groups fail mostly as "right file, 0 target tests pass" (68%), then "wrong file" (17%).
(`trace_failures.py compare` runs over all steps: 200 groups, same means to within 0.02.)

The pattern is the same in e4b_long1 (481 mixed groups of 1,000):
- winners have fewer failed edits (0.49 vs 1.21) and fewer reads (7.8 vs 9.5);
- running a test barely separates them (0.71 vs 0.68 of tries; 205 vs 171 groups).

The reward pays for landing on the right file, editing cleanly and finishing. **It gives almost no push towards
testing.** A test is only worth something if the agent acts on what it shows, and the base model rarely does. The
reward also does not, on its own, explain the read growth: in both runs, more reads go with losing.

### 4.1 Pairs read side by side

12 pairs from steps 1-24, each from a mixed group. In every pair the loser had edited a right file and still failed.
Each try was read in full: trace, patch, verifier log and the reference fix. In 7 pairs the winner had a clearly better
process. In 5 (pairs 0, 5, 6, 10, 11), both tries took nearly the same path and the loser made one slip, so those wins
look like luck.

**What was wrong in the losers' patches:**
- **Edit put where it has no effect, 5/12.** The wrong function, a neighbouring function, or a new method that an
  existing one overrides.
- **Right place, wrong or partial logic, 4/12.** A misread URL pattern, a change so broad it broke 5 old tests, a missed
  second branch, or a test fixture imported into production code.
- **Right place, but the file left unparseable, 3/12.** In each, an `old_string` spanned a structural line (a `def`
  header, an `else:`), or an `allow_multiple` repair copied a bad block 9 times.

**How the process differed:**
1. **The winner read the code that actually runs; the loser never opened it, 6/12.** Winners found it with a grep for a
   name from the PR text or for the function being called (`__module__`, `load_registry`, `def span`). Losers read
   files from the top. In 2 of these, the loser asked for lines 151-542, got 151-300 (the 150-line cap) and didn't
   notice.
2. **The loser had a clear signal and ignored it, 5/12.** In two pairs its own test failed 4 or more times with a
   message that pointed at the missed branch. In two, `py_compile` reported the same SyntaxError up to 6 times while
   it kept editing elsewhere and then submitted a file that doesn't parse. In one, the PR text named the exact API call.
3. **Churn until the clock ran out:** losers were cut in 4/12 pairs, winners in 1/12. Losers also had more tool errors
   and more repeated edits of the same region.
4. **Big edits broke the file, 3/12.** Winners' edits were small and anchored to the exact lines that change.

**Running tests alone did not separate them.** Both tries ran pytest in 5/12 pairs. What separated them was acting on
the failure: winners did in 2 pairs, losers ignored it in 2. This matches the counts above. The habits that line up
with winning:
- finding the code with a grep for a name, then reading that definition before editing;
- noticing a truncated read;
- stopping to fix a compile error first;
- keeping edits small.

None of these is directly rewarded. Several wins came out of re-read loops nearly as bad as the loser's, so some
group signal rewards luck rather than process.

## 5. Connection errors and what was changed

Docker host connection errors spread through the tool results as the link between the GPU box (California) and the
Docker VM (Quebec) degraded from 03:28Z on 2026-11-15. Share of tries with at least one: step 4 14% · step 22 6.5% ·
step 25 74% · step 26 97% (before the restart). Tries with them: 6.5% solved, 58% cut. Tries without: 14.8% / 19.5%.
They were trained on as ordinary failures.

What was changed (2026-11-15, deployed to the GPU box and the Docker VM):
- **Retry** (`kits/swe-agent/run/run_tasks.py`). swegemma 0.2.10 retried only model calls, never Docker calls. The
  sandbox's `exec` is now retried when the container lookup fails, or when the command never started (exit -1 with
  connection refused, socket missing or "Error while fetching server API version"). A reset in the middle of a command
  is not retried, because the command may have run. File copies into and out of the container are retried on any
  connection error. Waits are 2, 4, 8, 16 and 30 s, each logged as `DOCKER_RETRY`.
- **Stat** (`kits/swe-agent/run/trace_stats.py`). `infra_tool_errors` counts tool results that are connection
  failures. It counts `ConnectionError`, and `CommandError` only when the exit code is -1. Checked: 0 false positives
  on 200 step-12 tries; flags 37/60 at step 25, where the unflagged ones only mention "connection" in code.
- **Reward exclusion** (`training/rl/reward.py`). A try with `infra_tool_errors > 0` gets no reward
  (`infra:tool_connection`) and is left out of training, like a runner crash. It needs a trainer restart to take
  effect. Tests: `training/rl/tests/test_reward.py`.

## 6. Tool and prompt issues found

- `read_file` caps at 150 lines (`max_file_lines`) **even when a line range is given**, and also at 10,000
  characters. It returns `is_truncated`, `start_line`, `end_line` and `total_lines`. The agent prompt
  (`prompts/system.md` line 25) says the cap applies only without a range. That is wrong, and it likely feeds the
  re-reads.
- Reads never fail, so a read loop gets no error feedback.
- Output caps on `ls` and grep hid the target file in half of the wrong-file tries that were read.

## 7. Recommendations

Not yet tested; each is a hypothesis to measure.

**Prompt** (bundled, one change set):
1. After editing, call the new code with a one-line `python -c` or run the target test. Compiling is not enough.
2. Grep the exact names from the PR text before choosing a file.
3. After a truncated read, continue from `end_line` instead of re-reading.
4. Never resend an edit that just failed. Re-read the region first.
5. Fix the 150-line wording.
6. A completeness checklist before submitting: defined, imported, exported, called.
7. When a test or compile check fails, read the message and fix what it names before editing anything else.
8. Keep each `edit_file` small: never put a `def`/`class`/`else:` line in `old_string` unless that line changes.

**RL setup** (next run):
- Run an ablation to find what drives the drift: learning rate 1e-4 vs 2e-5, at_cut vs strict.
- Keep the test checks on a cadence (steps 20, 30), with reads, test runs and cut share as the drift signals.
- Possible shaping, to be tested: a small penalty for re-reads or for a final patch that does not compile.

**Data:**
- More SFT traces that reproduce, fix and rerun.
- Fewer hard tasks that no try solves. These give no signal (hard set: 2.1% solved).

## 8. Caveats

- Test checks: step 20's outside half was partial (41 scored) and its Kaggle half had not run. Step 0's Kaggle half
  (`s0000k`) is a separate rerun from its outside half.
- The test-check "ran a test" count looks for pytest, unittest and similar in `run_command`. A test run another way
  is missed.
- The e4b_long1 comparison is between runs with four settings changed (section 3), so it cannot attribute the drift.

## 9. Files

- `analysis/trace_failures.py`: extraction (`extract` for training tries, `extract_eval` for a test-check ledger),
  the outcome tables (`report`) and the drift and winner/loser tables (`compare`).
- Run data: `runs/rl/e4b_m2_box/run/tries/`, `runs/rl/e4b_long1_box/run/tries/` (local, gitignored); test checks on
  the GPU box under `runs/rl/test_v4_e4b_m2_sNNNN/`.

## 10. Reproduce

```bash
python -I analysis/trace_failures.py extract runs/rl/e4b_m2_box/run/tries rows.jsonl
python -I analysis/trace_failures.py report rows.jsonl labels.json     # labels.json: task id -> set name
python -I analysis/trace_failures.py compare rows.jsonl long1.jsonl test_s0000.jsonl test_s0010.jsonl
python -I analysis/trace_failures.py extract_eval runs/rl/test_v4_e4b_m2_s0010/ledger.jsonl test_s0010.jsonl \
  data/outside/test_v4/test_v4_kaggle.jsonl data/outside/test_v4/test_v4_outside.jsonl
```
