<!-- training/rl/rubric/README.md contract
WHAT: the failed-group rubric: what it scores, who answers each question, the files here and the order of work.
Facts and paths only; measured numbers carry their date and source. Run results go to journal.md and docs/.
-->
# Failed-group rubric (`training/rl/rubric/`)

**Why.** In a group of 8 tries where none passes, every try gets advantage 0 (`training/rl/advantage.py`), so the
group teaches nothing. In e4b_small3 that was 61% of groups (2,800 of 4,580, measured 2026-11-20 from
`runs/rl/e4b_small3_box/tries`). The rubric gives each failed try in such a group a score between 0 and 1, so the
group can be ranked. Groups with a passing try are not touched. Status: design agreed with the user 2026-11-20;
nothing here is wired into training yet.

## The seven questions

| group | # | question | answered by |
|---|---|---|---|
| Where | 1 | Does the patch edit a source file the reference fix edits? | code |
| Where | 2 | Does it change the behaviour of the function or code path where the change belongs? | judge model |
| What | 3 | Share of the to-do list's `add` lines the patched code does | judge model |
| What | 4 | Share of the to-do list's `keep` lines still true | judge model |
| Proof | 5 | Does the patched code still load, so the tests can start? | code |
| Proof | 6 | Share of the target tests (FAIL_TO_PASS) passing | code |
| Proof | 7 | Share of the previously passing tests (PASS_TO_PASS) still passing | code |

The **to-do list** is written once per task by the judge model from the task text, the reference fix and the hidden
tests (`todo_prompt.md`): what a correct fix must make the code do, one checkable line each. `add` = the old code
does not do it; `keep` = the old code does it and a wrong fix could lose it.

Score, starting weights (to be fitted on the calibration set):

    earned = 0.10 * q1 + 0.15 * q2 + 0.50 * q3 + 0.25 * q6
    kept   = min(q4, q7), or 0 when q5 is no
    score  = earned * (0.5 + 0.5 * kept)

An empty patch scores 0. Nothing about the trajectory is scored; a try stopped by the call budget or the clock is
scored on its patch as it stands (same as the at_cut reward). Blind edit retries already carry their own penalty
(`failed_edit_retry_penalty`), so the rubric does not score them again.

Refused edits: the failed-edit mask covers solved tries only, so in a failed try a refused edit takes the try's
advantage, and the rubric can make that advantage positive. With `ext.reward.failed_edit_zero_cap: true` such an edit
gets advantage min(the try's, 0): never rewarded, still punished in a try below its group's mean
(`training/verl_ext/rows.py`; count `failed_edit_capped`). On the replayed steps 25/50/100 of e4b_small3 (536 tries
in rubric groups) the sum of advantage x refused edits was +19.4 on tries above the mean and -21.3 on tries below.

## Rules

- Train tasks only. A test task's reference fix or hidden tests never go into a request.
- The judge answers yes or no with a quoted line as evidence; no free numbers.
- A to-do list is accepted only if the reference fix and every stored solved try get yes on every `add` line.

## Files

| file | what |
|---|---|
| `try_facts.py` | per-try facts from stored tries: questions 1, 5, 6, 7 and where a failed try stopped |
| `pick_trial.py` | picks the trial tasks (spread over target tests x fix size x solved history) |
| `trial_v1.ids`, `trial_v1.md` | the 36 trial tasks and the tries each brings |
| `todo_prompt.md` | the prompt that writes a task's to-do list |
| `todo_requests.py` | one request per task: the prompt + task text, reference fix, hidden tests |
| `check_todo.py` | form checks on the lists (JSON, quotes found in the tests, place in the fix, 1-5 `add` lines) |
| `score_prompt.md` | the prompt that answers questions 2, 3, 4 for one try: place, then yes or no per list line, with a quoted diff line as evidence |
| `score_requests.py` | one request per distinct try diff (plus the reference fix): task, list, diff, test failure lines |
| `check_score.py` | form checks on the answers, the score, and the known-answer checks (reference fix and solved tries must get every yes) |
| `run_opus.py` | sends requests to Claude Opus through the local login (single shot, no tools), stores raw replies |
| `litellm_neon.yaml`, `neon_proxy.sh` | LiteLLM proxy on this machine (127.0.0.1:14403 -> Vertex): start, stop, test |
| `neon_low.yaml`, `neon_medium.yaml` | neon.yaml with thinking level low / medium |
| `neon_low_schema.yaml` | neon_low.yaml plus a JSON schema on the reply: **the live judge setting** |
| `live.py` | the rubric inside an RL run: the score of one failed try, asked from the judge right after the try's verifier (see "In the RL run") |
| `replay_step.py` | replays stored RL steps with the rubric: scores the no-pass groups and prints the advantages before and after |
| `compare_scores.py` | one judge against a reference judge: answers, score, and the order of tries inside failed groups |
| `trial_v1_dev.ids`, `trial_v1_held.ids` | the trial tasks split 12 / 24: tune the scoring prompt on dev, confirm on held-out |
| `run_model.py`, `neon.yaml` | the same for an OpenAI-compatible endpoint (Gemini 4 Neon), with the teacher's client |

Outputs live in `runs/rl/rubric/` (local only).

**Which model does what** (user, 2026-11-20): Claude Opus on high writes the to-do lists (once per task); Gemini 4
Neon scores the tries, because it is the judge that runs inside an RL run and so the one to calibrate. `unclear`
lines are scored like `keep` lines.

## Calibration of the scoring judge (2026-11-20)

Trial set: 36 tasks, 1,049 scoring requests; 12 tasks (319 requests) to tune the prompt, 24 (730) held out. Reference
judge on the same requests: Claude Opus on high. Neon settings: temperature 0, 24 calls in parallel.

Thinking level, on the 12 dev tasks (prompt v1):

| | default (= high) | medium | low |
|---|---|---|---|
| reference fixes that get every yes | 12 / 12 | 12 / 12 | 12 / 12 |
| solved tries that get every yes | 9 / 9 | 8 / 9 | 8 / 9 |
| empty replies (thinking used all 32,768 output tokens) | 6 | 0 | 0 |
| `add` / `keep` answers equal to Opus | 99.2% / 95.8% | 99.2% / 95.0% | 99.0% / 94.1% |
| pairs inside failed groups ranked as Opus ranks them | 97.5% | 95.1% | 96.3% |
| cost per call | $0.070 | $0.039 | $0.027 |

Chosen: **low**. Prompt v2 (passed tests outrank the judge's reading of the code, as its own rule) fixed the one
solved try that low and medium marked down. Final setting = low + prompt v2:

| | dev (12 tasks, 319) | held-out (24 tasks, 730) |
|---|---|---|
| reference fixes that get every yes | 12 / 12 | 24 / 24 |
| solved tries that get every yes | 9 / 9 | 31 / 31 |
| form problems, empty replies, errors | 0 | 0 |
| place / `add` / `keep` answers equal to Opus | 98.4% / 99.5% / 94.1% | 96.7% / 98.6% / 91.2% |
| mean absolute score difference to Opus, failed tries | 0.006 | 0.011 |
| pairs ranked as Opus ranks them: same / tied / other way | 96.2% / 3.1% / 0.8% | 92.9% / 2.5% / 4.6% |
| cost per call; seconds p50 / p90 / max | $0.027; 9 / 20 / 147 | $0.030; 10 / 17 / 172 |

Opus is a second judge, not the truth: of the 18 dev answers where low and Opus differ, read by hand, about half are
Opus breaking a rule of the prompt (yes for code inserted in a docstring, no for a change in the right function that
nothing calls yet) and four are one case the test log cannot settle. On held-out the differences are spread over 18
of the 24 tasks; most flipped pairs come from the place question.

With a JSON schema on the reply (`neon_low_schema.yaml`, dev): every `add` and `keep` answer equal to the plain-JSON
run, 3 of 319 place answers differ, same cost, slowest call 41 s.

Neon facts: default thinking behaves like level high; Vertex rejects a thinking budget and level minimal; the proxy
drops `reasoning_effort`; the level goes in `extra_body.generation_config.thinking_config.thinking_level`. Prompt
caching did not kick in for requests that share the task part. One call alone takes 5-10 s.

## Replay of stored steps and the passed-tries test (2026-11-20)

Steps 25, 50 and 100 of e4b_small3 replayed with the judge above (`replay_step.py`, 593 calls, 0 errors): 132
groups, 55 with a pass and 77 with none, 1,056 tries.

| | today | with the rubric, size 0.5 |
|---|---|---|
| tries with an advantage that is not 0 | 528 (50%) | 882 (84%) |
| groups without a pass that train | 0 of 77 | 65 of 77 (12 have the same score on every try) |
| advantage of a passing try in a mixed group, median / max | +0.29 / +1.03 | unchanged |
| advantage of the best try of a group without a pass, median / max | 0 | +0.07 / +0.45 |

Mean score by where the try stopped: some target tests pass 0.61, broke old tests 0.27, clean failure 0.21, code
does not load 0.18, wrong file 0.01, empty patch 0. The judge's answers make 76% of the score differences inside a
group; 257 of the 1,226 pairs the rubric ranks apart are ties without the judge.

Flaky tests: of 1,625 sets of tries with the same task and the same diff, the test counts differ in 5 (0.3%).
Tries with the same diff share their best result.

Passed tries, 199 tasks outside the trial set, one passed try each:

| | reference fix | passed try, test result shown | passed try, test result hidden |
|---|---|---|---|
| every answer yes | 199 of 199 | 194 of 197 | 176 of 198 |
| mean score | - | 0.989 | 0.948 |

With the test result shown, the 3 misses are `keep` lines the judge reads as broken in code the tests do not run,
and 7 passed tries score 0.90 because they fix the task in another file than the reference fix. With the test
result hidden the judge says no on 29 `add` lines of 20 passing tries: read from the diff alone it is stricter than
the tests. In a run the test result is always shown.

## In the RL run

`ext.reward.rubric_size` (0 = off; agreed size 0.5) turns it on, with `algorithm.filter_groups.metric=signal`.

1. Agent loop (`training/verl_ext/agent_loop.py rubric_info`): after a try's verifier, a try that did not pass is
   scored by `live.Judge` (an empty patch scores 0 without a call). A judge call has 180 s; a call that fails or a
   reply that fails the form checks is asked again, up to 3 calls per try (`attempts` and `failed` in the note).
   The answer is kept in the try folder as `rubric.json`. Every row of the try carries `rubric`, `rubric_ok`, `diff_id` and
   `signal` (1 for a pass, else size x score).
2. Group filter (verl's, on `signal`): a group whose tries all have the same signal is dropped and refilled, as an
   all-pass or all-fail group is today. With the filter on `solved` no group without a pass reaches the trainer,
   so the launch check refuses that pair of settings.
3. Trainer (T7, `ops/advantage.py rubric_rewards`): in a group where no try passed, every try has a score and the
   scores differ, the reward used for the advantage is the stored reward + size x score; tries with the same diff
   share their best score. A group with a pass is never touched. A group with an unscored try (all 3 judge calls failed
   or gave a reply that failed the form checks, or no to-do list) is left as today. The stored reward (`rm_scores`) does not change.
4. Counts per step in the metrics and in `trained.jsonl`: `rubric_nopass_groups`, `rubric_groups`,
   `rubric_flat_groups`, `rubric_unscored_groups`, `rubric_tries`, `rubric_mean_score`.

Checked 2026-11-20: the live code with the stored judge answers gives the replay's advantages on 130 of 132 groups
(the other 2 are groups with one score on every try, where the replay let thinking-penalty differences through and
the run does not); six stored tries scored through the real judge give the replay's scores. Tests:
`training/verl_ext/tests/test_rubric.py`.

What a run needs: the lists file (`runs/rl/rubric/todo_all_opus.jsonl`, not in git) on the machine that runs the
agent loop, `GEMINI_PROXY_KEY` in its environment, a route to the judge's endpoint (`neon_low_schema.yaml`
base_url), and `kits/swe-agent/teacher/` (the client). Every failed try is scored, also in groups with a pass,
because a try does not know its group's outcome: about 0.03 USD per failed try with a patch.
A step's batch then holds groups without a pass too: with the same `train_batch_size` a step has fewer groups with
a pass than today.

## Flash A/B (2026-11-21)

Gemini 3.8 Flash against the live Neon scores of e4b_rubric1b: 292 failed tries of 40 all-fail groups (batches 21-43
and 49-52, every try Neon had scored with a call) plus 40 solved tries, through live.Judge with the same prompt, lists
and form checks; only the model and thinking level change. Flash ran on revideo's A/B proxy :4401 (call only).

| judge | score diff (mean) | same score | order same / tie / reversed | solved all-yes | $ / call | s p50 / p90 / max |
|---|---|---|---|---|---|---|
| Neon again (20 groups) | 0.001 | 99% | 99 / 0 / 1 | 39/40 | 0.028 | 7.5 / 60 / 120 |
| Flash, level low | 0.017 | 87% | 85 / 10 / 6 | 39/40 | 0.005 | 3.9 / 10 / 73 |
| Flash, level medium | 0.011 | 91% | 92 / 3 / 4 | 39/40 | 0.009 | 6.5 / 16 / 197 |
| Flash, level high | 0.009 | 93% | 92 / 4 / 4 | 39/40 | 0.016 | 12.4 / 37 / 357 |

"Order" counts the pairs inside a group that Neon ranks apart. Neon at temperature 0 repeats itself, so the gap is the
models', not noise; agreement with Neon is not proof of right answers. Flash at level low thinks about one token a
call. On the add lines Flash medium and high match Neon on 100%, on place 95-96%. The solved try below all-yes is the
same in every arm (a passing fix in another file than the reference). Flash priced at 0.825 / 4.125 USD per M tokens
(OpenRouter's list for the same model; Vertex's table not read). From step 65 the run uses Flash high
(flash_high_schema.yaml, user's choice).

## Order of work

1. To-do list prompt on the trial tasks; fix the prompt until the lists pass the checks and a read by hand.
2. The prompt that scores one try against a list (questions 2, 3, 4), calibrated on tries with known outcomes.
   Done 2026-11-20, see above. The lists for all 1,100 train tasks are written (39 fail a form check).
3. Weights kept as they are; size next to a real pass 0.5 (user, 2026-11-20), from the replay above.
4. The gated term is built (see "In the RL run"). Next: one RL run with it.
