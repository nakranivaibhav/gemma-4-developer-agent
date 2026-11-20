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
| `neon_low.yaml` | neon.yaml with thinking level low |
| `trial_v1_dev.ids`, `trial_v1_held.ids` | the trial tasks split 12 / 24: tune the scoring prompt on dev, confirm on held-out |
| `run_model.py`, `neon.yaml` | the same for an OpenAI-compatible endpoint (Gemini 4 Neon), with the teacher's client |

Outputs live in `runs/rl/rubric/` (local only).

**Which model does what** (user, 2026-11-20): Claude Opus on high writes the to-do lists (once per task); Gemini 4
Neon scores the tries, because it is the judge that runs inside an RL run and so the one to calibrate. `unclear`
lines are scored like `keep` lines.

## Order of work

1. To-do list prompt on the trial tasks; fix the prompt until the lists pass the checks and a read by hand.
2. The prompt that scores one try against a list (questions 2, 3, 4), calibrated on tries with known outcomes.
3. Fit the weights; choose how large the score is next to a real pass from the measured advantage scale.
4. Build the gated term in `training/rl/`, then one RL run.
