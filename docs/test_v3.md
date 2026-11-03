<!-- docs/test_v3.md contract
WHAT: the test_v3 local test set (frozen 2026-11-02): what is in it, how it was chosen, the triage agent that labels
task types, the checks every task passed, and what is short. Update in place if the set is ever revised (a revision
is a new version, test_v4, never an edit of test_v3's files). Numbers come from the files named here.
-->
# test_v3: the local test set (frozen 2026-11-02)

## In one paragraph

`test_v3` has 120 tasks. It replaces `test_v1` and `test_v2` for every eval. It is built to look like the Kaggle public
tasks in two ways the old sets did not. First, the **mix of task types and fix sizes** is close to Kaggle's. Second,
**the text the agent sees** is PR title + body, the way Kaggle builds every task (checked on all 129 public tasks),
for 95 of the 120 tasks. 25 tasks keep a bug-report text, as a robustness slice in case the hidden set has some.
Every outside task passes the Kaggle scorer's strict rule with its reference fix, and an empty patch fails it.

## What is in it

| block | tasks | text the agent sees |
|---|---|---|
| A: Kaggle holdout (rich) | 42 | PR text (15 with our "Requirements:" note) |
| B: outside tasks kept from `test_v2` | 60 | 35 PR text (4 with notes), 25 bug-report text (3 with notes) |
| C: new tasks | 18 | PR text (12 with notes) |

| type | `test_v3` | Kaggle public target (119 tasks) |
|---|---|---|
| Bug fix | 93 (78%) | 89 (75%) |
| Feature | 15 (12%) | 16 (13%) |
| Behaviour change (`enhancement`) | 10 (8%) | 8 (7%) |
| Performance | 1 | 2 |
| Deprecation / removal | 1 | 3 |
| Compatibility | 0 | 1 |

| fix size (tokens the reference fix adds) | ≤50 | 51–200 | 201–1k | 1k–2k | >2k |
|---|---|---|---|---|---|
| `test_v3` | 42 (35%) | 38 (32%) | 33 (28%) | 3 (2%) | 4 (3%) |
| Kaggle target | 48 (40%) | 31 (26%) | 30 (25%) | 4 (3%) | 6 (5%) |

- **Repos:** no outside repo has more than 12 tasks. moto 12, astropy 12, sympy 11, litellm 8, nested-pandas 6,
  PSyclone 5, schemathesis 4, cfn-lint 4, anta 4, keras 3, xarray 3, aeon 3, PyPSA 1, wiktextract 1, fastmcp 1.
- **Dates:** every outside task was created after Gemma 4's January 2025 cutoff. 23 Kaggle holdout tasks predate it.
- **The 4 large tasks (>2k tokens):** `aeon-toolkit__aeon-2927` (forecasting behaviour change, 2.6k),
  `aws-cloudformation__cfn-lint-4082` (TargetGroup rules, 2.4k), `getmoto__moto-8745` (RDS↔SecretsManager, 2.1k),
  `getmoto__moto-8833` (S3 RestoreObject fix, 2.1k).

## Files

| file | what it holds |
|---|---|
| `tasks/test_v3.csv` | one row per task: id, block, source, repo, category, size_bin, tok_added, text form, created, checks |
| `tasks/test_v3_notes.jsonl` | per PR-text task: judge result, flags, status, the note (if any) |
| `data/outside/test_v3/test_v3_outside.{ids,jsonl,images}` | the 78 outside tasks; `problem_statement` is exactly the text shown |
| `data/outside/test_v3/test_v3_kaggle.{ids,jsonl}` | the 42 Kaggle holdout ids; all 129 Kaggle rows with notes (same as `test_v2_kaggle.jsonl`) |

None of the 78 outside ids, and none of the 13 spares, is in any training pool, the screen deck or a trial list
(checked 2026-11-02). Training pools must keep it that way: the RL sampler's train-only check globbed only `test_v1`
and `test_v2` when this set was frozen.

## How the tasks were chosen

### 1. The triage agent labels the task type

`training/judge/run_triage.py` runs Opus (medium effort, Agent SDK, local login) once per task on a read-only folder
built by `training/judge/triage_packets.py`. The folder holds the text the agent sees, the full reference fix, the
test changes, and a per-file size table. The agent has no repo and no shell. The prompt is
`training/judge/triage_prompt.md`. It returns:
- a category: `bug_fix`, `feature`, `enhancement`, `deprecation_removal`, `perf`, `refactor`, `docs`, `tooling_ci`,
  `compat_deps` or `other`, with a one-sentence reason, a runner-up and a confidence. `other` needs a proposed
  category name;
- the host's exclusion flags (docs only, mechanical refactor, large-scale change);
- the same descriptive fields as the task map: issue form, location given, fix spec, new API, scope, domain
  knowledge, difficulty.

The categories are decided by one question: *what changes for a user after this PR?* Seven written boundary rules
cover the hard cases. The most important one: an **unintended** old behaviour is a bug fix, while a **working design
replaced by another** (status code, message, default, schema shape, validation strictness) is a behaviour change,
even when the new design follows a spec more closely.

**Calibration** was run on the 219 tasks we had already labelled (129 Kaggle + 90 outside):

| round | prompt | result |
|---|---|---|
| 1 | v1 | 202/219 (92%) agree with the earlier labels; bug fix vs not 94%; high-confidence labels 177/178 |
| 2 | v2 (sharper bug / behaviour-change / feature / deprecation rules) | 16/17 disagreements match answers written down **before** the run; 39/40 controls unchanged |
| final | v2, all 450 tasks | same-prompt rerun 90/93 identical; issue text vs PR text of the same task 87/90; pre-registered answers 17/17; no `other` |

The "minimal text" field stayed noisy against the old labels, so the text form is measured mechanically instead:
words in the body beyond the title, after removing templates, checklists, links and issue references.

Kaggle's own tasks were relabelled by the same agent, so the target and the test are labelled alike.

### 2. Candidates

All post-cutoff tasks in the 10 held-out repos plus 6 never-trained repos (cfn-lint, anta, aeon, wiktextract,
holidays, fastmcp), from SWE-rebench V1, its leaderboard and V2: 231 tasks, 141 of them new.
`training/judge/test_v3_candidates.py` fetched every PR's title and body from GitHub. All 223 Docker images were
checked to exist before any pull (`kits/swe-agent/outside/image_exists.py`).

### 3. Selection (`training/judge/test_v3_select.py`)

- **Target:** the 119 scoreable Kaggle public tasks, minus the kinds the host says the hidden set leaves out (docs
  3, tooling 1).
- **Quotas** per type × fix size, scaled to 130:
  - bug fixes use 5 size bins;
  - features and behaviour changes use 3 coarse bins, since they have only 8–16 examples;
  - the rare kinds are matched by count only.
- **Fill order:** block A whole; then block B (over-quota cells drop the most-represented repo first); then block C.
  The largest-fix cells fill first, then the other non-bug cells, then bug fixes.
- **Rules:**
  - at most 12 tasks per repo;
  - no holidays "Add <country> holidays" tasks (data entry; the user asked for a code task instead);
  - fixes over 11k tokens are out;
  - no task from the outside manifest's train split;
  - duplicated changes are taken once.
- **Removed from `test_v2`:**
  - `rich_3930` (157k tokens of Unicode tables);
  - 16 tasks that fail the strict rule even with the reference fix;
  - 14 over quota (11 sympy, 3 small behaviour changes).
- **Hand calls,** each with a reason in the script:
  - `moto-8739`: same code as `moto-8745` under an unrelated title;
  - `moto-8581`: unrelated service mixed into the diff;
  - `aeon-2668`: same change as `aeon-2659`, under a CI title.

### 4. Checks (`training/judge/test_v3_checks.py`)

- **Gold, on revideo** (`runs/outside/gold_test_v3*/`). The reference fix must resolve the task on 2 runs, strictly:
  exit 0, and nothing in the whole test run fails or errors. An empty patch must fail. Every image these runs pulled
  was removed afterwards. Of 40 new tasks checked, 24 passed:
  - 13 fail the strict rule, because other tests in their files fail even with the reference fix (fastmcp-284, -301,
    -317, -434, litellm-12551, anta-1144, cfn-lint-4149, moto-8796, and 5 holidays tasks);
  - 2 fail outright (litellm-8512, and fastmcp-1214, whose performance test is timing-based);
  - 1 passes with an empty patch (astropy-18958).
- **Text** (`runs/judge/test_v3/run.sh`). Every PR-text task was judged on exactly that text, by judge v3. Flagged
  tasks got a minimal note from fixer v2, which then had to pass a blind leak check and a blind re-judge (trimmed
  note first, full note as fallback). Of 73 tasks judged:
  - 42 were clean as written;
  - 26 were repaired with a note;
  - 5 failed: 2 notes leak the fix (aeon-2565's note had to spell out the DTW-GI algorithm), 2 could not be fixed,
    and 1 failed for an environment reason.
- **Freeze** (`training/judge/test_v3_freeze.py --write`): applies the checks, swaps spares for failures (none were
  needed at the end), and writes the files. A converted `test_v2` task whose PR text fails would keep its bug-report
  text; none needed that.

Cost: about $110 of Opus. Triage was $80 (calibration $34, final labels $46); judge, notes and re-judge about $31.

## Where it falls short

- **Fix size counted every file (found 2026-11-02, after the freeze).** The sizes above count every added line of
  the reference patch, so changelogs, docs and lock files inflate some outside tasks. Counting code files only
  (`analysis/code_size.py`), `test_v3` is ≤50: 43, 51–200: 40, 201–1k: 32, 1k–2k: 4, >2k: 1. Only `moto-8745` stays
  over 2k: `cfn-lint-4082` is 777 code tokens, `aeon-2927` 1,113, `moto-8833` 122. Kaggle's own sizes are the same
  on both counts (its reference fixes are code only). So the real tail is 1 task against Kaggle's 6. The set stays
  frozen; a `test_v4` would select on code size.
- **Large-fix tail:** 4 tasks over 2k tokens (all files counted; 1 on code size, see above), against Kaggle's 6. After the strict gold rule and the text checks,
  the post-cutoff pool in these repos holds no more large code tasks. There are 28 pre-cutoff tasks of 2k–11k tokens
  in the same repos, 14 of them outside moto. They could fill the tail, at the cost of breaking the date rule for
  those tasks.
- **Small cells short:** 5 small bug fixes (≤50 tokens), 2 deprecations, 1 performance task and 1 compatibility task.
  The pool had no more that passed.
- **Text form:** the body-word mix is wordier than Kaggle's. Beyond the title, 7% of `test_v3` bodies add nothing,
  against 5% for Kaggle; 31% add 1–30 words, against 43%; the rest are longer. The bug-report slice is wordy by
  nature.
