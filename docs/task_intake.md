<!-- docs/task_intake.md contract
WHAT: the steps every new outside task goes through before it can be trained on (and the extra steps for a test
task), with the rule, the script, its inputs and outputs, and what the step removed on the 2026-11-02 pool.
Every future intake run follows this doc in order; a new rule is added here in place, with the date and who
decided it. Numbers are from the files named here; journal.md holds the event history.
-->
# Task intake: the steps every new outside task goes through

A task that fails a step is dropped and keeps its reason. Steps 1–9 apply to every outside task (train or test);
the test-only extra steps follow. Paths are repo-relative unless absolute; `J` = `/home/vaibhav/data/gemma4/judge`.

## Summary

| # | step | rule (drop when) | script | output |
|---|---|---|---|---|
| 1 | Source and image | no Docker image; test only: created before 2025-02-01 | `training/judge/new_sources.py`, `kits/swe-agent/outside/export_tasks.py`, `kits/swe-agent/outside/image_exists.py` | `data/outside/<name>.jsonl` |
| 2 | Gold check | reference fix fails the required tests (2 runs), or an empty patch passes | `kits/swe-agent/outside/gold_check.py` (batches: `gold_batches.sh`) | `runs/outside/gold_*/gold/gold.jsonl` |
| 3 | Judge the issue text | not solvable as written and no minimal note passes | `training/judge/build_packets.py` → `run_judge.py` → `run_fixer.py` → re-judge → `second_opinion.py` | `runs/judge/…`, `data/outside/approved_addenda.json` |
| 3b | No hints | `hints_text` is blanked for training (Kaggle's are empty); a text judged with hints shown is re-judged without them, and dropped if it fails and no note passes | `training/judge/nohint_packets.py` → `run_judge.py` → fixer + re-judge | `J/packets_nohint/`, `runs/judge/nohint_*` |
| 4 | Manifest | not approved, not gold-valid, held-out repo, duplicate id | `kits/swe-agent/outside/manifest.py build` | `tasks/outside_manifest.csv` |
| 5 | Triage label | (labels only) | `training/judge/triage_packets.py` → `run_triage.py` | `runs/judge/triage_*/<id>.json` |
| 6 | Code size | (measure only) | `analysis/code_size.py` | `results/train_triage/code_size.tsv` |
| 7 | Filter | the host's exclusion list; fix over 11k code tokens; test repo; Kaggle-like repo; duplicate change | `training/judge/train_filter.py --write` (uses `analysis/train_overlap.py`) | `results/train_triage/labels.tsv`, `keep.ids` |
| 8 | PR-text version | PR text not solvable as written and no note passes (the issue version stays) | `training/judge/fetch_pr_texts.py` → `pr_packets.py` → `run_judge.py --follow` → fixer + re-judge → `second_opinion.py` | `J/pr/texts/`, `J/packets_pr/`, `runs/judge/pr_judge_*` |
| 9 | RL use | E2B never solves it inside the Kaggle clock | `kits/swe-agent/outside/pass_pipeline.sh`, `screen_rank.py`, `screen_rl.sh` | `training/rl/pools/outside_e2b_pass1.txt`, `data/outside/screen_rl_promoted.ids` |

## The steps

### 1. Source and image
- New sources are normalised to the SWE-rebench row format by `training/judge/new_sources.py` (V2 →
  `data/outside/candidates/norm/v2py.parquet`). Rows are exported with their Docker image by
  `kits/swe-agent/outside/export_tasks.py`.
- Check that every image exists on Docker Hub before pulling: `kits/swe-agent/outside/image_exists.py`
  (anonymous manifest HEAD; strips `docker.io/`).
- Test candidates only: created on or after 2025-02-01 (after Gemma 4's cutoff). Parse `created_at` with
  `format="mixed"`; the sources mix formats.

### 2. Gold check
- `kits/swe-agent/outside/gold_check.py <tasks.jsonl> <out>` with `GOLD_RUNS=2`: the reference fix must resolve the
  required tests on both runs, and an empty patch must not. It also records `strict` (the Kaggle scorer's rule:
  exit 0 and nothing failed or errored in the whole run).
- Train: `strict` is recorded, not required, because our reward reads the required tests. Test: `strict` is
  required on both runs.
- Many tasks: `kits/swe-agent/outside/gold_batches.sh <name>` pulls, checks and removes images 40 at a time.
  **Run one image-pulling chain at a time on local Docker**: two at once saturated the link (Docker Hub TLS
  handshake timeouts, 2026-11-02). Remote (revideo): `runs/outside/gold_test_v3/run.sh`, which removes only the
  images it pulled. Many tasks on revideo: `kits/swe-agent/outside/gold_stream.py`, one continuous queue with no
  batch barrier (2026-11-03, see the V2 section below).

### 3. Judge the issue text
- Packets: `training/judge/build_packets.py` (repo at `base_commit`, `TASK.md` with the text the agent sees, the
  reference fix and test changes, read-only for the judge).
- Judge: `training/judge/run_judge.py` (prompt `training/judge/judge_prompt.md`, rubric `docs/judge_rubric.md`;
  R7 = solvable as written). Opus by default; `--model gemini-*` goes through the revideo proxy (see "Models").
- Flagged tasks: `training/judge/run_fixer.py` writes a minimal "Requirements:" note (fixer v2: trim + blind leak
  check), then a blind re-judge of the trimmed note, with the full note as a fallback. The chain as one script:
  `runs/judge/test_v3/run.sh` (same as `runs/judge/kaggle_holdout/run.sh`).
- Drop: leak (the note gives away the fix), unfixable, env (R6: environment problem), note fails the re-judge.
  Approved notes: `data/outside/approved_addenda.json`.
- Second opinion (2026-11-03, after the Opus QA of Gemini's notes): when the trim step drops every line of a note,
  `run_fixer.py` ships the untrimmed note and marks `trim_emptied`. Run `training/judge/second_opinion.py
  --fixer-run R --packets <original-text packets>`: Opus re-judges the original text; solvable → train on the text
  as is, no note; otherwise keep the note. Writes `J/pr/<R>.trim_emptied_decision.json` (first run: 32 of 43 back
  to the plain text).

### 3b. No hints (2026-11-03)
- Kaggle's `hints_text` is empty on all 129 public tasks, and our hints were mostly PR bot comments (codecov,
  coveralls) or review chatter; 5% held a line of the reference fix. So every training row has `hints_text` blanked
  (`training/judge/train_freeze.py`, from `train_v1`).
- A text the judge approved WITH hints shown is re-judged without them: `training/judge/nohint_packets.py
  --ids-file F` (the frozen text, its note if any, hints "(none)") → `run_judge.py --packets J/packets_nohint` →
  fixer + re-judge as in step 3. Which tasks: the user chose high + medium risk only (2026-11-03), i.e. the earlier
  verdict was unsolvable-then-noted, or its evidence cites the hints. Low risk (solvable, hints never cited) is kept.
- Judge new sources on hint-free text from the start; then this step is not needed (Scale-SWE and V2 rows carry no
  hints).

### 4. Manifest
- `kits/swe-agent/outside/manifest.py build` derives `tasks/outside_manifest.csv` from the run artifacts (never
  edited by hand): judge, repair, approved, split (train / heldout / duplicate), gold, graph.
- The usable train pool is `split=train`, `approved=1`, `gold=valid` (6,290 on 2026-11-02).

### 5. Triage label
- `training/judge/train_triage_rows.py` (train) or `test_v3_candidates.py` (test candidates) builds the rows;
  `training/judge/triage_packets.py --rows R --out DIR` builds the packets; `training/judge/run_triage.py --run R
  --ids-file F --packets DIR` labels them (prompt `training/judge/triage_prompt.md` v2, Opus medium).
- Labels: category (bug fix, feature, behaviour change, deprecation, perf, refactor, docs, tooling, compat, other),
  the host's exclusion flags, difficulty 1–5 and the descriptive fields. Calibration and stability:
  `docs/test_v3.md` §1. Sonnet agrees on 96% of categories but missed 6 of 17 hard boundary cases: use Opus, or
  re-calibrate a cheaper model first.

### 6. Code size
- `analysis/code_size.py`: tokens the reference fix adds in **source-code files only** (outside `docs/` and
  `examples/`, lines of at most 1,000 characters). The all-file count inflated small fixes with notebooks, lock
  files, generated code and blobs (`NREL__rdtools-152`: 293,862 → 249). A fix that only deletes lines has 0.

### 7. Filter (`training/judge/train_filter.py --write`)
Drop rules, first match wins (2026-11-02 pool: 6,290 → 6,229):
- `very_large_fix`: over 11,000 code tokens (removed 0). Fixes of 2,000–11,000 are kept as `tier=tail`, at most 3
  per repo. No per-model budget cutoff for E2B or E4B: the 330 s clock cut 0–0.4% of E2B runs at every fix size
  (`analysis/fix_size_budget.py`). For 12B or 31B, measure with a real pass before cutting.
- `host_excluded`: **the host's own list** (data page, "Filtering & De-noising": mechanical refactors,
  documentation-only changes, large-scale automated changes). The triage's `mechanical_refactor` or
  `large_scale_change` flag, or `docs_only` only when no source-code file changes (removed 13). Tooling and runnable
  docs examples stay: Kaggle's public set has them.
- `test_repo`: a `test_v3` repo or a held-out repo (removed 3, `jlowin/fastmcp`).
- `kaggle_like_repo`: repo name matches `fastapi|rich|requests|httpx`, as the RL sampler skips (removed 35).
- `duplicate_change`: the same code change on the same paths as another task; the lowest PR number stays (removed
  10: backports and re-applied changes).
- Leak check to run after any change: `analysis/train_overlap.py` (no test id, no held-out repo, no task with the
  same code change as a test task). `strict` is recorded per task, not filtered.

### 8. PR-text version (Kaggle's form)
- Kaggle shows PR title + blank line + PR body (129/129 public tasks); SWE-rebench shows the linked issue. The
  hidden form is not stated, so tasks keep both versions: the issue text and a `_pr` version.
- `training/judge/fetch_pr_texts.py --order F` (GitHub API, gh token, resumable, waits out rate limits) →
  `training/judge/pr_packets.py --ids-file F --follow /tmp/pr_fetch.done --done-marker M` (packets as texts land;
  repo hard-linked from the issue packet) → `training/judge/run_judge.py --packets J/packets_pr --follow M`
  (judges each packet as it appears).
- Then fixer + leak check + re-judge as in step 3. Never train on a PR text that fails the judge.
- 2026-11-02: running with Gemini 3.8 Flash on the first 50% of the pool, under calibration (see "Models").

### 9. RL use
- E2B pass: `kits/swe-agent/outside/pass_pipeline.sh <name>` (pull → graphs → gold → E2B → remove). Tasks it solves
  inside the Kaggle clock go to `training/rl/pools/outside_e2b_pass1.txt`.
- Screen of the rest: `kits/swe-agent/outside/screen_rank.py` orders `data/outside/screen_rl_deck.ids`;
  `screen_rl.sh` runs 4 tries; tasks solved some of the time go to `data/outside/screen_rl_promoted.ids`. The
  triage difficulty predicts the yield (any solve in 4 tries: difficulty 1 33%, 2 10%, 3 1%).
- The RL sampler's train-only guard (`training/rl/sampler.py`, main's side) reads every `data/outside/test_v*/*.ids`.

## A large intake end to end: SWE-rebench V2 (2026-11-03/04)
The steps above, in the order and with the tools a 2,800-task source used. Rerunnable: every step skips finished work.
1. **Pick** (`training/judge/v2_select.py`): drops (in V1, test repo, Kaggle-like repo, duplicate change, no code
   change, fix > 11k code tokens, no or > 50 FAIL_TO_PASS tests), then Kaggle's code-size mix × 1.5 for losses, a
   **random** sample inside each size bin (user: no ranking), at most 12 per repo → `J/v2/pick.ids`, `select.tsv`.
   User 2026-11-03: past gold, only a size-stratified random 50% at first (`data/outside/v2half.ids`), the other
   half (`v2half2.ids`) later.
2. **No-Docker prep** (`runs/judge/v2_prep.sh`): PR texts by GraphQL, 50 per query
   (`fetch_pr_texts.py --graphql --repo-map`); image check (`image_exists.py`, `WORKERS=32`); issue packets,
   PR packets. Rows: `export_tasks.py --parquet data/outside/candidates/norm/v2py.parquet` → `data/outside/v2pick.jsonl`.
3. **Gold on revideo as one queue** (`kits/swe-agent/outside/gold_stream.py`, launcher `runs/outside/gold_v2pick.sh`):
   no batches. N check slots stay full, images are pulled ahead (`--ahead`, disk guard 150 GB) and each image is
   removed when its task ends; images on revideo before the run are never removed. Live tuning: write a number to
   `<out>/par` or `<out>/pull_par`. `--skip-done` resumes. revideo was CPU/disk-bound at 16–22 slots (~220–370
   tasks/h); more slots did not help. End with removing our `swerebenchv2/*` images only, not `remote_cleanup.sh`:
   other runs' `swerebench/*` images live there too. Result: 2,804 checked, 2,499 sound, 305 not (10.9%).
4. **Judge the PR text only** (Gemini, `run_judge.py`): the PR text is Kaggle's form and, with a note where the tests
   need one, solvable by a capable developer (user 2026-11-04: no issue-text version for V2). The 26 tasks with no PR
   on GitHub are judged on their issue text.
5. **Follow-up chain** (`runs/judge/v2_follow.sh`, env `HALF`, `JUDGE_DONE`, `FIXC`, `RJC`): every 15 min
   `training/judge/v2_ready.py --ids <set>` lists the tasks that are gold-sound and judged (R6 yes dropped) → Opus
   triage (`triage_v2`) in parallel with the notes chain (fixer → leak check → re-judge → full-note fallback); ends
   after gold and the judge are done, then `second_opinion.py`.
6. **Filter** (`training/judge/train_filter.py --pool v2 --write`): the step-7 rules, also deduplicated against the
   V1 pool and with the tail cap counting V1's tail → `results/train_triage/v2_{labels.tsv,keep.ids}`.
7. **Text per task** (`training/judge/v2_texts.py`): as_is, as_is_second_opinion, note, full_note, or a drop reason →
   `J/v2/{text_decisions.tsv,final_texts.jsonl}`.
8. **Triage noted tasks on the text with the note** (`runs/judge/v2_note_triage.sh` → run `triage_v2_note`; user
   2026-11-04). The first triage read the PR text without the note: on 544 noted tasks `fix_spec` vague fell 411 → 20
   and difficulty 4–5 fell 230 → 26 once the note was included.
9. **Re-triage the V1 `_pr` rows on PR text [+ note]** (`training/judge/v1pr_triage_rows.py` → `runs/judge/v1pr_triage.sh`,
   run `triage_v1_pr`; user 2026-11-04): `difficulty`, `fix_spec`, `location_given` and `names_stated` depend on the
   text; category, host flags, `domain_knowledge`, `needs_new_api` and `confidence` stay from the issue-row triage.
10. **Freeze** (`training/judge/train_v2_freeze.py [--write]`): train_v1_1 (issue rows) + `<id>_pr` rows (same task,
   PR text [+ note]) + V2 rows; fields `base_id`, `text_form`, `note`; refuses pending decisions. A task with two rows
   is one task: a sampler draws one of its forms. Decision rules beyond step 3: a trimmed re-judge with no verdict
   falls through to the full-note verdict (as the chain does); R6 yes on the PR text drops that PR version
   (`drop_env`); a judge that hits its 60-turn limit again on a rerun drops it (`drop_no_verdict`). A dropped PR
   version leaves the task's issue row in place.

V2, both halves: 2,804 → gold sound 2,499 → judged, no env 2,482 → filter 2,463 → usable 2,344 (1,252 as written,
48 after the second opinion, 1,003 with a note, 41 with the full note; dropped: 70 no note, 37 leak, 12 note fails).
**train_v2** (frozen 2026-11-04T12:07Z, `data/outside/train_v2/`, `tasks/train_v2.csv`): 14,566 rows, 8,561 tasks =
6,217 issue rows + 6,005 `_pr` rows + 2,344 V2 rows; hints empty on every row. Opus triage, SDK cost estimate: V2
$274 (2,482), V2 noted re-triage $135 (1,045), `_pr` re-triage $622 (6,005). Cap: weekly ≤ 92% (live file
`J/usage_cap.json`).

## Extra steps for a test task
- Candidates: `training/judge/test_v3_candidates.py` (held-out and never-trained repos, post-cutoff, PR text from
  GitHub). Selection: `training/judge/test_v3_select.py` (type × fix-size quotas from the Kaggle target, repo cap,
  tail quota). Checks: `training/judge/test_v3_checks.py` (gold must be strict on 2 runs; the PR text must pass the
  judge, with a note if needed). Freeze: `training/judge/test_v3_freeze.py --write`. A new set is a new version
  (`test_v4`), never an edit of a frozen one. Select on code size (step 6), which `test_v3` predates.

## Models
- Opus 5.5 (medium) through the local Claude login: the default judge, fixer and triage agent. Watch the weekly cap:
  `training/judge/usage_guard.py` (runs pause near the cap).
- Gemini through the agent-video-v2 LiteLLM proxy on revideo (`agent-video-v2/orchestrator/gemini-proxy`, port
  4400, Vertex project `new-aila-test`, user's OK 2026-11-02): open `ssh -f -N -L 14400:127.0.0.1:4400 revideo`,
  key in `J/.gemini_proxy_key` (mode 600, never in the repo), then `--model gemini-3.8-flash`. The SDK's
  `cost_usd` for Gemini is a Claude-price estimate, not the bill. Gemini needs calibration against Opus labels on a
  curated set and then an unseen set before its verdicts count (2026-11-02: Kaggle 122 + unseen 100).
