<!-- docs/README.md contract
WHAT: the index of this competition's write-ups, plus the handful of facts every other doc assumes. One line per doc.
A new write-up goes in this folder and gets a line here. The journal (../journal.md) stays the event history;
these files are the current picture and are updated in place.
-->
# Gemma 4 developer agent: docs, as of 2026-10-20

Focus now: training only (curate SWE data, then RL). Kaggle submissions are parked.

## Docs

| file | what it holds |
|---|---|
| [competition.md](competition.md) | The competition in one page: metric, scorer, allowed models, submission format, deadlines |
| [bench_report.md](bench_report.md) | Speed tests and solve counts for every model on the RTX 5090, in plain language |
| [measured_numbers.md](measured_numbers.md) | Output-token budgets per model, fixed run settings, where the sampling config lives, Kaggle speeds |
| [pass_histogram_e2b.md](pass_histogram_e2b.md) | E2B pass counts over 8 tries per task: how many tasks are in the mixed band |
| [outside_data.md](outside_data.md) | Outside task sets and solved-run sets, the adapter we need, graph-tools A/B result, plan for the first outside run |
| [outside_tasks_judge.md](outside_tasks_judge.md) | task-quality judge on 7,137 SWE-rebench tasks: 60.5% solvable as written, reasons, clean pool, held-out repos, repair pilot (2026-10-25) |
| [code_graph_builder.md](code_graph_builder.md) | Our code-graph builder: rebuilds all 127 official graphs exactly (nodes, texts, edges) |
| [embeddings.md](embeddings.md) | The official node embeddings: what they are, why we cannot rebuild them, what they are worth to the agent; decision: random vectors for outside repos |
| [training_prep.md](training_prep.md) | Local training data on hand, the tools that make it, open training steps |
| [training_research.md](training_research.md) | Full research notes with links: datasets, Gemma 4 LoRA stack, RL frameworks |
| [rl_notes.md](rl_notes.md) | RL on E2B in plain words: run 2 result and cause, run 3 changes, KL sizing, published KL values, DAPO/DeepSWE ideas; section 7: the run-5 collapse (entropy proxy, where the gradient went, ranked mitigations; `analysis/rl_run_probe.py`); 7.5 item 2 built as support scoring (2026-11-03) |
| [../training/rl/README.md](../training/rl/README.md) | The RL loop's own README; section "Support scoring" (2026-11-03): scoring the sampled token over vLLM's kept set (`model.score_support: topk_topp`), what was measured (one-token sets at 67-73% of positions, set agreement with vLLM, mismatch dilution, memory and time), what is open (KL at one-token positions, `<channel|>` join-rule outliers) |
| [distillation_research.md](distillation_research.md) | How industry distills from open models (OPD, SWE trajectory SFT, logit KD), licences + Kaggle rules, teacher cost; fit for us (2026-11-02) |
| [opd.md](opd.md) | On-policy distillation from Gemma 4 31B into E2B (2026-11-14): setup, what was built (patch O1, metrics M2), the teacher at the student's temperature (patch O2), the decision left before a run (one-token kept sets), top-k / top-p, the live Vast test |
| [task_intake.md](task_intake.md) | The steps every new outside task goes through (source, gold, judge, manifest, triage, code size, filter, PR-text version, RL use; extra test steps; models), each with its rule and script (2026-11-02) |
| [splits.md](splits.md) | START HERE for data: the current train / test split in one page (frozen 2026-11-16): test_v5, the big and the small train set, the rules, what a training session has to do |
| [test_v3.md](test_v3.md) | The frozen local test set (120 tasks, 2026-11-02): Kaggle-like type × fix-size mix and PR text, the triage agent and its calibration, selection rules, gold + text checks, what is short |
| [Kaggle Task Difficulty Map](https://claude.ai/artifact/75gxCWqCzaN8C4kiVScza2) | artifact: the 129 Kaggle tasks by task type (profile per type, clock tiers per type, fix size per type, every task by type, bug fixes up close); data in `results/task_map/`, code `analysis/task_features.py` (2026-11-02) |
| [Kaggle Task Texts](https://claude.ai/artifact/9NfRz33Z9EcA2LWzFHSWvC) | artifact: all 129 Kaggle problem statements exactly as the agent reads them, words beyond the title vs our train texts, by repo, what the harness sends; page built by `analysis/kaggle_texts_page.py` (2026-11-02) |
| [autopilot/](autopilot/README.md) | The Claude Code autopilot that drives the work: playbook, design, decision cards |
| [rl_improvement.md](rl_improvement.md) | Improving and debugging the RL runs, from the E4B long run e4b_long1 (2026-11-13): what the run showed, checks done, changes proposed for the next run with their status, the graded-at-cut reward |
| [task_sampler.md](task_sampler.md) | The next RL task sampler (2026-11-13, proposals): the class-mix idea weighed on e4b_long1's data, other ideas ranked, the first version to build; full study in [task_sampler_study.md](task_sampler_study.md) |
| [train_set_relevant.md](train_set_relevant.md) | A Kaggle-shaped RL train set (2026-11-13, proposal): what "like Kaggle" means measured on our data, what E4B solves at each difficulty, a 1,000-task set (PR text, no note, small fix) dealt in full, and the left-out tasks as reserve. 2026-11-14: an Opus judge with two yes/no questions (fair; same kind of change as a Kaggle task) audits the 1,000 and picks the rest in three rounds that cover every candidate task, giving one set of 2,557 tasks for every model (978 + 690 similar + 889 hard); a task's "Requirements:" note is worked into its PR text (761 in the set, 2,921 texts in all) and 57 tasks carry a PR text that Opus wrote for a task with an issue row only, each text checked for added and lost facts; with the judge's calibration, its check against the teacher, the smoke runs and the cost |
| [fast_step.md](fast_step.md) | WORKLOG (2026-11-15, open): one E4B RL step under 5 minutes of wall clock, proven by measurement. Item 0, from e4b_m2's own records: a step-20-like update is 2.17 M tokens, a 5090 trains 1,425 to 1,820 tokens/s, 217 tries make 8 mixed groups, a try takes 490 s, so 300 s needs 12 to 15 RTX 5090s on these numbers. Next: one-GPU speed ratios, the EC2 Docker host, real steps. |

## Facts the docs assume

- **Tasks:** 129 public tasks (fastapi 67, rich 48, requests 13, httpx 1). 46 are holdout (`split=holdout` in
  `tasks/manifest.csv`, all rich) and never go into training. 6 are unscoreable and left out of every run (`split=excluded`, reason in `excluded_reason`):
  4 where even the real fix fails, 2 where an empty patch passes. Runs use the other 123 (selector `usable`):
  77 training + 46 holdout.
- **Models allowed on Kaggle:** Gemma 4 31B, 12B, E4B, E2B, one per submission. Qwen 27B is a local reference only.
- **Kaggle scoring:** one task at a time on 4× L4, about 120 tasks in 12 h, so about 6 min per task.
- **Time formula:** task seconds ≈ output tokens ÷ decode speed + 1.9 s per tool call + new prompt tokens ÷ prefill
  speed + 30 s setup (profiles in `kits/swe-agent/run/kaggle_time_profiles.json`).
- **Run ledger:** every task run is one row in `results/task_runs.jsonl`, with its settings pinned in the row.
- **Machine:** RTX 5090 32 GB, 12 CPU cores, 93 GB RAM, 122 GB free disk (2026-10-17), no CUDA compiler.
- [Sandbox hosting options](sandbox_hosting_options.md) — parked: ephemeral big VM vs Modal vs Cloudflare for task containers (2026-10-27)
- [QA: run-4 trainer changes](qa_trainer_multigpu_2026-11-01.md) — adversarial QA 2026-11-01: real-model 2-rank DDP matches 1 process only with DDP broadcast_buffers off; the FSDP CPU test was really DDP; sampler/loop defects; every trial-run and rl_notes number re-derived
- [E4B trace analysis, 2026-11-15](trace_analysis_15_nov.md) — why tries go unsolved in RL run e4b_m2 (steps 1-26) vs e4b_long1 and the test checks: 52% right file but 0 target tests pass, 17% wrong file, failed edits; reads 4x up and testing halved during training (also on test tasks); testing does not separate winners from losers in a group; Docker connection-error retry + reward exclusion
- [Prompt and skill rounds on base E4B](pe_rounds.md) — rounds 0-12 on test_v4 x 2 with paired statistics: bundle prompt beats lean (+3.1 points, P 0.98), equals the start prompt on Kaggle so far; no skill moved the score; which instructions E4B follows; failure counts from traces (2026-11-16)
- [test_v5: a test set meant to read closer to the leaderboard](test_v5.md) — 130 new outside tasks at Kaggle's difficulty mix + 69 kept Kaggle tasks; the train set after (2,602 judged tasks + 50 Kaggle); what SFT and RL have to change; which earlier runs overlap (2026-11-16)
- [Prompt and skill work on E4B: plain report](pe_report.md) — what was tried in 12 runs, how the model behaved, why tries fail; no version beat the start prompt (2026-11-16)
