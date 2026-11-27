<!-- docs/README.md contract
WHAT: the index of this competition's write-ups, plus the handful of facts every other doc assumes. One line per doc.
A new write-up goes in this folder and gets a line here, under its topic. The journal (../journal.md) stays the event
history; these files are the current picture and are updated in place.
-->
# Gemma 4 developer agent: docs

One topic per file. Each file says in its title or first lines how old it is. Start with
[competition.md](competition.md) and [splits.md](splits.md).

## The competition and the local scorer

| file | what it holds |
|---|---|
| [competition.md](competition.md) | The competition in one page: metric, scorer, allowed models, submission format, deadlines |
| [bench_report.md](bench_report.md) | Speed tests and solve counts for every model on the RTX 5090, in plain language |
| [measured_numbers.md](measured_numbers.md) | Output-token budgets per model, fixed run settings, where the sampling config lives, Kaggle speeds |
| [pass_histogram_e2b.md](pass_histogram_e2b.md) | E2B pass counts over 8 tries per task: how many tasks pass on some tries and fail on others |
| [code_graph_builder.md](code_graph_builder.md) | The code-graph builder: rebuilds all 127 official graphs exactly (nodes, texts, edges) |
| [embeddings.md](embeddings.md) | The official node embeddings: what they are, why they cannot be rebuilt, what they are worth to the agent |

## Tasks and data

| file | what it holds |
|---|---|
| [splits.md](splits.md) | The current train / test split in one page (frozen 2026-11-16): `test_v5`, the big and the small train set |
| [test_v5.md](test_v5.md) | The test set: 130 outside tasks at Kaggle's difficulty mix + 69 Kaggle tasks, how it was built, first scores |
| [task_intake.md](task_intake.md) | The steps every new outside task goes through (source, gold check, judge, triage, filters), each with its rule and script |
| [outside_data.md](outside_data.md) | Outside task sets and solved-run sets, and the graph-tools A/B result |
| [outside_tasks_judge.md](outside_tasks_judge.md) | The task-quality judge on 7,137 SWE-rebench tasks: 60.5% solvable as written, reasons, repair pilot |
| [judge_rubric.md](judge_rubric.md) | The rubric the task-quality judge answers |
| [train_set_relevant.md](train_set_relevant.md) | How the Kaggle-shaped train set was chosen: what "like Kaggle" means measured on the data |
| [test_v3.md](test_v3.md) | The earlier test set (120 tasks, 2026-11-02): type and fix-size mix, selection rules, checks |

## Prompts

| file | what it holds |
|---|---|
| [pe_report.md](pe_report.md) | Prompt and skill work on base E4B, plain report: what was tried in 12 runs, how the model behaved, why tries fail |
| [pe_rounds.md](pe_rounds.md) | The same rounds with paired statistics, round by round |

## Supervised fine-tuning

| file | what it holds |
|---|---|
| [sft.md](sft.md) | The SFT worklog: every SFT step from 2026-10-22 on, one entry per event |
| [training_prep.md](training_prep.md) | Training data on hand at the start (2026-10-15) and the tools that make it |

## Reinforcement learning and distillation

| file | what it holds |
|---|---|
| [../training/rl/README.md](../training/rl/README.md) | How the RL code is laid out: one step phase by phase, token capture, scoring the sampled token over vLLM's kept set |
| [rl_notes.md](rl_notes.md) | RL on E2B in plain words: runs 2 to 5, the run-5 collapse and its cause, KL sizing |
| [rl_improvement.md](rl_improvement.md) | What the first long E4B run showed, the checks done, the changes for the next run, the graded-at-cut reward |
| [trace_analysis_15_nov.md](trace_analysis_15_nov.md) | Why tries go unsolved in the E4B RL runs: right file but failing tests, wrong file, failed edits |
| [async_rl.md](async_rl.md) | Design and build plan for async RL on verl's trainer: decisions, recipe, architecture, phases |
| [fast_step.md](fast_step.md) | Worklog: one E4B RL step under 5 minutes of wall clock, by measurement |
| [task_sampler.md](task_sampler.md) | Proposals for the RL task sampler; the measurements are in [task_sampler_study.md](task_sampler_study.md) |
| [opd.md](opd.md) | On-policy distillation from Gemma 4 31B into the small models: setup, what was built, the live test |
| [qa_trainer_multigpu_2026-11-01.md](qa_trainer_multigpu_2026-11-01.md) | Adversarial QA of the multi-GPU trainer changes, every number re-derived |

## Research notes and parked ideas

| file | what it holds |
|---|---|
| [training_research.md](training_research.md) | Research notes with links: SWE task datasets, the Gemma 4 LoRA stack, RL frameworks (2026-10-15) |
| [distillation_research.md](distillation_research.md) | How industry distills from open models, licences and competition rules, teacher cost (2026-11-02) |
| [sandbox_hosting_options.md](sandbox_hosting_options.md) | Parked: where to host task containers (one big VM, Modal, Cloudflare) |

## Pages

- [Kaggle Task Difficulty Map](https://claude.ai/artifact/75gxCWqCzaN8C4kiVScza2): the 129 Kaggle tasks by task type; code `analysis/task_features.py`
- [Kaggle Task Texts](https://claude.ai/artifact/9NfRz33Z9EcA2LWzFHSWvC): all 129 Kaggle problem statements as the agent reads them; built by `analysis/kaggle_texts_page.py`

## How the work was driven

[autopilot/](autopilot/README.md): the Claude Code setup that drove the work (playbook, design, decision cards).

## Facts the docs assume

- **Tasks:** 129 public Kaggle tasks (fastapi 67, rich 48, requests 13, httpx 1) in `tasks/manifest.csv`. 6 are
  unscoreable and left out of every run (`split=excluded`, reason in `excluded_reason`): 4 where even the real fix
  fails, 2 where an empty patch passes. Runs use the other 123 (selector `usable`). The `split` values `tune` / `holdout`
  are the first split (October); the split in use since 2026-11-16 is in [splits.md](splits.md).
- **Models allowed on Kaggle:** Gemma 4 31B, 12B, E4B, E2B, one per submission. Qwen 27B is a local reference only.
- **Kaggle scoring:** one task at a time on 4× L4, about 120 tasks in 12 h, so about 6 min per task.
- **Time formula:** task seconds ≈ output tokens ÷ decode speed + 1.9 s per tool call + new prompt tokens ÷ prefill
  speed + 30 s setup (profiles in `kits/swe-agent/run/kaggle_time_profiles.json`).
- **Run ledger:** every task run is one row in `results/task_runs.jsonl`, with its settings pinned in the row.
- **Machine:** RTX 5090 32 GB, 12 CPU cores, 93 GB RAM, 122 GB free disk (2026-10-17), no CUDA compiler.
