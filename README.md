# Gemma 4 Developer Agent

A personal project built around the Kaggle competition
[Google - The Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent). The task: a
coding agent on Gemma 4 gets a real Python repository and an issue, works in an offline sandbox with 9 fixed tools,
and must produce a patch that makes hidden tests pass. A submission is config only (prompts, tool list, sampling,
LoRA adapters), and the scorer gives about 6 minutes per task on 4x L4 GPUs. The competition in one page:
[docs/competition.md](docs/competition.md).

This repo is the whole working setup: a local copy of the scorer, a test set built to read like the leaderboard,
prompt experiments, supervised fine-tuning, and reinforcement learning on the small Gemma 4 models, all on one
RTX 5090 plus rented GPU boxes. Shared under the competition rules (public code, Apache-2.0).

## What was built

| part | what it does | where |
|---|---|---|
| Local scorer | Runs an agent folder on tasks the way Kaggle does: vLLM with the 4-bit model, an offline Docker sandbox per task, the hidden tests on the patch. Every task-run is one ledger row with its settings pinned. | [kits/swe-agent/](kits/swe-agent/README.md) |
| Sandbox repair | In the competition image as shipped, the real fix passes 43 of 129 public tasks. In the repaired image it passes 125. | [kits/swe-agent/sandbox/](kits/swe-agent/sandbox) |
| Kaggle clock | Replays a trace at the scorer's measured speeds (decode, prefill, per tool call), so a local run is cut where Kaggle would cut it, on any machine. | [kits/swe-agent/run/](kits/swe-agent/run), [results/kaggle_speed/](results/kaggle_speed) |
| Code-graph builder | Rebuilds all 127 official code graphs exactly: 367,985 nodes, every text, 226,247 edges. Needed to give outside repos the same graph tools. | [graph/](graph), [docs/code_graph_builder.md](docs/code_graph_builder.md) |
| Outside tasks | 7,137 SWE-rebench pull requests taken through an LLM judge (60.5% solvable as written), triage and filters into frozen train and test sets. | [training/judge/](training/judge), [docs/task_intake.md](docs/task_intake.md) |
| Test set `test_v5` | 69 Kaggle sample tasks + 130 outside tasks picked to match Kaggle's difficulty mix, 2 tries each. | [docs/test_v5.md](docs/test_v5.md), [docs/splits.md](docs/splits.md) |
| SFT | LoRA fine-tuning of E2B and E4B on solved runs: teacher runs, the model's own passing runs, teacher takeovers of failed runs. | [training/](training), [docs/sft.md](docs/sft.md) |
| RL | On-policy RL with a LoRA adapter on the production serving stack. Exact token capture through a proxy (nothing is re-tokenized), grouped tries per task, rewards from the hidden tests. First a step-by-step loop, then async RL on [verl](https://github.com/volcengine/verl)'s trainer across several GPUs. | [training/rl/](training/rl/README.md), [training/verl_ext/](training/verl_ext), [docs/rl_notes.md](docs/rl_notes.md) |
| On-policy distillation | Gemma 4 31B scores the small model's own tokens as the training signal. | [docs/opd.md](docs/opd.md) |
| Adapter guard | Every eval proves which weights answered: adapter file hashes, the server's adapter list, and the adapter name on every captured request. | [training/verl_ext/env/adapter_guard.py](training/verl_ext/env/adapter_guard.py) |

## Results

### Models out of the box (local, repaired sandbox, 123 usable public tasks)

| model | tasks solved per run |
|---|---|
| Gemma 4 31B | 60.5 of 123 (49%), average of 2 runs |
| Gemma 4 12B | 31 (25%) |
| Gemma 4 E4B | 18 (15%) |
| Gemma 4 E2B | 7.3 (6%) |
| Qwen3.8 27B (reference, not allowed) | 60 (49%) |

The code-graph tools help: E2B over 123 tasks x 8 samples solves 72 with the graph tools and 54 without
(P(no-graph better) = 0.007). [docs/embeddings.md](docs/embeddings.md)

### E4B on `test_v5` (398 tries, cut at 480 Kaggle-seconds)

| what ran | solved of 398 |
|---|---|
| base E4B, the same bundle run twice | 77, then 71 |
| SFT adapter `v7_clean_e23`, run twice | 85, then 74 |
| RL run `e4b_small3`, step 64 | 86 |
| RL run `e4b_rubric1b`, step 48 | 88 |
| RL run `e4b_rubric1b`, step 96 | 59 (of 396) |

Two runs of the identical base bundle differ by 6 solves, and 52 of the 398 tries flip between them. No adapter
is clearly outside that spread, and a long RL run can go well below base.

### Kaggle public leaderboard

About 120 hidden tasks, so one task is about 0.008. An unchanged resubmission (sub14) scored 0.03 both times.

| # | model | what was submitted | public score |
|---|---|---|---|
| 01 | 31B | starter agent, max output 8,192 tokens | 0.12 |
| 03 | E2B | first SFT LoRA | 0.00 |
| 04 | E4B | base, short prompt, 8 tools | 0.01 |
| 05 | E2B | RL LoRA (run 5, step 5) | 0.05 |
| 06 | E2B | RL LoRA (run 7, step 8) | 0.01 |
| 07 | E4B | RL LoRA (run 8, step 14) | 0.05 |
| 08 | E4B | RL LoRA (run 9, step 14) | 0.05 |
| 09 | E4B | base + the prompt that won the prompt rounds | 0.06 |
| 10 | 31B | the same prompt as 09 | 0.10 |
| 11 | E4B | base + a public prompt bundle | 0.05 |
| 12 | E2B | SFT LoRA from teacher takeovers | 0.03 |
| 13 | E4B | SFT LoRA, round 1 | 0.06 |
| 14 | E4B | base, the SFT prompt, 50 tool calls | 0.03, 0.03 |
| 15 | E4B | 14 + SFT LoRA | 0.05 |
| 16 | E4B | 14 + RL LoRA (`e4b_small3`, step 64) | 0.06 |
| 17 | E4B | 14 + RL LoRA (`e4b_rubric1b`, step 48) | 0.05 |

### What the numbers say

- **The small models sit in a narrow band.** Every E4B and E2B submission scored between 0.00 and 0.06. Local gains
  of 5 to 10 solves on 398 tries are about the size of the run-to-run spread, and they did not move the leaderboard.
- **Local and leaderboard scores are far apart.** E4B solves about 21% of the Kaggle sample tasks locally and 0.06 on
  the hidden set, which comes from private repositories.
- **Copying a strong teacher's style breaks a small student.** An adapter trained only on teacher turns solved 17 of
  398: it kept calling tools and rarely edited or submitted. Training on the student's own passing runs stayed
  healthy.
- **RL gains peak and then fall.** `e4b_rubric1b` rose to 88 at step 48 and fell to 59 by step 96.

The write-ups behind each line are indexed in [docs/README.md](docs/README.md).

## Where everything is

```
kits/swe-agent/  the run machinery: sandbox image, model server, runner, gold check, benchmarks, outside tasks,
                 scripts for remote GPU boxes and Docker hosts
agents/          agent folders exactly as they ran: baselines, RL start agents, submissions (agents/README.md)
tasks/           manifest.csv (the 129 Kaggle sample tasks), outside_manifest.csv, the frozen test and train lists
results/         task_runs.jsonl and outside_task_runs.jsonl: one row per task-run; small summaries; Kaggle speed tests
graph/           code-graph builder and the exact-match check against the official graphs
training/        SFT (sft_*.py, gemma_lora.py), RL (rl/, verl_ext/), the task judge (judge/), run configs
analysis/        the scripts behind the numbers in docs/: paired tests, trace and failure stats, set building
docs/            write-ups, one topic per file
journal.md       the research log: one line per event, append-only
CLAUDE.md        operating rules for the Claude Code sessions that drove the work (.claude/, .codex/, tools/)
```

Not in git: `data/` (competition data, model weights, task images), `envs/` (Python environments), `runs/` (run
outputs: traces, patches, test logs, trained adapters).

## Quick start

Needs Linux, an NVIDIA GPU, Docker, `uv`, `make`, and a Kaggle account that has accepted the competition rules
(`KAGGLE_USERNAME` / `KAGGLE_KEY` set).

```bash
make setup                                   # data, E2B weights, Python env, sandbox image
make serve SIZE=e2b                          # model server in the background
make run AGENT=agents/e2b_t07 TASKS=smoke6   # 6 tasks; results in runs/ and results/task_runs.jsonl
make down
```

Details and options: [kits/swe-agent/README.md](kits/swe-agent/README.md).

## How the work was driven

The work ran inside [Claude Code](https://claude.com/claude-code) sessions under a written contract: `CLAUDE.md`
holds the rules (dates from the shell, facts with their numbers, no verdicts without evidence, long runs detached
with a watchdog), and every decision and measurement is one line in `journal.md`. Several sessions worked in
parallel in git worktrees, each on its own track (prompts, SFT, RL, distillation). See
[docs/autopilot/README.md](docs/autopilot/README.md).

## License

Apache License 2.0, see [LICENSE](LICENSE). The competition data, the model weights and the competition's own
harness (`swegemma`, `adk-submission`) are not part of this repo and keep their own terms.
