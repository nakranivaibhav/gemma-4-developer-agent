# Agents

An agent folder is exactly what the competition accepts as a submission: `agent.yaml` (model, tools, sub-agents),
`prompts/`, `configs/sampling.yaml`, `eval_config.yaml`, and optional LoRA `adapters/`. Each folder here is
byte-for-byte as it ran. Every ledger row in `results/task_runs.jsonl` pins the sha256 of each file of the agent it
ran, so a result can be traced back to its folder.

Run one with `make run AGENT=agents/<name> TASKS=<selector>` (see `kits/swe-agent/README.md`).

This folder keeps the agents that the code, the tests or a headline result still point at. The other 37 folders
(single prompt-section arms, duplicate arms, harness probes, rounds that led nowhere) are in git at the tag
[`pre-cleanup-2026-11-27`](https://github.com/nakranivaibhav/gemma-4-developer-agent/tree/pre-cleanup-2026-11-27/agents).

Adapter weights: the starter's placeholder adapters (`lora_B` all zeros, 213 KB) are in git. Trained LoRA weights
(hundreds of MB) are not; the folder then holds only `adapter_config.json`.

## Baselines

| agent | model | what it is |
|---|---|---|
| `sample` | 31B | the competition's starter agent, unchanged |
| `out8k` | 31B | `sample` with max output tokens 8,192: the first full baseline |
| `r03_lean` | 31B | system prompt cut to about half (340 words): the "lean" agent |
| `lean_12b`, `lean_e4b`, `lean_e2b` | 12B, E4B, E2B | the lean agent with the model name switched |
| `lean_qwen` | Qwen 27B | the lean agent on a reference model that the competition does not allow |

## Code-graph tools A/B (E2B, 123 tasks x 8 samples per round)

| agent | what it is | solved per round |
|---|---|---|
| `e2b_t07` | `lean_e2b` at temperature 0.7, all 9 tools | 72, 78 |
| `e2b_t07_nograph` | without the 3 code-graph tools | 54 |
| `e2b_t07_nosimilar` | without `search_similar_code` only | 66, 58 |

Details: `docs/embeddings.md`, `docs/pass_histogram_e2b.md`.

## Short prompt, 8 tools (the base for the first SFT and RL runs)

| agent | model | what it is |
|---|---|---|
| `r08_lean_facts` | E2B | a 167-word facts-only prompt, no analyzer sub-agent |
| `r09_e2b_8tool`, `r09_31b_8tool` | E2B, 31B | the same prompt with `search_similar_code` off (8 tools) |
| `r09_e2b_8tool_sft`, `r09_e2b_8tool_sft_v2` | E2B | plus a LoRA slot for the first SFT adapters |

## Prompt and skill rounds on base E4B

`e4b_pe_r2`, `e4b_pe_r4`, `e4b_pe_r7`, `e4b_pe_r9`: four of the 13 rounds in `docs/pe_rounds.md`, kept because the
tests use their skill scripts (`check`, `retry-edit`).

## SFT agents

| agent | model | what it is |
|---|---|---|
| `teacher_31b_merge2` | 31B | the teacher that records solved runs for SFT data |
| `pe_12_merge_e2b_lora`, `pe_12_merge_e4b_lora` | E2B, E4B | the student: same prompt family, T 0.2, 28 calls, 8 minutes, one LoRA slot |

## RL start agents

The agent an RL run samples with. The run's config names it (`training/configs/`, `training/verl_ext/config/`).

| agent | model | what it is |
|---|---|---|
| `rl_start_e2b_zero` | E2B | the 8-tool agent with a zero LoRA: the start of the E2B runs |
| `rl_start_e2b_pe05`, `_t1`, `_full` | E2B | a longer prompt; `_t1` and `_full` at temperature 1.0 for on-policy distillation |
| `rl_start_e4b_pe05_t1`, `rl_start_e4b_merge2_t1` | E4B | E4B start agents for on-policy distillation |
| `rl_start_e4b_sft50`, `_t1` | E4B | the SFT prompt, 50 tool calls, 8 minutes: the start of the E4B runs |
| `rl_start_e4b_c420_c32` | E4B | the same with 32 tool calls: run `e4b_c420_maxrl` |

## Submitted to Kaggle

| agent | what it is | public score |
|---|---|---|
| `sub01_base_l100_t55` | 31B, the starter agent with max output 8,192, 5.5 minutes per task | 0.12 |
| `sub03_e2b_sft_lean_t55` | E2B + the first SFT LoRA | 0.00 |
| `sub04_e4b_lean_t55` | E4B base, short prompt, 8 tools | 0.01 |
| `sub05_e2b_rl5s5` | E2B + an RL LoRA (run 5, step 5) | 0.05 |
| `sub09_e4b_pe05` | E4B base + the prompt that won the prompt rounds | 0.06 |
| `sub12_e2b_dagger_all` | E2B + an SFT LoRA trained on teacher takeovers | 0.03 |

The full list of 17 submissions is in the top-level `README.md`.
