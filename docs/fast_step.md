<!-- fast_step.md contract
WHAT: the worklog of the fast-step project: one E4B RL step under 5 minutes of wall clock, proven by measurement.
Tests only; the long run needs the user's go. One dated entry per piece of work, newest at the bottom of "Log".
Every number names its source (file, run, box). "Predicted" = worked out before the test; "measured" = read off a run.
The plan table at the top is edited in place as items finish; log entries are never edited (a mistake gets a new
entry). Times are UTC. No verdict words about what can or cannot be reached: tried X, measured Y, reopen-if Z.
-->
# Fast step: one E4B RL step under 5 minutes

**Goal.** A full step (collect 8 mixed groups of 8 tries, update the weights, push them to the rollout servers) in
under 300 s of wall clock, with e4b_m2's learning settings: 8 tries per task, 8 mixed groups per step, `at_cut`
reward, the fixed nudge penalty (c67dfcf), all 2,557 tasks. Start adapter for every test: e4b_m2 step 20
(`runs/rl/e4b_m2_box/dock/e4b_m2_probe/adapter_s0020`, md5 `e77aa15724c7`), with `adapter_guard` on.

**Rules.** Spend cap $80 Vast + $40 EC2, report at 80%. Vast credit never below $35 ($15 floor + $20 for the other
session). No 8x B200 node without the user's go. No box left rented when it is not running a test.

## Plan

| # | Item | State |
|---|---|---|
| 0 | Numbers from e4b_m2's own records (no rental) | done 2026-11-15 |
| 1a | One-GPU speed ratios: RTX 5090, RTX PRO 6000 96 GB, H200 (B200 only if 8 H200 fall short): update tokens/s and tries/min on the same inputs | next |
| 1b | Docker host on EC2 (64 cores, ca-central-1): containers per core, try start time, tool-call round trip | open |
| 1c | Real steps on one multi-GPU box: update tokens/s at 2, 4, 8 trainer GPUs; tries/min per rollout GPU against tries in flight; idle share with `num_warmup_batches` raised | open |
| 1d | Restate the GPUs and Docker hosts needed for under 300 s from 1a-1c | open |
| 2 | Stress test: 3 consecutive steps under 300 s, tries left out under 2%, no tunnel reopens, staleness reported | open |

## Spend

| Date | Item | Vast | EC2 |
|---|---|---|---|
| 2026-11-15 | item 0 (records only) | $0 | $0 |

## Log

### 2026-11-15T17:36Z. Item 0: what e4b_m2's records say (no rental)

Source: `runs/rl/e4b_m2_box/run/` (metrics_*.jsonl, tries/step_*/*/rows.json and ledger.jsonl). The "step-20-like
model" is the policy of steps 10 to 22 (13 steps); steps 1 to 9 ran with the VM still filling and 24 to 52% of tries
left out, steps 25 to 27 with the tunnel stalling.

| Quantity | Napkin (chat, 2026-11-15) | From the records | Note |
|---|---|---|---|
| Tokens in one update, step-20-like model | "about half" of step 30's 7.7 M = 3.9 M | 2.17 M mean, 1.61 to 2.74 M (steps 10-22) | `perf/total_num_tokens`; step 30 had 7.7 M |
| Update tokens/s per trainer RTX 5090 | 1,800 | 1,425 on the California box (steps 10-22, 2 GPUs: 2,790 to 2,997 /s), 1,820 on the North Carolina box (step 30 only, 2 GPUs: 3,639 /s) | two boxes, two numbers; step 30's rows were much longer, so the two are not the same input |
| Tries generated per trained step | "about half" of 460 = 230 | 204 mean (176 to 256) | tries/step_N holds the tries queued at step N |
| Share of full groups that are mixed | about 1 in 7 at step 30 | 29.5% (98 of 332 groups), so 27 groups = 217 tries for 8 mixed groups | steps 10-22 |
| One try, start to finish | 7 to 10 min | 490 s mean, about 650 s at the 90th percentile | `wall_seconds`; per step the mean runs 400 to 581 s |
| Sequences (rows) per try | about 12 at step 30 | 3.5 mean (2.8 to 4.3); 22.6 by step 31 | `stats.rows` |
| Tries per minute per rollout RTX 5090 | 7 | 6.3 at 51 tries in flight per GPU (256 in flight over 5 GPUs, 490 s each) | not known whether the GPU, the Docker link or the harness set this; California reached the VM over a 300 ms route |
| Tries in flight | 256 | 256 = (`num_warmup_batches` 3 + 1) x 8 groups x 8 | |

**What a 300 s step needs, from these records (predicted, to be checked by 1a-1c):**

- **Generation:** 217 tries per 300 s = 43 tries/min. At 6.3 tries/min per rollout 5090 that is 6.9 rollout 5090s.
- **Tries in flight:** 217 x 490 / 300 = 354, so `num_warmup_batches` 5 (384 in flight) and a Docker host that holds
  about 400 containers.
- **Update:** 2.17 M tokens in 240 s (60 s left for the weight push and the checkpoint) = 9,000 tokens/s; a 2.74 M
  step needs 11,400. At 1,425 to 1,820 per 5090 that is 5 to 8 trainer 5090s, if tokens/s grows in line with the
  GPU count (not measured: every e4b_m2 step trained on 2).
- **Together: 12 to 15 RTX 5090s.** One 8x 5090 box falls short on these numbers by about half. One 8-GPU node of a
  larger card needs about 1.6 to 1.9 times a 5090 per GPU on both jobs; item 1a measures that ratio.
- **Staleness:** a 490 s try spans 1.6 steps of 300 s, so most tries are trained 1 to 3 versions after they were
  sampled. The queue drops a try at staleness above 4 (`max_off_policy_threshold`).

**Corrections to the chat napkin of 2026-11-15:** the step-20-like update is 2.17 M tokens, not 3.9 M; tokens/s per
5090 is 1,425 to 1,820, not a flat 1,800; "one 8x 5090 box at about 10 minutes a step" stands (8 mixed groups need
about 34 rollout-GPU-minutes and 20 to 25 trainer-GPU-minutes), but 5 minutes on that box does not follow from the
records.

**AWS quota (read 2026-11-15T17:33Z):** 96 standard vCPUs on demand and 96 spot in each of ap-south-1 and
ca-central-1. ap-south-1 has a 64-vCPU host of another session running (not ours), so a 64-vCPU host of ours fits in
ca-central-1 only; a 192-vCPU host needs a quota raise.

### 2026-11-15T17:38Z. Item 0b: where one try's time goes (records only)

(The entry above first carried 17:40Z, written before the clock was read; its heading now says 17:36Z.)

Source: 599 kept tries sampled from queue steps 12, 16, 20, 22 (California box, 5 rollout GPUs) and 31 (North
Carolina box, 2 rollout GPUs), 120 per step, seed 0. Each try's `requests.jsonl.gz` gives every model call's start
(`response.created`, whole seconds, so 0.5 s is taken off each call) and end (`utc`); `run.log` gives the try's
start. Script: `analysis/fast_step_try_time.py 12,16,20,22,31 120 out.json`; the per-step table of item 0 is
`analysis/fast_step_try_stats.py`.

| Per try (mean) | California, steps 12-22 (479 tries) | North Carolina, step 31 (120 tries) |
|---|---|---|
| Link to the Docker VM | about 300 ms route | 34 ms |
| Tries in flight per rollout GPU | 51 | 128 |
| Wall | 520 s | 575 s |
| Before the first model call (container start, harness start) | 102 s | 39 s |
| Model calls | 175 s | 449 s |
| Tool calls (gap between a reply and the next call) | 104 s, 4.3 s per call | 65 s, 0.9 s per call |
| After the last reply (tests, clean-up) | 138 s | 21 s |
| Not model, total | 344 s | 125 s |
| Output tokens | 11,405 | 10,260 |
| Model calls | 25 | 72 |
| Prompt tokens per call | 9,000 | 8,900 |
| Output tokens/s of one running call | 65 | 23 |
| Calls running per GPU (tries in flight x model share) | 17 | 100 |
| Output tokens/s per rollout RTX 5090 | 1,115 | 2,300 |

**What this changes:**

- "Tries per minute per rollout GPU" (6.3) was not a GPU number. On California two thirds of a try's wall time was
  the link and the host, and each GPU ran only 17 calls at once. The GPU number is output tokens/s: 2,300 per 5090
  with 100 calls running (the one loaded reading on hand; where it levels off is not measured).
- **Generation for a 300 s step:** 217 tries x 11,400 output tokens = 2.47 M tokens = 8,250 tokens/s = 3.6 rollout
  5090s at 2,300 each (was: 6.9).
- **Per-try time that no GPU buys back:** 125 s on a 34 ms link, 344 s on the 300 ms route. The Docker host has to
  sit close to the GPU box; item 1b measures the 125 s on EC2.
- **GPUs for 300 s, restated: 9 to 12 RTX 5090s** (3.6 rollout + 5 to 8 trainer). One 8x 5090 box is predicted at
  5 to 6.5 minutes a step: with 4 + 4, generation 268 s and the update 298 to 381 s. An 8-GPU node of a larger card
  needs about 1.15 to 1.5 times a 5090 per GPU.
- **Tries in flight:** 217 x (125 s + 175 to 450 s of model time) / 300 = 217 to 416, so `num_warmup_batches` 3 to 6.
- The update is now the larger half of the GPU work: 20 to 25 GPU-minutes a step against about 18 for generation.

### 2026-11-15T17:43Z. Item 1a started: three one-GPU boxes rented

- **Benchmark:** `training/verl_ext/ref/gpu_bench.py`, two jobs on one GPU, the same inputs on every card (the frozen
  slice of run 9's step 14, the e4b_m2 step-20 adapter):
  - `update`: verl's FSDP actor as its worker builds it, forward + backward over the slice's first rows up to
    300,000 tokens (median row 11,249 tokens), two timed passes. Tokens/s.
  - `serve`: the rollout server with the 65 top log-probs and V5's cut answers the slice's 341 requests at 512
    output tokens each, with 32, 100 and 200 in flight. Output tokens/s.
- **Driver:** `training/verl_ext/env/bench_box.sh <instance> <host> <port> <name>`: sets the box up, runs both jobs,
  brings the JSON to `runs/rl/fast_step/`, destroys the box (at once on success, after 20 min on a failure, at 90 min
  in any case).
- **RTX 5090 numbers already on hand (this machine, 2026-11-09), the control for the rented 5090:**
  - serve: 1,558 output tokens/s at 32 in flight, 2,254 at 200 (`runs/rl/ref/e4b_v9_s0014_g4/replays/serve_cost.json`,
    65 log-probs with V5). The North Carolina box read 2,300 with 100 calls running (item 0b).
  - update: a 28,672-token row in 19.1 s = 1,500 tokens/s (`replays/trainer_memory.json`, our old trainer, one GPU).
- **Boxes (Vast, rented 17:43Z):** 60817228 RTX 5090 California $0.71/h; 60817229 RTX PRO 6000 S 96 GB Michigan
  $1.58/h; 60817232 H200 NVL 140 GB Colorado $3.62/h. Together $5.91/h. Vast credit before: $140.92.
- **Vast's own score (`dlperf`) for these offers:** 5090 199, RTX PRO 6000 S 279, H200 NVL 453: ratios 1.4 and 2.3
  to a 5090. Predicted; the benchmark measures ours.
