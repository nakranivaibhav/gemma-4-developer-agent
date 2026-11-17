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

**Rules.** Spend cap $80 Vast + $40 EC2, report at 80% (2026-11-16: the user approved a new Vast cap for run fs6,
about $25 more, so about $105). Vast credit never below $35 ($15 floor + $20 for the other
session). No 8x B200 node without the user's go. No box left rented when it is not running a test.

## Plan

| # | Item | State |
|---|---|---|
| 0 | Numbers from e4b_m2's own records (no rental) | done 2026-11-15 |
| 1a | One-GPU speed ratios: RTX 5090, RTX PRO 6000 96 GB, H200 (B200 only if 8 H200 fall short): update tokens/s and tries/min on the same inputs | done 2026-11-15 |
| 1b | Docker host on EC2 (64 cores, ca-central-1): containers per core, try start time, tool-call round trip | done 2026-11-15 (96 vCPU host) |
| 1c | Real steps on one multi-GPU box: update tokens/s at 2, 4, 8 trainer GPUs; tries/min per rollout GPU against tries in flight; idle share with `num_warmup_batches` raised | done 2026-11-15 (runs fs1 to fs4) |
| 1d | Restate the GPUs and Docker hosts needed for under 300 s from 1a-1c | done 2026-11-15: 11 to 14 RTX PRO 6000 S or 13 to 17 RTX 5090, one 96 to 128 vCPU host |
| 2 | Stress test: 3 consecutive steps under 300 s, tries left out under 2%, no tunnel reopens, staleness reported | line met on steps 3 to 5 of fs3 and of fs4 (8x RTX PRO 6000 S, 4 + 4); not held after (776, 922 s). Next test needs the user's go (16x RTX 5090, past the 80% spend line) |
| 3 | 16 groups per update on one 16x RTX 5090 box (8 + 8), pass line 600 s a step (user go 2026-11-16: "Yes go") | run 2026-11-16 (fs5): line not met. Steps 2 and 4 at 500 and 412 s, step 3 at 1,591 s; the update holds 16,100 to 16,500 tokens/s; the new Docker host's image supply and a stall of its Docker daemon starved generation. Reopen with the images on the host before the run |
| 3b | Item 3 again with the images on the Docker host before the run and Docker on local NVMe (user go 2026-11-16: "the new cap is approved go") | run 2026-11-16 (fs6): line met. Steps 2 to 7 at 465, 446, 422, 378, 308, 323 s (six in a row under 600 s), 1 of 3,776 tries left out, no tunnel reopen, staleness 1.0 to 2.2 mean and 3 worst |
| 3c | Two fixes before a long run: the free-disk reading on Docker's own disk, failed image pulls pulled again (user, 2026-11-16: "do this first") | code and tests done 2026-11-16; not yet run on a rented host |
| 3d | RL moved to the new split (docs/splits.md): train from train_v4 / train_small_v4, probe on test_v5 | code and tests done 2026-11-16; not yet run on a rented box |
| 3e | RL start agent = the SFT prompt and harness limits (agents/rl_start_e4b_sft50): 50 calls, 8 min, cut 480 s, RL sampling kept | code and tests done 2026-11-17; not yet run on a rented box |

## Spend

| Date | Item | Vast | EC2 |
|---|---|---|---|
| 2026-11-15 | item 0 (records only) | $0 | $0 |
| 2026-11-15 | item 1a: three one-GPU boxes, 21 to 37 min each (60817228, 60817229, 60817232) | $3.04 | $0 |
| 2026-11-15 | setup-speed test box (60822288, destroyed 18:47Z) | about $0.15 | $0 |
| 2026-11-15 | items 1b, 1c, 2: 8x RTX PRO 6000 S (60820058, 18:11Z to 22:21Z, $12.55/h) and the EC2 Docker host (m6a.24xlarge spot, 18:10Z to 22:21Z, with its gp3 volume) | $52.3 | about $8 |
| 2026-11-16 | item 3, run fs5: 16x RTX 5090 (60874732, 03:38Z to 05:13Z, $13.75/h) and the EC2 Docker host (c6a.24xlarge spot, ap-southeast-1, 03:35Z to 05:14Z, 3,000 GB gp3) | $21.9 | about $4 |
| 2026-11-16 | item 3b, run fs6: 16x RTX 5090 (60886751, 05:55:49Z to 07:20:09Z, $13.75/h) and the EC2 Docker host (c6id.24xlarge spot, ap-southeast-1, 05:50:55Z to 07:20Z, about $1.90/h) | $19.3 | about $3 |
| | **Total** (Vast cap $80 raised by the user for fs6; EC2 cap $40) | **about $97** | **about $15** |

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

### 2026-11-15T18:20Z. Item 1a: one-GPU speeds, measured

Source: `runs/rl/fast_step/gpu_bench_{5090,pro6000,h200}_{update,serve}.json` (the three boxes of the entry above; all
destroyed, the last at 18:20Z). Same inputs on each: 29 rows, 312,576 tokens for the update (second of two passes
shown, the two agree within 1%); 341 requests of 512 output tokens for the server.

| GPU (one) | Update tokens/s | vs 5090 | Server output tokens/s at 32 / 100 / 200 in flight | vs 5090 at 200 | Vast's score said |
|---|---|---|---|---|---|
| RTX 5090 (California) | 2,160 | 1.00 | 1,617 / 1,976 / 2,231 | 1.00 | 1.0 |
| RTX PRO 6000 S 96 GB (Michigan) | 2,846 | 1.32 | 1,640 / 2,115 / 2,549 | 1.14 | 1.4 |
| H200 NVL 140 GB (Colorado) | 3,639 | 1.68 | 1,440 / 1,841 / 2,280 | 1.02 | 2.3 |

- **The update follows the GPU; the server does not.** The H200 trains 1.68 times as fast as a 5090 and serves no
  faster. During the server job vLLM's engine process used 1.7 to 1.8 CPU cores for the whole wall time on all three
  boxes (`engine_core_cpu_s` / `wall_s`), so one server process is held by the host's CPU, not by the card. More
  output tokens/s per GPU would need a second server process on the same card (not built; verl starts one per GPU).
- **The rented 5090 matches this machine's 5090** on the server (2,231 against 2,254 at 200 in flight) and beats the
  per-GPU update speed of e4b_m2 (2,160 alone against 1,425 to 1,820 with two GPUs training together, on other rows).
  What is lost when GPUs train together is item 1c.
- **Peak GPU memory of the update:** 24 GB on every card (one row per micro-batch), so the larger cards' memory is
  unused by the trainer as configured.
- **The H200 box needed a second setup:** its first stopped on a download timeout from NVIDIA's package server
  (17:58Z); the rerun on the same box passed. That cost about 11 of its 37 minutes.

**The node for items 1c and 2 (predicted from these numbers):**

| Node | $/h | Split | Update, 2.17 M / 2.74 M tokens | Generation, 2.47 M output tokens |
|---|---|---|---|---|
| 8x RTX 5090 | 4.48 to 6.08 | 4 train + 4 generate | 251 s / 317 s | 277 s |
| 8x RTX PRO 6000 S | 12.48 | 4 train + 4 generate | 191 s / 241 s | 242 s |
| 4x H200 NVL | 16.96 | 2 train + 2 generate | 298 s / 376 s | 542 s |

All three assume tokens/s grows in line with the trainer GPU count and that each server runs at its 200-in-flight
speed. The 8x RTX PRO 6000 S node is the only one with room on both jobs, so it is the one rented. 8 H200 would not
fall short on the update (14,500 tokens/s on 4), so no B200 was rented; an 8x H200 node costs $30 to $63/h, above
what the cap holds for a stress test.

### 2026-11-15T18:21Z. Items 1b and 1c started: the node and its Docker host

- **GPU box:** Vast 60820058, 8x RTX PRO 6000 S 96 GB, 256 cores, 755 GB RAM, Michigan, $12.55/h, rented 18:11Z.
- **Docker host:** EC2 `i-007ef0b78777e08b5`, m6a.24xlarge spot (96 vCPU, 369 GB RAM, 1,000 GB gp3 at 16,000 IOPS),
  ca-central-1d, about $1.58/h, up 18:10Z. Script: `training/verl_ext/env/ec2_dock.sh` (up, allow, down, list).
- **Route, GPU box to Docker host:** TCP connect 41.0 ms median over 10 (40.6 to 43.4): under the 50 ms rule; both
  ends are in North America.
- **Start agent:** `agents/rl_start_e4b_m2s20` = `agents/rl_start_e4b_merge2` with the step-20 adapter (md5
  `e77aa15724c7`); the optimizer starts fresh.
- **Trainer scaling:** `gpu_bench.py update` under `torch.distributed.run` with 2, 4 and 8 ranks, one GPU each,
  every rank training the same rows.

### 2026-11-15T18:31Z. Item 1c, part 1: the update on 1, 2, 4 and 8 GPUs of the node

Source: `runs/rl/fast_step/scale_{1,2,4,8}.json` (Vast 60820058). `gpu_bench.py update --tokens 150000` under
`torch.distributed.run`, one rank per GPU (`ref/gpu_bench_rank.sh`), every rank training the same 162,816 tokens, so
N GPUs do N times the work of one. The 1-, 2- and 4-GPU jobs ran at the same time on GPUs 6, 4-5 and 0-3; the 8-GPU
job ran alone after them.

| Trainer GPUs | Tokens/s, all GPUs | Tokens/s per GPU | vs one GPU |
|---|---|---|---|
| 1 | 3,002 | 3,002 | 1.00 |
| 2 | 5,751 | 2,875 | 0.96 |
| 4 | 11,529 | 2,882 | 0.96 |
| 8 | 22,859 | 2,857 | 0.95 |

- **Predicted:** tokens/s grows in line with the GPU count. **Measured:** it does, with 4 to 5% lost from one GPU to
  two and nothing more up to eight.
- **4 trainer GPUs:** 11,529 tokens/s, so a 2.17 M-token update takes 188 s and a 2.74 M one 238 s (predicted 191
  and 241 from the one-GPU number).
- The first try of this job put every rank on GPU 0 (the GPU was chosen inside Python, after CUDA had started) and
  NCCL refused it; the rank's GPU is now set before Python starts.


### 2026-11-15T18:35Z. Correction to the 18:31Z entry

Each rank trained 155,434 tokens (17 rows), not 162,816: the entry's figure was written before the JSON was read. The
table's tokens/s are the JSON's and stand.

### 2026-11-15T18:48Z. Box setup time (user: "make sure the setup on the vm's is super fast")

Source: `runs/logs/fs_setup.log` (the 8-GPU box, steps one after the other) and `runs/logs/fs_setuptest.log` with
`runs/logs/setuptest_*.log` (Vast 60822288, one RTX 5090, wiped and set up again; destroyed 18:47Z, about $0.15).

| Step on the GPU box | One after the other (vast_setup.sh) | Side by side (fast_setup.sh) |
|---|---|---|
| Code push | 19 s | 16 s |
| R2 fetch | 85 s (wheelhouse + the E2B and E4B folders, 20 GB) | 9 s (wheelhouse), then the E4B folder in 56 s beside the envs |
| Harness env | 27 s | 108 s, beside envs/verl |
| envs/verl + sandbox hook | 39 s | 127 s, beside the harness env |
| E4B weights from Hugging Face | 111 s (the file was already there from R2: a second download) | none |
| Rows, test ids, graphs from here | 90 s (2,161 graph files) | 75 s (start adapter, rows, test ids; no graphs with GRAPHS=0) |
| **Total** | **6 min 26 s** | **2 min 35 s** |

- The Docker host took 2 min 5 s for its own role and about 30 s for the access step. Run beside the GPU box
  (`pair_setup.sh`) only the access step adds to the total: about 3 min for the pair, against 9 min one after the
  other. `pair_setup.sh` has not been run as a whole yet; its two halves have.
- A first version of the side-by-side script took 8 min 26 s: it skipped the R2 model folders and pulled the E4B file
  from Hugging Face, which gave 24 MB/s on that box. R2 gave about 235 MB/s on the 8-GPU box.
- The two env builds side by side take as long as one after the other (they download the same large wheels at once).
  What is left on the path is those two builds, about 2 min. Not tried: both envs packed once and fetched from R2.
- `dock_setup.sh`'s address check failed on this pair: on a 41 ms link a refused login is gone before the host lists
  its peers. The GPU box now holds a bare connection open for the listing.
- Boot time is outside these scripts: the Vast box answered ssh 1 min 45 s after the rent call, the EC2 host about
  2 min after its launch.

### 2026-11-15T19:20Z. Run fs1: three real steps on 4 trainer + 4 rollout GPUs (items 1b, 1c part 2)

Source: `runs/rl/fast_step/fs1/` (metrics, trained.jsonl, config, fs1.log, hostload log, fs1_try_time.json), copied
from Vast 60820058 (8x RTX PRO 6000 S, Michigan) with the task containers on EC2 `i-007ef0b78777e08b5` (m6a.24xlarge
spot, 96 vCPU, ca-central-1, 41 ms away). e4b_m2's settings from its step-20 adapter, `num_warmup_batches` 6, 4 tunnel
links, 520 container slots. Launched 18:31:46Z, stopped by hand at 19:17Z after step 3 (the 12 tries it cut are the
only ones left out). Tables: `analysis/fast_step_steps.py`, `analysis/fast_step_try_time.py` (env TRIES).

| Step | Wall | Wait for tries | Update | Push | Save | Tokens | Update tok/s | Staleness mean / worst | Groups evicted |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,270 s | 933 s | 332 s | 2 s | 2 s | 2.32 M | 6,995 | 0 / 0 | 3 |
| 2 | 377 s | 0 s | 373 s | 3 s | 1 s | 3.01 M | 8,071 | 1.0 / 1 | 33 |
| 3 | 762 s | 373 s | 385 s | 2 s | 2 s | 3.01 M | 7,829 | 1.5 / 2 | 1 |

No step under 300 s. Two parts are slow, each with a measured cause.

**1. The update: 7,000 to 8,100 tokens/s on 4 GPUs, against 11,529 in the 18:31Z bench.**

- The 4 trainer GPUs meet at every forward (FSDP gathers the weights), so the i-th forward lasts as long as the
  longest of the four i-th rows. verl deals each GPU the same number of rows and about the same tokens, and each GPU
  runs its rows in index order. The bench gave every GPU the same rows, so it had no such wait.
- Simulated from the three steps' own rows (row lengths rebuilt from each try's request log; rebuilt totals 2.07,
  2.94 and 2.90 M tokens against the 2.32, 3.01 and 3.01 M trained): the sum over forwards of the longest row is
  1.29, 1.30 and 1.31 times one GPU's own tokens. With each GPU's rows ordered longest first: 1.01 times.
- At the bench's 2,857 tokens/s per GPU and the 1.30 factor, step 2 is predicted at 334 s; measured 373 s. The
  12% left over has no measured cause yet (py-spy is not allowed in the rented container).
- **Fix built: patch T23** (`training/verl_ext/patches/trainer.py`, test `tests/test_row_order.py`): each GPU runs
  its rows longest first. The same rows stay on the same GPU and the step is one optimizer step over all rows, so the
  gradient is the same sum in another order. Predicted update with it: 259 s for step 1's rows, 291 s for step 2's.
  Not yet measured in a run.

**2. The wait for tries: 373 s at step 3.**

- verl evicts all-fail groups and asks for new ones only when the trainer samples its next batch, so the refill comes
  in one burst per step: 472 tries queued at the start, 328 at step 2, 72 at step 3, 352 at step 4. Containers on the
  host: 420 at 18:42Z, 4 at 18:57Z (the first wave was over, the first update still running), 330 at 18:59Z, 260 at
  19:09Z.
- Step 3's batch had to come from the 328 tries queued 6 minutes before, and a try took 9 minutes.
- Mixed groups: 34 of 107 finished groups (31.8%); 73 all-fail, none all-pass. 8 mixed groups need 25 groups = 201
  tries (e4b_m2: 217).
- One try (289 kept tries of steps 1 and 2): wall 537 s = 61 s before the first model call + 421 s in model calls
  + 23 s in tool calls + 32 s after the last reply. 12,120 output tokens, 33 calls, 29 output tokens/s per running
  call. Model calls are 78% of the wall.
- Output per rollout GPU, from those numbers at about 80 tries in flight per GPU: about 2,300 tokens/s, so 4 GPUs
  finish about 45 tries a minute = 228 per 300 s when they stay loaded. That is 13% above the 201 needed.
- **Change for the next run:** `num_warmup_batches` 9 (80 groups = 640 tries in the system), 700 slots, 8 links, so
  that a burst is still running when the next one starts.

**Item 1b, the Docker host (96 vCPU, 369 GB):**

| | Measured |
|---|---|
| Containers at once | 420 (4.4 per vCPU) at 28% CPU busy and 10 GB of RAM; load 51 |
| Worst minute | load 161 and 68% CPU at 18:39Z, with 52 images pulled in that minute and the first containers starting |
| Before a try's first model call (image on the host or pulled, container start, harness start) | 61 s mean (64 s in the first wave, 56 s in the second) |
| Tool call, reply to next request | 0.7 s (0.9 s on the 34 ms link of e4b_m2, 4.3 s on the 300 ms one) |
| After the last reply (tests, clean-up) | 32 s |
| Tries left out | 0 of 870 before the stop |
| Tunnel reopens | 0 |
| Images / disk at the end | 206 images, 570 GB of 1,000 |

The host is not the limit at 420 containers; 64 vCPU would hold the same load at about 42% CPU.

**Adapter check (fs1):** the start agent's file is trained (`adapter_guard files`: 258 of 258 lora_B tensors
nonzero); the 4 trainer workers logged loading it from `agents/rl_start_e4b_m2s20`; the 4 rollout servers list
`main_lora`; 28,472 of 28,472 model calls asked for `main_lora`. Not checked: the bytes inside the servers (they hold
what the trainer pushed; `adapter_guard server` compares against a folder, and there is none).

**Run fs2** launched 19:19:02Z on the same pair: T23, `num_warmup_batches` 9, 700 slots, 8 links, 10 steps, 4 + 4.
fs1's checkpoints were deleted on the box (a test's; its metrics and tries are kept).

### 2026-11-15T19:55Z. Run fs2: T23 measured (item 1c part 2, continued)

Source: `runs/rl/fast_step/fs2/` (metrics, fs2.log, fs2_gen_rate.txt, fs2_try_time.json, fs2_gpusamp.log, hostload
log). Same pair of machines and settings as fs1, with T23, `num_warmup_batches` 9 (640 tries queued at the start),
700 slots and 8 tunnel links. Launched 19:19:02Z, stopped by hand at 19:54Z during step 4's update.

| Step | Wall | Wait for tries | Update | Tokens | Update tok/s | Staleness mean / worst | Groups evicted |
|---|---|---|---|---|---|---|---|
| 1 | 1,166 s | 932 s | 229 s | 1.87 M | 8,161 | 0 / 0 | 3 |
| 2 | 237 s | 0 s | 233 s | 2.29 M | 9,838 | 1.0 / 1 | 46 |
| 3 | 327 s | 0 s | 323 s | 3.34 M | 10,332 | 2.0 / 2 | 2 |

- **T23, measured:** the update ran at 9,838 and 10,332 tokens/s on 4 GPUs, against 8,071 and 7,829 in fs1's steps 2
  and 3 (+22% and +32%). Predicted from the simulation: +28%. The first update of a run is slower in both runs
  (6,995 and 8,161). The 18:31Z bench read 11,529; the 10 to 15% left has no measured cause. The trainer GPUs drew
  about 420 W of their 600 W limit during the update (`fs2_gpusamp.log`), with one row per forward.
- **One step under 300 s** (step 2, 237 s). Step 3 trained 3.34 M tokens in 323 s: at 10,300 tokens/s an update fits
  295 s up to 3.04 M tokens. The six warm steps of fs1 and fs2 trained 1.87, 2.29, 2.32, 3.01, 3.01 and 3.34 M
  (mean 2.64 M; e4b_m2's steps 10 to 22: 2.17 M), so on this node a 4-GPU update is over 300 s on some steps.
- **Tries:** 0 of 862 left out, no tunnel reopen. 33 of 87 finished groups mixed (37.9%; fs1 31.8%; both runs
  together 67 of 194 = 34.5%, so 8 mixed groups need 23 groups = 185 tries).
- **The bursts are still there:** containers on the host went 640 (19:25Z), 254 (19:38Z), 19 (19:41Z), 446 (19:43Z);
  432 tries were queued at step 2, 80 at step 3, 88 at step 4.
- **Output of the rollout servers against the model calls running** (`fs2_gen_rate.txt`, the first wave, 4 GPUs):

| Calls running per GPU | 160 | 141 | 125 | 101 | 83 | 71 | 48 |
|---|---|---|---|---|---|---|---|
| Output tokens/s per GPU | 2,553 | 2,287 | 2,196 | 2,095 | 1,962 | 1,930 | 1,684 |

  The 18:20Z bench read 2,115 at 100 and 2,549 at 200 in flight. 185 tries of 11,900 output tokens per 300 s are
  7,340 tokens/s = 1,835 per GPU on 4, so the 4 rollout GPUs need about 70 or more calls running each, all the time.
- **One try with 640 queued at once** (277 kept tries of steps 1 and 2): wall 641 s = 41 s before the first model
  call + 564 s in model calls + 22 s in tool calls + 15 s after the last reply; 21 output tokens/s per running call.
- **Docker host:** 644 containers at once (6.7 per vCPU), at most 54% CPU, load 50, 14 GB of RAM.
- **Fix built: patch T24** (`patches/trainer.py`, test `tests/test_refill.py`): the pass that drops rejected groups
  and asks for new prompts also runs every 5 s while the update runs (verl runs it only while the trainer waits for a
  batch). Not yet measured in a run.

**Run fs3** launched 19:54:31Z on the same pair: T23 + T24, `num_warmup_batches` 9, 700 slots, 8 links, 12 steps,
4 + 4.

### 2026-11-15T21:12Z. Run fs3: T23 + T24, seven steps; two brakes found (item 2, first try)

Source: `runs/rl/fast_step/fs3/` (metrics, fs3.log.gz, fs3_gen_rate.txt, fs3_try_time.json, fs3_flight.txt,
fs3_waits_2014_2027.tsv, fs3_per_worker.txt, fs3_gpusamp.log, hostload log). Same pair of machines and settings as
fs2 plus T24. Launched 19:54:31Z, stopped by hand at 21:07Z during step 8.

| Step | Wall | Wait for tries | Update | Tokens | Update tok/s | Staleness mean / worst | Groups dropped by the filter |
|---|---|---|---|---|---|---|---|
| 1 | 1,219 s | 974 s | 241 s | 2.02 M | 8,388 | 0 / 0 | 52 |
| 2 | 311 s | 0 s | 307 s | 3.15 M | 10,284 | 1.0 / 1 | 4 |
| 3 | 263 s | 0 s | 260 s | 2.66 M | 10,236 | 2.0 / 2 | 13 |
| 4 | 291 s | 0 s | 287 s | 2.98 M | 10,383 | 2.4 / 3 | 13 |
| 5 | 255 s | 0 s | 251 s | 2.59 M | 10,298 | 2.9 / 4 | 7 |
| 6 | 743 s | 394 s | 346 s | 3.51 M | 10,161 | 2.4 / 4 | 30 |
| 7 | 534 s | 164 s | 366 s | 3.74 M | 10,211 | 1.3 / 3 | 16 |

- **The pass line of item 2 was met on steps 3 to 5** (263, 291, 255 s; 0 of 1,619 finished tries left out up to
  20:58Z; no tunnel reopen; staleness as in the table). **It did not hold:** step 2 was 311 s and steps 6 and 7
  were 743 and 534 s. Item 2 stays open until a run holds it without the two brakes below.
- **T24, measured:** the pass replaced 43, 4, 13, 13, 6, 17 and 8 groups during the updates of steps 1 to 7
  (`verl_ext/refill/groups_in_update`); steps 2 to 5 waited 0 s for tries. The single burst per step is gone.
- **The update:** 10,161 to 10,383 tokens/s on every warm step, the trainer GPUs 93 to 94% busy at about 410 W
  (`fs3_gpusamp.log`, 20:16Z to 20:33Z). An update fits 295 s up to 3.04 M tokens; steps 2, 6 and 7 trained 3.15,
  3.51 and 3.74 M. The seven steps trained 2.95 M on average, which is 287 s of update.
- **Brake 1: nearly every replacement try went to one of the 8 agent-loop workers.** verl cuts a batch of prompts
  into one chunk per worker and gives chunk i to worker i (`AgentLoopManagerTQ.generate_sequences`); a replacement
  batch of one to a few prompts therefore goes to the first workers, worker 0 every time. The slots are split evenly
  (700 / 8 = 87 per worker). At 21:06Z worker 0 ran 87 tries and the others 8, 4, 3, 5, 0, 0, 0
  (`fs3_per_worker.txt`). Tries waited for a slot of worker 0, one group about every 40 s:

| UTC | Tries queued, not started | Tries running | Finished, their group still open |
|---|---|---|---|
| 20:00 | 0 | 640 | 0 |
| 20:10 | 0 | 334 | 290 |
| 20:20 | 103 | 270 | 99 |
| 20:30 | 191 | 227 | 86 |
| 20:40 | 228 | 229 | 143 |
| 20:50 | 362 | 156 | 74 |
| 21:00 | 446 | 129 | 41 |

  (`fs3_flight.txt`, script `analysis/fast_step_flight.py`.) Of the 71 groups queued from 20:14Z to 20:27Z, 26 waited
  137 to 744 s before their first try started, and each of their images had been on the host since fs1
  (`fs3_waits_2014_2027.tsv`: tagged 18:46Z to 19:02Z), so they did not wait for a pull. The rollout GPUs ran 47 to
  69 model calls each during steps 2 to 5 and gave 6,300 to 7,800 output tokens/s together; the first wave ran 161
  calls each and gave 10,243 (`fs3_gen_rate.txt`). So the wait of steps 6 and 7 was not a GPU limit.
  **Fix built: patch T25** (`patches/agent_loop.py`, test `tests/test_deal.py`): each call starts at the worker after
  the last one the call before used.
- **Brake 2: the Docker host's disk.** A pull needs 220 GB free (the 100 GB floor + 15 GB for each of 8 pulls). fs3
  follows the same task order as fs1 and fs2 and reached tasks whose images were not on the host at about 20:27Z;
  the 1,000 GB volume went from 652 GB used to 765 GB in 8 minutes, and from 20:35Z no pull was allowed (201 to 205
  GB free). The run removes only images it pulled itself and has not used for 2 hours, so nothing was removed. From
  20:58Z the tries of those tasks were left out: 432 of 2,185 finished tries by the stop (54 groups, all queued at
  step 8). At 21:01Z the volume was grown to 2,000 GB with the run going (`aws ec2 modify-volume`, `growpart`,
  `resize2fs`); pulls resumed (879 GB used at 21:10Z).
  From 20:27Z to 20:35Z the host took 35 new images and 113 GB (3.2 GB each, 14 GB a minute). At that rate a
  2-hour keep holds about 1,700 GB above the floor, so a long run needs a shorter keep or a larger volume (not yet
  set).
- **One try** (368 kept tries of steps 1 to 5): wall 563 s = 16 s before the first model call + 506 s in model calls +
  25 s in tool calls + 16 s after the last reply; 30.5 calls. All finished tries: 572 s at the median, 948 s at the
  90th percentile, 1,054 s at the 99th.
- **Staleness:** verl dropped 11 tries at step 6 and 1 at step 7 for staleness 6 (limit 5).
- **One server error:** one chat request failed inside vLLM's chat-template rendering at 20:31Z (a traceback in the
  log); no try was left out for it.
- **Leftover containers:** the stop left 82 containers on the host (49 running); removed by hand at 21:10Z before
  fs4's first try.

**Run fs4** launched 21:10:12Z on the same pair: T23 + T24 + T25, `num_warmup_batches` 9, 800 slots (100 per
worker), 8 links, 10 steps, 4 + 4, the volume at 2,000 GB.

### 2026-11-15T22:23Z. Run fs4: T23 + T24 + T25, seven steps (item 2, second try); items 1d and 2 closed

Source: `runs/rl/fast_step/fs4/` (metrics, fs4.log.gz, fs4_gen_rate.txt, fs4_try_time.json, fs4_flight.txt,
fs4_per_worker.txt, fs4_gpusamp.log, hostload log). Same pair of machines; `num_warmup_batches` 9, 800 slots (100
per worker), 8 links, 4 + 4, the Docker host's volume at 2,000 GB. Launched 21:10:12Z, stopped by hand at 22:19Z
after step 7.

| Step | Wall | Wait for tries | Update | Tokens | Update tok/s | Staleness mean / worst | Groups dropped by the filter |
|---|---|---|---|---|---|---|---|
| 1 | 1,179 s | 964 s | 210 s | 1.79 M | 8,534 | 0 / 0 | 48 |
| 2 | 311 s | 0 s | 307 s | 3.18 M | 10,358 | 1.0 / 1 | 1 |
| 3 | 217 s | 0 s | 213 s | 2.23 M | 10,492 | 2.0 / 2 | 2 |
| 4 | 274 s | 0 s | 270 s | 2.80 M | 10,349 | 2.8 / 3 | 18 |
| 5 | 268 s | 0 s | 264 s | 2.76 M | 10,443 | 3.4 / 4 | 19 |
| 6 | 776 s | 464 s | 308 s | 3.21 M | 10,424 | 1.9 / 4 | 20 |
| 7 | 922 s | 354 s | 563 s | 5.91 M | 10,495 | 1.2 / 3 | 47 |

- **T25, measured:** the 8 workers ran 56 to 65 tries each at the stop (`fs4_per_worker.txt`; fs3: 87, 8, 4, 3, 5,
  0, 0, 0). At most 24 tries were queued and not started at any 2-minute reading (fs3: 100 to 446), and a try
  started 6 s after it was queued at the median, 47 s at the 90th percentile. 398 to 495 tries ran at a time from
  21:52Z on (`fs4_flight.txt`).
- **Tries:** 0 of 1,885 finished tries left out, no tunnel reopen; the one traceback in the log is the stop by hand. verl dropped
  5 tries at step 6 for staleness 6.
- **The pass line of item 2 was met on steps 3 to 5** (217, 274, 268 s), as in fs3. **It did not hold:** steps 6 and
  7 waited 464 s and 354 s for tries, and step 7's update took 563 s. Steps 2 to 7 averaged 461 s.
- **Why the wait, with no brake left:** the 4 rollout GPUs ran 98 to 119 model calls each and gave 6,700 to 8,130
  output tokens/s together (`fs4_gen_rate.txt`, 21:52Z to 22:16Z). In the 65 minutes from the first try to the
  stop, 221 groups finished and 66 were mixed (29.9%): 5.1 mixed groups per 300 s, against the 8 a step trains.
  Steps 2 to 5 had no wait because the first wave (640 tries at once, 162 calls per GPU, 9,400 to 9,900 tokens/s)
  left a stock of mixed groups; the stock ran out at step 6.
- **One try:** wall 763 s at the median, 1,068 s at the 90th percentile, 1,270 s at the 99th (all finished tries).
  363 kept tries sampled over queue steps 1 to 7: 733 s = 14 s before the first model call + 671 s in model calls +
  30 s in tool calls + 18 s after the last reply; 43.6 calls, 13,926 output tokens, 21 output tokens/s per running
  call. Tries queued at step 1 made 35 calls, those queued at steps 2 to 6 made 42 to 49.
- **Tokens per step are not steady:** step 7 trained 5.91 M tokens in 64 tries, 62% of them from tries sampled one
  step before. The 14 warm steps of fs2, fs3 and fs4 trained 2.23 to 5.91 M (mean 3.17 M); 7 of them were above the
  3.04 M that a 4-GPU update fits in 295 s. (e4b_m2's step 30 trained 7.7 M.)
- **Docker host:** at most 640 containers, 55% CPU, load 37, 14 GB of RAM; 368 images and 1,016 GB on the volume at
  the stop.

**Item 2, the answer.** On 8x RTX PRO 6000 S split 4 + 4 with one 96-vCPU Docker host, three consecutive steps
under 300 s were measured twice (fs3 and fs4, steps 3 to 5 each: 0 tries left out, no tunnel reopen, staleness 2.0
to 3.4 mean, worst 4). Past the first wave's stock the same setup ran 776 and 922 s a step. The slowest part is
generation: 5.1 mixed groups per 300 s where 8 are needed (a step every 470 s on generation alone); the second is the
update, which is over 295 s on 7 of 14 warm steps. Cost on this pair at $14.2/h: $1.00 a step over steps 3 to 5,
$1.82 a step over steps 2 to 7 of fs4.

**Item 1d, the GPUs and hosts for a 300 s step, restated from the runs:**

| Job | Measured on this node | Needed for 300 s | In RTX PRO 6000 S | In RTX 5090 (1a ratios: update 0.76, server 0.93) |
|---|---|---|---|---|
| Generation | 4 GPUs at about 100 calls each: 5.1 mixed groups per 300 s | 8 per 300 s = 1.57 times | 6.3 | 6.8 |
| Update, a 3.17 M-token step (the mean) | 4 GPUs: 10,400 tokens/s | 10,750 tokens/s | 4.1 | 5.4 |
| Update, a 3.75 M-token step (13 of 14 warm steps are at or under it) | | 12,700 tokens/s | 4.9 | 6.4 |
| Update, a 5.91 M-token step (the largest) | | 20,000 tokens/s | 7.7 | 10.1 |
| Docker host | 96 vCPU: 640 containers at 55% CPU | about 1.6 times the tries in flight (700 to 800) | one 96-vCPU host near 90% CPU, or 128 vCPU | same |

- More tries in flight on the same 4 rollout GPUs is not a way out within the learning settings: 162 calls per GPU
  gave 2,351 to 2,486 tokens/s per GPU against 1,700 to 2,030 at 100 (1.3 times), short of the 1.57 needed, and a
  try then lasts longer; staleness was already 3.4 mean and 4 worst at step 5 with verl's drop limit at 5.
- **So 11 to 14 RTX PRO 6000 S, or 13 to 17 RTX 5090, with the update of the largest steps over 300 s on the low
  end.** No 8-GPU node of these cards holds 300 s on these numbers.
- **Options (prices read 22:00Z, not rented, all predicted):**
  1. One 16x RTX 5090 box, 8 + 8: Taiwan $13.65/h or Vietnam $13.61/h (Vast offers 60837674, 60841290). Predicted:
     generation 1.86 times this node's (9.5 mixed groups per 300 s), update 15,800 tokens/s (a 4.66 M-token step in
     295 s; a 5.91 M step in 374 s). Needs a Docker host near it: the spot quota in ap-northeast-1 and
     ap-southeast-1 read 96 vCPUs at 22:00Z (requested 20:35Z; on-demand 32); the route (under 50 ms, no China egress) is not checked.
     About $15.5/h with the host, $1.30 a step at 300 s. A test of it (setup, a cold start, 8 steps) is about $21
     of Vast, which takes this project's Vast spend from $56 past the 80% line ($64) to about $77.
  2. This node plus a second box of 4 RTX 5090 for generation (about $3/h, about $17/h together with the host): a build across
     two machines (the rollout servers of one verl run on two hosts), not built.
  3. This node as it is: about 460 s a step measured (fs4, steps 2 to 7), $1.82 a step.
  4. Code levers on this node, not built and not measured: a second server process per rollout GPU (1a: one server
     process is held by 1.7 CPU cores, not by the card), several rows per forward in the update (the trainer GPUs
     drew 410 W of 600 W and 24 GB of 96 GB).
- **For any long run:** the Docker host's image keep time (2 hours now) and its volume have to fit about 14 GB of new
  images a minute (the fs3 entry).

**Torn down 22:21Z:** Vast 60820058 destroyed, EC2 `i-007ef0b78777e08b5` terminated with its volume. Nothing of this
project is rented.

### 2026-11-16T03:42Z. Item 3 started: 16 groups per update on a 16x RTX 5090 box (run fs5), predictions

The user's go (chat, 2026-11-16): test the 16x RTX 5090 option with 16 mixed groups per update instead of 8, and a
step target of 600 s (the same groups per minute as 8 per 300 s). Tries per group stay at 8. This is one change to
e4b_m2's learning settings; the rest stands (`at_cut`, the nudge penalty, all 2,557 tasks, the step-20 adapter). The
go covers passing the 80% Vast line and the $35 credit floor for this one test (credit $48.30 at 03:38Z).

- **GPU box:** Vast 60874732, 16x RTX 5090, 384 cores, 755 GB RAM, Vietnam, $13.75/h with 300 GB of disk, rented
  03:38Z. A timer on this machine destroys both machines at 05:23Z whatever happens.
- **Docker host:** EC2 `i-065c3fd067b046460`, c6a.24xlarge spot (96 vCPU, 184 GB RAM, 3,000 GB gp3), ap-southeast-1,
  up 03:35Z, about $1.6/h. Spot had no c7a.24xlarge (96 full cores) in the region at 03:35Z.
- **Route, GPU box to Docker host:** TCP connect 26.8 ms median over 10 (26.4 to 27.5); the trace leaves Vietnam on
  Viettel's own network straight to AWS Singapore. Taiwan's 16x boxes were 47 to 53 ms from the same host.
- **Code:** the tree fs4 ran (this checkout's working tree with the T23 + T24 trainer file and the T25 block laid
  over it), not origin/main's newer files of other work.
- **Settings:** 8 trainer + 8 rollout GPUs, `data.train_batch_size` 16 and `ppo_mini_batch_size` 16,
  `num_warmup_batches` 6 (7 x 16 x 8 = 896 tries in flight; fs4 had 640 on 4 rollout GPUs), 16 agent-loop workers with
  72 slots and 8 links each (fs4: 8 workers; 56 to 65 tries each), 8 steps.

| Quantity | Predicted for fs5 | From |
|---|---|---|
| Update tokens/s, 8 trainer RTX 5090 | 14,800 to 15,800 | 1a: 2,160 per 5090 alone; 1c: 0.95 with 8 together; fs2 to fs4: the run reaches 0.90 of the bench |
| Tokens in one update | 6.3 M mean (2 x 3.17 M), most between 4.5 and 7.5 M | 14 warm steps of fs2 to fs4 |
| Update time, a mean step | 400 to 425 s | the two rows above |
| Mixed groups finished per 600 s | 17 to 19 (16 needed) | fs4: 5.1 per 300 s on 4 RTX PRO 6000 S; 8 RTX 5090 are 1.86 times that |
| Warm step, once the first wave's stock is used | 500 to 570 s, set by generation | 600 x 16 / 17 to 19 |
| Staleness, mean / worst | about 2 / 3 to 4 (fs4: 3.4 / 4 at step 5) | a group takes 18 to 20 min from queue to ready |
| Docker host CPU | about 77% of 96 vCPU at 896 containers | fs4: 55% at 640 on the same core type |
| Step 1 (cold start) | 17 to 20 min | fs1 to fs4: 933 to 964 s of wait |
| Cost | $15.4/h; about $2.3 a step of 16 groups at 540 s ($1.15 per 8 groups) | prices above |

**Pass line for this test:** three consecutive warm steps under 600 s each after the first wave's stock is gone,
tries left out under 2%, no tunnel reopens, staleness reported.

### 2026-11-16T05:20Z. Run fs5: 16 groups per update on 8 + 8 RTX 5090, four steps (item 3)

(The entry above carries 03:42Z in its heading; it was committed at 03:40Z, before the run's launch at 03:59:37Z.)

Source: `runs/rl/fast_step/fs5/` (metrics, config, trained.jsonl, fs5.log.gz, fs5_steps.txt, fs5_groups_time.txt,
fs5_gen_rate.txt, fs5_flight.txt, fs5_try_time.json, fs5_gpusamp.log, hostload.log, dstate.log, ahead.done,
images.json). Vast 60874732 (16x RTX 5090, Vietnam) with the task containers on EC2 `i-065c3fd067b046460`
(c6a.24xlarge spot, 96 vCPU, ap-southeast-1, 26.8 ms away, a new host with no task image on it). Settings as the
entry above. Launched 03:59:37Z; the 16 server and trainer processes and the tunnels were up at 04:07:05Z; both
machines torn down at 05:13:30Z after step 4, before the 05:23Z timer.

| Step | Wall | Wait for tries | Update | Tokens | Update tok/s | Staleness mean / worst | Groups dropped by the filter |
|---|---|---|---|---|---|---|---|
| 1 | 1,406 s | 1,037 s | 358 s | 4.99 M | 13,963 | 0 / 0 | 62 |
| 2 | 500 s | 117 s | 374 s | 6.19 M | 16,542 | 0.99 / 1 | 20 |
| 3 | 1,591 s | 1,191 s | 387 s | 6.25 M | 16,151 | 0.44 / 2 | 118 |
| 4 | 412 s | 0 s | 403 s | 6.51 M | 16,135 | 1.00 / 1 | 10 |

**Pass line (three consecutive warm steps under 600 s, under 2% left out): not met.** Steps 2 and 4 are under 600 s,
step 3 is not, and 104 of 2,276 finished tries (4.6%) were left out, all between 05:05Z and 05:12Z. No tunnel reopen.

| Quantity | Predicted | Measured |
|---|---|---|
| Update tokens/s, 8 trainer RTX 5090 | 14,800 to 15,800 | 16,135 to 16,542 on steps 2 to 4 (13,963 on step 1) |
| Tokens in one update | 6.3 M mean | 6.19 to 6.51 M on steps 2 to 4 |
| Update time | 400 to 425 s | 374 to 403 s |
| Mixed groups finished per 600 s | 17 to 19 | not held: 64 mixed of 275 full groups in 65 min (5.9 per 600 s); see the two brakes |
| Warm step | 500 to 570 s | 500, 1,591, 412 s |
| Staleness, mean / worst | about 2 / 3 to 4 | 0.44 to 1.0 / 2 (few steps, long waits) |
| Docker host CPU | about 77% at 896 containers | 39% mean, 54% highest at 450 to 675 containers (19 samples); 896 were never running |
| Step 1 | 17 to 20 min | 23.4 min from launch, 16.0 min from the first try |

**Brake 1, the images.** Every group is a new task and every task has its own image on Docker Hub; a new host has
none. The run pulls one image per agent-loop worker at a time (`pull_par` 8 divided over 16 workers, floor 1), so 16
at once.
- Tries waited for their image: queue to start 507 s at the median and 894 s at the 90th percentile (fs4, on a host
  that had kept its images: 6 s and 47 s). 304 to 600 tries were queued and not started from 04:20Z to 04:46Z
  (`fs5_flight.txt`), and 125 to 369 were running where 896 were meant to.
- The 16 pulls brought 21 images by 04:12:56Z and 132 by 04:28:50Z (7 a minute), with 35 to 160 MB/s coming in.
  From 04:33:40Z 32 more `docker pull` at once were started by hand on the host for the images next in the deck
  (`ahead.done`: 137 pulled by 04:56Z, 244 by the end): 276 MB/s came in. The host had 390 images and 1,088 GB at the end.
- Steady need at this setting: about 52 new groups per 600 s, 5.2 images a minute.

**Brake 2, the Docker daemon stopped answering.** From 05:04:39Z to 05:12:32Z the threads of `dockerd` in
uninterruptible wait rose from 195 to 876 and fell to 3 at 05:12:52Z (`dstate.log`, 20 s samples, started 05:03:57Z).
`docker ps` on the host showed 371 falling to 66 containers in that time while the run had 589 to 684 tries open
(`fs5_flight.txt`), and the load average went from 245 to 782 with the CPU 25 to 47% used and 2 to 4% I/O wait.
- The 104 tries left out are from this window: 91 `runner_crash` (the Docker API read timed out after 300 s during
  the tests) and 13 `infra:docker`.
- The container count also stood still at 121 from 04:34Z to 04:38Z and at about 130 from 05:00Z to 05:02Z
  (`hostload.log`); no thread sampling ran then.
- Cause not established. On hand: image unpacking and the containers share one volume, which wrote 700 to 900 MB/s
  of its 1,000 MB/s in the samples of 04:31Z and 04:34Z; 48 to 67 pulls ran at once from 04:33:40Z; the volume's
  raise to 2,000 MB/s and 40,000 IOPS was asked at 04:32:13Z and read "optimizing, 23%" at 04:40Z. fs4 (8 pulls at
  once on a host that already held most images) left out 0 of 1,885.

**What the run did measure.**
- **Update:** 8 RTX 5090 train at 16,100 to 16,500 tokens/s inside the run, so 600 s fits a 9.6 M-token update and
  300 s a 4.8 M one. The step-1 number is lower as in every run.
- **Generation, one window only:** from 04:48Z to 04:56Z, with 522 to 626 calls running (65 to 78 per GPU), the 8
  rollout GPUs gave 13,300 to 14,100 output tokens/s together (fs4: 6,700 to 8,130 on 4 RTX PRO 6000 S at 98 to 119
  calls per GPU). 548 tries finished from 04:50Z to 05:00Z, which is 68 groups' worth per 600 s: 16 mixed groups at
  this run's mixed share (64 of 275, 23%) or 21 at e4b_m2's (31%). These tries started together in a wave, so this
  is not a held rate.
- **One try:** 736 sampled: 496 s at the median, 831 s at the 90th percentile, 518 s mean = 44 s before the first
  call + 360 s of model calls + 23 s of tools + 91 s after the last reply; 36.3 calls, 13,708 output tokens (fs4:
  763 s median, 1,068 s at the 90th percentile, at more calls per GPU).
- **Route and tunnels:** 26.8 ms, 16 workers with 8 links each, no reopen.

**Setup, the time before the first try: 29 min, about $6.6 of the box.**
- `fast_setup.sh` took 19 min 31 s, not 2 min 35 s: its `rows` job (the start adapter, the rows and test ids, sent
  from this machine) took 18 min 55 s to Vietnam (75 s to Michigan on 2026-11-15). The envs and the weights were
  done after 4 min.
- The run's start (16 processes loading the model, the tunnels) took 7 min 28 s.

**Reopen with (none built):**
1. The images on the Docker host before the GPU box is rented: the deck's first few hundred pulled with 48 or more
   at once, or a volume snapshot of a filled host.
2. Images and containers on separate disks (an instance type with local NVMe, or a second volume), and the pull
   count a run setting that is not cut to one per worker.
3. The start adapter and the rows on R2, so the box fetches them itself.

**Cost and state.** Vast $21.85 (95 min at $13.75/h), EC2 about $4. Project totals: about $78 of $80 Vast, about $12
of $40 EC2. A $25 payment reached the Vast account at 04:50Z; credit $45.63 at 05:15Z. Vast 60874732 destroyed and
EC2 `i-065c3fd067b046460` terminated at 05:13:30Z; the spot request is cancelled. Nothing of this project is rented.

### 2026-11-16T05:58Z. Item 3b started: run fs6, the fs5 settings with the two brakes taken away; predictions

The user's go (chat, 2026-11-16): "okay the new cap is approved go. and finish fast now". Same settings as fs5 (8 + 8
RTX 5090, 16 groups per update, `num_warmup_batches` 6, 16 workers, 8 links each). What is different:

- **Docker host:** EC2 `i-06202dcdb42b0c72a`, c6id.24xlarge spot (96 vCPU, 185 GB RAM), ap-southeast-1, up 05:51Z,
  about $1.9/h. Docker's and containerd's folders sit on its four local NVMe disks as one 5.2 TB RAID 0, not on an
  EBS volume. The run reads the host's free disk with `df /` (the 200 GB root volume), so `ext.sandbox.disk_free_gb`
  is 20 for this run (the pull need is then 140 GB against 190 GB free on `/`).
- **Images before the run:** the deck's first 900 images are pulled on the host with 96 `docker pull` at once, from
  05:53:35Z (the deck's order from fs5's config; fs5's first 300 pulled images are its first 300). 15 images and
  123 GB after 100 s, 300 to 360 MB/s coming in.
- **Adapter and rows through the Docker host:** staged there in 53 s (573 MB), copied to the GPU box from there.
- **GPU box:** Vast 60886751, the machine of fs5 (16x RTX 5090, Vietnam), $13.75/h, rented 05:55:49Z. A timer destroys
  both machines at 07:41Z.

| Quantity | Predicted for fs6 | From |
|---|---|---|
| Queue to start of a try | under 60 s at the 90th percentile | fs4 on a host with its images: 6 s median, 47 s |
| Tries running | 750 to 850 of 896 open; 85 to 100 calls per rollout GPU | fs4: 398 to 495 running of 640 |
| Output tokens/s, 8 rollout GPUs | 14,500 to 16,500 | fs5: 13,300 to 14,100 at 65 to 78 calls per GPU; 1a: 1,976 per 5090 at 100 |
| Mixed groups finished per 600 s | 17 to 21 (16 needed) | fs5's one window: 16 to 21 |
| Update | 375 to 405 s for 6.2 to 6.5 M tokens at 16,100 to 16,500 tokens/s | fs5 steps 2 to 4 |
| Warm step | 400 to 560 s | the larger of the update and the time to 16 mixed groups |
| Staleness, mean / worst | about 2 / 3 to 4 | a group takes 15 to 18 min over steps of 7 to 9 min |
| Docker host CPU | 70 to 80% at 800 containers | fs5: 39% at 450 to 675, with the pulls beside |
| Tries left out | under 2%; no Docker daemon stall (threads in uninterruptible wait sampled every 20 s) | fs4: 0 of 1,885 |
| Setup, rent to launch | about 6 min, then about 7.5 min to the first try | fs5 without its 19 min upload |

**Pass line:** three consecutive warm steps under 600 s after the first wave's stock is used, tries left out under
2%, no tunnel reopens, staleness reported.

### 2026-11-16T07:21Z. Run fs6: 16 groups per update, images on the host first, Docker on local NVMe (item 3b)

Source: `runs/rl/fast_step/fs6/` (metrics, config, trained.jsonl, fs6.log.gz, fs6_steps.txt, fs6_groups_time.txt,
fs6_gen_rate.txt, fs6_flight.txt, fs6_try_time.json, fs6_gpusamp.log, hostload.log, ahead.done, ahead.err). Vast
60886751 (16x RTX 5090, Vietnam) with the task containers on EC2 `i-06202dcdb42b0c72a` (c6id.24xlarge spot, 96 vCPU,
ap-southeast-1). Settings as the entry above. Launched 06:05:35Z; first try 06:14:18Z; the trainer's clock starts at
about 06:13:18Z; both machines torn down at 07:20:09Z after step 7, before the 07:41Z timer.

| Step | Wall | Wait for tries | Update | Tokens | Update tok/s | Staleness mean / worst | Groups dropped by the filter |
|---|---|---|---|---|---|---|---|
| 1 | 1,574 s | 1,218 s | 344 s | 4.82 M | 13,984 | 0 / 0 | 83 |
| 2 | 465 s | 0 s | 455 s | 7.31 M | 16,062 | 1.00 / 1 | 42 |
| 3 | 446 s | 96 s | 341 s | 5.45 M | 15,962 | 1.51 / 2 | 57 |
| 4 | 422 s | 148 s | 264 s | 4.29 M | 16,221 | 1.41 / 3 | 40 |
| 5 | 378 s | 0 s | 369 s | 5.87 M | 15,917 | 1.76 / 3 | 39 |
| 6 | 308 s | 0 s | 299 s | 4.84 M | 16,198 | 1.96 / 3 | 21 |
| 7 | 323 s | 0 s | 314 s | 5.05 M | 16,101 | 2.22 / 3 | 36 |

**Pass line (three consecutive warm steps under 600 s, under 2% left out, no tunnel reopens, staleness reported):
met.** Steps 2 to 7 are six in a row under 600 s (mean 390 s); steps 3 and 4 waited for tries, so they did not come
from the first wave's stock. 1 of 3,776 finished tries left out (0.03%, `unknown_error`). No tunnel reopen. No step is
under 300 s: the project's first goal (8 groups, 300 s) is a different setting and is not what this run measured.

| Quantity | Predicted | Measured |
|---|---|---|
| Queue to start of a try | under 60 s at the 90th percentile | 8 s median, 49 s at the 90th percentile, 68 s at the 99th (fs5: 507 and 894 s) |
| Tries running | 750 to 850 of 896 open; 85 to 100 calls per rollout GPU | first wave up to 889; from 06:32Z 348 to 582 running with 126 to 329 finished tries held in groups still open; 37 to 78 calls per GPU. Predicted too high |
| Output tokens/s, 8 rollout GPUs | 14,500 to 16,500 | 14,189 median, 10,603 to 16,411, from 06:26Z to 07:16Z (26 two-minute samples) at 37 to 78 calls per GPU; 5,765 to 7,786 in the first wave (06:16Z to 06:22Z) at 101 to 110 calls per GPU |
| Mixed groups finished per 600 s | 17 to 21 (16 needed) | 19, 29, 26 in the 600 s from 06:40Z, 06:50Z, 07:00Z; 21 from 07:10Z to the stop at 07:20Z |
| Tries finished per 600 s | (not predicted) | 728, 749, 637 from 06:40Z, 06:50Z, 07:00Z |
| Update | 375 to 405 s for 6.2 to 6.5 M tokens at 16,100 to 16,500 tokens/s | 15,917 to 16,221 tokens/s; 264 to 455 s for 4.29 to 7.31 M tokens. The token count swings more than predicted |
| Warm step | 400 to 560 s | 308 to 465 s |
| Staleness, mean / worst | about 2 / 3 to 4 | 1.0 rising to 2.2 / 3 |
| Docker host CPU | 70 to 80% at 800 containers | 25% mean, 32% highest at 800 to 885 containers (18 samples); 33% mean and 79% highest over the run (167 samples). Predicted far too high |
| Tries left out; Docker daemon | under 2%; no stall | 0.03%; threads in uninterruptible wait 0 to 8 in 163 of 167 run samples (06:16Z to 07:20Z), 9 to 28 in three, 98 in one (07:01:46Z, as 32 pulls started); 113 at 06:15:06Z as the first wave's containers started |
| Setup, rent to launch | about 6 min, then 7.5 min to the first try | 9 min 46 s with a lock-out of 2 min 15 s in it (below); 6 min 15 s from the relay's start to the launch; then 8 min 43 s to the first try |

**Share of mixed groups:** 127 of 447 full groups (28%).

**One try** (727 sampled, steps 1 to 7): 407 s mean, 354 s median, 673 s at the 90th percentile = 8 s before the
first call + 363 s of model calls + 19 s of tools + 16 s after the last reply; 29 calls, 12,062 output tokens. fs5 on
the EBS host: 518 s mean with 44 s before and 91 s after.

**The images.**
- Before the launch: 96 `docker pull` at once from 05:53:26Z brought 285 images by 06:05:35Z, 23.6 a minute, with
  300 to 360 MB/s coming in and no container running.
- Beside the run: 409 images at 06:10Z, 600 at 06:38Z, 6.8 a minute with about 880 and then 350 to 580 containers.
- 301 of the 900 pulls failed on name lookups (`lookup auth.docker.io on 127.0.0.53:53 ... connection refused`,
  `ahead.err`; the times were not recorded). Found at 07:00Z; the missing ones pulled again from 07:00:40Z with 32 at
  once, no failure: 717 images and 1,895 GB at the end, 6.2 a minute.
- The run finished 447 groups in 65 min, 6.9 a minute. The run's own 16 pulls were never the supply here, so their
  rate on this host is not measured.

**Mistakes in this run (mine).**
- The relay step added the Docker host's key to the GPU box's `authorized_keys` without a line break, then removed
  that line, which took our own key with it: locked out from 05:56:52Z to 05:59:07Z. A one-off key attached through
  Vast got back in; the step now writes the key on its own line.
- The GPU sampler's first start wrote into a folder that did not exist yet; `fs6_gpusamp.log` starts at 06:17:14Z.

**Before a long run on this layout (none built):**
1. The run reads the Docker host's free disk with `df /`. With Docker on the NVMe disks that is the wrong disk: 717
   images took 1,895 GB, so 2,557 need about 6.8 TB against 5.2 TB, and the image eviction has to read Docker's
   folder.
2. The image supply has to stay ahead of 6.9 groups a minute: pull before the GPU box is rented (2,557 images at 23.6
   a minute is about 110 min of the host alone, about $3.5), with the name-lookup failures retried.
3. The first wave puts 110 calls on each rollout GPU and gives 5,800 to 7,800 output tokens/s; from 40 to 70 calls it
   gives 10,600 to 16,400. Step 1 took 26 min. A start that opens fewer tries at once is not tested.
4. The adapter and rows through the Docker host: 14 s to the GPU box (fs5's direct upload: 18 min 55 s).

**Cost per step at this setting:** $13.75/h + about $1.90/h = $0.26 a minute: $1.70 a step at the mean of steps 2 to
7 (390 s).

**Cost and state.** Vast $19.3 (84.3 min at $13.75/h), EC2 about $3. Project totals: about $97 Vast, about $15 EC2.
Vast credit $43.91 at 07:21Z, with a $25 payment at 06:41Z in the invoices. Vast 60886751 destroyed and EC2
`i-06202dcdb42b0c72a` terminated at 07:20:09Z. Nothing of this project is rented.

### 2026-11-16T09:48Z. Item 3c: the disk reading on Docker's disk, and pulls that are pulled again (code only, no rental)

**1. Free disk is read where Docker keeps its images** (`training/verl_ext/sandbox.py`: `DOCKER_DIRS`,
`free_disk_gb`, `remote_read`).
- Before: `df /` on the Docker host. On fs6's host the images sat on the local NVMe disks (5.2 TB) and `/` was a 200
  GB volume, so the run read 173 GB free whatever the images took, and fs6 ran with the floor lowered to 20 GB by hand.
- Now: the smallest free figure of `/var/lib/docker` and `/var/lib/containerd` (the first holds images with the
  overlay2 store, the second with the containerd store, Docker 29's default). On a host with one disk that is the
  number `df /` gave. A host with neither folder gives a failed read, which holds tries back, not a wrong number.
- The same reading feeds the try floor (`Slots`) and the image eviction (`images.py`), so both follow.
- The next run takes the config's own floor again (`disk_free_gb: 100`); fs6's `ext.sandbox.disk_free_gb=20` goes.
- Tests (`test_sandbox.py`, 3 new or changed): the folder choice, and the shell line itself run here against real
  file systems (a missing folder skipped, the smaller of two taken, no folder = a failed read).

**2. Image pulls before a run are pulled again when they fail** (`training/verl_ext/env/prepull.sh`, run here;
`env/pull_list.sh`, run on the Docker host; `images.deck_images`).
- `prepull.sh start <host> [first N] [par]` builds the deck's image list from the run's own tasks file
  (`config/tasks/<TASKS>.yaml`), copies it and starts `pull_list.sh` detached; `status` and `wait` read it.
- `pull_list.sh`: every missing image pulled with `par` at once; then what is still missing again, in up to 5 rounds,
  half the pulls from round 2 on (8 at least), 30 s between rounds. Failures are logged with their time and round
  (fs6's `ahead.err` had neither). Exit 0 only when nothing is missing.
- The list for the judged set is fs6's list line for line (2,557 images, `diff` empty against
  `runs/rl/fast_step/fs6_deck_images.txt`).
- Found on the way: the deal depends on the ORDER of the pool files (the shuffle is over the files as one list).
  `ls` sorts them (hard, relevant_fair, similar) and gives another deal than the tasks file's order (relevant_fair,
  similar, hard); the script reads the tasks file, so it cannot drift.
- Tests (`test_prepull.py`, 5, with a stand-in `docker` on PATH; no Docker here): failed pulls pulled again and
  logged by round, an image that never comes reported with exit 1, the pull count per round, a host that cannot list
  its images, the list's order. The first version called a host with NO image "nothing missing" (awk's `NR==FNR`
  on an empty listing); the test caught it and it is fixed.
- The run's own pulls (`images.py` `pull`) already retried 3 times; this is the pull before the run, which had none.

**3. The NVMe setup is in the host script** (`training/verl_ext/env/ec2_dock.sh up`): on a type with local disks
they become one RAID 0 file system holding Docker's and containerd's folders, before Docker is installed, and sshd
takes 500 connections at once. These are the lines typed by hand in fs6. **The scripted form has not run on a host**
(that needs a rental); it is syntax-checked only.

**Not run on a rented host yet:** all three. The first rental exercises them; check `prepull.sh status` and the
run's "free disk" log line there.

**Still open for a full pass over the 2,557 tasks (measured sizes, nothing built):**
- All images take about 6.8 TB (717 took 1,895 GB); fs6's c6id.24xlarge holds 5.2 TB.
- The run never removes an image the host had before it started (the rule that protects a shared host), so images
  pulled ahead by `prepull.sh` are never evicted. Pulling all 2,557 ahead on a 5.2 TB host fills it.
- Two ways: a host with more local disk (i4i.24xlarge: 4 x 3,750 GB, $3.13 to $3.36/h spot in ap-southeast-1 at
  05:50Z against $1.90 for the c6id), with nothing to evict; or pull only the first part ahead and let the run pull
  and evict the rest with `image_keep_s` under its 7,200 s (not tested).

### 2026-11-16T17:41Z. Item 3d: RL on the new split (code only, no rental)

The split was frozen today (docs/splits.md): test_v5 (130 outside + 69 Kaggle tasks), train_v4 (2,935 tasks),
train_small_v4 (1,100 of them). Every fast-step test above, and e4b_m2, dealt the judged set of 2,557 tasks.

**What the old set holds, counted against the new lists:**

| | tasks |
|---|---|
| Judged set (tasks=relevant_judged) | 2,557 |
| ... also in train_v4 | 2,373 |
| ... from a repo of test_v5's outside lane, so no train task now | 184 |
| ... of those, a test_v5 task itself (same task, with or without `_pr`) | 33 |
| train_v4 tasks the judged set did not have | 562 |

- The deck's own check (`deck.read_pool`) reads every `data/outside/test_v*/*.ids`, test_v5's included, so since
  the freeze it refuses the three older tasks files: 181 listed ids for relevant_judged, 65 for relevant_pr_1000,
  260 for outside_v3_l12. A run started from them stops at load. train_v4 and train_small_v4 pass.
- **e4b_m2's step-20 adapter** (the fast-step start adapter, and one candidate start for the long run): its 160
  trained groups hold 9 tasks from test_v5 repos and no test_v5 task (`trained.jsonl` groups mapped to tasks through
  `tries/step_*/*/ledger.jsonl`). Through step 31: 12 of 242 tasks. By the split's rule a score of that adapter on
  test_v5's outside lane is not a clean one. Its Kaggle-lane score is not touched by this. The zero adapter has no
  such tasks behind it.
- The fast-step adapters were thrown away with their boxes; the timings do not depend on which tasks trained.

**Changed:**
- `config/tasks/train_v4.yaml` and `train_small_v4.yaml`: the list is the frozen one tracked in git
  (`tasks/test_v5_lists/<set>.ids`), the task file `data/outside/<set>/<set>.jsonl`. `e4b_async_v1.yaml` takes
  `tasks: train_v4` by default. The three older tasks files carry a note that they no longer load.
- `env/fast_setup.sh` sends train_v4's list and task file by default; `env/prepull.sh` builds train_v4's image list.
- `kits/swe-agent/remote/box_probe.sh` (the test check during a run) takes `TEST`, default test_v5, and runs it
  through `env/test_eval.py`; `dock_kaggle.sh` passes it to the Docker host. Results go to
  `runs/rl/<test>_<exp>_s<NNNN>/`. The box and the Docker host need `data/outside/test_v5/`'s four files (ids and
  jsonl of both lanes); the launch script has to copy them, `fast_setup.sh` sends the ids only.
- Tests (`test_tasks.py`, 36 with `test_prepull.py`; 908 over the config, deck, sandbox, image and pull tests): each
  set's list and task file are the frozen files by sha256 (`FROZEN.json`), one row and one image a task; the small
  set is cut from the big one with the same rows; neither holds a test_v5 task, a task of the 121 test repos or a
  Kaggle reserve task; the older tasks files are refused by the check and by the deck; the image list is the run's
  deal. `box_probe.sh` and `dock_kaggle.sh` are syntax-checked only.

**Predicted for one pass, from fs6 by task count** (fs6: 28% of full groups mixed, 16 mixed groups a step, 390 s a
step, $0.26 a minute; the mixed share was read on the old set with the step-20 adapter and moves with both):

| | tasks | mixed groups | steps | wall | cost | images |
|---|---|---|---|---|---|---|
| train_v4 | 2,935 | about 820 | about 51 | about 6 h | about $95 | about 7.8 TB |
| train_small_v4 | 1,100 | about 310 | about 19 | about 2.5 h | about $40 | about 2.9 TB |

The small set's images fit fs6's 5.2 TB host whole. Its difficulty mix has more level 4 and 5 tasks (160 of 1,100
against 203 of 2,935), so its mixed share is the less sure of the two.

### 2026-11-17T07:14Z. Item 3e: the RL start agent takes the SFT prompt and harness limits

User, 2026-11-17: "i want the rl prompt to be the same as the sft one also other harness settings". The SFT agent is
`agents/sft_e4b_merge2_8m` (docs/sft.md, 2026-11-17T06:44Z).

| Setting | Before (`rl_start_e4b_merge2`) | Now (`rl_start_e4b_sft50`) | Source of the new value |
|---|---|---|---|
| Prompt | merge2: "5.5 minutes in total", edit by call 12, no new exploration from call 20, 1 verify round | the SFT prompt, byte for byte: "50 tool calls in total", verify to call 30, no new exploration from call 35, up to 3 verify rounds | `sft_e4b_merge2_8m/prompts/system.md` |
| `max_tool_calls` | 100 | 50 | its `eval_config.yaml` |
| `max_time_minutes` | 60 | 8 | its `eval_config.yaml` |
| Cut (`ext.harness.kaggle_clock_cut_s`, probe `KAGGLE_CLOCK_CAP_S`) | 330 | 480 | SFT evals run at 480 |
| Start adapter | zero LoRA, md5 9380d465 | the same file | |
| Sampling | 0.7 / top_p 0.95 / top_k 64 | unchanged | kept: SFT samples at 0.2, which would give eight near-identical tries per task and few mixed groups |

Changed: `config/model/e4b_qat_lora64.yaml` (base_agent), `config/e4b_async_v1.yaml` (cut 480), `env/fast_setup.sh`
(AGENT default), `kits/swe-agent/remote/box_probe.sh` (exports `KAGGLE_CLOCK_CAP_S`, default 480) and
`dock_kaggle.sh` (passes it to the Docker host; before this the Kaggle lane on the host used the harness default 330).
New test `tests/test_harness_limits.py`: the prompt's call count equals `max_tool_calls`, the cut equals
`max_time_minutes` x 60. The OPD configs keep their own agents and 330.

Effect on the step-time numbers above (predicted, not measured): fs6's tries ran under a 330 s cut and 100 calls; a
480 s cut lets a try run up to 45% longer in Kaggle-s, so tries in flight and step time can grow; the 50-call limit
pulls the other way. The first rented run measures it.

