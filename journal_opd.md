<!-- journal_opd.md contract
WHAT: the on-policy distillation (OPD) journal, kept apart from journal.md for now (user, 2026-11-15) and
appended by the OPD session; same grammar as journal.md (tools/render_state.py docstring): one `date -u`
timestamped line per event, a structured prefix, then free prose after " — ". Write-up with tables: docs/opd.md.
Lines before 2026-11-15T02:40Z were filled in afterwards from docs/opd.md and the branch's commits.
NEVER: edit or delete a past line — a mistake is fixed by appending a CORRECT line. Banned words (hard rule 10)
apply here too.
-->
2026-11-14T13:46Z  SETUP vast box — instance 60652964 (South Korea, 4x RTX 5090, $2.336/h); setup failed 14:33Z (uv timed out; Hugging Face 0.4 MB/s per connection), destroyed
2026-11-14T13:50Z  NOTE — OPD built on worktree-opd (commit d15334e): verl's own distillation path (loss, teacher pool, teacher calls); our code adds O1 (teacher scores every row of a try), O2 (teacher at the rollout temperature), M2 metrics and checks; 13 CPU tests in training/verl_ext/tests/test_opd.py
2026-11-14T14:40Z  SETUP vast box — instance 60658206 (California, $2.29/h) never started (host Docker error), destroyed; instance 60659046 (Norway, 4x RTX 5090, 128 CPUs, 503 GB RAM, $3.049/h) from 14:47Z, 31B teacher downloaded in 46 s, sha256 checked
2026-11-14T14:56Z  NOTE — vast_setup.sh's last step calls push_outside.py --jsonl / --graphs-only, which exist only in main's uncommitted copy; run by hand with that copy
2026-11-14T15:00Z  NOTE — decision (user): the teacher scores at the rollout temperature exactly (patch O2); 16 CPU tests
2026-11-14T15:45Z  PROBE teacher_check — O2 scale 1.4286 = 1/0.7 as built; sampled vs scored log-prob max |diff| 0.034 (tp 1) / 0.102 (tp 2); teacher at gpu_memory_utilization 0.76 tp 1: a 32k-token row prefilled in 15.1 s, peak 31,240 of 32,607 MiB; 0.85 ran out of memory; vLLM admission gate turned off (scheduler_reserve_full_isl false) after two WATCHDOG_STALLs
2026-11-14T15:45Z  NOTE — online research (docs/opd.md 4.4): temperature 1.0 on both sides is the published default; matched temperatures where stated; most recipes sample untruncated; nobody cuts the teacher to the student's kept set
2026-11-14T15:56Z  PROBE opd_smoke_t1 try 1 (E2B, kept-set arm, T 1.0) — failed before step 1: the box's outbound port 22 is throttled by its host (9 of 10 connects timed out), the sandbox could not reach revideo; worked around with a reverse tunnel from this machine
2026-11-14T16:15Z  PROBE opd_smoke_t1 try 2 — rollouts ran, first update failed: KeyError 'teacher_logprobs' (verl losses.py:464); TransferQueue hands a step only the fields every row has, so one row without teacher fields drops them for all; added O1's own check and T7's check_teacher_fields
2026-11-14T16:51Z  PROBE opd_smoke_t1 try 3 — T7 stopped step 1: 65 of 66 rows held no teacher fields, O1's check silent
2026-11-14T17:00Z  NOTE — relay moved to revideo (~/opd_box_relay.sh keeps ssh -R 2223 to the box), 10 of 10 connects in 7 s; one multiplexed ssh connection failed as a tunnel (a forward's ssh exits at once); E4B run file config/e4b_opd_v1.yaml written (kept arm, rl_start_e4b_pe05_t1, T 1.0 / top-k 64 / top-p 0.95, at_cut, 40 steps x 64 tasks x 1 try)
2026-11-14T17:00Z  NOTE — A/B of truncated vs untruncated rollouts built and CPU-tested (arm TR: top-k 64 / top-p 0.95, scored over the kept set; arm UN: untruncated, scored over the full vocabulary, ops/full_scorer.py); its long runs wait on the user's go
2026-11-14T17:40Z  NOTE — cause found: O1 never ran; verl's AgentLoopWorkerTQ is @ray.remote and Ray builds the actor from __ray_metadata__.modified_class, which holds its own copy of every method; O1 patched the wrapper; fix: actor_class() in patches/agent_loop.py, tests check modified_class incl. a cloudpickle round trip. Open: why each try's last row also lacked the fields before the fix
2026-11-14T18:00Z  PROBE opd_probe (E2B, 1 task x 2 tries, 1 step) — trained: distillation loss 1.46, grad norm 5.8, teacher k1 0.80, actor peak 15.0 GB, step 466 s; every row reached the step with teacher fields
2026-11-14T18:54Z  PROBE e4b_opd_smoke (separate_1p1_t2, 3 steps x 8 tasks x 1 try) — clean: loss 0.935 / 0.918 / 1.104, teacher k1 0.68 / 0.55 / 0.69, step 438 / 201 / 298 s, actor peak 22.40 GB; rows stayed far below the 28,672-token cap, so the long run takes separate_1p2_t1 (2 trainer GPUs, 1 rollout, 1 teacher)
2026-11-14T19:00Z  NOTE — QA (two Opus reviewers): fixed E2B arms graded strict (now at_cut), vast_setup.sh not fetching E4B / the _t1 adapter, teacher_support.py crashing on top_k -1, a MiB/GB slip; open: O2 scales logits in bf16 (mean 0.04, max 0.17 nats at T 0.7, opd_31b_k1 only), check_teacher_fields pulls ~100 MB a step, O1's gather leaves sibling requests running, no run-time check that O2 reached the teacher at T != 1. Full suite 732 passed, 3 failed on files missing from the worktree
2026-11-14T19:08Z  LAUNCH e4b_opd_v1 config=training/configs/e4b_opd_v1.yaml (+topology separate_1p2_t1) log=runs/logs/e4b_opd_v1.log marker=/tmp/e4b_opd_v1.done (on the Vast box) | 40 steps x 64 tasks, kept arm, T 1.0, at_cut, teacher scale 1, checkpoint every step, watchdog idle 2,700 s; signed off by the user; credit $196.37
2026-11-14T19:45Z  NOTE — e4b_opd_v1 step 1: loss 1.107, grad norm 1.75, teacher k1 0.62, 64 tries, 2,193 s (rollout 1,225, update 960), actor 18.3 GB per trainer GPU
2026-11-14T20:47Z  NOTE — e4b_opd_v1 steps 2-3: loss 1.22 / 1.14, k1 0.61 / 0.55, 930 / 2,770 s; step 3 trained 37 of 64 tries
2026-11-14T21:03Z  NOTE — e4b_opd_v1 stalled at step 4: every pull refused ("207 GB free, 240 GB needed"); 179 of revideo's 183 images (349 GB) were the run's own, kept 7,200 s after last use; fix: ext.sandbox.image_keep_s (images.py), 1,800 s for the run
2026-11-14T21:06Z  LAUNCH e4b_opd_v1 resume 1 from step 3 (image keep 1,800 s) — crashed 21:15Z: pulls still refused, all tries left out, verl failed on the empty batch ("number of items:[0] < k_partitions:[2]"); the run's image record was empty afterwards, cause not settled
2026-11-14T21:20Z  NOTE — remote_cleanup.sh revideo --keep-base: 116 swerebench images removed, 218 -> 487 GB free (61 swerebenchv2 images kept). Open gap: a step with every try left out crashes the run
2026-11-14T21:24Z  LAUNCH e4b_opd_v1 resume 2 from step 3 (image keep 1,800 s)
2026-11-14T22:03Z  NOTE — revideo 487 -> 242 GB free in 40 min, 22 pulls refused, 3 evictions: 64 tries a step outrun a 30-min keep with 40 prefetched; set prefetch 16, image_keep_s 600
2026-11-14T22:06Z  NOTE — e4b_opd_v1 step 4: loss 1.049, grad norm 1.33, k1 0.45, 45 of 64 tries, 2,090 s, actor 18.9 GB
2026-11-14T22:07Z  LAUNCH e4b_opd_v1 resume 3 from step 4 (prefetch 16, image keep 600 s)
2026-11-14T22:38Z  NOTE — e4b_opd_v1 step 5: loss 1.007, grad norm 1.03, k1 0.46, 44 of 64 tries (first batch after the resume; 1 runner_crash), 1,840 s; no pull refused, 62 images evicted, revideo 238 GB free
2026-11-15T00:03Z  NOTE — e4b_opd_v1 steps 6-7: 64 / 64 tries, loss 1.061 / 1.041, k1 0.43 / 0.39, 2,027 / 1,836 s; the update now sets the pace (step 7 waited 12 s for rollout)
2026-11-15T01:03Z  NOTE — e4b_opd_v1 step 8: 64 tries, loss 1.094, k1 0.36, 2,573 s
2026-11-15T02:05Z  NOTE — e4b_opd_v1 step 9: 64 tries, loss 1.025, k1 0.32, 2,392 s. Vast credit $136.08; three instances on the account at $8.63/h together ($40 at ~13:10Z, zero at ~17:50Z, before the run's end)
2026-11-15T02:20Z  NOTE — e4b_opd_v1 step 10: 64 tries, loss 1.012, k1 0.31, 3,207 s; verl's checkpoint rotation (keep 3) leaves transfer_queue/ (4-6 GB each) behind, ~6 GB of box disk a step; hourly monitor copies each checkpoint's LoRA shards to data/gemma4/opd/e4b_opd_v1 (steps 2-4, 8-10) and prunes old box folders after a size match; box 138 -> 153 GB free
2026-11-15T02:25Z  NOTE — decision (user): keep the run going and keep monitoring; the other two Vast instances (60670128, 60670280) are the user's, not to be touched
2026-11-15T02:40Z  NOTE — journal_opd.md started (user: a separate OPD journal for now); earlier lines filled in from docs/opd.md and the commits
2026-11-15T03:05Z  NOTE — e4b_opd_v1 step 11: 64 tries, loss 1.017, k1 0.30, 2,685 s, actor 21.1 GB; no pull refused, revideo 238 GB free, box 153 GB free; local copy holds steps 2-4 and 8-11 (step 11 copied); credit $127.19 ($40 in ~10 h at $8.63/h)
