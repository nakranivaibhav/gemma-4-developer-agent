<!-- qa_trainer_multigpu_2026-11-01.md contract
WHAT: the adversarial QA of the run-4 trainer changes (multi-GPU trainer, dynamic sampler, attention option, loop,
config) done on 2026-11-01 at the user's request: what was checked, every number re-derived from the artifacts,
defects with severity and a proposed fix, and the claims that held. A dated record: append an update line under a
finding when a fix lands; do not rewrite history. Raw outputs: runs/qa/trainer_multigpu_2026-11-01/ (local only).
-->
# QA of the run-4 trainer changes (2026-11-01)

**Scope.** The uncommitted work as of 2026-11-01 15:09Z: `training/rl/dist.py` (new), `train_step.py`, `loop.py`,
`config.py`, `gemma_lora.py`, `logprob.py`, `sampler.py` (new) and their tests, plus the run-3 numbers added to
`docs/rl_notes.md`. **Method.** Three independent reviewers (Claude Opus, high effort, separate scopes: trainer
numerics; loader / attention / loop; sampler + trial-run numbers), the main session's own source checks, the CPU
test suite, and a real-model probe on the local RTX 5090. Every reviewer claim below was re-checked at source by the
main session or reproduced by a run. UNVERIFIED marks what could not be run here (no second GPU).

## 1. Real model, 2 DDP ranks vs 1 process: matches only with the buffer broadcast off

**Setup.** E2B, run-3 step-29 batch cut to the 23 trained segments of at most 4,000 tokens (9,139 target tokens),
adapter-in `runs/rl/e2b_v3/step_0028/adapter_out` (on-policy), `rl_e2b_v4_trial.yaml` (flex_swa_f32full, KL off),
2 PPO epochs, fresh AdamW. One process run twice (the bf16 backward is not bit-reproducible, so two runs give the
noise floor) and 2 DDP ranks on the same card. Two ranks on one 32 GB GPU need three probe-only accommodations, none
a code change: the gloo backend (NCCL refuses two ranks on one device), staggered model loads (a 4.5 GiB transient
per load), and DDP `init_sync=False` (its flat broadcast buffer for the 4.7 GB per-layer-embedding table does not
fit twice). The model is loaded before the process group exists (see 1b). Scripts and logs:
`runs/qa/trainer_multigpu_2026-11-01/gpuqa/`.

| run | epoch-0 grad norm | epoch-1 loss | epoch-1 grad norm | trainer-vs-vLLM mean abs diff | ratio in 0.8–1.2 |
|---|---|---|---|---|---|
| 1 process, run A | 0.0023681 | −0.0020884 | 0.0019347 | 0.017229 | 0.9975 |
| 1 process, run B | 0.0023673 | −0.0020872 | 0.0019638 | 0.017229 | 0.9975 |
| 2 ranks, Accelerate default (`broadcast_buffers=True`) | **0.042762** | **−0.0020064** | **0.0059335** | **1.1776** | **0.6497** |
| 2 ranks, `broadcast_buffers=False` | 0.0023671 | −0.0020874 | 0.0019804 | 0.017229 | 0.9975 |

Adapter after 2 steps, distance over the size of the update: run A vs run B 0.150; run A vs the 2-rank run
(broadcast off) 0.130; with the broadcast on 1.316. Optimizer `exp_avg` relative difference: A vs B 0.25, A vs
2-rank 0.20. Segments 23 and mismatch count 9,139 in every run. The epoch-0 loss is identical in every run and is
**not evidence**: at epoch 0 the PPO ratio is exactly 1, so the loss value does not depend on the model output (this
also makes the "epoch-1 loss identical" check in the 15:09Z journal line uninformative; its grad-norm check is the
real one).

**Cause, located with a staged probe** (`gpuqa/probe_fwd.py`): both ranks score the same segment identically on the
bare model (log-prob sum −103.654533 on each). After the first forward through the DDP wrapper, rank 1's buffers
`language_model.rotary_emb.sliding_attention_inv_freq`, `..._sliding_attention_original_inv_freq` and
`..._full_attention_original_inv_freq` hold different values and every later forward on rank 1 gives −886.687;
rank 0, the broadcast source, is unchanged. DDP's default `broadcast_buffers=True` re-sends all 984 buffers (rotary
tables plus the frozen vision/audio-tower observers) from rank 0 at each sync-period forward. Over gloo on CUDA that
transfer corrupted them; over NCCL it would copy identical values and most likely not (UNVERIFIED). Either way it
is useless work on this model: the E2B rope types are `proportional` (global) and `default` (sliding), neither
dynamic, so no buffer ever changes.
- **Fix:** in `dist.Dist.__init__`, pass `kwargs_handlers=[DistributedDataParallelKwargs(broadcast_buffers=False)]`
  and add a one-time cross-rank checksum of `named_buffers()` after `prepare` (all_gather of sums; raise on
  disagreement). Keep `init_sync` on: on separate GPUs the flat buffer fits, and it verifies the shapes.

**1b. The multi-rank model load is a different, untested path.** With a process group alive before
`from_pretrained` (that is the order in `train_step.main`: `Dist()` first, then `load_policy`), compressed-tensors
0.19 switches its decompression to `replace_module_parallel` (modules bin-packed across ranks, each rank decompresses
its share, the rest is received) and its dispatch to `DistributedDeviceCache` (GPU: `dist.broadcast` of every
tensor from the owning rank) or `DistributedCPUCache` (CPU: one shared-memory copy per module, handles broadcast).
The author's torchrun runs had one process, where all of this is a no-op. Observed here: over gloo+CUDA the
parameter broadcast fails on autograd's in-place check for leaf tensors. Over NCCL it is the library's designed
path (UNVERIFIED here). Two consequences worth knowing: for FSDP (`device="cpu"`) the ranks would share one CPU copy,
so the "31B: 4 × 62 GB of CPU RAM" note in `dist.py` is probably pessimistic; and `norm_device` maps `cuda:N` to
the current device under a process group, so DDP ranks stay on their own GPU only because Accelerate calls
`torch.cuda.set_device` first.
- **Suggestion:** load the model before creating the Accelerator (rank/local rank come from the env), or make the
  first job on the 2×5090 box a load-only smoke test with a cross-rank parameter checksum.

## 2. Distributed trainer (`dist.py`, `train_step.py`)

Everything arithmetic held on CPU: loss, grad norm, segment count, mismatch count, weights (within 4e-7) and
`optim.pt` round trips for 2, 3 and 4 processes, DDP and real FSDP2, with fillers, filler-only ranks, exact
division, one segment at N=4, two PPO epochs, clipping on, NaN advantages (every rank raises, no hang), 1-GPU
↔ N-process optimizer resume, and a PEFT LoRA toy with non-reentrant checkpointing. `schedule()` passed 20,000
random cases (reviewer) and 390 exhaustive ones (main session). Sync happens only on each rank's last pass:
instrumented FSDP2 at N=3 showed 6 reduce-scatters for 3 groups × 2 epochs, identical on every rank. Accelerate
1.15's `no_sync` does cover FSDP2 (`set_requires_gradient_sync(False)`), and its `clip_grad_norm_` reaches the
DTensor-aware global norm for the trainable-only parameter list. Defects:

1. **HIGH (false assurance). `tests/test_dist.py`'s "fsdp" runs are DDP.** Accelerate enables FSDP only for the
   multi-GPU run types; on CPU (`MULTI_CPU`) `is_fsdp2` is False and the model comes back wrapped in
   `DistributedDataParallel`, so the FSDP2 code (sharding, DTensor clipping, `trainable_full`, the DCP optimizer
   state dict) had no automated coverage. With FSDP2 forced on, the same matrix matched single-process. **Fix:**
   raise in `Dist.__init__` when `strategy == "fsdp"` and `not self.acc.is_fsdp2`; make the test force FSDP2 (the
   reviewer's `qa_dist/force_fsdp.py` shows how; Accelerate resets `distributed_type` after `prepare`, so the force
   has to be re-applied).
2. **MEDIUM (latent, silent). A trainable parameter that never receives a gradient is never all-reduced under DDP**
   (`find_unused_parameters=False`): with `ppo_epochs: 1` each rank steps on its own gradient (toy: grad norm 0.364
   vs 0.224, weights off by 5e-3); with 2 epochs DDP raises. Under FSDP the optimizer load raises on the missing
   state. Not live: every LoRA module of the current adapters is used. **Fix:** after the passes, when
   `dist.world > 1`, raise if any trainable `p.grad is None`.
3. **MEDIUM (from source). DDP with `model.offload_ple: true` breaks** and `validate()` allows it (only fsdp is
   rejected). Two mechanisms, found by both reviewers: Accelerate's `prepare_model` moves the model back to the GPU
   (`hf_device_map` has one entry, so `verify_device_map` is False), undoing the offload while the CPU pre-hook
   stays; and DDP refuses a module whose parameters span CPU and CUDA. E4B is the documented DDP target. **Fix:**
   reject `offload_ple` whenever `num_processes > 1`.
4. **LOW. ×world on the loss is exact in bf16 only for power-of-two world sizes** (relative rounding 5.5e-3 at 3
   ranks, 3.5e-3 at 5; end-to-end weight difference 5.7e-4 at N=3 vs 3e-8 at N=2/4). Noise, not bias. **Fix:**
   keep the loss unscaled and multiply the fp32 gradients by `world` after the last pass, before `dist.clip`.
5. **LOW. FSDP with an empty optimizer state** saves/loads a different state (torch's `_init_optim_state` runs a
   zero-lr step that creates `step=1`), reachable only if every step so far had zero trained segments. **Fix:** write
   `{"state": {}, ...}` directly when the state is empty.

## 3. Loader, attention, loop, config (`gemma_lora.py`, `logprob.py`, `loop.py`, `config.py`)

Held: the FlexAttention window predicate equals HF's `sliding_window_causal_mask_function` and vLLM's window at
(w,T) = (7,40), (128,300), (512,1100), (512,2048) with 0 differing pairs; `flex_swa_f32full` returns the same
layout as `sdpa_attention_forward` (tiny-model difference 6.9e-6 in fp32, bf16 error no worse than SDPA);
`fsdp_ready` leaves the forward, the trainable-parameter order and the adapter state dict unchanged; the BlockMask
dict survives DDP/FSDP2 input handling; the torchrun argv (`-m torch.distributed.run ... -m training.rl.train_step`)
is parsed as intended and a failing rank becomes a `CalledProcessError`; `gpu.free_mb` as a minimum over GPUs
cannot wait on a GPU the loop itself holds (the server is stopped in `sampler.run`'s `finally` before `_train`
waits); the trial yaml and run-4 variants (groups 32, fsdp ×4, ddp ×2) load. Defects:

1. **MEDIUM (footgun). Under `flex_swa*` a forward without the masks dict runs every sliding layer with full causal
   attention, silently** (final hidden state differed from SDPA by 5.0 on a tiny model). `Scorer` always passes the
   dict, so training is safe today; `tests/test_gpu.py:88` calls the model directly. **Fix:** decide by
   `module.is_sliding` and raise when a sliding layer gets no BlockMask.
2. **MEDIUM-LOW. `tests/test_gpu.py`'s `policy` fixture is broken by this diff**: `load_policy` now reads
   `cfg.model.attention`, which its `SimpleNamespace` lacks (the GPU tests are marker-gated, so the 187/8 CPU result
   does not show it).
3. **LOW-MEDIUM (pre-existing). Extending a run that finished with `eval.final`**: the final eval-only step writes
   `step_N/done` and its `_prune(N)` deletes `step_{N-1}/optim.pt`; a later `steps: N+k` run skips step N, loses the
   Adam state and looks for `step_N/adapter_out`, which does not exist. The 03:50Z prune incident is the same prune.
   **Fix:** a separate `final.done` marker and no prune of `optim.pt`/`adapters` when `final=True`.
4. **LOW.** `validate()` rejects a Kaggle-only sampling config when the default `outside_concurrency` (48) is not a
   multiple of `tries` (check it only with an outside lane). `model.attention: flex_swa` is accepted for training
   although `gemma_lora.py` says not to train with it.
5. **Docstring.** `gemma_lora.py` and the 2026-11-01 journal lines say "the first global layer (9)"; the E2B
   `layer_types` put full attention at layers 4, 9, 14, 19, 24, 29, 34, so the spikes at layers 6–8 sit under the
   second global layer, not the first.
6. **UNVERIFIED, pre-existing.** `sampler.stop_server` gives up after 120 s without SIGKILL; a lingering vLLM
   process would make `wait_free` in `_train` log `GPU_WAIT` forever, which keeps the watchdog quiet.

## 4. Dynamic sampler (`sampler.py`) and the trial-run numbers

**Every number in the 10:54Z journal line was re-derived** from `runs/rl/e2b_v4t/` (the RL ledger is
`runs/rl/e2b_v4t/ledger.jsonl`; `results/task_runs.jsonl` holds no `rl_e2b_v4t_*` rows): rollout 843/612/614 s,
train 920/905/770 s (train_metrics alone say 847/831/699; the loop's figure adds the GPU wait and load), segments
158/177/161, grad norm 0.0487/0.0383/0.0418, kept 8 groups = 64 tries with 3 Kaggle + 5 outside every step,
launched Kaggle 11/9/9 and outside 8/6/6, mixed 12/29 and 18/20, 392 ledger rows with no duplicate (run, task),
0 crashes, 0 excluded kept tries, 13 pulls, 0 starvation, 78 min. Three qualifications: the mean rewards
0.43/0.26/0.52 are the **penalised** ones (raw solve rates 0.453/0.266/0.531); "grad_norm about 3× run 3's" is
2.3× the run-3 mean (0.0183) and 1.7× run-3 steps 0–2; and "outside 32 at once" was not what ran (defect 5). The
try-1 artifacts were removed in the 12:45Z storage trim, so the 09:35Z try-1 counts cannot be re-derived beyond
its log (16 launched, closed at 9 mixed, 13 min, 19 images, 64 tito_missing: confirmed from the log). 0 of the 192
kept tries had advantage 0 (possible in principle with the nudge penalty, e.g. rewards [1, 0×5, −0.6, −0.4]).
The pool file holds 565 unique ids and `check_outside_train_only` passes with 0 matches (the trial ran before the
guard existed, with 567 ids; the two dropped ones sat at queue positions 494 and 532 and were never launched;
three `encode__starlette` tasks remain, outside the guard's rule). Defects, each reproduced against the real
`sampler.run` with the repo's test fakes (`qa_sampler/test_qa.py`):

1. **HIGH. Runner processes are never stopped when `sampler.run` raises** (the `finally` stops prefetch, proxy and
   server only; `ln.procs` are waited on only in the normal path). After the tito guard, the dead-runner check or a
   server death, all 16 `run_tasks` processes keep polling the open feed; a relaunch then runs the same run ids
   twice (duplicate ledger rows, `rollouts.build` raises). **Fix:** `os.killpg` every live runner in `finally`.
2. **MEDIUM. A step can wait forever.** The close rule needs every lane's queue exhausted, and the 565-task outside
   queue never is: Kaggle pool used up + outside lane starved (RAM gate, disk floor, or `prefetch: 0`, which
   `validate()` allows) + fewer than `groups` mixed = an endless loop whose 60 s log line keeps the watchdog quiet.
   **Fix:** close when no lane can launch and nothing is in flight for N minutes; validate `prefetch >= 1`.
3. **MEDIUM. The outside cursor repeats and skips tasks**: `outside_cursor += len(launched)` assumes launches are a
   prefix of the queue, but a launch takes the first *ready* image and failed pulls are dropped (simulation: step 0
   launched positions 0, 2–8, cursor 8; step 1 relaunched 8 and skipped 1). The trial was not affected (positions
   0–7, 8–13, 14–19). **Fix:** persist the launched ids and build the next order from the rest.
4. **MEDIUM. A resume after the feeds closed raises** "exited before the feed closed": a resumed runner with
   nothing left exits at the first `END`, and the dead-runner check runs before the close check (timing: needs a
   runner to exit within the ~48 s start stagger; UNVERIFIED on real hardware). **Fix:** evaluate the close
   condition first, or skip the dead check when the feed already ends in `END`.
5. **MEDIUM-LOW. Lane concurrency is not enforced**: each try-index runner gets `CONCURRENCY = ln.concurrency` and
   the launcher allows `slots + 1` groups in flight, so the extra group runs instead of queuing. Measured from the
   capture timestamps: up to 40 outside tries at once (configured 32) and 68 Kaggle (configured 64). **Fix:**
   `CONCURRENCY = ln.slots(tries)` per runner.
6. **MEDIUM-LOW. A resume loses the launch order** (groups are rebuilt lane by lane), so `select` keeps a different
   set: on the trial data step 0 would keep `requests_7309` instead of `celery__py-amqp-357`. **Fix:** persist a
   combined launch log.
7. **LOW-MEDIUM. "Mixed" is judged before the batch exclusions** (`tito_missing`, `no_calls`, `restarted`), so a kept
   group can be unmixed at batch time while a mixed one was dropped (try 1: 8 kept, 0 mixed in the batch). **Fix:**
   flag `stats["mixed_groups"] < len(kept)` in `_batch`.
8. **LOW.** `capture_has_tito` stops a healthy step if the first captured call had a non-200 status; `Prefetch._pull`
   raises `UnboundLocalError` when stopped before its first attempt; `starved_seconds` over-counts (adds `POLL_S`
   per inner-loop pass and while merely at the in-flight cap); images already on the host are marked as pulled and
   become evictable (32 marked vs 13 pulled); editing the candidate file resets the cursor to 0 and reshuffles.

## 5. `docs/rl_notes.md` run-3 numbers (2026-11-01 updates)

| claim | re-derived from `runs/rl/e2b_v3/step_*` | match |
|---|---|---|
| KL 0.000 / 0.011 / 0.015 / 0.024 at steps 0/10/20/29; 0.013–0.016 over 13–22 | 0.0000 / 0.0107 / 0.0152 / 0.0237; 0.013–0.016 | yes |
| scaled KL 0.05 × kl_loss ≈ 0.0007 vs total loss 0.027 at step 29 | 0.00070 vs 0.02683 | yes |
| nudged tries 1–9 per step, 151 over 30 steps | 1–9 per step, **150** (none excluded) | off by one |
| nudged solved 0–2 per step, about 20 of ~1,900 solves | 0–2 per step, 23 of 1,850 | approximate |
| 1 no-submit ending | 1 (`policy:no_submit`) | yes |
| 76 all-fail groups (10% of group-steps) trainable | **75** of 750 (10.0%), same under three definitions | off by one |
| 65 nudged solves ranked below clean ones | 21 nudged solves share a group with a clean solve and all 21 rank below; 65 is not reproduced by any definition tried (nudged fails below clean fails 127; both 148; sign flips 93) | **no** |
| pool 26% → 34% | steps 0–3 mean 51.5/200 = 26%; steps 26–29 mean 68.8/200 = 34% | yes |

## 6. Also confirmed

`uv run pytest training/rl/tests` on CPU: 187 passed, 8 skipped (as journaled). `optim.pt` layout 410 parameters.
The 15:09Z line's one-GPU checks could not be re-run on the same inputs (its batch of 31 segments was not kept), but
the 23-segment probe above reproduces the same picture for the single-process pair.

## 7. Suggested order

1. `broadcast_buffers=False` + a cross-rank buffer checksum (section 1); a load-only smoke test with a parameter
   checksum as the first job on the 2-GPU box (1b).
2. Make the FSDP test real (2.1); unused-parameter guard (2.2); `offload_ple` with `num_processes > 1` rejected (2.3).
3. Sampler: kill runners in `finally` (4.1), a stall-proof close rule (4.2), the cursor (4.3), per-runner slots (4.5),
   persisted launch order (4.6).
4. Loop final-eval prune (3.3); the `flex_swa` missing-mask guard (3.1); the `test_gpu` fixture (3.2); the
   "first global layer" wording (3.5); the rl_notes counts (section 5).
