<!-- contract: the OPD write-up. Facts with numbers and file paths; results are appended with their UTC date; a
wrong statement gets a dated correction under it, never a silent edit. -->
# On-policy distillation from Gemma 4 31B

## 1. In short

- **What:** the E2B student plays tries in our harness as in RL. A frozen Gemma 4 31B teacher scores every token of
  every row. Each trained token gets advantage `-(log pi_S - log pi_T)` (the k1 estimate of the reverse KL, clamped
  to ±10), trained with verl's policy-gradient loss. The task reward is logged, not trained.
- **Library code:** the loss, the teacher pool and the teacher calls are verl's own (`verl/trainer/distillation/`,
  `teacher_manager.py`), set up as verl's CI recipe runs them (`tests/special_e2e/run_v1_separate_async_opd.sh`).
  Our code only feeds it: one patch so the teacher scores every row of a try (O1), one so it scores at the
  student's temperature (O2), metrics (M2), and checks.
- **Status 2026-11-14:** built and CPU-tested (`training/verl_ext/tests/test_opd.py`, 13 tests). The live smoke test
  is running on a rented Vast box (section 7). No training run yet: a real run needs the user's go and two decisions
  (section 4).
- **Update 2026-11-14 15:00Z:** the teacher now scores at the rollout temperature, exactly (patch O2, section
  4.1); 16 CPU tests. One decision is left before a run (section 4.2), and top-k / top-p is measured before
  anything is built for it (section 4.3).
- **Update 2026-11-14 15:45Z:** online research on how others set the teacher's and student's temperature and
  top-k / top-p (section 4.4): O2 matches the same-temperature rule; sampling at 1.0 untruncated is the
  common default and a candidate A/B.
- **Update 2026-11-14 17:00Z:** the teacher runs on the box (section 7: O2's scale measured at 1.4286, a 32,000-token
  row in 15 s, after a vLLM admission gate that stalled long rows was turned off). The A/B of section 4.5 is built
  and CPU-tested: arm TR samples with top-k 64 / top-p 0.95 and scores over the kept set, arm UN samples untruncated
  and scores over the whole vocabulary (new `ops/full_scorer.py`). Its long runs wait on the user's go and credit.

## 2. Setup

| part | value |
|---|---|
| student | Gemma 4 E2B int4 QAT (`data/external/models/gemma-4-e2b-it-qat-w4a16-ct`) + LoRA r64 / alpha 128, start adapter all zeros (sha 760298aa) |
| student agent | `agents/rl_start_e2b_pe05`: the system prompt of `pe_05_gate_e2b` (sha 34718b12, 33/400 on test_v4) |
| teacher | `google/gemma-4-31B-it-qat-w4a16-ct`: int4 QAT, compressed-tensors, `model.safetensors` 23,265,352,448 bytes, sha256 `1b9b1d62...`. Same `tokenizer.json` as E2B and E4B (sha `cc8d3a0c...`), so token ids match with no mapping. 60 layers (50 sliding-window 1,024, 10 global), hidden 5,376, vocab 262,144 |
| teacher serving | vLLM 0.19.1 in envs/verl, one replica per GPU (tp 1), `gpu_memory_utilization` 0.90, `max_num_batched_tokens` 1,024, `max_num_seqs` 4, `max_model_len` 32,769 (a 32,768-token row + 1 generated token) |
| topology | `separate_1p1_t2`: 1 trainer GPU, 1 rollout GPU, 2 teacher GPUs (4 in all) |
| tasks | `relevant_judged` (2,557 train_v3 tasks); test_v4 is never trained on |
| sandbox | Docker on revideo |
| run file | `training/verl_ext/config/e2b_opd_v1.yaml` = the knobs of `e4b_async_v1.yaml` + model `e2b_qat_lora64` + topology `separate_1p1_t2` + `distill/opd_31b_k1.yaml` (the test checks the run knobs stay equal) |

Correction 2026-11-14: teacher serving is `gpu_memory_utilization` 0.76 (0.90 ran out of memory allocating the KV
cache) with `scheduler_reserve_full_isl: false` (section 7).

Kaggle: the teacher is used in training only; the submission stays one Gemma 4 model + LoRA. The 31B is itself one of
the four models allowed on Kaggle.

## 3. What was built

| piece | file | what it does |
|---|---|---|
| distill config | `config/distill/opd_31b_k1.yaml` | verl's pure OPD: `loss_mode k1`, `use_policy_gradient true`, `use_task_rewards false`, clamp 10; `filter_groups` off (the teacher's signal needs no mixed groups); score centering off (verl refuses it with distillation, `utils/config.py:118`) |
| topology | `config/topology/separate_1p1_t2.yaml` | the 1 + 1 + 2 GPU split |
| O1 | `patches/agent_loop.py` | verl's v1 worker asks the teacher for a try's **last** output only (`agent_loop_tq.py`, "TODO: Support output:list[AgentLoopOutput]"). A try gives one row per segment, so the other rows would reach the actor with no `teacher_logprobs`. O1 scores the other rows with verl's own per-row call, all at once, then runs verl's postprocess |
| O2 | `patches/rollout.py` | Gemma 4's logits layer takes its `scale` from the text config's `logit_scale` (vLLM's Cohere model reads the same key); the OPD config sets it to 1 / 0.7 on the teacher only, so its log-probs are at the rollout temperature (section 4.1) |
| M2 | `ops/teacher_stats.py`, `ops/kept_step.py` | the teacher metrics of section 5, summed per micro-batch in T4 and finished in T8 |
| T8 | `patches/trainer.py` | distillation is allowed with the estimator losses only (k1 etc., not the top-k ones, which need logits our kept-set step does not build); the no-signal skip counts trained tokens, since the teacher gives every trained token an advantage |
| checks | `check_try_rloo` | refuses a top-k loss, `use_task_rewards: true` (verl would train the task part without our score centering) and `use_policy_gradient: false` |
| setup | `env/vast_setup.sh` with `OPD=1` | the box downloads the teacher from Hugging Face (sha256 checked) and copies the zero adapter into the E2B agent |
| teacher check | `env/teacher_check.py` | the teacher alone on one GPU: alignment, seconds per row, peak memory (section 7, L2) |
| smoke pool | `pools/opd_smoke.txt` | 16 tasks: `random.Random(0)` picks 6 / 5 / 5 from the three `relevant_judged` pools, minus every task in `runs/tko2/dev200/deck.ids` |

## 4. What the two log-probs score: two decisions before a real run

**4.1 Temperature.** T4 scores the student exactly as the sampler drew: log pi_S = log-softmax of z / 0.7 over the kept
set S (top-k 64, top-p 0.95). The teacher's number is log-softmax of its logits l at temperature 1 over the whole
vocabulary: vLLM 0.19.1 applies no temperature to prompt log-probs (`gpu_model_runner._get_prompt_logprobs_dict`), and
verl sends the teacher temperature 1 whatever the config says (`teacher_manager.py:45`). So the expected gradient is
the reverse KL from the student at 0.7 to the **teacher at 1**: training makes the student, sampled at 0.7, sample like
the 31B at temperature 1, which is flatter (more random) than the 31B at 0.7.

- **Option A (as built):** keep the teacher at temperature 1.
- **Option B:** use log p_T / 0.7. Since log p_T,0.7(x) = log p_T,1(x) / 0.7 + c, where c = LSE(l) / 0.7 - LSE(l / 0.7)
  depends on the position only, and a per-position constant added to every token's advantage there leaves the
  expected gradient unchanged (E over x ~ pi_S of grad log pi_S(x) = 0), B gives the reverse KL to the **teacher at
  0.7** exactly in expectation; only the variance changes. c >= 0 for 0.7 < 1, so B's k1 reads larger than the true
  term by c, and the ±10 clamp acts on that value. Needs a small patch (scale `teacher_logprobs` by 1 / 0.7 before
  verl's loss); not built.
- **Recommendation:** B: the student then imitates the 31B as it would be served. M2 logs both versions on the same
  tokens (`k1` and `k1_tau`, `clamped_share` and `clamped_share_tau`), so the smoke gives numbers for the choice.
- **Decided 2026-11-14: neither, the teacher at the rollout temperature exactly.** The user asked for the teacher to
  match the student's temperature. vLLM's logits layer multiplies the soft-capped logits by its `scale`
  (`layers/logits_processor.py`); Gemma 4's model leaves it at 1. Patch O2 (`patches/rollout.py`) makes it read the
  text config's `logit_scale`, as vLLM's Cohere model does, and the OPD config sets `logit_scale = 1 / 0.7` on the
  teacher only (`hf_overrides` in `config/distill/opd_31b_k1.yaml`; `check_try_rloo` refuses a value that is not
  1 / the rollout temperature). Every teacher log-prob is then log_softmax(softcap(l) / 0.7) over the whole
  vocabulary: the expected gradient is the reverse KL to the 31B sampled at 0.7 (before top-k / top-p), with no
  extra variance (B's per-position term c is gone). verl still sends temperature 1, which now only sets how the one
  discarded generated token is drawn. M2's `k1_tau` metrics are dropped (they divided by 0.7 a second time).
  Checked on the box by `env/teacher_check.py` (section 7, L2).

**4.2 One-token kept sets.** Where the sampler keeps one token (its top token already holds 95% at temperature 0.7),
log pi_S = 0 whatever the weights, so the loss has no gradient there, whatever the teacher says. Those are the
student's most confident tokens; a teacher with p < 0.5 there marks a confident mistake the kept-set step cannot
train. M2 reports how many such tokens there are and how often the teacher disagrees. A fix (scoring distilled tokens
over the whole vocabulary) would change T4's importance ratio, which assumes the sampler's support; decide on the
smoke's numbers.

**4.3 Top-k / top-p.** The student's log-prob is over its kept set S (top-k 64, then top-p 0.95, renormalised over
S); the teacher's is over the whole vocabulary. For tokens inside S, the teacher's mass outside S only adds a
per-position constant (zero expected gradient), so the student learns the teacher's preferences among the tokens
it keeps. The difference is on a token the student keeps but the teacher's own top-k / top-p would drop: as
built, it is pushed down by its small teacher probability; with the teacher truncated too, its log-prob is -inf and
it gets the clamp (advantage -10). Not built yet: first measure how often the student samples such tokens. Since
top-k is 64, the teacher's top-64 log-probs at 0.7 give its kept set exactly; a script over the smoke's rows can
ask for them (vLLM `prompt_logprobs=64`) and count.

**4.4 What others do (online research, 2026-11-14).** Two research passes, papers / reports and open-source code;
the claims below marked (checked) were read at source by hand.

Temperature:
- **1.0 on both sides is the default wherever it is stated.** GKD (checked: "During training, the student's
  temperature is kept at 1"), MiniLLM, DistillSpec, DistiLLM, tinker-cookbook (default 1.0), slime, AReaL,
  Nemotron-Cascade 2 (1.0, top-p 1.0), NeMo-RL's `distillation_math.yaml` (1.0, no top-k, top-p 1.0; its
  full-vocabulary multi-teacher path requires generation temperature 1.0). Offline sweeps (Minitron; Apple's
  distillation scaling laws) find 1 best. Industry reports (Qwen3, MiMo-V2-Flash, DeepSeek-V4, Gemma) state none.
- **Where both sides are stated, they share one temperature:** TRL's DistillationTrainer and GOLD (the sampling
  temperature, "applied to both distributions"), NeMo-RL (teacher and student logits divided by their generation
  temperature), MiniLLM, DistillKit (rescales saved teacher log-probs by T_gen / T_distill and renormalizes: O2's
  arithmetic). TRL's GKD samples at 0.9 but scores both sides at 1.
- **verl is the asymmetric case** (checked): the student's logits are divided by the rollout temperature
  (`workers/engine/fsdp/transformer_impl.py`, `_scale_logits_by_temperature`), the teacher is sent 1.0
  (`teacher_manager.py:40-56`: "Temperature has no effect on prompt_logprobs"; its distillation.yaml had copied the
  rollout temperature). vLLM 0.19.1 computes prompt log-probs from the raw logits whatever `logprobs_mode` says
  (`gpu_model_runner.py:5063-5071`, checked); a vLLM PR adding `prompt_logprobs_temperature` ("Needed for verl",
  vllm-project/vllm#37082) was closed unreviewed by the stale bot on 2026-09-24 (checked). So with a rollout
  temperature below 1, stock verl trains toward the teacher at 1: what O2 removes.
- **One published test of a matched temperature below 1** (checked): Liu et al., "Your Teacher Can't Help You Here"
  (arXiv 2605.30833, 2026-05-29; math and code, 1.5B-7B students) patched SGLang to temperature-scale the teacher's
  prefill logits, as O2 does. Both at 0.8, and student 1.0 with teacher 0.2, "degraded performance" against both at
  1.0 (AIME-24, their Figure 8; no numbers in the text); they explain the 0.8 loss partly through their own
  method's confidence reward. GKD sets its teacher to 0.1 for students evaluated by sampling at 1 (App. A.3,
  checked): the teacher's temperature is picked for how the student will be used.
- Matching at any shared temperature has the same end point as matching at 1 (softmax(z_s / T) = softmax(z_t / T)
  exactly when z_s = z_t + c); what differs is the rollout distribution (which states the student visits) and the
  per-token weighting.

Top-k / top-p:
- **Most recipes sample untruncated** (top-k off, top-p 1.0). Exceptions: TRL GOLD (top-p 0.95), ROLL's OPD example
  (0.99 / 100 / 0.99), Fu et al. 2026 (top-p).
- **When the sampler truncates, the trainer is renormalized over the sampler's kept set:** DeepSeek-V3.2 §3.1 "Keep
  Sampling Mask" (checked: "we preserve the truncation masks during sampling from πold and apply them to πθ ...
  ensuring both policies share identical action subspaces"), vLLM's `sampling_mask`, slime's top-p replay, MiniLLM
  (the generation mask on both sides). That is T4's kept-set scoring.
- **Nobody cuts the teacher to the student's kept set.** Teacher top-K variants renormalize both sides over the
  teacher's top K: NeMo-RL (K = 64), Fu et al. 2026 (arXiv 2603.25562, K = 32, checked: "Renormalization inside the
  truncated support is essential, as removing it leads to rapid collapse"; their Table 3, AIME24 avg@32:
  sampled-token OPD 20.4, with top-p rollouts 21.6, teacher top-K 17.7, with top-p 23.6; rollout temperature 1,
  top-p left uncorrected in the loss).
- Cutting the teacher's own distribution to its top tokens without a correction costs: Apple +0.11 nats at top-k
  128, Minitron a drop at K <= 100.

What it means here:
- O2 follows the same-temperature rule; stock verl does not.
- Our unusual choice is sampling at the deployment setting (0.7 / 64 / 0.95) instead of 1.0 untruncated. Two costs:
  one-token kept sets train nothing (4.2; median kept-set size 1 over 99,183 trained tokens of an earlier verl run's
  rows, `blocke_sync3`, same sampling), and the one published matched-low-temperature test was worse. The industry
  default would be rollout temperature 1, no top-k, top-p 1.0 (O2's scale then 1), the student still evaluated at
  0.7 / 64 / 0.95. T4's kept-set scoring needs a truncated sampler (a K = 65 head proves the set complete), so that
  arm needs full-vocabulary log-probs on the student side; a candidate A/B for the first real run, not built.

**4.5 The A/B: truncated vs untruncated rollouts (built 2026-11-14).** The user asked for an A/B of the two samplers
with enough tries for a strong signal. Both arms are `e2b_opd_v1.yaml` plus one overlay
(`--config-name e2b_opd_v1 +opd_ab=kept` or `+opd_ab=full`; a run file cannot include another, since hydra takes its
search path from the primary config only):

| | arm TR (`config/opd_ab/kept.yaml`) | arm UN (`config/opd_ab/full.yaml`) |
|---|---|---|
| rollout sampler | T 1.0, top-k 64, top-p 0.95 | T 1.0, top-k off (-1), top-p 1.0 |
| head captured per token | K = 65 (proves the kept set complete) | none (`topk_log_probs: 0`) |
| student log-prob | over the kept set S (T4, `ops/kept_scorer.py`) | over the whole vocabulary (`ops/full_scorer.py`) |
| teacher log-prob | whole vocabulary at T 1.0 (O2 `logit_scale` 1) | the same |
| start agent | `agents/rl_start_e2b_pe05_t1` | `agents/rl_start_e2b_pe05_full` (the same adapter bytes) |
| size | 1 try per task (OPD needs no group), 64 tasks a step, 40 steps: 2,560 tries, about each of the 2,557 `relevant_judged` tasks once | the same |

`test_opd.py test_ab_arms_differ_in_the_support_only` checks the two composed configs differ in these keys and the
run names alone. Evaluation, the same for both: the final adapter on test_v4 (200 tasks) x 4 tries at 0.7 / 64 /
0.95 under the 330 Kaggle-s cut, next to base E2B (`pe_05_gate_e2b`, 33/400, plus 400 more tries to match); paired
bootstrap over tasks, UN preferred if P(UN > TR) >= 0.90.

The full-vocabulary scorer: log p(y) = z_y / T - logsumexp(z / T) with z = 30 tanh(h W^T / 30) (Gemma 4's final
soft-cap), in fp32, over 256-token chunks of the trained positions, each chunk under activation checkpointing so the
backward keeps no [chunk, 262,144] logits (28,000 trained tokens would hold 29 GB of fp32 logits otherwise). verl's
fused kernel (`utils/experimental/torch_functional.py`, `FusedLinearForPPOFunction`) has no soft-cap and works in
bf16; Liger and Cut Cross-Entropy are not in envs/verl. It refuses TF32 matmuls. `test_full_scorer.py`: float64
truth at T 1.0 and 0.7, two chunk sizes, bf16 gradients, the kept-set scorer's value over a full head, no saved
logits.

The wiring: `rows.py` (`Rules.full_vocab`) builds rows with no head, and masks a trained token whose sampled log-prob
is NaN, infinite or vLLM's -9999 (`bad_logprob_masked`; nothing sampled has p = 0 when every token is kept); the
proxy asks for the sampled log-probs only (K = 0, no V5 cut); T8 marks the batch `verl_ext_support: full`; T4
(`ops/kept_step.py`) scores each trained token with the full scorer from the same final hidden states; M2's kept-set
size is the vocabulary size (so no one-token sets); score centering is refused with it (no head to correct).
CPU tests: `test_opd.py` (configs, refusals, one step against the loss by hand, with log-probs from the tiny model's
own forward), `test_proxy.py` (K = 0), `test_agent_loop_replay.py` (run 9's step 14 built both ways).

Known risk: at T 1.0 untruncated, rare tokens make more malformed tool calls. vLLM 0.19.1's Gemma 4 parser loops
forever on some (V4 in docs/async_rl.md); the training env carries the patch (`GEMMA4_PARSER_STALL`), the Kaggle
scorer does not, and the trained student is evaluated at 0.7 / 64 / 0.95 in both arms.

## 5. M2: the teacher metrics

Per step, over the trained tokens (`verl_ext/teacher/*`; definitions in `ops/teacher_stats.py`):

| metric | meaning | what to expect |
|---|---|---|
| `k1` | mean of log pi_S - log pi_T | small and positive (student and teacher agree on most tokens). Near the clamp on every token would mean the teacher's numbers are shifted by a position |
| `clamped_share` | share with abs(k1) > 10 | a few tokens at most |
| `teacher_below_half` | share the teacher gives p < 0.5 | where the teacher disagrees |
| `one_token_share`, `one_token_teacher_below_half` | section 4.2 | |
| `one_token_k1`, `multi_token_k1` | k1 split by kept-set size | |
| `shifted_share` | share of tokens T6 scores from an earlier position (channel-shift joins): there the two log-probs have different contexts | small |

## 6. Teacher cost and memory

- vLLM skips prefix-cache reads for requests that ask for prompt log-probs (`sampling_params.py:425`), so the teacher
  prefills every row in full. A try's rows are not prefixes of each other in general (each segment starts with a new
  prompt), so the teacher's work per try is the sum of its row lengths.
- Memory on a 32 GB card: the weights are ~23 GB. Prompt log-probs build a [chunk, 262,144] fp32 log-softmax (about
  1 GiB per 1,024 tokens) that vLLM's start-up memory profile does not count, so `max_num_batched_tokens` is 1,024.

## 7. Live test (Vast, 2026-11-14)

Plan:
- **L1:** rent one 4x RTX 5090 box, `OPD=1 vast_setup.sh`.
- **L2:** `teacher_check.py`.
- **L3:** smoke: 3 steps x 4 tasks x 4 tries on `opd_smoke.txt`.
- **L4:** read M2, teacher vs rollout seconds and the peak memory per GPU.
- **L5:** destroy the box, remove its key line from revideo, `remote_cleanup.sh revideo --keep-base`.

- **L1** 13:46Z: Vast instance 60652964 (offer 44189816, South Korea, 64 CPUs, 236 GB RAM, $2.336/h with a 250 GB
  disk). The US offers in the plan ($2.24/h) were gone.
- **L1, box swap** 14:40Z: that box's setup failed at 14:33Z (uv timed out on a PyPI wheel). Measured from the box:
  0.4 MB/s per connection from Hugging Face, 2.3 MB/s with 16 (its offer said 246 Mbps): the 23 GB teacher would
  have taken ~2.8 h. Destroyed. A California offer (instance 60658206, $2.29/h) never started (a host-side Docker
  error); destroyed. Instance 60659046 (Norway, 4x RTX 5090, 128 CPUs, 503 GB RAM, $3.049/h with the 250 GB disk,
  verified host) from 14:47Z: 77 MB/s per connection from Hugging Face, 300 MB/s with 16. Setup relaunched 14:50Z,
  done 14:56Z (the 31B in 46 s, sha256 checked). Its last step failed: vast_setup.sh calls push_outside.py with
  `--jsonl` / `--graphs-only`, flags that exist only in the main checkout's uncommitted copy; that step and the
  two after it were run by hand with that copy. 15 of the 16 smoke tasks have a code graph
  (`toblerity__shapely-895` has none, so its tries run without the code tools). The box reaches revideo's Docker.
- **Chat templates** (14:57Z): the 31B repo's `chat_template.jinja` is a newer revision than our E2B copy (its
  header: "Canonical Chat Template, 2026-07-09, fixed tool-calling loops, turn closures, and thinking
  content-ordering"; 18,683 vs 16,804 bytes). No template is applied on the teacher's side (it gets token ids),
  so it scores the rows exactly as E2B's template formatted them. Not measured whether the older format puts
  either model off its training distribution.
- **L2** (15:00-15:45Z, `teacher_check.py` on the box): the O2 ratio (teacher log-prob at logit_scale 1/T vs the
  same call at T 1, then scaled) is 1.4286 = 1/0.7 in every run, as O2 says. Sampled vs scored log-prob of the
  same tokens: max |diff| 0.0340 at tensor parallel 1, 0.1019 at tensor parallel 2. Memory: at
  gpu_memory_utilization 0.85 the teacher ran out ("CUDA out of memory. Tried to allocate 1024.00 MiB"); two
  configs stalled behind verl's admission gate until the watchdog (WATCHDOG_STALL), the cause of the gate fix and
  `scheduler_reserve_full_isl: false`. Prefill seconds for one row of 4k / 16k / 32k tokens and 4 rows of 8k:
  | config | KV | 4k | 16k | 32k | 4 x 8k | peak MiB |
  |---|---|---|---|---|---|---|
  | 0.80, max_num_batched_tokens 512 | 6,256 | 1.4 | 6.7 | 16.0 | 13.2 | 31,002 |
  | 0.76, tensor parallel 1 (the run's) | 4,800 | 1.4 | 6.4 | 15.1 (2,117 tok/s) | 12.1 | 31,240 of 32,607 |
  | 0.70, tensor parallel 2 | 24,768 | 1.7 | 7.3 | 16.0 | 15.0 | 28,424 |
- **Smoke B, try 1** (15:56Z, E2B, kept-set arm at T 1.0): failed before step 1. The box's outbound connections to
  port 22 are throttled by its host: 9 of 10 TCP connects to github.com:22 timed out at 16:17Z, and revideo's sshd
  saw only 5 connections from the box in 15:50-16:14Z. The sandbox could not read revideo, the tries were left out
  ("cannot list the host's images"), and verl stopped on an empty batch (`number of items:[0] < k_partitions:[1]`).
  Workaround: a reverse tunnel from this machine carries the box's ssh to revideo (6 of 6 connects, ~3 s each;
  Docker API ~0.6-0.8 s a call). Logs: `runs/logs/opd_smoke_t1_try1*.log` on the box.
- **Smoke B, try 2** (16:15-16:40Z): the rollouts ran (the teacher got requests), and the first update failed:
  `KeyError: 'teacher_logprobs'` in verl's reverse-KL estimator (`losses.py:464`), the actor's batch holding neither
  `teacher_ids` nor `teacher_logprobs`. TransferQueue hands a step only the fields every one of its rows has
  (`transfer_queue/controller.py` kv_retrieve_meta: "must fetch fields that the requested samples all have"), so
  one row without the teacher's fields drops them for all rows. Not yet known which rows lacked them: O1 is applied
  and a CPU probe keeps the fields through `as_dict` (T9). Added: O1 now raises if a row leaves it without
  teacher log-probs and logs the first try per worker (rows, distillation on, validate); T7 checks every row of
  the step holds them and names the rows that do not (`check_teacher_fields`, patches/trainer.py). Try 3 from
  16:51Z.
- **Smoke B, try 3** (16:51-17:17Z): T7's check stopped the first step: 65 of 66 rows held no teacher fields, last
  rows of tries included, and O1's own check stayed silent. Ruled out on CPU: rows of different lengths keep the
  fields through `as_dict` and `list_of_dict_to_tensordict` (a nested tensor), and a local TransferQueue stores and
  returns them per row (`kv_batch_get`). No `verl_ext O1` log line reached the Ray logs. Try 4 (17:22Z) is a
  probe: 1 task x 2 tries, 1 step, printing per try which rows hold teacher fields before and after verl's
  postprocess, and whether the worker has distillation on (temporary `VERL_EXT_DEBUG` prints).
- **Cause found** (17:40Z): the probe failed the same way (9 of 9 rows without teacher fields) and printed nothing:
  O1 never ran. verl declares `AgentLoopWorkerTQ` with `@ray.remote`, so the module attribute O1 patched is Ray's
  `ActorClass` wrapper; Ray builds each actor from `__ray_metadata__.modified_class`, a subclass it made at
  decoration that holds its own copy of every method (`ray/actor.py` `_modify_class`). The test checked the
  wrapper, so it passed. Not explained by this: with O1 dead, verl's own postprocess should still have scored each
  try's last row, yet the last rows lacked the fields too (9 of 9 in the probe); the probe's print of the worker's
  `distillation_enabled` is there to tell.
- **Fixed, probe rerun** (17:43-18:00Z, E2B, 1 task x 2 tries, 1 step): O1 ran in the actor (distillation on,
  teacher manager present). Before verl's postprocess every row but each try's last held the teacher's fields;
  after it, all rows (4 + 7). The step trained: distillation loss 1.46 (abs 1.13, min -4.3, max 28.2), grad norm
  5.8, clip fraction 0.0002, PPO KL 0.0014; teacher k1 0.80 (one-token positions 0.06, multi-token 1.57), clamped
  share 0.012; actor peak 15.0 GB allocated; step 466 s (rollout 342 s, update 119 s), mean response 3,679 tokens.
  Debug prints removed. Full suite with main's E4B agent folders linked in: see QA below. The open question above
  (why the last rows lacked the fields) is not settled; with O1 running, every row reaches the step scored.
- **E4B smoke** (18:38Z): e4b_opd_v1 as is on `separate_1p1_t2`, 3 steps x 8 tasks x 1 try.
- Tick 18:41Z: the E4B smoke holds all 4 GPUs, so the E2B smoke B rerun waits (the 1-step probe above already
  covers the fix live). The relay through the local machine is stopped (the revideo-side relay carries the runs).
  QA: two reviewers running (code path; configs and tests).
- **QA, configs and tests** (19:00Z): pool (the 2,557 judged tasks, test refused), reward `at_cut`, sampling (T 1.0,
  top-k 64, top-p 0.95, same in the agent's sampling.yaml), teacher (logit_scale 1, scale x T = 1) and checkpoints
  resolve as intended for e4b_opd_v1. Fixed: the E2B run and both A/B arms graded `strict`, now `at_cut` like
  every RL run (the reward is logged, not trained, so the E2B smokes so far are unaffected); vast_setup.sh's
  OPD branch never fetched E4B or the `_t1` start adapter (now it does both); a MiB/GB slip in the teacher config
  comment. Open, decided by the smoke: `separate_1p1_t2` trains E4B on one 32 GB GPU, which left 0.01 GB spare
  at a 28,672-token row before weight sync was added (docs/async_rl.md block G); `separate_1p2_t1` gives the
  trainer two GPUs and the teacher one. Noted: 40 steps x 64 = 2,560 slots, but verl drops the last partial
  batch, so one pass is 39 steps (2,496 tasks) and step 40 starts the deck again.
- **QA, code path** (19:10Z): nothing serious. Checked and holding: teacher/student alignment (vLLM's prompt
  log-probs shifted by verl so entry j scores token j+1; kept_step and M2 read the same index; tool tokens carry
  mask 0), O1 on Ray's `modified_class` (the leaf class, survives a cloudpickle round trip; the other patch
  targets are plain classes), O2's scale after the soft-cap (as the student's scorers), full_scorer.py against
  float64 (forward 5e-6, gradient 3e-6). Fixed: teacher_support.py now refuses a full-arm (top_k -1) run instead
  of crashing. Open, none touching tonight's run (teacher scale 1): O2 multiplies the teacher's logits in bf16, a
  toy put the error at mean 0.04, max 0.17 nats over the top 64 at T 0.7 (opd_31b_k1 only; fix: scale in fp32);
  `check_teacher_fields` pulls the teacher tensors to the driver each step to test they exist (about 100 MB at
  full size; `kv_retrieve_meta` would read the field list instead) and reads a TransferQueue error as missing
  fields; O1's gather leaves sibling teacher requests running when one fails; nothing checks at run time that O2
  reached the teacher's worker when T != 1.
- **E4B smoke result** (18:38-18:54Z, `separate_1p1_t2`, 3 steps x 8 tasks x 1 try): clean, checkpoint at step 3.

  | step | distill loss | grad norm | teacher k1 | resp. mean / max | step s (gen / update / sync) |
  |---|---|---|---|---|---|
  | 1 | 0.935 | 1.67 | 0.68 | 4,461 / 10,057 | 438 (298 / 134 / 4.4) |
  | 2 | 0.918 | 1.69 | 0.55 | 5,070 / 13,797 | 201 (104 / 92 / 4.4) |
  | 3 | 1.104 | 3.33 | 0.69 | 4,471 / 12,180 | 298 (150 / 141 / 4.3) |

  Actor peak 22.40 GB allocated (23.26 reserved) every step; nvidia-smi peaks 29.5-31.8 GB per GPU (the vLLM
  GPUs hold their memory share). Micro-batches are one row each (`use_dynamic_bsz` false), so the peak follows the
  longest row, and these rows stayed far below the 28,672-token cap: the smoke does not clear one trainer GPU
  for the worst row. Decision (reversible, resumable from any step's checkpoint): the run takes
  `separate_1p2_t1`, two trainer GPUs (FSDP shards the student) and one teacher replica. Cost rough from the smoke:
  64 tries a step on 20 slots ~15-20 min a step, 40 steps ~10-13 h, ~$30-40 at $3.05/h. Credit $196.37 at 19:07Z.
- **E4B OPD run launched** 19:08:13Z on the box: e4b_opd_v1 as committed plus the topology switch (40 steps x 64
  tasks, kept arm, T 1.0, at_cut, teacher scale 1), checkpoints every step to runs/rl/e4b_opd_v1, watchdog idle
  2,700 s, marker /tmp/e4b_opd_v1.done.
- **E4B run, step 1** (19:45Z): distillation loss 1.107, grad norm 1.75, teacher k1 0.62, responses mean 4,219 /
  max 15,775 tokens; step 2,193 s (rollout 1,225, update 960, sync 3.9); actor peak 18.3 GB allocated per trainer
  GPU (nvidia-smi: trainers 21.4 / 23.7 GB, rollout and teacher ~31 GB). Step 1 runs rollout and update in turn;
  after it separate_async overlaps them, so a step should take about the longer of the two (~16-20 min): 40 steps
  ~12-13 h, ending ~08:00-09:00Z, ~$40.
- Tick 20:08Z: run live, GPUs busy, so smoke B's rerun and smoke UN wait. QA's O2 bf16 finding deferred: it bites
  only at T != 1 (opd_31b_k1, no run planned; the A/B arms and the E4B run use scale 1, where O2 does nothing),
  and scaling in fp32 doubles the teacher's logit chunks on a GPU that peaked at 31,240 of 32,607 MiB. Reopen if
  a T != 1 run is planned: scale in fp32 and re-measure the teacher's peak with env/teacher_check.py.
- **E4B run stalled at step 4; fixed and resumed** (tick 21:03Z). Steps 2 and 3: loss 1.22 / 1.14, k1 0.61 /
  0.55, 930 s / 2,770 s; step 3 trained 37 of 64 tries (37 tries left out). Then all 4 GPUs sat at 0% and revideo
  ran no container: every pull was refused, "no disk to pull ...: 207 GB free on the Docker host, 240 GB needed"
  (floor 150 GB + 15 GB x 6 parallel pulls). The run's own pulls filled the disk: 179 of revideo's 183 images
  (349 GB) were this run's, all last used under 2 h ago, and eviction keeps an image for `keep_s` = 7,200 s after
  its last use, so none could go. With one try per task a pass, an image is not needed again soon. Fix:
  `ext.sandbox.image_keep_s` (images.py from_config; default 7,200 s as before) set to 1,800 s in e4b_opd_v1.
  Stopped by PID at 21:06:29Z (checkpoint step 3), resumed 21:06:56Z from step 3; the first log moved to
  runs/logs/e4b_opd_v1_part1.log. Earlier E4B RL runs dealt 8 tasks x 8 tries a step, so far fewer images in 2 h.
- **Resume 1 crashed** (21:07-21:15Z): the pulls were still refused at 217 GB free, the step's tries were all left
  out, and verl's partitioning of an empty batch over the two trainer GPUs failed ("number of items:[0] <
  k_partitions:[2]", trainer_base.py fit). revideo's Docker events: no image pull at all 19:00-21:10Z, then 60
  untags / 59 deletes 21:10-21:20Z (eviction ran with the 30-min keep), not enough to reach 240 GB before the
  crash. The run's record (images.json) was empty afterwards, cause not settled. Cleared with the sanctioned
  `remote_cleanup.sh revideo --keep-base`: 116 swerebench task images removed, no container running, 218 -> 487 GB
  free (61 swerebenchv2 images kept). Open gap: a step whose tries are all left out crashes the run; guard it
  before a long run on a tight disk.
- **Resume 2** 21:24:13Z from step 3 (same config, image keep 30 min); logs of the earlier parts kept under
  runs/logs/e4b_opd_v1_<HHMM>.log.
- Tick 22:03Z: revideo 487 -> 242 GB free in 40 min, 22 pulls refused, 3 evictions; trainers at 100% (step 4's
  update). At 1,800 s an image used in a try stays for 30 min and the 40 prefetched ones count as fresh, so 64
  tries a step (~3 GB an image) outrun eviction. Set prefetch 16 (~5 min of deck) and image_keep_s 600 (running and
  stopped containers are kept by in_use anyway): ~66 images, ~200 GB, inside the ~247 GB above the 240 GB need.
  Applied by a restart right after step 4's checkpoint (reversible; step 5's rollouts so far are lost).
- **Step 4** (22:06Z): loss 1.049, grad norm 1.33, k1 0.45, 45 of 64 tries, responses mean 4,914 / max 14,192,
  step 2,090 s (rollout 1,224, update 859), actor 18.9 GB. One vLLM context error (a 24,577-token prompt + 8,192
  output > 32,768), a single request the harness handles. **Resume 3** 22:07:40Z from step 4 with prefetch 16 and
  keep 600 s; revideo 223 GB free, the record holds 90 images (evictable after 10 min), 23 leftover containers.
- **Step 5** (22:38Z): loss 1.007, grad norm 1.03, k1 0.46 (one-token positions 0.02, multi-token 1.24), 44 tries,
  421,921 trained tokens, responses mean 4,596 / max 19,971, step 1,840 s (waiting on rollout 922, update 908),
  actor 19.1 GB, staleness k3 0.0004 / 0.002 (ESS 0.999 / 0.996). Disk fix holds: no pull refused, 62 images
  evicted, revideo steady at 238 GB free. 44 of 64 tries with one `runner_crash` left out and no other drop logged:
  the other 19 are unexplained (steps 1-2 had 64 and 63; maybe the first batch after a resume). Pace: rollout-bound
  (one rollout GPU, 20 slots), ~31 min a step, 35 steps left -> ~18 h, ending ~16:45Z on 2026-11-15, ~$55 more.
- Tick 23:03Z: step 6 not out yet (step 5 at 22:38Z); no pull refused since resume 3; revideo 241 GB free.
- Tick 00:03Z (2026-11-15): steps 6 / 7 trained 64 / 64 tries (so step 5's 44 was the first batch after the
  resume), loss 1.061 / 1.041, teacher k1 0.43 / 0.39 (0.62 at step 1: the student moves toward the teacher),
  2,027 / 1,836 s. Step 7 waited 12 s for rollout: the update (~30 min for 64 tries on two GPUs) now sets the
  pace. No pull refused; revideo 221 GB free. ETA: 33 steps x ~31 min -> ~17:00Z.
- Tick 01:03Z: step 8: 64 tries, loss 1.094, k1 0.36, 2,573 s. No pull refused; revideo 245 GB free.
- **Morning state** (02:05Z): step 9 checkpointed: 64 tries, loss 1.025, k1 0.32, 2,392 s. Steps 7-9 average
  ~38 min, so 31 steps left -> ~19-20 h, ending ~21:30Z. Vast credit $136.08 (196.37 at 19:07Z). Three instances
  run on the account: this box (4x 5090, $3.049/h, since 14:47Z, ~$34 so far) and two not started here (8x 5090
  $4.493/h and 1x RTX 2070S $1.083/h, since 16:36Z / 16:38Z). Together $8.63/h: the $40 floor at ~13:10Z and zero
  at ~17:50Z, before this run ends, unless the other two stop. The overnight cron is deleted. Fix: O1 patches the class Ray pickles (`actor_class` in
  patches/agent_loop.py); test_opd.py checks that class, including after a cloudpickle round trip, and
  test_env.py's Ray-worker probe reads the same class. Rerun of the probe 17:43Z.
- **Relay on revideo** (17:00Z): fresh direct connects from the box to revideo:22 still failed 6 of 10 at 16:58Z;
  one multiplexed connection (ControlMaster) carried 10 sessions in 0.8 s and Docker pings in 0.07 s, but a
  forward's ssh then exits at once, which `sandbox.Tunnel` reads as a dead tunnel. So the relay moved to revideo
  itself (an always-on VM): `~/opd_box_relay.sh` there keeps `ssh -R 127.0.0.1:2223:127.0.0.1:22` to the box
  (its key `~/.ssh/opd_box_relay`, on the box with `restrict,port-forwarding,permitlisten`), so the run does not
  hang on this machine. 10 of 10 connects through it in 7 s. Teardown: kill the loop (`~/opd_box_relay.pid`),
  remove that key, and the `127.0.0.1` added to the box key's `from=` on revideo.
- **E4B run file** (17:00Z): `config/e4b_opd_v1.yaml` = the kept arm (`opd_ab/kept.yaml`) with model
  `e4b_qat_lora64`, start agent `agents/rl_start_e4b_pe05_t1` (pe05's E4B adapter and prompt, sampling at T 1.0 /
  top-k 64 / top-p 0.95) and `ext.reward.outcome: at_cut`; 40 steps x 64 tasks x 1 try. `test_opd.py`
  checks it differs from the kept arm in those keys only. `topology/separate_1p2_t1.yaml` (1 rollout, 2 trainer,
  1 teacher GPU) is there for E4B because one 32 GB GPU left 0.01 GB spare for the E4B actor at a 28,672-token row
  (docs/async_rl.md block G).
- 02:25Z: user: keep the run going and keep monitoring; the two other Vast instances are the user's (not to be touched).
  Step 10: 64 tries, loss 1.012, k1 0.31, 3,207 s. Found: when verl rotates checkpoints (keep 3) it deletes the
  actor folder but leaves `transfer_queue/` (4-6 GB each), so the box disk lost ~6 GB a step (138 GB free at step 10).
  Hourly monitor now copies each checkpoint's LoRA shards + configs + metrics to local data/gemma4/opd/e4b_opd_v1
  (steps 2-4 and 8-10 so far; 5-7 were already rotated away) and deletes old `global_step_*` folders on the box only
  when the local shard sizes match or only TransferQueue state is left; box 153 GB free after. Optimizer state is not
  copied, so a resume after losing the box restarts Adam moments from the last local LoRA.
- 03:05Z: step 11: 64 tries, loss 1.017, k1 0.30, 2,685 s; no pull refused; credit $127.19.
- Correction 03:05Z: in the 02:05Z "Morning state" entry above, the text from "Fix: O1 patches the class Ray pickles"
  to "Rerun of the probe 17:43Z." belongs to the 17:40Z "Cause found" entry; it landed there by an edit slip.
- 04:05Z: step 12: 63 tries, loss 0.938, k1 0.29, 3,196 s; credit $118.60. Steps 10-12 average ~50 min, so the
  28 left take ~23 h; credit at $8.63/h reaches zero ~17:45Z, ~12 steps short.
- 05:06Z: step 13: 64 tries, loss 0.892, k1 0.28, 2,748 s; credit $109.74.
- 05:44Z: **task outcomes are falling.** Steps 6-15 (64 tries each): resolved at the Kaggle cut 11 -> 4 (avg 10.2
  over steps 6-10, 6.2 over 11-15), tries cut by the clock 23 -> 64 of 64, empty patches 6 -> 38, mean tool calls
  33 -> 56. The student imitates the teacher token by token and drifts to longer tries that the 330 Kaggle-s cut
  stops before a patch; the task reward is not in the loss. Teacher k1 still falls (0.43 -> 0.26).
- 05:59Z: run stopped (user) after step 15 trained, last checkpoint step 14. Step 8 exported to
  data/gemma4/opd/e4b_opd_v1/adapter_s0008; its test_v4 eval is not started (revideo needed for other work). revideo
  freed: leftover container and 121 run images removed (481 GB free), relay and box key removed. Credit $101.66.
- 06:02Z: correction: e4b_opd_v1 ran with the pe05 prompt (agents/rl_start_e4b_pe05_t1), not the Kaggle-merged prompt
  (agents/rl_start_e4b_merge2, pub024 + pe_05) the user expected. Next E4B OPD run: start from merge2.
- 06:29Z: check 2 (teacher scores its own samples, training/verl_ext/env/teacher_self_check.py): PASS. 24 real run contexts
  (2.3k-14.8k tokens), 4,199 tokens: mean |sampled - scored| 0.0047 (max 0.29) vs 0.271 one token off; same vocab.
  The k1 drop and the outcome drop are not a log-prob or offset bug.
- 08:45Z: adapter guard (user: "be super sure that whenever we test we are using the trained adapter in place and not
  the base model"). training/verl_ext/env/adapter_guard.py, required by clock_eval.sh through EXPECT=trained|zero|base:
  (1) reads the adapter weights before the server starts (a zero-init LoRA, lora_B all zeros, IS the base model, so
  "an adapter is loaded" is not enough), (2) the server's /v1/models lists the adapter, (3) after the eval every
  captured request asked for it. Any mismatch fails the eval. Checked on real files: rl_start_e4b_merge2's adapter
  (md5 9380d465) is zero (0 of 258 lora_B nonzero), v1's step-8 export trained (258 of 258); on the live box the E4B
  Kaggle eval sent 3,483 of 3,483 requests to main_lora and the 31B 315 of 315 to its base model; cross-wired cases fail.
  So the E4B clock eval is the step-0 point of run 2 (= base model behaviour), not a trained model. Checkpoint evals:
  an agent folder with that checkpoint in adapters/main_lora and EXPECT=trained.
- 12:18Z: **the 31B teacher has the pacing run 1 drifted to.** Base 31B, merged prompt (the one that says "You MUST
  have edited a source file by call 12"), E4B's Kaggle clock, 95 finished tries: first edit at median call 15
  (quartiles 9-24), 37% edited by call 12, 85% ran past call 20, median 36 calls; E4B step 0 on the same prompt edits
  at call 5 and makes 12 calls. Tries that edited by call 12 solved 77% (14% cut, n=35); later first edits 40% (38%
  cut, n=53); no edit 14% (n=7). At 82 tries: 50% solved, 59% graded at the cut, 32% cut by the clock.
- 12:18Z: user: pause the OPD run and finish this eval on a hosted 4-bit Gemma 4 31B so the GPUs stop billing. The
  two GPU-box halves were stopped at 169 tries (153 valid on 80 tasks; 16 dropped: the harness's 45-minute wall guard
  ended them before the clock did, because half b on GPUs 0+3 served 107 tok/s against 314 on GPUs 1+2). The other
  46 tasks run on the Docker VM through `training/verl_ext/env/or_passthrough.py`: a vLLM-shaped front that passes the
  harness's own requests to OpenRouter unchanged (messages, tools, sampling, thinking on), pinned to fp4 endpoints
  (CoreWeave first). Checked on 3 real captured requests: valid tool calls, prompt tokens within 5 of our vLLM's.
  Not kits/swe-agent/teacher/proxy.py, which rewrites the prompt into a JSON reply format. Caveat: the provider's
  4-bit weights are not our QAT w4a16 checkpoint; the write-up reports API tries apart and together. GPU box
  60659046 stopped (disk kept, $0.116/h); restart: `vastai start instance 60659046`.
- 12:56Z: **31B teacher on E4B's clock, final** (base 31B, merged prompt, 330 Kaggle-s counted at E4B's speed x 0.88,
  test_v4 Kaggle lane, 119 tasks x 2 tries = 238 valid tries; rows in `results/opd_teacher_clock31.jsonl`):

  | | 31B teacher | E4B step 0 (main) |
  |---|---|---|
  | solved inside the clock | **56.7%** (135 of 238) | 21.6% |
  | graded at the cut | 64.7% | - |
  | cut by the clock | **31.5%** | 4.9% |
  | tool calls (median) | 31 | 12 |
  | first edit (median call) | 14 | 5 |
  | edited by call 12 (the prompt's rule) | 42.0% | - |
  | ran past call 20 | 78.2% | - |

  By pacing: edited by call 12 -> 74% solved, 16% cut (n=100); first edit after call 12 -> 47% solved, 41% cut
  (n=129); never edited -> 11% solved (n=9). Per task: 57 solved in both tries, 21 in one, 41 in none.
  Served two ways: 106 tries by our QAT w4a16 checkpoint on the GPU box (54 tasks, 62.3% solved) and 132 by
  CoreWeave's fp4 endpoint through `or_passthrough.py` (67 tasks, 52.3% solved; 5,344 calls, none failed, $5.31).
  The two sets are different tasks (the box's are the ones that finished first) and only 2 tasks have a try from
  each, so the gap is not a measured provider difference. Reopen with a same-task A/B if API teachers are used again.
  Adapter guard: every captured request (10,688 API, 12,692 box) asked for the base model.
- 12:56Z: correction to the 12:18Z entry: "153 valid on 80 tasks" counted 49 rows that my own stop created (model
  servers killed before the harness, so in-flight tries were written as 'Sandbox execution error'). Valid box tries:
  106 on 54 tasks; the 21 tasks left without a valid try ran as a second API leg. Stop order from now on: harness
  first, then the server.
- 12:56Z: the model rarely knows where it is: `get_status` was called in 7 of 135 tries (first at median call 24), and
  its reply reports the harness limits (100 tool calls, 45 minutes), not the prompt's 5.5 minutes.
- **Run 2 is paused (user, 12:10Z).** Proposal on the table: do not start `e4b_opd_v2` as configured. Run 1 moved
  toward the teacher (k1 0.62 -> 0.26) while tries cut by the clock went 23 -> 64 of 64; the teacher itself is cut on
  31.5% of tries and the OPD loss holds no task outcome. First test one bundled prompt revision on the teacher through
  the API (a few dollars, no GPU), e.g. the model writes its call number in each thought; start run 2 only if the
  teacher's cut share falls (to ~15% or less) while it still solves about half. GPU box 60659046 is stopped.
- 13:32Z: **`docs/trace_analysis_15_nov.md` measured on our runs** (same definitions, `analysis/trace_failures.py`
  features; aggregate only). OPD run 1 shows the doc's drift, faster (E4B student, training tasks, ledger stats):

  | OPD run 1 | tries | solved at cut | cut | calls (median) | reads | repeated calls | submitted |
  |---|---|---|---|---|---|---|---|
  | steps 1-3 | 164 | 11.0% | 4.3% | 14 | 6.4 | 1.3 | 93.9% |
  | steps 4-7 | 281 | 18.9% | 30.6% | 27 | 14.3 | 3.3 | 69.8% |
  | steps 8-11 | 255 | 14.1% | 84.3% | 52 | 26.3 | 9.6 | 18.4% |
  | steps 12-15 | 256 | 9.8% | 98.4% | 56 | 25.4 | 13.8 | 2.3% |

  The 31B teacher (238 valid tries, Kaggle test tasks) fails differently from E4B: wrong file 5.0% of tries (E4B step
  0: 24.1%), right file and finished unsolved 8.4%, right file and cut by the clock 26.5%. Failed edits 0.19 per try
  (9.7% of tries; e4b_m2 steps 1-8: 1.51). It calls the code with `python -c` in 71.8% of tries (E4B training tries:
  2%) and runs pytest in 26.5% (E4B step 0: 77.8%). Reads 14.2 per try, 11.3 of them on a file it had already opened.
  In the 21 tasks solved in one try of two, the unsolved try has more reads (19.9 vs 12.0), calls (50 vs 35) and
  repeated calls (5.9 vs 2.2), and 17 of 21 were cut; pytest does not separate them (0.19 vs 0.10).
- 13:32Z: tool finding: `write_file` rejects `/tmp` paths ("Path traversal detected"), while the prompt says scratch
  files go in `/tmp` only. 216 rejects in 168 of the 31B's 238 tries (70.6%); the next call is mostly `python -c`
  (127) or a shell heredoc (38). E4B rarely calls `write_file` (10 calls in 686 tries of e4b_m2 steps 1-3), so it
  costs E4B little today. Read cap: 12.2% of the 31B's reads came back truncated; e4b_m2 steps 1-3 28.1%.
- 14:07Z-17:36Z: E4B prompt and skill arms on the full test set (119 Kaggle + 81 outside tasks, 2 tries each, zero
  adapter, E4B on the local 5090, containers on the rented Docker VM, Kaggle clock). Solved rate per arm:

  | arm | agent | Kaggle (238 tries) | outside (162 tries) | both |
  |---|---|---|---|---|
  | start prompt (main, step 0) | `rl_start_e4b_merge2` | 21.6% (162 clean) | 18.7% (134 clean) | - |
  | prompt bundle | `e4b_pe_r1` | 22.7% (54) | 17.9% (29) | 83 of 400 = 20.8% |
  | bundle + `check` skill | `e4b_pe_r2` | 19.3% (46) | 23.5% (38) | 84 of 400 = 21.0% |

  No arm moved the total. The prompt bundle did not change behaviour: `python -c` use 7%, own pytest 80%, failed
  edits 1.48 per try, wrong file 20.6% on Kaggle.
- 17:36Z: the `check` skill is used but does not lift the score. 360 of 400 tries called it and 496 of 497 calls ran.
  370 `CHECK_OK`, 127 `CHECK_FAILED` (68 syntax errors in the model's own edit, 18 import errors, 22 no change).
  After a `CHECK_FAILED` the next call was an edit or a read in 75 and `submit_patch` in 33. Tries whose last check
  was OK: 68 solved, 228 not, so a passing check says little about the hidden tests. Tries ending on a failed check:
  6 solved, 58 not. E4B's own pytest runs fell from 80% of tries to about 10%.
- 17:36Z: wrong-file tries are a search failure. Over the 733 tries of both arms with a patch and a known fix, the
  right file's path appeared in an output before the first edit in 35% of the 168 wrong-file tries (98% of the 565
  right-file tries); 86% of them used grep, and a grep hit the 20-line head limit in 41% (26%).
- 17:36Z: tasks solved in at least one of the 4 tries of both arms: Kaggle 40 of 119 (33.6%), outside 33 of 81
  (40.7%), against about 21% for one try.
- 17:36Z-17:57Z: stage 5, `e4b_pe_r3` (bundle + `check` + `search-code` skill as the first call), run `e4bpe_r3a`,
  stopped after 123 Kaggle tries: E4B did not use the skill. 11 of 123 tries called it and 10 of its 13 calls failed
  (the script-path field held a folder or a source file). Partial score 20.3% (25 of 123).
- 17:57Z: the search script measured offline on the 63 outside test tasks that have a gold source file and a
  code-like name in the issue (query = the first 4 such names): gold file as the top hit in 27, in the top 3 files
  in 31 (49%). On the 20 tasks where E4B had a wrong-file try it is in the top 3 for 3. A plain `grep -l` of the
  same names contains the gold file in 42 tasks, among 33 files per task. Search is closed for base E4B; reopen if
  the model is trained on the call form.
- 17:57Z: edit failures in the `check` arm (400 tries): 142 tries had a failed `edit_file`, 50 of them five or more
  in a row. Tries ending on a syntax error: 0 of 32 solved; on no change: 0 of 15.
- 17:59Z: round 4 launched, `e4b_pe_r4`, run `e4bpe_r4a`: `e4b_pe_r2` with a `check` that takes
  `args={"code": ...}` (the model's own one-line test of the new behaviour, run before the closest test file) and
  prints the diff for review on `CHECK_OK` (tests in `training/verl_ext/tests/test_skill_check.py`).
- 17:59Z-18:16Z: round 4 (`e4b_pe_r4`, run `e4bpe_r4a`) stopped after 62 Kaggle tries, 16.1% solved. E4B does pass
  test code to `check`, but as long multi-line programs, and the nested string breaks the call: 59 of 148 check calls
  did not run, 123 ended `CHECK_FAILED`, and the model re-ran the check in a loop. Code inside skill arguments is not
  reliable on base E4B (same result as the `edit-lines` skill of 2026-11-08); zero-argument skills are.
- 18:01Z: the first round 4 launch ran nothing: another session's ssh forward had taken local port 8300 and answered
  the launcher's checks with another run's `main_lora`. The adapter md5 check on the VM stopped it before any request.
  `adapter_guard.py server` now requires the served weights to be the agent folder's, and `clock_eval.sh` refuses a
  port that already has a listener.
- 18:20Z: **history compaction is the strongest signal in the traces.** ADK summarises the history once the prompt
  passes 14,336 tokens (the Kaggle scorer does the same). Over 800 tries of the bundle and check arms:

  | history summaries in the try | tries | solved |
  |---|---|---|
  | 0 | 312 | 37.5% |
  | 1 | 304 | 13.8% |
  | 2 or more | 184 | 4.3% |

  The first summary comes after a median of 10 model calls. The first prompt is already 4,830 tokens (3,985 without
  a skill), a `read_file` adds a median 1,340 and an `edit_file` 927. `edit_file` is rejected 37% of the time before
  any summary and 58% after one; in the call right after reading the file 24%, two to three calls later 54%. In the
  53 tasks solved in some tries and not in others, solved tries had a summary in 37% and unsolved tries in 65%.
- 18:20Z: rejected edits: 46% of all `edit_file` calls, at every `old_string` size. Tries with no rejected edit
  solved 29%, tries with one or more 4.5%. An edit-rescue script (`analysis/pe/edit_rescue.py`) replayed on 281 real
  rejections would have applied 148; it is not run as a skill because it needs code in skill arguments.
- 18:17Z: round 5 launched, `e4b_pe_r5`, run `e4bpe_r5a`: lean context. Prompt 2,561 chars (was 7,130), no skill,
  `get_status` off the tool list, reads of at most 60 lines, edit in the call after the read, compile gate, no own
  test runs. Scripts behind these numbers: `analysis/pe/`.
- 18:26Z: over half of the prompt growth is the model's own earlier output. Before the first history summary the
  prompt grew by 7.03M tokens over 7,253 calls, and 3.92M of that (56%) were the calls' own completion tokens, about
  85% of them thinking. `include_thoughts: true` re-sends every past thought; the harness strips them when it is
  `false` while thinking stays on. Round 6 (`e4b_pe_r6`) is the bundle prompt with that one setting flipped; by
  estimate the first summary moves from call 10 to about call 18. It runs after round 5.
- 19:20Z: why edits stay rejected. Of 1,028 wrong lines in rejected `old_string`s, 62% are the same wrong line the
  model already sent in an earlier rejected edit of that file. After a rejection the model re-sends an edit at once
  in 322 cases (285 rejected again) and re-reads the file in 221; the edit after that re-read is still rejected 72%
  of the time. The model copies from its own earlier call, not from the file text.
- 19:20Z: `retry-edit` skill built for round 7 (`e4b_pe_r7` = round 5 + the skill). The model writes the edit to
  `_edit.txt` with `write_file` and calls a script with no argument; the script replaces the closest block of the
  file and refuses an edit that stops the file compiling. Replayed on 281 real rejected edits it applies 154. A
  whole-function rewrite was built first and dropped before any run: the function around a rejected edit is a
  median 49 lines.
- 19:30Z: round 5 result (`e4bpe_r5a`, lean prompt): Kaggle 20.3% (48/237), outside 15.4% (25/162), 73/399 in
  total, against 83/400 for the bundle and 84/400 for bundle + check. No gain. Tries without a history summary rose
  from 39% to 65%, but their solve rate fell from 37.5% to 25%: fewer summaries did not mean more solves, so the
  summary count is at least partly a marker of a try already going wrong. Round 6 (past thoughts dropped) started
  19:28Z; round 7 (round 5 + `retry-edit`) follows it.
- 20:00Z: where unsolved tries fail, against the gold patch (960 unsolved tries of four arms): the gold lines with a
  wrong fix 430 (45%), wrong file 247 (26%), right file but other lines 206 (21%), no patch 77 (8%). Of the 430,
  306 are on fixes that need two or more places and touch only some of them. 120 of 200 tasks were never solved in
  six tries; their gold patches are larger (4+ hunks in 53 of 120, against 14 of the 80 solved at least once).
- 20:00Z: round 6 interim (run continues to the end): without past thoughts the model writes 2.5x the output tokens
  per try and 28 of the first 89 tries hit the time budget. Round 8 queued behind round 7: the bundle prompt at
  temperature 0.2 instead of 0.7, one knob, aimed at copy errors in `old_string`.
- 21:59Z: strings the issue spells out. Where the gold patch adds a string that also stands word for word in the
  issue, tries with every such string in their patch are solved 36% of the time (67 of 187) and tries missing one
  6% (7 of 115). The prompt already asks for exact strings three times, so round 9 (`e4b_pe_r9`, bundle prompt)
  makes it mechanical: the model writes the issue's exact strings to `_spec.txt` in call 1, and a new static
  `check` skill (no test run; syntax, undefined names with the import to add, and the `_spec.txt` lines missing
  from the change) replaces the compile gate. It runs after round 8.
- 22:03Z: round 6 final (`e4b_pe_r6`, past thoughts dropped from history): 16.3% (65 of 400; Kaggle 40 of 238,
  outside 25 of 162) against 83 of 400 for the bundle prompt. 43% of tries hit the 330 s cut (19.0% solved if late
  solves counted). History stayed short as intended (244 of 400 tries with no summary) but the model wrote about
  three times the output tokens per try. Round 7 (lean prompt + `retry-edit`) started 22:02Z.
- 23:04Z: round 7 interim (399 of 400 tries; lean prompt + `retry-edit` skill): 73 of 399 solved, the same count as the
  lean prompt alone. The skill did its mechanical job (not-found rejections 297 to 137, 48 of 167 calls applied an
  edit) but tries that hit a not-found rejection still fail (3 of 89 solved; 7 of 85 without the skill). Trace reading
  for the next rounds, all in `journal_opd.md`: 230 of 332 wrong-file tries never saw a gold file, yet a lexical file
  ranker over the issue's own tokens ranks the gold file in its first three for only 31 of 153 such tries; 25% of the
  gold hunks a try misses mention a function it changed; 75% of unsolved patched tries fail exactly as many tests as
  no patch at all; Kaggle issues carry no runnable example. No skill is built on the ranker or a callers listing.
- 23:15Z: round 7 final (`e4b_pe_r7`, lean prompt + `retry-edit`): 18.3% (73 of 400; Kaggle 50 of 238, outside 23 of
  162) against 73 of 399 for the lean prompt alone. Round 8 (bundle prompt at temperature 0.2) started 23:15Z.
- 00:00Z: round 8 interim (bundle prompt at temperature 0.2), Kaggle lane: 24.4% (58 of 238) against 22.7% at 0.7;
  paired +1.7 points, P(better) 0.74, so inside the noise. A paired bootstrap of all finished arms shows one
  400-try round resolves about +-3.5 points: only round 6 (thoughts dropped) is a clear loss. New trace finding: in
  179 of 306 unsolved outside tries that edited the right file, a name the gold patch relies on (a helper, constant,
  exception) was never shown to the model, and in 124 of those it lives in the gold-patch files. Round 9 therefore
  also gets a one-command outline of the file before its first edit (now three coupled changes against round 1).
- 00:14Z: round 8 final (`e4b_pe_r8`, bundle prompt at temperature 0.2): 21.0% (84 of 400; Kaggle 58 of 238, outside
  26 of 162) against 83 of 400 at 0.7; paired +0.2 points, P(better) 0.53. No measured difference; the sampler
  stays at 0.7.
- 00:58Z: round 9 interim (spec list + static check + file outline), Kaggle lane: 22.7% (54 of 238), equal to the
  bundle prompt. The model wrote `_spec.txt` in 71% of tries and ran the check in 61%, but ran the outline command in
  2 of 254 tries, and the share of patches carrying the issue's exact strings did not rise (36 of 60 against 40 of
  56). Round 10 (`e4b_pe_r10`) makes the outline a fixed call in the call plan, as the only change against the
  bundle prompt; it runs after round 9.
- 01:20Z: round 9 final (`e4b_pe_r9`): 20.0% (80 of 400; Kaggle 54 of 238, outside 26 of 162) against 83 of 400 for the
  bundle prompt; paired -0.8 points, P(better) 0.32. The spec list (271 of 400 tries) and the static check (246
  tries) were used and did not move the solved count; the outline command ran in 3 tries.
- 02:05Z: round 10 interim, Kaggle lane: 25.2% (60 of 238) against 22.7% for the bundle prompt, but the model ran the
  outline command in 1 of 237 tries, so round 10 is in effect a second sample of the bundle prompt and the gap is
  run-to-run variation. Measured and not built: a callers / same-name finding in the check skill (points at a missed
  gold place in 17 of 459 replayed tries). Round 11 (`e4b_pe_r11`) adds a worked example to the bundle prompt, a
  two-place fix on an invented repository, to test showing instead of telling; it runs after round 10.
- 02:45Z: round 10 final: 22.0% (88 of 400; Kaggle 60 of 238, outside 28 of 162), paired +1.2 points against the bundle
  prompt (P(better) 0.71); a second sample of the bundle prompt, since its one change was not followed. Pooled at 4
  tries per task, the bundle prompt beats the lean prompt by +3.1 points (171 against 146 of 800, P(better) 0.98).
  Round 11 (bundle prompt + worked example) started 02:44Z.
- 04:17Z: round 11 final (bundle prompt + worked example): 22.0% (88 of 400; Kaggle 52 of 238, outside 36 of 162), paired
  +0.6 points against the pooled bundle prompt (P(better) 0.63). The example raised `python -c` checks (18% of tries
  against 7%) but not two-file edits (44 against 47 tries). Thinking tokens measured: the 4096 budget binds in under
  1% of calls. Running next: the start prompt in this lane (for a paired bundle-vs-start number), then a thinking
  budget of 1024.
- 05:14Z: start prompt in this lane: 21.0% (84 of 400; Kaggle 57 of 238, outside 27 of 162). The bundle prompt is +0.4
  points against it (P(better) 0.58): not told apart. The user stopped the prompt loop; the thinking-budget arm was
  built and not run. Plain report: `docs/pe_report.md`.
- 05:22Z: teardown on the user's word: run data copied to `runs/pe_vm/` (12 GB, verified), then both of this session's
  Vast instances destroyed (Docker VM and the stopped 4x5090 box). Nothing is running; OPD run 2 stays paused until
  the user says otherwise.
- 2026-11-17T08:13Z: **run 3 file, the SFT prompt** (user: use the new starter SFT prompt in OPD as RL does since
  4c088f5, temperature 1.0). `config/e4b_opd_v3.yaml` = `e4b_opd_v2.yaml` with start agent
  `agents/rl_start_e4b_sft50_t1` (`rl_start_e4b_sft50` byte for byte, i.e. the prompt of `agents/sft_e4b_merge2_8m`,
  50 tool calls, 8 minutes, zero LoRA md5 9380d465; only the temperature changed, 0.7 -> 1.0, top-k 64 / top-p 0.95
  kept), the cut 330 -> 480 Kaggle-s (`e4b_async_v1`'s), the tasks `relevant_judged` -> `train_v4` (the old set no
  longer loads, docs/splits.md), and its own names. The teacher scores at 1.0 (logit_scale 1.0, O2). New test
  `test_e4b_run3_is_run2_with_the_sft_prompt`; the run-knob test now allows the run-1 files' 330 s next to RL's
  480 s. Not run yet: needs a box and the user's go. Speed levers measured on run 1 (update = 97-100% of a step,
  6.1-6.7 M tokens read for 0.9 M trained, teacher and trainer both near 2,400 tokens/s) are not in this file.
