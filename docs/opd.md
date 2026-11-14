<!-- contract: the OPD write-up. Facts with numbers and file paths; results are appended with their UTC date; a
wrong statement gets a dated correction under it, never a silent edit. -->
# On-policy distillation from Gemma 4 31B

## 1. In short

- **What:** the E2B student plays tries in our harness as in RL. A frozen Gemma 4 31B teacher scores every token of
  every row. Each trained token gets advantage `-(log pi_S - log pi_T)` (the k1 estimate of the reverse KL, clamped
  to ±10), trained with verl's policy-gradient loss. The task reward is logged, not trained.
- **Library code:** the loss, the teacher pool and the teacher calls are verl's own (`verl/trainer/distillation/`,
  `teacher_manager.py`), set up as verl's CI recipe runs them (`tests/special_e2e/run_v1_separate_async_opd.sh`).
  Our code only feeds it: one patch so the teacher scores every row of a try (O1), metrics (M2), and checks.
- **Status 2026-11-14:** built and CPU-tested (`training/verl_ext/tests/test_opd.py`, 13 tests). The live smoke test
  is running on a rented Vast box (section 7). No training run yet: a real run needs the user's go and two decisions
  (section 4).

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

Kaggle: the teacher is used in training only; the submission stays one Gemma 4 model + LoRA. The 31B is itself one of
the four models allowed on Kaggle.

## 3. What was built

| piece | file | what it does |
|---|---|---|
| distill config | `config/distill/opd_31b_k1.yaml` | verl's pure OPD: `loss_mode k1`, `use_policy_gradient true`, `use_task_rewards false`, clamp 10; `filter_groups` off (the teacher's signal needs no mixed groups); score centering off (verl refuses it with distillation, `utils/config.py:118`) |
| topology | `config/topology/separate_1p1_t2.yaml` | the 1 + 1 + 2 GPU split |
| O1 | `patches/agent_loop.py` | verl's v1 worker asks the teacher for a try's **last** output only (`agent_loop_tq.py`, "TODO: Support output:list[AgentLoopOutput]"). A try gives one row per segment, so the other rows would reach the actor with no `teacher_logprobs`. O1 scores the other rows with verl's own per-row call, all at once, then runs verl's postprocess |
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

**4.2 One-token kept sets.** Where the sampler keeps one token (its top token already holds 95% at temperature 0.7),
log pi_S = 0 whatever the weights, so the loss has no gradient there, whatever the teacher says. Those are the
student's most confident tokens; a teacher with p < 0.5 there marks a confident mistake the kept-set step cannot
train. M2 reports how many such tokens there are and how often the teacher disagrees. A fix (scoring distilled tokens
over the whole vocabulary) would change T4's importance ratio, which assumes the sampler's support; decide on the
smoke's numbers.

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
| `k1_tau`, `clamped_share_tau` | option B's values (section 4.1) | |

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
