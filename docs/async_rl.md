<!-- async_rl.md contract
WHAT: the design and build plan for moving RL from the sync loop (training/rl/loop.py) to async RL on verl's v1
trainer: the decisions the user made, the recipe, the architecture, the YAML layout, the verl patches, the risks and
the phased build plan. A plan, not a record of runs: section 9 marks what is built. Update in place when a decision changes; date
every update and mark who decided (user / proposed). Numbers carry their source. Section 9 is the single home of the
build order and of each phase's done-when: close a phase only with a dated line naming the test that passed. The
journal stays the event history.
-->
# Async RL: design and build plan

Started 2026-11-07. Status: **phase 0 closed 2026-11-08 (untracked): verl serves E4B int4 on vLLM 0.19.1 with patches V1 + V2; noise
floor in `runs/rl/ref/e4b_v9_s0014_g4/replays/noise.json`.** Phase 1 passes on one GPU (2026-11-09, block B; open:
FSDP2 on 2 GPUs, and the max-row memory test on a GPU without a desktop). Phase 2 passes on one GPU (2026-11-09,
block C, review fixes applied and rerun). Phase 3 passes (2026-11-10, block D: replay on the CPU, one task x 8 tries
live on this GPU and local Docker, and on Docker on an EC2 host; review fixes applied and rerun). Phase 4 in
progress (block E: advantage per try and one step per batch built and tested; both GPU equivalence tests pass
2026-11-10; the 3-step live sync run passed 2026-11-10, and serve parity on its step-3 adapter). Phase 5 done on one GPU
(block F, 2026-11-10: H2, H4, M1 reviewed; 3-step colocate_async run and live resume pass). Phase 6 run on a rented
4x RTX 5090 box (block G, 2026-11-10: `sync_4gpu` and `separate_2p2` 3 steps each, clean; W3 pushes the LoRA over
nccl; measured times in 4.1). Phase 7: resume passes; the long run waits for the user's go. Reason (user): "2.5 days is too long for real signal to
come in" for a long no-penalty run on the sync loop.

Changes:
- 2026-11-07: first version: run 9 phase times, algorithm decisions, trainer / rollout / Docker roles, review gaps.
- 2026-11-08: rewritten. User: move to verl's trainer; decisions in YAML; topology and Docker placement as YAML
  switches; keep a sync mode that takes turns; filter the token set between sampler and trainer; a start-to-finish
  build plan for pair programming. Proposed: the recipe form (2.5), the architecture (3), the patches (6), the phases
  (9). The first version's queue-directory design is now fallback (ii) in section 10.
- 2026-11-08 (phase 0, proposed): env, patches V1, run files and the frozen reference built. Findings folded in:
  transformers is Kaggle's 5.13.1 (E0); verl's quantized-refit patches crash vLLM 0.19.1 workers (new patch V1);
  score centering needs an actor-side mirror (5.2); verl's rollout defaults differ from the served values (5.2).
- 2026-11-08 (user): phase 4 bars set from the phase 0 noise (grad norm 1e-3 relative, adapter diff <= 10% of the
  update, gradient cosine vs a measured floor) instead of 1e-4; option (b), a deterministic backward, not taken.
- 2026-11-09 (block B, proposed): patches T16 (the token embedding stays out of FSDP2) and T17 (expandable segments in
  the actor); risk 16 (the actor's extra GPU memory on one GPU); the T1 line under phase 1 corrected (compressed-tensors
  takes no distributed path for our load); the max-row memory test needs a GPU without a desktop.
- 2026-11-09 (block B review): fixes to T1, T5, T11, T12 and `kept_step`; new T18 and T19; risk 16 corrected (NCCL's
  544 MiB is 194 small allocations of one 2 MiB granule each plus a fixed 156 MiB, not its kernels); the memory
  figures rerun with one warm-up row on both sides and with AdamW's states, each in a log.
- 2026-11-09 (block C, proposed): patch V5 (a request can ask for its top log-probs cut after the first -inf),
  because K = 65 cost run 9's server 45.5-52.8% of its output tokens per second; with V5 at most 2.7%, so K stays 65
  (2.2, section 10 question 2). Forced closes in batches of 8 or more rows have finite log-probs outside S (2.2). The
  proxy opens a connection per request (phase 3).
- 2026-11-09 (block C review): block C's patches are V3, V4, V5, V6, H1, W1, W2. New V6: verl's server refuses the
  variables that swap vLLM's kernels. H1 asks the engine only until it has seen the LoRA loaded. verl's replicas keep
  vLLM's runtime LoRA routes closed (`VLLM_ALLOW_RUNTIME_LORA_UPDATING=0` over verl's default "true"). V5 cuts only
  for the flag's value 1 or true. The proxy asks for token ids (`return_tokens_as_token_ids`, H3). Triton keeps a
  whole bf16 tie group at a top-p cut (2.2). The parity test adds batches of 8, a push of changed weights, the routes
  and the kernel config. Run 9's step-13 adapter, the frozen slice's adapter_in, was deleted in a cleanup on
  2026-11-09: the serving checks and phase 1's actor parity use the slice's adapter_out_full_step (phase 2).
- 2026-11-10 (block D, proposed): phase 3 built and passed (replay, live 1 task x 8 tries). Phase 1's actor parity
  rerun on adapter_out_full_step: 61/61 bitwise. New patch row T20 (the turn floor, phase 4); H3, T6's field, T9 and
  D1's order built. Found: outside tasks go to the harness in a file of ids; the harness's own RAM and disk gates run
  in stream mode only, so the loop checks the Docker host itself; phase 4 must keep too-long tries' rewards in the
  group baseline.
- 2026-11-10 (block E live, block F, proposed): the first live sync step ran (phase 4 status). verl's
  `trajectory_staleness` read -1 on every row: our rows gave verl the step their prompt was queued at as
  min/max_global_steps, and verl counts (step - 1) - max_global_steps. Rows now carry the policy version of each
  trained token (H4). Patches H2, H4 and M1 built (section 6, phase 5). Two findings while building H2: vLLM's thinking
  budget restarts its countdown in a resent part, and the parts' texts do not add up at a cut inside a multi-byte
  character (H2's row has both fixes). A caveat for phase 6: in `separate_async` verl turns its own calls away from a
  hybrid replica while that replica trains; our chat calls wait at the gate instead (phase 5 status).
- 2026-11-10 (block F review): H2's first fix for the thinking budget (a smaller budget for a resent part) ends
  thinking early when the part's prompt takes several prefill steps; H2 now changes vLLM's budget processor instead
  (section 6). vLLM forces a second `<channel|>` for a request whose budget is spent when it starts; H2's state avoids
  it. H2 refuses calls with repetition detection. The proxy strips the reply also when it cannot record the call; a
  try that raises writes its rows.json first; a later attempt of the same prompt gets its own folder (`_a2`); the
  server note's step is `queued_at_step`. M1 has a test on verl's micro-batches, and T8 raises when a step that trains
  gets no M1 sums. 3.4 corrected: verl drops a group by its prompt's queue step, not by the versions.
- 2026-11-10 (block F close review, three reviewers): H2's budget change now acts only on H2's parts (marked in their
  `extra_args`): a normal prompt whose tool output holds the marker's text also ends inside thinking, and got the
  change. A try whose rows fail the loop's checks writes its error note before raising. `check_try_rloo` refuses
  `parameter_sync_step` > 1 (M1 and trained.jsonl count pushes). T7 writes `trained.jsonl` (the groups each step
  took). `main.py` kills the run's harnesses and removes its containers at launch and at the end
  (`sandbox.clear_run`): an async run ends its last step with tries still going, and a killed launch leaves its own.
  Runs launch as systemd user units: a setsid run died with the Claude Code session's scope (2026-11-10 09:15Z).

## 0. In short

- **One box, one process tree.** verl's v1 trainer drives the loop. Our harness plugs in as a custom agent loop
  (`SweAgentLoop`); the ADK harness, the log proxy, `segments.py` and `reward.py` stay ours.
- **The loss:** REINFORCE with per-token TIS (cap 2) and score centering, scored over vLLM's kept token set, RLOO
  advantages, no KL, our reward, one optimizer step per batch.
- **One YAML key picks the mode:** `sync` (take turns), `colocate_async` (take turns, and tries still running carry
  over to the next step), `separate_async` (some GPUs generate while the others train).
- **Docker placement is a YAML group:** this box's socket, a remote host over ssh, or both.
- **First gate (phase 0):** verl is built against vLLM 0.29.0; Kaggle runs 0.19.1. If verl cannot run on 0.19.1,
  section 10 has the two fallbacks.

## 1. Decisions

| # | decision | value | who, when |
|---|---|---|---|
| 1 | Move RL to async | yes | user, 2026-11-07 |
| 2 | Trainer | verl v1 trainer, FSDP engine on HF transformers; our harness as a custom agent loop | user, 2026-11-08 ("we can move to the verl trainer") |
| 3 | Importance correction | TIS per token, cap 2.0 | user (TIS), 2026-11-07; cap 2.0 proposed (verl default) |
| 4 | Score centering | on (verl's `score_centering`, arXiv 2609.20807) | user, 2026-11-08 |
| 5 | PPO | off: one optimizer step per batch makes it a no-op; decoupled PPO kept as a YAML recipe for later | user, 2026-11-07; the REINFORCE form is proposed 2026-11-08 (2.5) |
| 6 | KL | none | user, 2026-11-07 |
| 7 | Reward | `training/rl/reward.py` unchanged; its penalty knobs are YAML keys | user, 2026-11-08 |
| 8 | Token set | the trainer scores over the sampler's kept set | user, 2026-11-08 |
| 9 | Staleness | at most 4 versions (verl threshold 5) | user, 2026-11-07; the threshold mapping is proposed, tested in phase 5 |
| 10 | Advantage | RLOO, no std division | kept from the sync loop |
| 11 | Config | every decision is a YAML key; topology, sandbox, model, recipe and tasks are YAML groups | user, 2026-11-08 |
| 12 | Sync mode | stays available: rollout and training take turns | user, 2026-11-08 |
| 13 | Topologies | any GPU split by YAML (e.g. 4 GPUs: 2 generate, 2 train, Docker remote); on-the-fly edits OK for odd ones | user, 2026-11-08 |
| 14 | Serving | rollouts serve exactly as Kaggle: int4 QAT base + LoRA, vLLM 0.19.1, no numeric changes | standing rule (serve like prod) |

## 2. The recipe in simple words

### 2.1 One step, start to end

1. **Rollout.** vLLM samples tries with the current LoRA. For every generated token the proxy records the token, its
   log-prob and the kept set (2.2). Docker runs the tools and the tests.
2. **Reward.** `reward.py`, unchanged. A group (8 tries of one task) is kept only if it is mixed: some solved, some not.
3. **Advantage.** RLOO: a try's reward minus the mean reward of the other 7 tries. No division by the std.
4. **Loss per sampled token.** advantage x TIS weight x trainer log-prob over the kept set, plus the score-centering
   term. Summed over a try's tokens, divided by 4096, averaged over the tries.
5. **Update.** One AdamW step (lr 2e-5, grad clip 1.0). Push the new LoRA to vLLM. Repeat.

In the async modes step 1 never stops. A group sampled by a LoRA up to 4 versions old is still trained on; TIS and
score centering correct for the gap.

### 2.2 Kept-set filtering, sampler to trainer

**What vLLM does.** It does not sample from the full softmax. For each token it divides the logits by 0.7, keeps the
64 most likely tokens (top-k), keeps the smallest group of those whose probabilities reach 0.95 (top-p), renormalises,
and samples. Call that group the **kept set S**. With `--logprobs-mode processed_logprobs`, the log-prob vLLM returns
is over S.

**What the trainer must do.** Score the sampled token over the same S at the same temperature:
`log p_S(token) = z_token/0.7 - logsumexp over S of z/0.7`. With the full softmax instead, the trainer's probability
is always smaller by the mass outside S, every TIS weight is biased low, and the cap hides it.

**Numbers** (run 9, last step, training metrics): 1,991,587 scored positions; S holds 1.865 tokens on average; 67.9%
of positions keep exactly one token. Those positions carry no gradient (the probability over a one-token S is 1
whatever the weights), which is right: the sampler had no choice there.

**Two ways to know S:**

| | (a) trainer rebuilds S | (b) sampler ships S (proposed default) |
|---|---|---|
| how | apply top-k 64 and top-p 0.95 to the trainer's own logits (today: `score_support: topk_topp`) | vLLM returns its top 65 processed log-probs per token; the proxy keeps the finite ones |
| same S as the sampler? | no: where trainer and vLLM logits differ, a boundary token can flip; the sampled token fell outside the rebuilt S at 0.11% of positions (run 9, last step) and is added back. On the frozen slice about 59% of the outside tokens are the `<channel\|>` targets of risk 14, not numerics | yes, by construction |
| data per step | none | 31.7 MB kept-only (1.04 GB if all 65 heads were stored) |
| score centering | no: it needs vLLM's probabilities over S, (a) has them for the sampled token only | yes |
| cost | trainer compute | measured on run 9's server in phase 2: 65 top log-probs cut its output tokens per second by 45.5-52.8%; with patch V5, which sends S and one token outside it, by at most 2.7% (below) |

**The set is exact, the values are not.** vLLM does the same math in the same order: softcap, temperature, top-k and
top-p, then log_softmax over S (`vllm/v1/sample/ops/topk_topp_sampler.py:106-111`). But it rounds x = h·W and the
softcap output to bf16. On the same h and W its processed log-probs are up to 0.13-0.14 off float64 (mean 0.02-0.035
at |x| of 10-18), while our scorer (`training/verl_ext/ops/kept_scorer.py`, fp32) is about 5e-6 off (review
2026-11-09). So even on identical weights a TIS ratio can sit about 0.15 from 1 in log space, and every bar that
compares vLLM's numbers with the trainer's must allow that.

**vLLM does not repeat itself.** Its LoRA kernel computes x·A in 64 parts (8 from 128 tokens up) and adds them with
atomic adds, in no fixed order (`vllm/lora/ops/triton_ops/utils.py:209`, `kernel_utils.py:340`). The same request
sent twice to one start of run 9's server: 4 of 8 greedy requests parted, each at a bf16 tie of the top two tokens,
and before that the chosen token's log-prob moved by up to 0.11 (phase 2, 2026-11-09). A kernel config with one part
(`split_k` 1) made it repeat bitwise, 8 of 8, within and across starts. The noise is per call, and the trainer only
uses the call that sampled the token, so TIS and score centering get that call's own numbers. Training and Kaggle
keep vLLM's default; only the phase 2 parity test sums in one order (patch V6 refuses the setting anywhere else).

**Ties at the top-p cut.** vLLM picks its top-k/top-p code by batch size: a Triton kernel from 8 rows up, a sort
under 8 (`topk_topp_sampler.py:251`). They differ only where the top-p cut falls inside a group of tokens whose
probabilities tie in bf16: Triton keeps the whole group, the sort only the part its order reaches (2026-11-09). With
(b) the trainer reads S from the call's own list, so it gets the S that call sampled from either way; (a), one rule
for every row, can differ from the sampler at those positions.

**Why K = 65.** top-k is 64, so S has at most 64 tokens and the 65th entry, outside S, proves the record is complete.
Two exceptions. Logits tied at the 64th place all stay in S (vLLM's top-k keeps ties, `topk_topp_sampler.py:281-283`),
so a position counts as complete only when verl's per-position `complete` flag says so: the agent loop masks and
counts an incomplete one (phase 3), and the trainer raises if one reaches it. And vLLM's server writes an off-S
log-prob as -9999, not -inf (`serving.py:1672,1726`), so the proxy reads any value at or below -9999 as outside S
(in-S log-probs stay above about -90). The same rule covers forced closes, whose off-S log-probs are finite (below).
Should V5 have to go, the fallback is a smaller K with verl's auto mode: the exact formula where the record is
complete, an approximation elsewhere (`verl/trainer/ppo/score_centering.py:262`). A list proves itself complete only
with an entry outside S, so K top log-probs cover kept sets of up to K - 1 tokens.

**What 65 costs, and patch V5 (phase 2, 2026-11-09).** vLLM's API server, one Python process, decodes every top
log-prob entry to text and builds a JSON object for it. Measured end to end, run 9's server and a Python client on
one machine: the server at its `gpu_memory_utilization` 0.84 with run 9's step-13 adapter (deleted since, phase 2),
the 341 captured requests of run 9's step 14 held to 512 output tokens each, all queued with at most C in flight
(`training/verl_ext/ref/serve_cost.py`, `runs/rl/ref/e4b_v9_s0014_g4/replays/serve_cost.json`, server log
`runs/logs/serve_cost_server_try4.log`). verl's colocated replica (0.50 on the RTX 5090, 46,576 KV tokens) cannot
hold 200 requests in flight, and its cost is not measured:

| in flight | K | V5 cut | output tok/s | vs K = 0 | bytes per token | API server CPU s |
|---|---|---|---|---|---|---|
| 32 | 0 | | 1,602 | | 172 | 10.0 |
| 32 | 65 | no | 873 | -45.5% | 5,682 | 127.5 |
| 32 | 65 | yes | 1,558 | -2.7% | 377 | 15.8 |
| 200 | 0 | | 2,264 | | 172 | 9.3 |
| 200 | 65 | no | 1,068 | -52.8% | 5,683 | 121.7 |
| 200 | 65 | yes | 2,254 | -0.4% | 378 | 16.7 |

The first run, repeated last, moved 0.4% (one repeat): the cut's 2.7% at 32 in flight is a cost, its 0.4% at 200
is within that drift. Without V5 even small K cost more than section 10's ~5% bar: K = 8 lost 6.6% (32 in flight)
and 8.4% (200), K = 20 lost 19.0% and 25.7% (`runs/logs/serve_cost_try2.log`: the same server and flags before V5
was installed, with a keep-alive client; its K = 0 and 32/65 rows match the table within 0.3%).
V5 (section 6) cuts each position's list after its first -inf, before the decode. The list is sorted, so every
entry after that is -inf too: tokens of probability 0, in no meaningful order, so the cut loses nothing. So K stays
65. Without V5, the large answers at 200 in flight also stall vLLM's event loop: 36-41 s in the first two tries,
which ended when the client lost a connection, and 35 and 38 s in the final run, which finished because the client
opened a connection per request (3.3, step 3).

Kept sets at their own lengths (K = 65 with V5), over the 325 agent calls of the 341: the 16 summary calls carry no
sampling settings, so vLLM sampled them at the generation config's temperature 1.0, and run 9's trainer leaves them
out. 232,522 positions, S of 1.99 tokens on average, one token at 63.4%, at most 35. A K of 20 would leave 0.046% of positions without the proof, 8 would leave
2.65%. V5 left 13 lists whole, all forced closes. When the thinking budget forces `<channel|>` (logit 1e9) in a batch
of 8 or more rows, vLLM's Triton top-k/top-p, used from 8 rows up (`topk_topp_sampler.py:251`), masks nothing for
that row. The other tokens then get finite log-probs near -1.4e9 (probability 0), not -inf, and the server writes
them as -9999. Under 8 rows, vLLM's sort version gives them -inf (checked on vLLM's own kernels, 2026-11-09). Either
way the proxy's rule gives S = {`<channel|>`}, a position with no gradient.

YAML: `actor_rollout_ref.rollout.topk_log_probs: 65` and `ext.support.source: sampler | trainer`. The same kept set
feeds both the filtering and score centering.

### 2.3 TIS (truncated importance sampling)

Each sampled token gets the weight `w = min(p_S,trainer(token) / q_S,vllm(token), 2)`, with no gradient through `w`.
The token was drawn by vLLM (int4 kernels, and in async a LoRA up to 4 versions old), but we update the trainer's
policy; `w` reweights the token toward what the trainer would have sampled. The cap bounds the variance from rare
tokens. verl keys: `rollout_is: token`, `rollout_is_threshold: 2.0`.

### 2.4 Score centering

- For one token, the gradient pushes the sampled token up and the other kept tokens down, scaled by the advantage.
- When every try has the same advantage (no information), these pushes should cancel on average. That is what makes a
  baseline such as RLOO's harmless.
- They cancel only if the token was sampled from the distribution the trainer computes. Ours differ: int4 vLLM vs bf16
  trainer, plus staleness in async. So the pushes do not cancel, and the model drifts toward vLLM's distribution even
  when the reward says nothing.
- TIS removes that drift on average only without a cap. The cap at 2 leaves part of it.
- **Score centering subtracts the average push**, computed from vLLM's probabilities over S, from every token's
  gradient. The no-information pushes then cancel exactly, and only the advantage moves the model.

Toy (`analysis/async_rl_toys.py`): one position, S = {t0, t1}, vLLM q = (0.95, 0.05), trainer p = (0.85, 0.15), cap 2.
Expected push on t0's logit, averaged over what vLLM samples:

| case | plain policy gradient | TIS (cap 2) | TIS + score centering |
|---|---|---|---|
| no signal: every try has advantage +1 | +0.100 | +0.042 | 0.000 |
| signal: tries that picked t0 won (+1), t1 lost (-1) | +0.185 | +0.212 | +0.174 |

Score centering removes the drift and keeps the signal.

For the build, per token with advantage A (verl's support formula, `score_centering.py:221`, added to the loss in
`core_algos.py:2396`):
`loss = -A * w(a) * log p_S(a) + A * sum over b in S of sg[q(b) w(b) - (sum over S of q w) * p_S(b)] * log p_S(b)`.
It needs the trainer's log-probs at the kept-set ids (at most 64 per position, 1.865 on average) and vLLM's q on S.
verl allows it only with `bypass_mode: true` and `loss_type: reinforce`.

### 2.5 The old log-prob, and why the PPO clip goes

**What the first version's line meant** ("Old log-prob = the detached log-prob of the same forward pass ... No
separate old-log-prob forward"):

- PPO compares the policy now with the policy before this update: `r = p_now(token) / p_old(token)`. The clip stops `r`
  leaving [0.8, 1.28] while one batch is reused for several optimizer steps.
- To know `p_old`, the usual way is an extra forward pass without gradient over every token of the batch (1.65 M on
  average in run 9): about 7-8 min per E4B step (e2b_v3 measured 294.6 s for that pass against a 1,857.9 s train step;
  scaled to run 9's 2,614-3,155 s).
- With **one optimizer step per batch**, the weights during the forward pass are `p_old`. So the code copies the
  current log-prob and cuts its gradient: `old = lp.detach()`. Then `r = 1` exactly, but its gradient equals the
  gradient of `lp`. The clip never fires and the loss is plain policy gradient. That saves the extra pass.
- Today's code does exactly this (`training/rl/train_step.py:142`, `ppo_epochs: 1`): "PPO in place, a no-op at one
  step" is today's state.

Toy (`analysis/async_rl_toys.py`): vLLM gave the token q = 0.25, advantage +1, clip 0.2 / 0.28, TIS cap 2. Push on the
token's logit:

| optimizer step on this batch | trainer's p(token) | PPO, extra pass | PPO, detach | REINFORCE + TIS |
|---|---|---|---|---|
| 1st (weights = batch start) | 0.30 | +0.840 | +0.840 | +0.840 |
| 2nd (token already raised) | 0.40 | 0.000 (clipped) | +0.960 | +0.960 |

At one step per batch, all three give the same gradient. Only a 2nd step on the same batch tells them apart, and then
only the extra-pass PPO protects.

**In verl:** score centering requires `bypass_mode: true` + `loss_type: reinforce`. Bypass sets the old log-prob to
vLLM's log-prob, so verl's PPO ratio would be p/q, the mismatch itself, and its clip would cut on the mismatch, not on
the update size. So the verl recipe is **REINFORCE + TIS + score centering**, which is row 1 of the toy. If we ever
want several optimizer steps per batch: `recipe=ppo_decoupled` (extra old-log-prob pass, clip on p_now/p_old, TIS
from p_old/q, score centering off because verl does not combine them), about +7-8 min per step.

### 2.6 Checklist: your list, and what it was missing

Your list (user, 2026-11-08):

| item | in the plan | where |
|---|---|---|
| Score centering | yes | `rollout_correction.score_centering: true` |
| TIS | yes, per token, cap 2 | `rollout_is: token`, `rollout_is_threshold: 2.0` |
| No KL | yes | `actor.use_kl_loss: false`, `algorithm.use_kl_in_reward: false` |
| Same reward | yes, `reward.py` unchanged; the no-penalty run sets the penalty knobs to 0 | `ext.reward` |
| Kept-set filtering | yes, the sampler ships S | `rollout.topk_log_probs: 65`, `ext.support.source: sampler` |
| PPO in place, a no-op at step 1 | becomes REINFORCE + TIS + score centering: the same gradient at one step (2.5); decoupled PPO is a recipe switch | `recipe` group |

Missing from the list. All exist in the sync loop today and must carry over:

| item | value today | in the verl plan |
|---|---|---|
| RLOO, no std | 8 tries, baseline = mean of the other 7 | `adv_estimator: try_rloo` (T7, built 2026-11-10): run 9's own RLOO per try (`training/rl/advantage.py` compute, min_group_size 2), with `loss_scale_factor: 4096`. The first plan, GRPO without std and 3584 (RLOO = (r - group mean) x 8/7), held for full groups of 8 only and gave a lone try its reward (block D review) |
| Mixed groups only | 32 mixed groups per step, up to 80 launched | `filter_groups` on `solved` (T10) |
| Segments | a try can be several rows: run 9 last step had 256 tries, 486 rows | one optimizer step over all rows (T8) |
| Loss divisor | tries, not rows or tokens; zero-advantage tries count | T8 |
| Same sampling settings on both sides | T 0.7, top-k 64, top-p 0.95, processed log-probs; trainer divides logits by 0.7 | `rollout.*` keys; the actor reads the same temperature |
| Masks | tool output and harness text, nudge turns, forced think close | `SweAgentLoop`'s `response_mask` |
| Joins | newline runs, template newline, eos swap, channel shift | `SweAgentLoop` + T6 |
| Long rows | a try with a row over 28,672 tokens is not trained; its reward still counts in its group and in the divisor | `rows.build` leaves its rows out and the agent loop sends its reward row instead (`rows.COUNTED`), which T7 and T8 count (built 2026-11-10) |
| LoRA | r 64, alpha 128, q/k/v/o/gate/up/down of the language model only; dropout forced to 0 | `model` group + T11 |
| Optimizer | AdamW lr 2e-5, betas (0.9, 0.999), eps 1e-8, no weight decay, clip 1.0, state kept across steps | `actor.optim`; verl's checkpoint holds the state |
| Harness settings | 330 Kaggle-s clock cut on, `search_similar_code` off, wall guard 30 min, nudge mode turn | `ext.harness` in the run file |
| Staleness metrics | not built | M1: k3, share of TIS weights at the cap, ESS, per staleness bucket 0-4 |
| Evals | test_v4 on a saved adapter loaded at startup, as on Kaggle | outside the training run |
| Resume | `optim.pt` + run dir | verl checkpoint + our deck state (phase 7) |
| Equivalence test | none | phase 4 |
| Remote cleanup | `kits/swe-agent/outside/remote_cleanup.sh` after every remote run | each try removes its own containers when it ends (`sandbox.remove_leftovers`, by run id); a sweep of this run's label after the run in phase 6; the EC2 host is terminated after the run |

No longer needed: pinning one LoRA version per try (gap 1 of the first version). Each token keeps the log-prob of the
version that sampled it, and staleness counts from the group's start.

### 2.7 verl defaults that differ from ours

Each row is a silent off-by-one if missed. `test_config_defaults.py` (phase 4) asserts every row on the composed
config; a row that is behaviour rather than a key is checked by the test of the patch or phase it names.

| key | verl default | ours |
|---|---|---|
| `trainer.use_v1` | true | true (set in the run file as well) |
| `algorithm.adv_estimator` / `norm_adv_by_std_in_grpo` | gae / true | try_rloo / false: run 9's RLOO once per try (T7); try_rloo does not read the std flag |
| `actor.optim.lr` / `weight_decay` | 1e-6 / 0.01 | 2e-5 / 0.0 |
| `actor.loss_agg_mode` / `loss_scale_factor` | token-mean / null | seq-mean-token-sum-norm / 4096: run 9's C, a try's summed token loss / 4096, averaged over the tries (T8) |
| `actor.ppo_mini_batch_size` | 256 | 32 (= `data.train_batch_size`) |
| `actor.optim.clip_grad` | 1.0 | 1.0: the engine clips with it (`transformer_impl.py:799-815`); `actor.grad_clip` is read only by verl's older actor, so we leave it unset |
| `actor.use_dynamic_bsz` / `ppo_micro_batch_size_per_gpu` / `rollout.log_prob_micro_batch_size_per_gpu` | false / null / null | false / 1 / 1: one row per forward, as today (true packs rows up to a token budget into one forward) |
| `actor.use_torch_compile` and `actor.fsdp_config.use_torch_compile` | true and true | false and false: it compiles only verl's entropy (`transformer_impl.py:185`), which the T4 hook refuses |
| `actor.fsdp_config.mixed_precision` | unset: FSDP2 casts every parameter to bf16 and a bf16 autocast wraps each forward, so the fp32 LoRA computes in bf16 | the bf16 base and the fp32 LoRA compute in their own dtypes, as `training/rl/dist.py:95` (T12) |
| `actor.fsdp_config.model_dtype` | fp32 | bf16 |
| `model.target_modules` | all-linear (would hit the vision and audio towers) | language-model projections only |
| LoRA dropout | the init adapter's 0.05 | 0 (T11) |
| `rollout.temperature` / `top_k` / `top_p` | 1.0 / -1 / 1 | 0.7 / 64 / 0.95 |
| `rollout.n` / `topk_log_probs` | 1 / 0 | 8 / 65 |
| `rollout.load_format` | dummy | auto |
| `rollout.tensor_model_parallel_size` | 2 | 1 (one replica per GPU, as today) |
| `data.train_batch_size` | 1024 | 32 |
| `data.max_prompt_length` / `max_response_length` | 512 / 512 | 28,672 / 28,672; `rows.build` leaves out a try with a row over 28,672 tokens in total (`ext.max_train_tokens`; the agent loop then sends only its reward row): with one row per forward nothing in verl checks it |
| `algorithm.filter_groups.enable` / `metric` | false / reward | true / solved |
| `algorithm.rollout_correction` | off, ppo_clip | bypass, reinforce, token, 2.0, score centering on |
| `actor.policy_loss.loss_mode` / `policy_loss.rollout_correction` | vanilla / unset | bypass_mode / every key of `algorithm.rollout_correction`, pointing there: verl's actor loss reads this mirror. `check_try_rloo` refuses another loss mode (vanilla would run PPO-clip on vLLM's log-probs) and the other settings under which T7 and T8 are not run 9's step (block E review) |
| `trainer.v1.sampler.max_off_policy_threshold` | 8 | 5 |
| `trainer.v1.separate_async.parameter_sync_step` | 4 | 1 |
| `rollout.checkpoint_engine.backend` | naive | nccl in separate_async |
| `trainer.save_freq` / `logger` | -1 / console, wandb | 1 / console, file |
| `actor.checkpoint.save_lora_only` / `trainer.max_actor_ckpt_to_keep` | false / null (keep all) | true / 3: verl's default saves the unpacked base too, about 17 GB a step for E4B, about 1 TB over 60 steps |
| `data.val_files` / `trainer.val_before_train` / `test_freq` | a gsm8k file / true / -1 | the train pool / false / -1: v1 builds the val set at start even when validation never runs (`v1/trainer_base.py:719`) |
| `actor.fsdp_config.seed` / `rollout.seed` | 42 / 42 | 42 / 42. Each vLLM replica seeds with replica_rank + 42 (`vllm_async_server.py:363`); our servers use vLLM's default 0. The seed picks which samples are drawn, not their distribution |
| `data.gen_batch_size` | null | 1, forced by v1 when `filter_groups` is on (`v1/trainer_base.py:728-736`): the deck serves one group per fetch |
| `trainer.balance_batch` | true | not read by the v1 trainer, which always pads the batch to a multiple of lcm(dp, `ppo_mini_batch_size` x n) = 256 rows with 128-token rows that train no token (`v1/trainer_base.py:1590-1634`, `padding_utils.py:153`). verl's loss raises on a micro-batch without a trained token (`rollout_corr_helper.py:441`), so the T4 hook gives such a row a zero loss and still runs its backward |
| `reward.num_workers` | 8 | 1: verl's reward workers score nothing here (the agent loop sets each try's reward); 8 held 9.4 GB of RAM in the smoke run |
| non-finite gradient norm | warn and skip the optimizer step (`transformer_impl.py:827`) | ours raises (`training/rl/train_step.py:171`). Kept (block E): T8 raises FloatingPointError after verl's engine skipped the step, so the weights are unchanged and the run stops on the broken batch; no run 9-era log shows it firing. Reopen if a long run stops on it: then a counted skip with a cap |
| our sampler's knobs: `ext.tasks.retire_window`, `retire_lanes`, `order`, `sort_seed`, `max_groups_per_step` | no verl counterpart | the deck (D1) |

Source: `envs/verl/lib/python3.12/site-packages/verl/trainer/config/_generated_ppo_trainer.yaml` (verl 0.10.0.dev at
3c6d9b43) and the code paths named in the rows (review 2026-11-09).

## 3. Architecture

### 3.1 Picture

```
 one YAML run file (Hydra groups: recipe, model, topology, sandbox, tasks)
        |
        v
 verl v1 driver (Ray, one box)   trainer_mode: sync | colocate_async | separate_async
        |
        +--> actor workers (trainer GPUs)
        |      Gemma 4 + LoRA r64 under FSDP2; our scorer: kept set, TIS, score centering
        |      after each optimizer step: push the LoRA (~558 MB) to every replica
        |
        +--> rollout replicas (rollout GPUs, or the same GPUs in sync / colocate)
        |      vLLM 0.19.1: int4 QAT base from disk + the pushed LoRA, OpenAI HTTP API
        |
        +--> agent-loop workers (CPU), SweAgentLoop, one try each:
        |      ADK harness subprocess --> log_proxy --> one replica's HTTP address
        |      tool calls and tests   --> Docker (this box's socket or a remote host)
        |      capture --> segments.py --> reward.py --> one row per segment
        |
        +--> replay buffer (TransferQueue): staleness <= 4, mixed groups only
               --> batches of 32 groups x 8 tries --> actor
```

### 3.2 The pieces

| piece | from | job | runs on |
|---|---|---|---|
| driver, replay buffer, staleness, weight push | verl v1 | the loop and the three modes | CPU (Ray) |
| actor | verl's FSDP engine on HF transformers, plus T1-T5, T11 | scoring, loss, AdamW | trainer GPUs |
| rollout replicas | verl's vLLM server, plus H1, H4 | serve int4 + LoRA over HTTP | rollout GPUs |
| `SweAgentLoop` | new, ours | run one try, turn its capture into rows | agent-loop workers (CPU) |
| ADK harness, `run_tasks` | ours, unchanged | the agent, as on Kaggle | one subprocess per try |
| `log_proxy` | ours, extended (H2, H3) | token-exact capture, kept set, resend after an abort | one per agent-loop worker |
| `segments.py`, `reward.py` | ours, unchanged | rows, masks, joins; reward | inside `SweAgentLoop` |
| sandbox | ours, moved out of `sampler.py` | Docker hosts, slots, image prefetch, RAM and disk gates, cleanup | CPU; containers local or remote |
| task deck | ours, moved out of `sampler.py` (D1) | which task next, retire, lanes | a Ray actor behind verl's dataset |

New code lives in `training/verl_ext/`, loaded into every verl process with `VERL_USE_EXTERNAL_MODULES=training.verl_ext`
(`verl/__init__.py:49`). verl's FSDP engine runs the HF transformers model, so Gemma 4 loads as in our trainer; three
open verl PRs show Gemma 4 gaps (head_dim 512 in FA2, KV sharing under FSDP2, softcap in the fused path), which T2, T3
and T4 cover. Patches register on import; verl itself stays unmodified in the venv. Every Ray worker must
get that variable (runtime_env); phase 0 checks a patch is live inside a worker.

### 3.3 One try's data path

1. The deck hands verl a task; verl asks `SweAgentLoop` for 8 tries of it (`rollout.n`).
2. `SweAgentLoop` takes a free Docker slot and pins the try to one replica (keeps that replica's prefix cache warm),
   then starts the harness as a subprocess pointed at the proxy.
3. The proxy adds `logprobs`, `top_logprobs: 65`, `return_tokens_as_token_ids: true` (chat's top log-prob entries
   carry text only; with it each comes back as `token_id:N`) and V5's cut (`vllm_xargs`) to each call, forwards it,
   strips them from the reply, and writes the capture: prompt ids, sampled ids, sampled log-probs, the kept set per
   token, the policy version of each part of the call (H4; a call a push cut off has two or more parts, H2). A cut list goes into verl's (L, K) head padded with -inf to K entries, so
   verl's `complete` rule holds as is: a list that ends at -9999 is complete, 65 finite entries (ties at the 64th
   place) are not (2.2). The proxy opens a connection per request. uvicorn starts a connection's 5 s keep-alive
   timer when it hands an answer to the socket, and a large answer is not sent until vLLM's event loop runs again;
   when one pass of the loop takes longer than 5 s, the timer has expired by the time the client can send its next
   request on that connection, and the close races that request (phase 2: 36-41 s passes at 200 in flight with
   K = 65 without V5, then `httpx.ReadError`; small answers survive the same stall). Between rollouts the proxy
   holds calls: H1's 503 covers only a LoRA never pushed (section 6).
4. The harness ends, the verifier runs in the container, `reward.py` gives the reward.
5. `segments.py` turns the capture into rows. `SweAgentLoop` returns one `AgentLoopOutput` per row (response_mask,
   rollout log-probs, kept set, reward, `solved`, version range); verl's v1 path accepts a list per try.

### 3.4 Weight push and staleness

- After each optimizer step the actor pushes only the LoRA (558,181,856 bytes at r 64, run 9). The base stays as vLLM
  loaded it from disk (`load_format: auto`).
- **sync:** vLLM sleeps while the actor trains and wakes with the new LoRA. Nothing is in flight.
- **colocate_async:** when the batch is full, tries still running are paused, vLLM sleeps, the actor trains, and the
  tries resume on the new LoRA.
- **separate_async:** generation never stops; each push pauses the replicas briefly.
- A push goes through `abort_all_requests`, which clears vLLM's prefix cache by default (`vllm_async_server.py:1096`),
  so each paused try re-reads its context once: up to ~200 tries x 20-30k tokens, a few million prefill tokens per push (estimate; measured in phase 5).
- A try can span two versions. That is fine: each token keeps the log-prob of the version that sampled it, and TIS uses
  it. One call can span two versions too: a call a push cuts off is sent again from where it stopped once verl's gate
  opens (H2). H4 records the version of every part, so staleness, (step - 1) - version, is known per token, and M1
  logs the off-policy numbers per staleness. verl drops a group by the step its prompt was queued (or queued again
  after a resume) at, not by the versions of its tokens: queued at s, it is dropped at step g when
  g - s + 1 > `max_off_policy_threshold` (`replay_buffer.py` `_stale_terminal_keys`). A token sampled for it has a
  version of at least s - 1, so its staleness (g - 1) - version is at most g - s: threshold 5 keeps staleness 4.
  The rule counts queue time, so a group still waiting to start is dropped as early as one that started at s. A step
  that makes no update (T8: no token with signal) still pushes, so versions can run ahead of the weights.

## 4. Topologies

### 4.1 Pick by YAML

| topology file | `trainer_mode` | GPUs | who uses them | step estimate | use it for |
|---|---|---|---|---|---|
| `sync_2gpu` | sync | 2 | both generate, then both train while vLLM sleeps | ~55 min | the equivalence test; default on a 2-GPU box |
| `colocate_2gpu` | colocate_async | 2 | as sync; tries still running carry over | ~45-55 min | a 2-GPU box once sync works |
| `separate_1p1` | separate_async | 2 | 1 generates, 1 trains | ~66 min | testing separate mode cheaply |
| `separate_2p2` | separate_async | 4 | 2 generate, 2 train | ~33 min | the long run, if phase 6 confirms |
| `sync_4gpu` | sync | 4 | all 4 generate, then all 4 train | ~28-36 min | if rollouts scale well with GPUs |

Estimates (proposed 2026-11-08, not measured): from run 9's means (rollout 33.0 min on 2 GPUs, train 43.6 min on 1
GPU); training assumed to scale with trainer GPUs; rollout ~2x on 1 GPU and 0.5-0.75x on 4 (slow tries do not speed
up). Phase 6 replaces them with measurements.

Read: on 2 GPUs, taking turns beats splitting, because both halves get both GPUs. Splitting pays on 4+ GPUs, and only
if rollouts do not scale with GPUs.

Measured (block G, 2026-11-10, 8 tasks x 8 tries a step, task containers on revideo with 20 slots; seconds per step,
steps 1 / 2 / 3; full numbers in phase 6):

| run | layout | step | generate | actor update | weight push |
|---|---|---|---|---|---|
| `blockf_async3e` | colocate_async, 1 GPU (this machine) | 1,686 / 2,176 / 3,033 | 949 / 1,394 / 2,244 | 734 / 781 / 786 | - |
| `blockg_s4` | `sync_4gpu` | 1,311 / 1,185 / 1,177 | 970 / 869 / 919 | 328 / 312 / 255 | 1.5-1.8 |
| `blockg_2p2` | `separate_2p2` | 1,517 / 678 / 807 | 1,034 / 291 / 331 | 477 / 383 / 471 | 2.5-2.7 |

Read: rollouts did not scale with GPUs (generation 870-970 s on 4 GPUs against 949 s on 1, as the slow tries and the
20 revideo slots set it), so splitting wins: after its first step `separate_2p2` runs a step in 680-810 s, 1.5-1.7x
faster than `sync_4gpu`, because training (2 GPUs, 380-480 s) overlaps the next batch's generation. In `separate_2p2`
"generate" is the wait for the batch after training, not the whole rollout. The block F run was held at 11 tries by
the RAM floor of that time, so its generation time is high.

A new combination is one small file: the mode, the trainer GPU count, the rollout GPU count. Combinations that need
code edits: tensor parallel > 1 (the 31B), more than one node, mixed GPU types.

### 4.2 Docker on the same VM, or outside

- **Docker uses no GPU.** A container runs the repo's tools and tests: CPU, RAM and disk.
- **Ray hands out the GPUs:** trainer GPUs to the actor, rollout GPUs to vLLM, or the same GPUs in turns. The
  agent-loop workers and the harness processes are CPU only.
- **Since 2026-11-10 no task container runs on this machine** (user: "kindly do not run any docker containers
  locally. revideo or aws only."): `training/verl_ext/main.py` refuses a sandbox with no remote host unless
  `VERL_LOCAL_DOCKER=1`, and the live tests default to `sandbox=revideo`. The local option below stays for the record.
- **Same VM** (`sandbox=local`): containers share CPU, RAM and disk with the trainer (CPU RAM for offloaded PLE and
  checkpoints), vLLM (tokenizer, HTTP) and ~200 harness processes. The sandbox stops launching tries when free RAM
  drops below `ram_free_gb` or free disk below `disk_free_gb`; slots cap the container count.
- **Outside** (`sandbox=ec2`): our own EC2 Docker host (`kits/swe-agent/outside/ec2_host.sh up`, ap-south-1, ssh alias
  `gm-aws`; docs/external_infra.md A). The sandbox opens the same ssh tunnel as `kits/swe-agent/outside/pass_pipeline.sh`
  (a local socket forwarded to the host's `/var/run/docker.sock`) and gives the harness `DOCKER_HOST=unix://<socket>`.
  Only tool calls and their output cross the tunnel; the GPU box keeps its RAM for trainer, vLLM and harness. Decided
  2026-11-09 (user): AWS, not revideo; reversed 2026-11-10 for block G and the block F runs (`sandbox=revideo`: the
  user's shared Docker VM, 16 vCPU, 31 GB, 20 slots; the run removes only its own labelled containers). The account's on-demand vCPU quota is 96 in ap-south-1 and 32 or less in the
  other regions checked, so the host is in Mumbai; a GPU box far from it adds the round trip to every tool call.
- After a run: remove this run's containers by label (phase 6; each try already removes its own), then terminate the
  EC2 host.

### 4.3 More than one box

- Supported: one GPU box running trainer and rollout, plus any number of Docker hosts over ssh.
- Deferred: trainer on one box and rollout on another. verl wants one Ray cluster, and Vast boxes sit behind NAT with
  random ports; it would need an overlay network. Revisit if one box is too small.
- Next runs (user, 2026-11-11: "4 x 5090 and h100 for the train", Docker on EC2 or revideo; proposed, not built):
  - The e4b_long1 numbers it starts from: a step is ~34 min, ~24 of them the trainer waiting for 8 mixed groups from
    2 vLLM GPUs and ~10 the update; the vLLM GPUs generate without pause (phase 7).
  - 4x RTX 5090 generating + 1 H100 training means two Vast machines: the deferred case above. The LoRA push is small
    (558 MB fp32 adapter), but verl's nccl checkpoint engine and Ray need both boxes in one cluster through NAT. The
    H100's 80 GB ends the 0.01 GB margin of a one-GPU trainer at 28,672 tokens (phase 6); whether one H100 updates as
    fast as two 5090s (~10 min) is unmeasured.
  - With what is built: one 8x RTX 5090 box, 6 generating + 2 training, a new topology file only. Generation ~3x, a
    batch in ~11 min, update ~10 min: ~11-12 min a step.
  - Docker: ~60 slots at 6 vLLM GPUs (20 now at 2). revideo (16 vCPU, 31 GB, shared) runs 20 at load ~2-5, but at up
    to 4 GB a try (4.2) 60 slots outgrow its RAM: an EC2 Docker host near the GPU box (block D ran on one) for that size.

## 5. YAML layout

### 5.1 Files

```
training/verl_ext/config/
  e4b_async_v1.yaml          a run: picks one file from each group + run name, steps, harness and reward knobs
  recipe/   sc_tis.yaml  ppo_decoupled.yaml
  model/    e4b_qat_lora64.yaml  e2b_qat_lora64.yaml
  topology/ sync_2gpu.yaml  colocate_2gpu.yaml  separate_1p1.yaml  separate_2p2.yaml  sync_4gpu.yaml
  sandbox/  local.yaml  ec2.yaml
  tasks/    outside_v3_l12.yaml
```

Launch, and switch any group on the command line:

```bash
bash training/verl_ext/env/build_env.sh          # once: envs/verl from the harness freeze + verl (no GPU)
envs/verl/bin/python -m training.verl_ext.main --config-name e4b_async_v1
# same run on a 2-GPU box, taking turns, Docker on this box:
envs/verl/bin/python -m training.verl_ext.main --config-name e4b_async_v1 topology=sync_2gpu sandbox=local
```

`main.py` gives every Ray worker the repo path and `VERL_USE_EXTERNAL_MODULES=training.verl_ext` through the job's
`runtime_env`, so the patches load even on a Ray cluster started elsewhere (`test_patches_live_in_ray_worker`).

Group files start with `# @package _global_`, so they set verl's own keys directly. Our keys live under `ext:`. The
exact Hydra wiring is checked in phase 0 by a test that composes every run file.

### 5.2 Example files (proposed 2026-11-08)

Built 2026-11-08 in `training/verl_ext/config/`; those files are the source of truth, and `test_compose.py` checks
them. They differ from the examples below in five ways, the first four found by the compose test:
- `recipe/sc_tis.yaml` also sets `actor.policy_loss.loss_mode: bypass_mode` and mirrors `bypass_mode`, `loss_type`,
  `rollout_is`, `rollout_is_threshold`, `score_centering` into `actor.policy_loss.rollout_correction`. Without the
  mirror verl's `validate_config` refuses score centering (`verl/utils/config.py`). The mirror key is not in verl's
  base config; verl's own examples add it with `+`.
- The model files set the served values instead of verl's defaults: `max_model_len` 32768 (verl: prompt + response
  = 57,344), `max_num_seqs` 200 (verl: 256), `max_num_batched_tokens` 2048 (verl: 8192; vLLM 0.19.1's server default
  on a GPU under 70 GB, `arg_utils.py:2053-2067`). Run 9's flags: `runs/rl/e4b_v9/step_0001/rollout_server.json`. The
  parser, reasoning and chat-template flags sit in `actor_rollout_ref.rollout.engine_kwargs.vllm` (phase 2), with
  `override_generation_config: {}`: requests fall back to the model's defaults, as on Kaggle, not to verl's.
- `ext.harness.base_agent` lives in the model files (E4B and E2B start from different agents).
- `separate_2p2` uses `standalone_gpu_memory_utilization` 0.88, the served value.
- Block A review (2026-11-09): `recipe/sc_tis.yaml` trains one row per forward (`use_dynamic_bsz: false`, both
  micro-batch sizes 1, no `ppo_max_token_len_per_gpu`) and drops `actor.grad_clip` (the engine reads
  `optim.clip_grad`); the model files turn `use_torch_compile` off; the run file turns validation off and saves
  LoRA-only checkpoints (keep 3); the tasks file points `val_files` at the train pool. Why: 2.7.

`e4b_async_v1.yaml`, the run:

```yaml
defaults:
  - ppo_trainer                # verl's base config, through hydra.searchpath
  - recipe: sc_tis
  - model: e4b_qat_lora64
  - topology: separate_2p2
  - sandbox: ec2
  - tasks: outside_v3_l12
  - _self_
hydra:
  searchpath: [pkg://verl.trainer.config]
trainer:
  use_v1: true
  project_name: gemma4_rl
  experiment_name: e4b_async_v1
  total_training_steps: 60
  save_freq: 1                 # steps are long: checkpoint every step
  resume_mode: auto
  logger: [console, file]
  default_local_dir: runs/rl/e4b_async_v1
ext:
  harness:
    base_agent: agents/rl_start_e4b_zero
    kaggle_clock_cut_s: 330
    search_similar_code: false
    wall_guard_minutes: 30
  reward:                      # training/rl/reward.py knobs; 0 turns a penalty off
    nudge_penalty: 0.5
    nudge_mode: turn
    think_cap_penalty: 0.2
    think_cap_ramp_start: 3280
    think_cap_budget: 4096
    think_cap_try_max: 0.5
    mask_forced_think_close: true
```

`recipe/sc_tis.yaml`:

```yaml
# @package _global_
# REINFORCE + token TIS + score centering, one optimizer step per batch, no KL.
algorithm:
  adv_estimator: try_rloo              # run 9's RLOO once per try (T7; first planned as grpo without std + 3584)
  norm_adv_by_std_in_grpo: false
  use_kl_in_reward: false
  filter_groups: {enable: true, metric: solved, max_num_gen_batches: 0}   # check its v1 meaning in phase 5
  rollout_correction:
    bypass_mode: true                  # old log-prob = vLLM's: no extra forward pass
    loss_type: reinforce               # verl allows score centering only with reinforce
    rollout_is: token
    rollout_is_threshold: 2.0
    rollout_is_batch_normalize: false
    score_centering: true
data:
  train_batch_size: 32                 # mixed groups per step
  max_prompt_length: 28672
  max_response_length: 28672
actor_rollout_ref:
  actor:
    ppo_epochs: 1
    ppo_mini_batch_size: 32            # one optimizer step per batch (rows: T8)
    loss_agg_mode: seq-mean-token-sum-norm
    loss_scale_factor: 4096            # run 9's C
    use_kl_loss: false
    use_dynamic_bsz: true
    ppo_max_token_len_per_gpu: 28672   # one long row per forward, as today
    grad_clip: 1.0
    optim: {lr: 2.0e-5, betas: [0.9, 0.999], weight_decay: 0.0, clip_grad: 1.0, lr_scheduler_type: constant}
  rollout:
    n: 8
    temperature: 0.7
    top_k: 64
    top_p: 0.95
    logprobs_mode: processed_logprobs
    calculate_log_probs: true
    topk_log_probs: 65                 # top_k + 1 proves the kept set is complete; on run 9's server it cost
                                       # 45.5-52.8% of the output tokens/s, at most 2.7% with V5's cut (2.2)
trainer:
  v1:
    sampler:
      max_off_policy_threshold: 5      # staleness <= 4: verl drops when steps - start + 1 > threshold
      max_off_policy_strategy: drop
ext:
  support: {source: sampler}           # sampler | trainer (rebuild S with topk_topp)
  divisor: tries                       # T8
  max_train_tokens: 28672
```

`model/e4b_qat_lora64.yaml`:

```yaml
# @package _global_
actor_rollout_ref:
  model:
    path: data/external/models/gemma-4-e4b-it-qat-w4a16-ct      # int4 QAT, compressed-tensors
    lora_rank: 64
    lora_alpha: 128
    target_modules: '.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
    lora_adapter_path: runs/rl/e4b_v8/step_0014/adapter_out     # init adapter
    enable_gradient_checkpointing: true
  actor:
    strategy: fsdp2
    fsdp_config: {model_dtype: bf16}
  rollout:
    name: vllm
    load_format: auto              # vLLM loads the int4 base from disk; only the LoRA is pushed
    max_model_len: null            # copy from kits/swe-agent/serve/serve_fast.sh
ext:
  model:
    trainer_weights: unpack_int4_to_bf16   # run_compressed=False (T1)
    attention: flex_swa_f32full            # T2
    offload_ple: auto                      # on with 1 trainer GPU; off under FSDP2 if it fits (T5)
    chunked_scorer: true                   # T4: never builds [tokens, 262144] logits
    lora_dropout: 0.0                      # T11
    joins: {newline_runs: true, newline_version: template, eos_swap: true, args_splice: false, channel_shift: true}
```

`topology/sync_2gpu.yaml`:

```yaml
# @package _global_
# 2 GPUs, take turns: both generate, then both train while vLLM sleeps.
trainer:
  nnodes: 1
  n_gpus_per_node: 2
  v1: {trainer_mode: sync}
actor_rollout_ref:
  rollout:
    nnodes: 0                      # 0 = on the trainer's GPUs
    tensor_model_parallel_size: 1  # one replica per GPU, as today (ports 8000 and 8002)
    gpu_memory_utilization: 0.50   # while awake, next to the actor on a 32 GB RTX 5090 (phase 2); set per GPU in phase 4
    free_cache_engine: true        # sleep during training
```

`topology/colocate_2gpu.yaml` is the same with `v1: {trainer_mode: colocate_async, colocate_async:
{num_warmup_batches: 1}}`.

`topology/separate_2p2.yaml`:

```yaml
# @package _global_
# 4 GPUs: 2 generate all the time, 2 train all the time.
trainer:
  nnodes: 1
  n_gpus_per_node: 2               # trainer GPUs
  v1:
    trainer_mode: separate_async
    separate_async: {parameter_sync_step: 1, num_warmup_batches: 1}   # verl asserts 32 = 1 x 32
actor_rollout_ref:
  rollout:
    nnodes: 1
    n_gpus_per_node: 2             # rollout GPUs
    tensor_model_parallel_size: 1
    standalone_gpu_memory_utilization: 0.88   # the production server's value
    checkpoint_engine: {backend: nccl}    # separate_async needs nccl, nixl or mooncake
```

`separate_1p1.yaml` sets both GPU counts to 1. `sync_4gpu.yaml` is `sync_2gpu.yaml` with 4.

`sandbox/ec2.yaml`:

```yaml
# @package _global_
ext:
  sandbox:
    host: gm-aws                   # ssh alias of our EC2 Docker host (ec2_host.sh up); null = this machine
    slots: 200                     # containers at once (c6a.16xlarge: 64 vCPU, 128 GB; measure in phase 6)
    prefetch: 40                   # images pulled ahead of the deck
    pull_par: 6                    # parallel image pulls
    ram_free_gb: 8                 # launch no try below this much free RAM on the host
    disk_free_gb: 100              # ... or below this much free disk
    try_ram_gb: 1.0                # one try's container on the host, off its RAM reading until the next
    local_ram_free_gb: 32          # ... nor below this much free RAM on the GPU box, where the harness runs
    harness_ram_gb: 0.5            # one try's harness on the GPU box
    thread_cap: true
```

`sandbox/local.yaml` has `host: null` and `ram_free_gb: 40` (8 for Docker + 32 for the trainer, measured in phase 6).
One Docker host per run: a bigger EC2 instance, not a second host, if one is too small.

`tasks/outside_v3_l12.yaml`:

```yaml
# @package _global_
data:
  train_files: training/rl/pools/outside_train_v3_v1_l12.txt   # read by our deck dataset (D1)
  custom_cls: {path: training/verl_ext/deck.py, name: TaskDeck}
  shuffle: false                   # the deck owns the order
ext:
  tasks:
    outside_jsonl: data/outside/train_v3/train_v3.jsonl
    kaggle_frac: 0.0
    retire_window: 3
    retire_lanes: [kaggle]
    order: shuffle
    sort_seed: 0
    max_groups_per_step: 80
```

### 5.3 What stays code

The join rules, the masks, the scorer and the proxy's capture format stay code with tests. Their switches are YAML
keys; their logic is not.

## 6. Patches to verl

All in `training/verl_ext/patches/`, one file per verl part (`rollout.py`: V, H; `actor.py`: T, W; `trainer.py`: T19;
`registry.py`: the machinery), registered on import. Plain torch code the patches call lives in `training/verl_ext/ops/`. Size: S under ~100 lines, M ~100-400 (estimates).

| id | change | why | size | phase |
|---|---|---|---|---|
| E0 | one env: verl@3c6d9b43, vLLM 0.19.1 (Kaggle's wheel, `data/external/wheelhouse/`), torch 2.10.0, transformers 5.13.1 (Kaggle's wheel), peft 0.21.2, ray 2.59.0. Built 2026-11-08: `training/verl_ext/env/build_env.sh`, 290 packages, 0 harness pins moved | verl's vllm extra pins vLLM 0.29.0 + torch 2.13.0; serve like prod needs 0.19.1; verl's metadata asks transformers < 5.13, which is only its newest tested version (5.12.1), so verl installs with `--no-deps` | spike | 0 |
| V1 | skip verl's quantized-refit vLLM patches (`apply_vllm_quant_patches`) | our compressed-tensors int4 base counts as quantized, and the patches import an MXFP4 MoE class vLLM 0.19.1 lacks: ImportError in every vLLM worker (`vllm_rollout/utils.py:193`). With `load_format: auto` only the LoRA is pushed (`engine_workers.py:716`), so the refit never runs. Built 2026-11-08, `test_quant_patch_crash_and_v1` | S | 0 |
| V2 | leave vLLM's `linear_backend` / `moe_backend` unset (skip `set_default_vllm_quantization_backends`) | verl sets both to deep_gemm for any non-NVFP4 quantized model; vLLM 0.19.1 has no `--linear-backend`, so the server exits with code 2; the Kaggle server sets neither (`moe_backend` stays `auto`). Built 2026-11-08, `test_quant_backend_flags_and_v2` | S | 0 |
| V3 | vLLM samples the whole vocabulary: verl's server bans no token (`get_vision_placeholder_token_ids` returns none) | verl masks `<|image|>` and `<|video|>` (ids 258880, 258884) out of every request through its logit patch (`vllm_async_server.py:518-523`); the Kaggle server masks nothing. The rest of verl's mask, every logit past `len(tokenizer)`, is empty for Gemma 4 (262,144 both). Built 2026-11-09, `test_serve_setup.py test_no_banned_tokens` | S | 2 |
| V4 | the env's vLLM Gemma 4 tool parser gets the harness env's fix for its endless loop (`build_env.sh` step 4 runs `kits/swe-agent/serve/patch_gemma4_parser.py`) | vLLM 0.19.1 loops forever on a stray `]` in a tool-call array (Kaggle forum 745138, fixed in vLLM 0.21.0), and one such call hangs every request on the server. The fix changes only inputs that hang the unpatched parser and logs `GEMMA4_PARSER_STALL` for each, so every other call parses as the scorer's does; the stalls must reach the run's metrics, as `training/rl/loop.py:152` counts them (phase 3). Built 2026-11-09, `test_env.py test_gemma4_parser_patched` | S | 2 |
| V5 | a request that sets `vllm_xargs: {"top_logprobs_stop_at_neg_inf": 1}` gets each position's top log-probs only up to the first -inf: the kept set and one token outside it (`ops/kept_logprobs.py`, a wrap of vLLM's `LogprobsProcessor`, which runs in the API server) | the kept set needs 65 top log-probs per token (2.2), and vLLM's front end decodes and serializes each entry on its own: 65 cost run 9's server 45.5-52.8% of its output tokens per second, at most 2.7% with V5 (phase 2, 2.2). The list is sorted, so every entry after the first -inf is -inf too and the cut loses nothing; S averages 2 tokens in run 9, so about 3 entries go out instead of 65. A list with no -inf stays whole: at a `<channel\|>` the thinking budget forced in a batch of 8 or more rows (2.2), 13 of 232,522 positions in phase 2. Opt-in, because verl's own generate path reads exactly K + 1 entries per position (`verl/workers/rollout/utils.py:254`); only the value 1 or true turns it on (0, "0", "false" or another key leave the list whole). Built 2026-11-09, `test_serve_setup.py test_cut_top_logprobs` (vLLM's own code on the CPU: flagged and plain requests in turns, the ids, the entries decoded), `test_serve_parity.py test_cut_lists_lose_nothing` (live) | S | 2 |
| V6 | verl's vLLM server refuses to start with a variable that changes vLLM's kernels: `VLLM_TUNED_CONFIG_FOLDER` (LoRA kernel configs) or `VLLM_BATCH_INVARIANT` set to anything but empty or 0, or `rollout.full_determinism` (verl sets the latter from it); `VERL_EXT_SERVE_PARITY=1` lets the parity test set the folder | serve like prod: Kaggle's server runs vLLM's default kernels. The parity test sums the LoRA in one order to compare two servers bitwise (2.2), and a run that inherited that setting would sample from other numerics than Kaggle's (block C review). Built 2026-11-09, `test_serve_setup.py test_refuses_kernel_swaps` | S | 2 |
| T1 | load the int4 QAT checkpoint unpacked to bf16 (`run_compressed=False`); before loading, refuse the settings verl accepts that our trainer does not run with: `qat.enable`, `full_determinism`, Ulysses sequence parallel above 1, a gradient sync after every row (`use_no_sync_for_gradient_accumulation: false`, verl's yaml default; our model YAMLs set true), `use_liger`, `override_config` keys other than `attn_implementation`, an optimizer other than torch's AdamW without overrides | the trainer must hold the served weights. The refused settings change what the actor computes or how often it syncs; `override_config` would reach T4's softcap (it reads `hf_config`) but not the model T1 loads (block B review) | S | 1 |
| T2 | our flex attention (`flex_swa_f32full`) instead of FA2: load with sdpa, then switch, as `gemma_lora.load_base`; one row per micro-batch, so no packing and no document mask | FA2 has no head_dim 512 (verl PR #7131); verl's model config defaults `attn_implementation` to flash_attention_2 | S | 1 |
| T3 | FSDP2 with Gemma 4's KV sharing | KeyError (verl PR #7657). No change needed on transformers 5.13.1: it passes the shared K/V in a UserDict, which FSDP2 does not rebuild (`modeling_gemma4.py:1715-1719`); the tiny 2-rank test reuses K/V in its last 2 layers | none | 1 |
| T4 | kept-set scorer in place of verl's `forward_step`: the model runs with `logits_to_keep=1`; the final hidden states of response targets go to `kept_head_logp`, which gives log pi_S of every S entry in verl's (n, K) head layout (score centering reads the table, the sampled token's entry is the log-prob), fp32 from the S rows of the LM head only and repeatable bit for bit (`ops/kept_scorer.py`); never emits `sc_log_support_mass` (log p(S) is 0 over S); raises if entropy is asked for, or at a trained position: an incomplete kept set, a head with no entry outside S, a NaN or +inf log-prob, vLLM's -9999; raises if the row's prompt and response lengths are not the ones verl's loss slices by; a row with no trained token gets a zero loss that still runs its backward | full logits are 15.0 GB for 28,672 tokens (28,672 x 262,144 x 2 bytes); the fused path drops softcap (verl PR #7991); verl's loss raises on a micro-batch without a trained token | M | 1 |
| T5 | the per-layer embedding table (PLE) stays out of FSDP2 and on the CPU, looked up there (`gemma_lora.ple_on_cpu`, as our trainer), and ignores whole-model moves (`pin_to_cpu`); the vision and audio towers are dropped (T13) | 5.6 GB less on each GPU, the same values. verl moves the whole actor to the GPU before every weight push (`get_per_tensor_param`, `fsdp_utils.py:226`): without the pin the table lands there and the next forward fails, its lookup running on the CPU (block B review; checked on the GPU, runs/logs/ple_push_gpu{,_nopin}.log). Once, during init, the table does pass through the GPU: `fsdp2_load_full_state_dict` moves the model before T5 runs, 5.6 GB for a moment; verl's worker empties torch's cache when its init ends, before vLLM starts (`engine_workers.py:742-743`) | S | 1 |
| T11 | LoRA dropout 0 after loading the init adapter; a new LoRA (no init adapter) cast to fp32 | the adapter carries 0.05; vLLM has none (`train_step.py:238-246` does this today). verl casts a new LoRA to the bf16 base (`transformer_impl.py:376-386`), where a step at our learning rate does not move a weight: 0.0123 + 2e-5 is 0.0123 in bf16 | S | 1 |
| T12 | the actor computes in our dtypes: FSDP2 `MixedPrecisionPolicy(param_dtype=None, reduce_dtype=fp32)` and no autocast | verl casts every parameter to bf16 and wraps each forward in a bf16 autocast (`transformer_impl.py:396-404, 457-459, 1580-1586`), so the fp32 LoRA computes in bf16; ours does not (`training/rl/dist.py:95`). Not `param_dtype=fp32`: that would upcast the bf16 base. T12 refuses a trainable tensor in any dtype but fp32 | S | 1 |
| T13 | `gemma_lora.fsdp_ready` before FSDP2 wraps the model: vision and audio towers dropped, int64 parameters made buffers | after T1 every quantized Linear keeps an int64 `weight_shape` parameter, and `fully_shard` raises "only Tensors of floating point dtype can require gradients" | S | 1 |
| T14 | the rotary inverse frequencies stay fp32 | verl's builder ends with `module.to(bf16)` (`transformer_impl.py:333`), which rounds every fp32 buffer: 0.0316228 becomes 0.0317383 on a sliding layer, a phase error of 1.15 rad at position 10,000 (vLLM and our trainer keep fp32). Test: `test_actor_load.py` compares buffers too | S | 1 |
| T15 | the FSDP2 root unit (final norm, per-layer projection and its norm: 57 MB on E4B once T5 and T16 keep the embeddings out) stays gathered from the forward to the backward; the decoder layers keep verl's setting | verl sets `reshard_after_forward=True` everywhere, so the root is freed after the forward and gathered again only when the gradient reaches the model's output. T4 takes the final hidden state from a hook, so the backward found freed weights (`setStorage ... storage of size 0`, 2-rank test). FSDP2's own default for a root is to keep it | S | 1 |
| T16 | the token embedding, which is also the LM head (tied), stays out of FSDP2: one frozen bf16 copy on each GPU, never gathered | sharded, FSDP2 gathered it at the start of the forward and kept it to the end of the backward: a second 1.34 GB copy (262,144 x 2,560 bf16) next to the shard. verl's actor peaked 1.62 GB above our trainer at every row length from 12,288 to 26,624 tokens, and the 28,672-token row did not fit (GPU memory snapshot, 2026-11-09). On N GPUs the replicated copy costs 1.34 x (1 - 1/N) GB at rest and saves 1.34 / N GB at the peak | S | 1 |
| T17 | expandable segments in the actor's CUDA allocator, switched on when `FSDPEngine.initialize` starts | `train_step.py` runs with them. Without them the 28,672-token row still ran out of memory after T16 (29.08 GB allocated at the failure). verl switches them on only after a colocated weight sync (`engine_workers.py:881`), and a job-wide `PYTORCH_CUDA_ALLOC_CONF` would trip vLLM's sleep-mode allocator (`cumem.py:132`). The nccl checkpoint engine copies into cupy buffers, outside torch's allocator; the colocated path switches the setting off around its CUDA IPC buffers itself (`engine_workers.py:822`) | S | 1 |
| T18 | metrics merged over ranks that report unequal counts, as verl's formula merges equal counts: SUM = the sum of all values / ranks, MEAN = the mean of all values, MIN and MAX over all values (a wrapper on the worker's gather, `engine_workers.py:241`) | T4 reports no metrics for a padding row, so ranks hold unequal counts; verl's `Metric.aggregate_dp` raises on that, after the optimizer step, and divides by the ranks that reported, so a SUM metric doubles when one of 2 ranks holds only padding (block B review) | S | 1 |
| T19 | verl's padding row gets a `back` of its own length, all zeros (`padding_utils.construct_minimal_padding_template`) | verl rebuilds the fields it knows for its 128-token padding row and copies the rest from a real row, so `back` kept that row's length and T4 refused the row (block B review) | S | 1 (built), 3 (used) |
| H1 | the pushed LoRA is model `main_lora` over HTTP, as run 9's `--lora-modules main_lora=...`: registered when vLLM's server starts (a wrap of `init_app_state` that keeps its signature, which verl reads to pick the call form), with verl's LoRA id 123 and its placeholder path; a request for it gets 503 until the first push (a wrap of `OpenAIServing._check_model` that asks the engine which LoRAs are loaded until it has seen id 123 once, then serves without asking) | verl attaches the LoRA only inside its own `generate()`, which falls back to the base model while id 123 is not loaded (`vllm_async_server.py:692-700`). Over HTTP the name is unknown (404); registered without the 503, a request before the first push would have vLLM load the placeholder path, and an engine error ends the engine (`core.py:1106-1110`, read, not run). Asking the engine is a call into its process, so H1 stops once the LoRA is loaded: the 503 covers only a LoRA never pushed, and calls between rollouts are the proxy's to hold (3.3). Built 2026-11-09, `test_serve_setup.py test_503_until_pushed`, `test_503_asks_the_engine_until_pushed` (stand-ins), `test_serve_parity.py` (live) | S | 2 |
| H3 | proxy asks for 65 processed top log-probs with V5's cut and `return_tokens_as_token_ids: true`, and reads each entry's id from its `token_id:N`; a value at or below -9999 is outside S (-inf, or at a forced close in a batch of 8 or more rows a finite log-prob near -1.4e9, 2.2) | kept set and score centering; chat's top log-prob entries carry text only, which does not map back to one id; vLLM's server writes -inf as -9999 (`serving.py:1672,1726`). Built 2026-11-10: `training/verl_ext/proxy.py`, one proxy per try in front of its pinned replica, writing log_proxy's LOG_PROXY_FULL format (it does not import `log_proxy.py`, which reads its arguments at import); it holds H1's 503 until the push and stops the try on a refused connection or an EngineDeadError; `test_proxy.py` | S (cost measured in phase 2) | 3 |
| W1 | the weight push sends the LoRA only, with its peft_config. Phase 2: a push that would send the base (`base_sync_done=False`, or `model.lora.merge`) raises before anything moves; phase 5: the nccl path sends the LoRA | the nccl path calls `get_per_tensor_param()` with `base_sync_done=False` (`engine_workers.py:809-817`, `transformer_impl.py:981`): it sends the bf16 base without the LoRA, and no peft_config, into the int4 server. Only the naive path pushes the LoRA (`engine_workers.py:840`). Built 2026-11-09 for the naive path, `test_actor_wiring.py test_push_sends_lora_only`; the pushed LoRA serves bitwise what run 9's server serves with the adapter loaded from disk, with vLLM's LoRA kernel summing in one order on both (`test_serve_parity.py`, 2.2) | S | 2 (naive), 5 (nccl) |
| W2 | the actor gets no quantizer for the weights it pushes; a `rollout.quantization` override is refused | for a base with a compressed-tensors `quantization_config`, verl's worker builds one at init to quantize a pushed base (`engine_workers.py:733-740`), and its FSDP engine refuses it: `NotImplementedError ... does not support trainer-side rollout quantization`, the first live start (2026-11-09). Only the LoRA is pushed (W1), so it would never run; an override would re-quantize the served model. Test: `test_actor_wiring.py test_no_rollout_quantizer` | S | 2 |
| W3 | separate_async pushes the LoRA alone over the checkpoint engine | verl's disaggregated push asks the actor for every weight (`engine_workers.py:816`), which W1 refuses, and its receiver (`CheckpointEngineWorker.update_weights`) loads what arrives as base weights: `blockg_2p2` stopped at its first push (2026-11-10). The actor sends the LoRA tensors (base_sync_done=True, as the naive push), the receiver passes base_sync_done=True and the LoraConfig read from `model.lora_adapter_path`, so vLLM swaps the adapter and keeps its int4 base; naive, delta, full-model and merge pushes stay verl's. Test: `test_lora_push.py` (CPU); live: block G `separate_2p2` | S | 6 |
| T6 | `channel_shift` targets: T4 reads the hidden state `back` positions before the target (`src = i - back[i+1]`, as `training/rl/logprob.py`), from a per-row field the agent loop fills (built 2026-11-10: `back` in each row's extra_fields, made a tensor by T9, which checks it has one entry per token) | verl scores target i+1 from position i only | S | 1 (scorer), 3 (the field) |
| T9 | kept-set heads in multi-turn rows | verl raises ValueError when a row with heads has `num_turns > 2` (`agent_loop.py:168`, "supports the single-turn agent loop only"); our tries have many turns. Built 2026-11-10 (`patches/agent_loop.py`, a wrap of `AgentLoopOutput.as_dict`): the check sees a turn count of at most 2 while the row has heads, the result keeps the real count; `test_agent_loop_replay.py test_agent_loop_outputs` | S | 3 |
| D1 | task deck: a verl dataset + a Ray actor for retire, lanes and prefetch hints. Phase 3 part built 2026-11-10 (`training/verl_ext/deck.py`, `data.custom_cls`): the pool in run 9's sampler's shuffled order, dealt by verl's sequential sampler, the train-only checks again at load; a config asking for retire, Kaggle tasks or another order is refused until phase 5; `test_tasks.py`. Image prefetch built 2026-11-10 (`training/verl_ext/images.py`, `test_images.py`): a try's image is pulled before it takes its slot (one pull per image, run 9's 3 attempts), the next `ext.sandbox.prefetch` deck tasks' images in the background, the run's own images removed oldest-used first below the disk floor + 15 GB (never one a container uses, one used in the last 2 h, or one the host had before), and at the end where the sandbox asks (`remove_pulled_images`, revideo) | verl's prompt sampler is random or sequential only (`verl/trainer/ppo/utils.py:140`) | M | 3 (order), 5 (retire, lanes, prefetch) |
| T20 | the turn floor: a nudged call's answer tokens train with min(the try's advantage, -turn_penalty), as run 9's `adv_spans` (`training/rl/batch.py:111`); the agent loop fills a per-row `turn_floor` (the floor at those tokens, NaN elsewhere) | verl has one advantage per row; run 9 also trains a zero-advantage try's nudged spans (`train_step.py:65`) | S | 4 |
| T7 | run 9's advantage per try: `adv_estimator: try_rloo` (`ops/advantage.py`, `patches/trainer.py`, built 2026-11-10): RLOO over a group's tries with min_group_size 2, 0 for groups not mixed by outcome when the thinking cap is on, T20's turn floor; reward taken from `reward_extra_info` and checked against `rm_scores` | verl's GRPO without std x 8/7 is RLOO for full groups of 8 only and gives a lone try its reward (block D review) | S | 4 |
| T8 | one optimizer step over all rows; divisor = tries; a non-finite grad norm stops the run | verl counts the mini-batch as 32 groups x n = 256 rows: 486 rows are padded to 512 and make 2 optimizer steps, and `seq-mean-token-sum-norm` divides by a fixed 256 rows (`core_algos.py:1140-1206`); a non-finite grad norm only warns (`transformer_impl.py:827`) With distillation on (docs/opd.md, 2026-11-14): allowed for the estimator losses only, with `use_policy_gradient` on and `use_task_rewards` off; the no-signal skip counts trained tokens (`verl_ext/trained_tokens`) | S | 4 |
| H2 | a chat call that a push aborted is sent again from where it stopped, as exact token ids (prompt + the ids sampled so far), and the parts are stitched into one output before vLLM's chat code parses it (`ops/resume.py`, `patches/rollout.py`): the chat endpoint's engine client becomes `ResumingClient`, and vLLM's `AsyncLLM.add_request` holds the chat endpoint's requests at verl's admission gate and counts them in verl's `_admitting`, so `abort_all_requests`' barrier covers them. A part keeps the call's sampling params, its thinking budget included; max_tokens and min_tokens lose the tokens sampled. vLLM's `ThinkingTokenBudgetLogitsProcessor` checks a request's thinking tokens only at checks, counting down to the next one once per engine step, prefill steps included, and a new request's first check waits the whole budget: a resent part would think up to that many tokens past the uncut call, and a smaller budget for the part ends thinking early when its prompt takes several prefill steps (block F review). So H2 changes the processor (in vLLM's engine process, through verl's worker extension): a request whose prompt ends inside a thinking section gets its first check where its budget runs out, counting the prompt's thinking tokens, and every check counts again (`ops/resume.py` `thinking_state`). Only H2's parts get it (marked in their `extra_args`): a normal prompt can end inside thinking too, when a tool's output holds the marker's text. The end lands on the uncut call's token under synchronous scheduling; vLLM schedules asynchronously, where the newest token is a placeholder at a check, so a <channel|> the model writes itself on a check's token can be missed and forced again 2-3 tokens later, depending on the prefill steps: vLLM does that to fresh calls too, and the review found it in 2 of 400 random cuts at budget 256, each with the model closing thinking in the budget's last ~3 tokens (block F close review). The reply's text is made again from all the ids: with Gemma's tokenizer, at 8 of 31 cut positions in a test string the parts' texts did not add up (a part primed with half a character starts with prompt text). Calls it cannot continue exactly (n > 1, streaming, structured outputs, stop strings, bad words, repetition detection, penalties) keep vLLM's abort; our harness sends none | the push aborts every call in flight; verl's own resume covers only its `generate()`. Without the gate a call sent during the pause waits in the paused engine and is scheduled at wake-up, before the new LoRA is pushed. Built 2026-11-10: `test_abort_resend.py` (63 cases on the CPU: verl's own abort and resume over a stand-in engine; cut once and twice, calls parked at the gate, the barrier, Gemma's tokenizer at cuts inside characters; vLLM's budget processor driven as its model runner drives it, cuts before, inside and after thinking with 1 to 40 prefill steps; a normal call with the marker in its prompt keeps vLLM's state); `test_abort_resend_gpu.py` (vLLM's engine, passes 2026-11-10) | M | 5 |
| H4 | each reply carries `verl_ext.versions` = [[version, tokens], ...], one entry per part (a wrap of vLLM's chat full generator); a part's version is verl's step counter (`vLLMHttpServer.global_steps`, set after each push) when the engine admitted it. The proxy records it and strips it; each row carries `token_versions` (the version of each trained token, -1 elsewhere, a row field through T9; T19 fills padding rows) and verl's min/max_global_steps from them. A call without versions, or with version None (before the first push), stops the try, after its rows.json names the error; a call aborted and not resent leaves its try out (`aborted_call`). When the proxy cannot record a call, the harness still gets the reply without the versions and the fields it did not ask for. A later attempt of the same prompt and queue step (a run resumed twice from one checkpoint) gets its own folder and run id, `<run id>_a2` | staleness per token for M1 and for verl's `trajectory_staleness`. Built 2026-11-10: `test_proxy.py`, `test_agent_loop_replay.py` (run 9's step 14 with planted versions: every trained token's version from its call and position, two-part calls) | S | 5 |
| T10 | `filter_groups` on `solved` | mixed groups only; check it in the async modes | config + S | 5 |
| T21 | a finished group with no rows (every try left out) is filtered with the value -1 and refilled, as an all-pass or all-fail group | verl's filter raises on it ("Finished groups are missing DAPO metric", `replay_buffer._dapo_filtered_keys`): blockf_async3d stopped on it at step 1, 2026-11-10, when all 8 tries of a group crashed. Built 2026-11-10, `patches/trainer.py`, `test_filter_groups.py` (verl alone raises) | S | 5 |
| T23 | each trainer GPU runs its rows longest first (a wrap of `get_seqlen_balanced_partitions` in verl's trainer: the same rows on the same GPU, in another order) | the GPUs meet at every forward, so a forward lasts as long as the longest of their i-th rows: 1.29 to 1.31 times one GPU's own tokens on run fs1's steps in verl's index order, 1.01 times sorted (`docs/fast_step.md`, 2026-11-15). Built 2026-11-15, `patches/trainer.py`, `test_row_order.py` | S | 5 |
| T24 | rejected groups are dropped and replaced also while the actor update runs: verl's own pass (`ReplayBufferAsync.wait_for_sampleable`), every 5 s in a thread of the trainer process, around `_update_actor`; async modes only | verl runs that pass only while the trainer waits for a batch, so with the update as long as the step the new tries come in one burst per step and the rollout GPUs run dry between bursts (run fs1: 4 containers at 18:57Z, 330 two minutes later; a 373 s wait at step 3; `docs/fast_step.md`, 2026-11-15). Built 2026-11-15, `patches/trainer.py`, `test_refill.py` | S | 5 |
| T25 | prompts go to the agent-loop workers in turn across calls: `AgentLoopManagerTQ.generate_sequences` starts at the worker after the last one the call before used; the chunks are verl's | verl gives chunk i of a batch to worker i, so a batch with fewer prompts than workers always lands on the first workers. The prompts that replace dropped groups come one to a few per call: in run fs3 worker 0 ran 87 tries, its whole share of the slots, the other seven 0 to 8, and 100 to 450 tries waited for a slot (`docs/fast_step.md`, 2026-11-15). Built 2026-11-15, `patches/agent_loop.py`, `test_deal.py` | S | 5 |
| M1 | metrics per staleness bucket s0, s1, ... over the trained tokens, w = pi_train / pi_rollout: k3 (mean of w - log w - 1), the share of TIS weights above the cap, the ESS of the capped weights, the bucket's token share; logged as `verl_ext/staleness/s<b>/...` (`ops/staleness.py`: per micro-batch sums from T4's step, as SUM metrics, finished in T8; a step that trains and gets none raises). Every trained token of the step weighs the same in its bucket; verl's `rollout_corr` metrics average per micro-batch. Over ranks the sums rest on T18's merge (all values / the rank count) | not in verl. Built 2026-11-10: `test_staleness.py` (on verl's micro-batches from a tiny Gemma: the four numbers per bucket equal a recount from the log-probs verl's loss compares, and verl's own `rollout_corr` numbers on a micro-batch of one bucket; 6 mutants of M1 fail it), `test_advantage.py` (T8 finishes planted sums; raises without them) | S | 5 |
| O1 | with distillation on, the teacher scores every row of a try: the rows before the last go to verl's own per-row call (`_compute_teacher_logprobs`), all at once, then verl's postprocess scores the last (`patches/agent_loop.py`, a wrap of the v1 worker's `_agent_loop_postprocess`; built 2026-11-14, docs/opd.md) | verl's v1 worker asks the teacher for a try's last output only (`agent_loop_tq.py`, "TODO: Support output:list[AgentLoopOutput]"); our tries give one row per segment, so the others would reach the actor with no `teacher_logprobs`. Test: `test_opd.py` (every row but the last scored; a guard fails if verl starts scoring every output itself) | S | OPD |
| O2 | with distillation on, the teacher's log-probs are at the rollout temperature: Gemma 4's logits layer takes its `scale` from the text config's `logit_scale` (`patches/rollout.py`, a wrap of `Gemma4ForCausalLM.__init__`), which the OPD config sets to 1 / the rollout temperature on the teacher only (`hf_overrides`; `check_try_rloo` refuses another value; built 2026-11-14, docs/opd.md section 4.1) | vLLM 0.19.1 applies no temperature to prompt log-probs and verl sends the teacher temperature 1, so the k1 advantage would train the student at 0.7 toward the 31B at temperature 1. Test: `test_opd.py` (the patched layer gives softcap(l) / T; the refusals); `env/teacher_check.py` on a GPU | S | OPD |
| M2 | teacher metrics over the trained tokens, summed in T4's `forward_step` and finished in T8 (`ops/teacher_stats.py`): mean k1 = log pi_S - log pi_T and its share past the clamp, the share the teacher gives p < 0.5, the share of one-token kept sets (no gradient under T4) and the teacher's view there, the share of shifted tokens; logged under `verl_ext/teacher/`. T8 raises on a distillation step with none | verl logs the distillation loss only; these show whether the teacher's numbers line up with the student's tokens (a one-position shift puts k1 near the clamp) and how much of the signal the kept-set step can use (docs/opd.md section 5). Test: `test_opd.py` (toy sums; one step of verl's loss on T4's log-probs equals the formula by hand) | S | OPD |

## 7. Where the time goes

Run 9 (`rl_e4b_v9`, 2x RTX 5090, E4B, 32 mixed groups x 8 tries), from `runs/rl/e4b_v9/metrics.jsonl` (15 steps):

| phase | per step | runs on |
|---|---|---|
| rollout | 23.0-46.4 min (mean 33.0) | both GPUs (one vLLM per GPU) + the box's Docker |
| batch build | ~13 s | CPU |
| train | 34.8-52.6 min (mean 43.6) | 1 GPU (`trainer.num_processes: 1`) |
| **step** | **~77 min** | one phase after the other |

The trainer is the slower half: 1.65 M tokens per step on average in 2,614 s, about 630 tokens/s. The PLE offload and
the full-logit kept-set scoring are part of that. Training on 2 GPUs (FSDP2) and the chunked scorer (T4) are the two
levers; both help sync and async alike. Topology estimates are in 4.1.

Re-prefill after a push, measured in phase 5 (`blockf_async3c` and `3e`, colocate_async, 2026-11-10): a call cut by
an actor update is sent again on the new version and its whole prompt is prefilled again (H2). Per step: 26 calls
and 281,910 tokens with 64 slots (3c, step 1), 6 calls and 41,097 tokens with 11 tries running (3e step 1), 1 call
and 12,687 tokens (3e step 2). At an assumed ~10k prefill tokens/s (not measured here) that is 1-30 s per step
against a 16-51 min step: small next to generation, so the KV cache is not kept across pushes (risk 4 stays closed unless a
larger batch shows otherwise).

## 8. Risks and checks

1. **Version skew.** verl is built against vLLM 0.29.0; we need 0.19.1. Phase 0 is go/no-go. 2026-11-08: on CPU it
   holds with one patch (V1); of the 90 vLLM names verl imports, the 11 missing in 0.19.1 sit in MoE, FP4/FP8, ROCm
   and delta-sharded paths our runs do not take. The GPU check passed in phase 2 (2026-11-09): verl's replica on
   vLLM 0.19.1 served 8 greedy requests bitwise as run 9's server did.
2. **vLLM-vs-trainer drift grows with the adapter.** k3 went 0.0026 to 0.0109 over run 8, 0.0111 to 0.0356 over run 9,
   0.0119-0.0176 over run 9c (`metrics.jsonl` `train.mismatch.k3_kl`). TIS and score centering correct a mismatch;
   they do not explain a growing one. Phase 2 scores one batch both ways on one adapter and finds where they differ.
   These k3 values include the `<channel|>` targets of risk 14, which carry 98% of the frozen slice's k3: recompute
   them without those targets before reading a trend.
3. **Length bias.** Groups with short tries finish first; long, hard groups arrive staler and are dropped first. Log
   staleness against try length and solve rate, watch the label-2 share, and switch `max_off_policy_strategy` to
   `wait` if it shows.
4. **Re-prefill after each push** (3.4). Measure it in phase 5. If it is large, one option is to keep the KV cache
   across pushes and let TIS correct the small mismatch (PipelineRL does this); proposed, not decided.
5. **Aborted HTTP calls.** A stitched call must stay token-exact (phase 5 test).
6. **Silent defaults.** About 30 verl defaults and behaviours differ from ours (2.7). A config test asserts every one.
7. **Equivalence.** verl's sync mode on the frozen batch must reproduce our loop's gradient (phase 4).
8. **Resume.** verl saves the actor, the optimizer and the dataloader state (`data.pt`); the deck and sandbox state
   must be saved next to it. Found in the block B review: verl's AdamW lists every module parameter (171 against 76
   trainable on the tiny model), so run 9's `optim.pt` cannot seed a resume without remapping; `save_lora_only`
   writes DTensor shards (`model_world_size_N_rank_r.pt`), not a PEFT folder, so phase 7 needs a converter for evals
   and Kaggle; the HF export dtype is fp32.
9. **Back-pressure.** The staleness drop and the replay buffer bound how far rollout runs ahead; captures on disk need
   `disk_floor_gb`.
10. **Serve like prod.** A pushed LoRA must give the same log-probs as the same adapter loaded at startup (phase 2).
11. **Shared-box resources.** Gates in 4.2; the trainer's RAM reserve is measured in phase 6.
12. **One-token positions.** 67.9% of scored positions keep one token and carry no gradient. Correct, and the divisor
    counts tries, so nothing changes; worth knowing when reading per-token metrics.
13. **-inf in JSON.** Answered 2026-11-09: vLLM's server writes -inf as -9999 (`serving.py:1672,1726`), so a proxy
    that kept the finite values would keep all 65 and no position would ever be complete. H3 reads values at or below
    -9999 as outside S.
14. **`<channel|>` scored after a newline vLLM never showed.** When the model samples `\n` then `<channel|>` and the
    next prompt shows the template's `\n\n`, `segments.py` scores `<channel|>` after `\n\n` (`channel_shift` covers
    only the case with no sampled newline). The frozen slice has 215 such targets: trainer vs vLLM mean |d| 57 nats,
    max 77.9. They carry 98% of its k3 (0.0517, 0.00094 without them), 76% of mean |d| and about 59% of
    `outside_frac`; three `<|tool_call>` targets after a forced close are the same class. Run 9's gradient from them
    was mostly 0: its loss (verl's vanilla PPO loss) clamps the log-ratio at -20 and the clip holds the rest, so this
    is mainly a metrics problem. Fix: mask them (mask 0, as forced closes) in `segments.py` and in `SweAgentLoop`
    (phase 3); the `segments.py` change is main's (asked 2026-11-09).
15. **A forward with gradients and no backward never frees its graph (Gemma 4).** Every decoder layer gets the same
    `shared_kv_states` dict, the K/V-storing layers put their K and V in it, and non-reentrant checkpointing (verl's
    setting and ours) keeps each layer's non-tensor arguments on an autograd node: a loop through C++ that Python's GC
    cannot see. Measured on verl's actor 2026-11-09: 1.35 GB more per forward of ~6,800 tokens, every leaked block a
    saved tensor of that graph, `gc.collect()` frees none of it; with reentrant checkpointing memory stays flat, and
    plain torch checkpointing does not leak. A backward releases the saved tensors and breaks the loop. verl's runs are
    not exposed: training forwards always run their backward, and `infer_batch` and forward-only calls run under
    `torch.no_grad()` (`base.py:147`, `transformer_impl.py:747`). A diagnostic that scores with gradients must run a
    backward (`(lp.sum() * 0.0).backward()`, as `train_step.py:134`) or use `torch.no_grad()`.
16. **verl's actor needs about 0.85 GB more GPU memory than our one-GPU trainer.** FSDP2's own copies, 0.28 GB at
    the peak (one decoder layer gathered for its backward, and the root unit), and a one-rank NCCL communicator our
    trainer never creates: 544 MiB outside PyTorch, 994 MiB against 1,538 at the optimizer step
    (runs/logs/gpu_overhead_{ours,verl}.log). NCCL 2.27.5 makes 194 device allocations for its 64 channels, 0.06 MiB
    of data in all. At one 2 MiB cuMem granule each that is 388 MiB, and the other 156 MiB is fixed: with
    NCCL_MAX_NCHANNELS=4 (14 allocations) the same split predicts 184 MiB, as measured. NCCL's pinned host buffers
    are 1.1 MiB (runs/logs/nccl_overhead_*.log, 2026-11-09). A mid-run step at max_train_tokens 28,672 fits our
    trainer on this box's RTX 5090 next to the desktop's 1.8 GB, with about 100 MiB spare, but not verl's actor
    (parity_full3.log:159). A GPU without a desktop has 32,069 MiB: about 1.1 GiB spare for verl's actor there, an
    estimate (our process plus the two extras above). Checks: blocks E and F on this box cap rows below 28,672 in
    local tests (verl's actor fits a mid-run step at 26,624 tokens, mem_verl_adamw.log; a colocated run also keeps
    vLLM's sleeping process on the GPU); block G runs `test_memory_at_max_train_tokens` and measures the actor with
    the NCCL weight sync on (its cupy buffers, and whatever NCCL copy cupy loads). On one GPU, NCCL_MAX_NCHANNELS=4
    would free 360 MiB with no numeric effect (a one-rank group reduces nothing); not set.

## 9. Build plan

For pair programming with a language model. Rules for every phase:
- Write the test first, see it fail, then write the code.
- Compare against the frozen reference from phase 0, never against a fresh run of the code under test.
- Never change a numeric setting to make a test pass; find the cause.
- Keep the sync loop (`training/rl/loop.py`) runnable until phase 4 passes: it is the reference.
- Close a phase with a dated line under it naming the test that passed.
- GPU work runs on this machine's RTX 5090 (free for this build as long as needed, user 2026-11-09); multi-GPU work on
  a rented Vast box, Docker outside the box on our EC2 host. Both are pre-approved (2026-11-09); state the offer and
  price in chat when renting, destroy when done. The long run starts only on the user's go.
- Every test must bite: plant the typical subtle bug (a label shifted by one, the wrong divisor, a flipped mask, the
  sampled token missing from its kept set, staleness off by one) and see the test fail before trusting it.
- Each block closes with three Opus reviewers at high effort, each with its own scope (numerics and alignment; verl
  wiring and silent defaults; async, Docker and resume). Every finding is rechecked at the source before acting.

### Order of work (agreed 2026-11-09)

Blocks A to F run on this machine; G is the rented box.

| block | what | phases | done when |
|---|---|---|---|
| A | fix and review what exists: sandbox configs (EC2, not revideo), the test-task guard, the folder layout, three reviewers over phase 0 and phase 1 so far | 0, 1 | `test_tasks.py` passes; review findings fixed or answered |
| B | finish phase 1 on one GPU: T12 and T13 (dtypes, the FSDP2 wrap), T2 flex attention one row per micro-batch, T4 hook on response rows only, T6 exact through T4's positions, T5, T3 on 2 CPU ranks over gloo (with T1 under a live process group) | 1 | `test_actor_parity.py` on the frozen slice |
| C | serving: run 9's serve flags, H1, H3, W1 and its every-backend key test, sleep/wake with a pushed LoRA, throughput at K 0, 20, 65 | 2 | `test_serve_parity.py` (a), (b) and (d) |
| D | the agent loop: `SweAgentLoop`, proxy, sandbox, deck (test guard at load); replay of at least 50 recorded tries; one live task x 8 tries with Docker on the EC2 host | 3 | `test_agent_loop_replay.py`; the live group's rows on disk |
| E | equivalence: T8, `test_config_defaults.py`, gradient dumps for the cosine floor, `test_equivalence.py`, 3 live sync steps on one GPU, a saved adapter scored by the Kaggle serving path | 4 | the phase 4 bars |
| F | async parts that fit one GPU: staleness, `filter_groups`, abort/resend (H2), H4, M1, 3 `colocate_async` steps, resume | 5, 7 | `test_staleness.py`, `test_abort_resend.py`, `test_filter_groups.py`, `test_resume.py` |
| G | the rented 4x RTX 5090 box: scripted setup; trainer on 2 GPUs sharded vs replicated; `separate_2p2` with Docker on EC2; `sync_2gpu`, `colocate_2gpu` and `separate_1p1` on GPU pairs; `sync_4gpu`; step times at 1, 2, 4 GPUs; resume again; final review | 1, 4, 5, 6, 7 | phase 6 done; the long run waits for the user's go |

### Phase 0. Environment spike and frozen reference (go/no-go)

- **Goal:** one env runs verl with vLLM 0.19.1; a frozen batch to compare against.
- **Files:** `training/verl_ext/env/` (build script, requirements, lock; the venv itself is `envs/verl/`, local);
  `training/verl_ext/{__init__.py, patches/, main.py, config/}`; `training/verl_ext/tests/test_env.py`,
  `test_compose.py`; `training/verl_ext/ref/{freeze.py, replay.py}`; `runs/rl/ref/` (local).
- **Test first:** `test_env.py`: versions are vllm 0.19.1, torch 2.10.0, transformers 5.13.1; a patch registered by
  `training.verl_ext` is live inside a Ray worker; one verl rollout replica serves the E4B int4 base and returns 16
  tokens. `test_compose.py`: every run file composes.
- **Also:** our trainer's tests (`training/rl/tests`) pass in this env on torch 2.10.
- **Reference:** one step of the sync loop on a small batch (4 mixed groups), or a saved run 9 step if its captures
  and adapters are on disk, saved with sha256s: captures, rows, rewards, advantages, per-token log-probs, loss,
  gradient norm, the adapter after the step. Run our loop twice on it: the spread between the two runs is the noise
  tolerance for phase 4.
- **Done when:** all of the above pass. If vLLM 0.19.1 does not run under verl after about a day of small patches,
  stop and take the fallback decision (section 10, question 1).
- **Status 2026-11-08:**
  - Passed: `test_compose.py` 75/75 (every run file, 60 group combinations, verl's `validate_config`).
  - Passed: `test_env.py` 5/5 CPU tests: versions, harness pins, verl's vLLM imports, patch V1, patches live in a
    Ray worker.
  - `training/rl/tests` in envs/verl: 368 passed, 15 skipped, 1 failed. The main .venv gives the same result. The
    failure is data, not the env: `test_sampler_sorted.py::test_run7_inputs_dry_run` finds 42 test tasks among the
    outside train candidates.
  - Reference frozen: `runs/rl/ref/e4b_v9_s0014_g4/` from run 9 step 14 (`freeze.py`; `--check` re-hashes). 4 mixed
    groups by seed 0, 32 tries, 61 trained segments, 237,482 target tokens, longest segment 21,114 tokens. The
    slice's n_tries (32) and n_tokens (237,885) are recounted with the loop's rules, which first reproduce the full
    step exactly (256 and 1,998,201). Its loss is not comparable to the full step's 0.3823: the divisor differs.
  - Passed 2026-11-08 (GPU): `test_rollout_replica_serves_e4b`, 16 tokens + log-probs in 156 s, after patch V2.
  - Passed 2026-11-08 (GPU): `replay.py`, three runs of `train_step.py` on the frozen slice from run 9's step-13
    adapter, `runs/rl/ref/e4b_v9_s0014_g4/replays/noise.json`. Trainer log-probs (732,188 positions) are bitwise equal
    run to run and across torch 2.11 (.venv) vs 2.10 (envs/verl); loss 0.23020 equal. Gradient norm 0.10666: spread
    4.5e-5 same env (4.3e-4 relative), 3.7e-5 across envs (3.4e-4). Adapter after the step: diff l2 0.0144 same env,
    0.0135 across, vs the update's own l2 0.225 (6.4%, 6.0%); max diff 4.0e-5 = 2 x lr. Run 9 deleted step 13's
    optim.pt (`loop.py:355`), so the replay starts Adam fresh: its first update is about lr x sign(g) per weight, and a
    weight whose gradient is near 0 can flip sign between runs (hence 2 x lr). Phase 4 must start Adam fresh too.
  - Review 2026-11-09: of the 732,188 bitwise-equal positions, 494,706 are not targets and 147,247 have a one-token
    S (both 0 by construction), so 90,235 carry information. The loss is model-free here (the ratio is exactly 1, so
    0.23020 = -sum(A x mask) / 4096 / 32 straight from `batch.json.gz`) and says nothing about numerics. With fresh
    Adam the update is about lr x sign(g), so the adapter diff is blind to gradient scale (a wrong divisor would pass
    it); the gradient norm is the scale check.
  - Finding for phase 4: its gradient-norm bar (1e-4 relative) sits below this noise floor (3.4-4.3e-4); our own loop
    fails it against itself. Decided 2026-11-08 (user): option (a), bars from the measured noise plus a gradient
    direction check; see phase 4.
  - The replay first stopped under the watchdog (no output for 900 s: the child runs logged only to their own files);
    `replay.py` now streams them and has `--resume`.
  - Closed 2026-11-08: test_env.py 6 passed + `test_rollout_replica_serves_e4b`, test_compose.py 75/75, replay done.

### Phase 1. verl's actor scores like our trainer

- **Goal:** verl's FSDP actor loads Gemma 4 E4B (int4 unpacked to bf16) + the LoRA and reproduces our log-probs.
- **Patches:** T1, T2, T3, T4, T5, T6 (scorer side), T11, T12, T13, T14, T15, T16, T17, T18, T19.
- **Test first:** `test_actor_parity.py` (GPU), on the frozen slice with one of its pinned adapters (run 9's step-13
  adapter until it was deleted on 2026-11-09, step 14's output since), two passes:
  1. verl's engine runs the forward (T1, T2, T11, T12, T13); run 9's own scorer (`training/rl/logprob.py`, with
     `back`) on the final hidden states it gives must reproduce `replays/verl_a_out/logprobs.pt` (`replays/verl_a`
     under the step-13 adapter) bitwise: same weights,
     kernels and order, so any gap is a finding to explain, not a tolerance.
  2. Kept sets rebuilt from those hidden states with run 9's rule (`select_support`); the T4 hook's log-probs equal
     `kept_head_logp` called directly, bitwise; the gaps to `logprobs.pt` (run 9 rounds h·Wᵀ to bf16, ours is fp32) and to
     float64 are reported, not barred.
  A bar of max |diff| <= 1e-2 against run 9's log-probs cannot hold: on the same h, W and S its bf16 path is up to
  0.095 off ours (mean 0.034, 420 of 512 rows over 1e-2; review 2026-11-09). Also: LoRA dropout 0; peak memory fits
  the GPU at 28,672 tokens.
- **Also:** T1 with the process group already up (verl starts torch.distributed before loading; our loader loads
  first, `training/rl/dist.py`): checked in the 2-rank gloo test. Corrected 2026-11-09 (measured): compressed-tensors
  0.15 takes no distributed path for this load. Its distributed loader runs only inside its own `load_offloaded_model`
  context, which transformers and verl never enter, so each rank loads its own copy.
- **Done when:** it passes on 1 GPU and under FSDP2 on 2 GPUs.
- **Status 2026-11-09:**
  - Step 1a passed (CPU): `test_actor_load.py` (marker `big`, `VERL_BIG_TESTS=1`, ~35 GB RAM): verl's
    `_build_module` + `_build_lora_module` with patches T1 + T11 vs `load_policy`: 2,308 parameters, names, dtypes and
    values bitwise equal, 516 trainable, every Dropout p 0. Before the patches (notebook): the base stayed compressed
    (no `.weight`, PEFT AttributeError), then dropout 0.05. Full suite 81 passed, 2 skipped.
  - Step 1b, scorer part passed (CPU): `training/verl_ext/ops/kept_scorer.py` `kept_logp`, S given flat (pos, id),
    only the S rows of the LM head, fp32. `test_kept_scorer.py` 7/7 vs DeepSeek's Keep Sampling Mask done literally in
    float64: value 5.4e-6, gradient into h 1.1e-6 relative; 1-token S and y = -100 give 0 and zero gradient; W no
    gradient. Run 9's full bf16 GEMM is 0.099 off the same truth on the toy: the phase 1 parity bar vs run 9's
    log-probs must allow bf16 rounding (user, 2026-11-09: fp32 path B; B vs bf16 path C vs vLLM measured in 1e).
    Open: wiring it into verl's actor forward.
  - Step 1b-ii passed (CPU): `kept_head_logp`, every S entry in verl's (n, K) head layout (S-only rows of W, -inf off
    S), one core shared with `kept_logp`. Fed to verl's own `score_centering_support_correction` it matches the same
    function fed float64 full-vocabulary logits: value 5.4e-7, gradient into h 1.04e-7 absolute (all fp32 rounding of
    the head; verl's own fp32 floor 1.9e-8; bar 5e-7 absolute, because the centering gradient is a cancellation
    peaking at 2.8e-3 and a bar relative to it magnifies fp32 noise), log p(S) ~0 so verl's subtraction at
    `score_centering.py:399` is a no-op. `test_kept_scorer.py` 11/11, suite 92 passed 2 skipped.
  - Found for the hook (1b-iii): verl marks prompt rows complete with dummy head ids 0..K-1 and finite log-probs
    (`agent_loop.py:186`), so in_s must also require a response row, or every prompt row gathers 65 W rows (~13 GB at
    20k prompt tokens). The metric `sc_train_head_mass` reads ~1 on our path (it needs the full vocabulary, like
    `log_z`).
  - Found for T2: verl's model config defaults `attn_implementation` to flash_attention_2 (not installed, no head_dim
    512); the test forces sdpa until T2 lands.
  - Block A closed 2026-11-09 (three reviewers: numerics, verl wiring, env and tests). Fixed: kept-set ids checked
    against [0, V) and int32 indices accepted; the no-gradient-into-W test can now fail; the test-task guard test
    covers each rule on its own; patches reach Ray workers through the job's `runtime_env`; the replay's children
    never import our patches (our trainer imports verl's losses); the env adds cupy (verl's nccl weight sync), pins
    the loose packages and rebuilds from its lock. New for block B: T12, T13, one row per micro-batch, a zero loss for
    rows with no trained token. For later blocks: W1, H3's -9999, risk 14. Suite: 85 passed, 2 skipped (GPU, big);
    92 at step 1b-ii, because the sandbox group then had 3 files (local, revideo, split), now 2 (local, ec2): 20
    fewer config combinations.
  - Block B on one GPU, 2026-11-09. Open for "done when": FSDP2 on 2 GPUs (the 2-rank tests run on CPU over gloo),
    and the memory test on a GPU without a desktop; both go to the block G box or an earlier Vast path test.
    - Rerun on step 14's output adapter, 2026-11-10 (`runs/logs/actor_parity_adapter_out.log`, 728 s; a first run was
      cut by a reboot after 43 of 61 segments, all passing, `actor_parity_adapter_out.cut_at_k43.log`): 2 passed (the
      memory test deselected). 61/61 segments bitwise in pass 1 and T4 against `kept_head_logp`; 237,482 targets,
      90,254 with more than one kept token; T4 against float64 at most 1.05e-5; run 9's bf16 head at most 0.0983 off
      float64; peak 24.32 GB.
    - Parity passed (`test_actor_parity.py::test_scores_like_run9`, runs/logs/parity_full3.log, 710 s): the frozen
      slice's 61 trained segments, 732,249 tokens (longest 21,114), 237,482 targets, 90,235 of them with more than one
      kept token. Pass 1 (run 9's scorer on the actor's module), pass 2's final hidden states, and T4's log-probs
      against `kept_head_logp` called directly: 61/61 bitwise. T4 against float64: at most 1.14e-5 (bar 1e-4). Run
      9's bf16 head is up to 0.0997 off float64, its own rounding.
    - The kept-set scorer is deterministic. Its first normaliser summed with index_add, whose CUDA atomic adds changed
      70,026 of 649,961 log-probs between identical calls (up to 1.9e-6); it takes a row logsumexp over the (n, K)
      table now, and the flat `kept_logp` is gone (`test_kept_scorer.py`). The step as a whole is not repeatable bit
      for bit: T4 runs the memory-efficient SDPA kernel (as run 9), whose backward is non-deterministic.
    - No memory growth across segments (risk 15's fix, a backward after each pass-1 forward): peak = 10.81 GB +
      0.638 GB per 1k tokens over the 61 segments, no detectable drift (a joint fit gives 0.56 ± 0.57 MB per
      segment), mean residual 0.002 GB over the first 10 and 0.007 over the last 10. The intercept was 12.19 GB before T16.
    - Found: verl's transfer queue stores every non-scalar field nested (transfer_queue/storage/managers/
      base.py:666-672), so the actor gets jagged rows. T4 takes one nested row per micro-batch; the tests build them so.
    - Memory, PyTorch's peak allocation for one row after the same warm-up row on both sides (the shortest trained
      segment, 3,146 tokens), T16 and T17 as committed: ours 18.47, 21.07, 23.67, 26.26, 27.56 and 28.85 GB at 12,288,
      16,384, 20,480, 24,576, 26,624 and 28,672 tokens; verl's actor 0.27 to 0.29 GB above at every length
      (runs/logs/mem_{ours,verl}_rerun.log). With AdamW's states present (one optimizer step after the warm-up row),
      0.27 to 0.28 GB above at 12,288, 20,480, 24,576 and 26,624 tokens (mem_{ours,verl}_adamw.log). Before T16 it
      was 1.62 to 1.63 GB above at 12,288, 20,480 and 26,624 tokens, and the 28,672-token row ran out of memory
      (mem_compare_verl2.log). GPU snapshots of the 12,288-token row (snap_{verl,ours}_bfix_breakdown.log; scripts
      and pickles in runs/logs/blockb_probes/): the same activation blocks on both sides; verl's extra at the peak is
      FSDP2's, one decoder layer gathered for its backward (0.234 GB) and the root unit (0.057 GB, T15). Gradients:
      0.558 GB on both sides, the LoRA's 139,526,144 parameters in fp32.
    - The mid-run step at max_train_tokens (AdamW's states and gradients present, `ref/trainer_memory.py`): our
      trainer peaks at 29.97 GB allocated and 30.56 GB reserved, with 994 MiB outside PyTorch, and fits this box next
      to the desktop with about 100 MiB spare (30,242 MiB free, runs/logs/bfix_gpu_state.log). verl's actor ran out
      of memory there, with 27.80 GiB allocated and 1.50 GiB outside PyTorch (parity_full3.log:159, risk 16).
      `test_memory_at_max_train_tokens` declares 31,000 MB free (`@pytest.mark.gpu(mb=...)`, checked at collection,
      so on this box it stops the run unless deselected); a 5090 without a desktop has 32,069 MiB (32,607 less the
      driver's 538, bfix_gpu_state.log).
    - Refused with a clear error, each under test (`test_actor_wiring.py`): `rollout_is_batch_normalize` (it runs a
      collective inside verl's loss, which T4 skips for a row with nothing to train); the old-log-prob pass with
      entropy (bypass off, `ppo_decoupled`: the entropy needs the full vocabulary; a phase 4 decision); flags that need
      the full logits; a trainable embedding (T16 keeps it out of FSDP2, so it would miss the gradient sync). verl's
      loss raises on a row with nothing to train (rollout_corr_helper.py:838) and its v1 trainer adds such rows
      (padding_utils.py); T4 gives them loss 0 and no metrics.
    - T1 on 2 ranks with the process group up (`test_actor_load.py::test_t1_two_ranks`, runs/logs/big_suite_bfix2.log):
      3,299 parameters and buffers equal on both ranks and to our trainer's load, byte for byte; no offload cache,
      nothing in shared memory. Both load tests keep verl's mesh on the CPU: verl finds the GPU through nvidia-smi
      even with CUDA hidden.
    - Suites after the review's fixes: CPU 111 passed, 7 skipped (GPU, big); big 2 passed (big_suite_bfix2.log). GPU
      (gpu_suite_bfix.log): `test_actor_as_built` (43 FSDP units, 516 trainable tensors, the embedding unsharded bf16
      on the GPU and tied, every allocator segment expandable) and `test_scores_like_run9` passed. Mutation checks, 25
      of 25 caught, among them: without T16 the 2-rank embedding assert fails; with T17's switch stubbed the
      expandable assert fails; without T16's guard `test_trainable_embedding_refused` fails; T18, T19, T5's pin and
      `kept_step`'s row checks each fail a test when removed.
    - T5's pin on the GPU (runs/logs/ple_push_gpu{,_nopin}.log): after a LoRA push (516 fp32 tensors, LoRA only, with
      the adapter's r 64 and alpha 128) the table is still on the CPU and the next forward gives the same hidden
      states; without the pin the table lands on the GPU (5.64 GB more) and the forward fails.

### Phase 2. verl's vLLM serves like Kaggle

- **Goal:** verl's replicas serve int4 + LoRA over HTTP, with the kept set.
- **Patches:** V3, V4, V5, V6, H1, W1 (naive backend; nccl in phase 5), W2. H3 is the proxy's side (phase 3).
- **Test first:** `test_serve_parity.py`: (a) the same prompts, one request at a time, greedy, 256 tokens: the LoRA
  pushed by verl gives the same ids and log-probs as `serve_fast.sh` with the adapter loaded at startup; (b) with
  `top_logprobs: 65` in processed mode: the 65th entry is outside S, the sampled token is inside, the kept
  probabilities sum to 1 within 1e-3; (c) one frozen batch scored by vLLM and by the phase 1 actor on one adapter:
  k3, and where it grows (risk 2); per-token bars allow about 0.15, vLLM's own bf16 rounding (2.2); (d) a push sends
  LoRA tensors only, with the adapter's peft_config (W1).
- **Measure:** tokens/s at concurrency 200 on one GPU with `top_logprobs` 0, 20 and 65.
- **Done when:** (a) and (b) pass; K is set in `recipe/sc_tis.yaml` with the measured cost next to it.
- **Status (2026-11-09, block C):** built and run on the local RTX 5090 (32 GB, about 1.8 GB taken by the desktop).
  - Server setup, CPU (`test_serve_setup.py`): verl's server arguments and vLLM's resolved engine config equal run 9's
    except an allowlist, each entry with its reason, compared by type and value, for every topology and replica mode
    (the separate topologies' standalone replicas get `standalone_gpu_memory_utilization`); no banned tokens (V3);
    `main_lora` names the pushed LoRA, 503 until the first push, the engine asked only until then (H1); V5 on vLLM's
    own code; V6; Ray's workers get `VLLM_ALLOW_RUNTIME_LORA_UPDATING=0` over verl's "true" (`test_env.py`).
  - On the GPU (`test_serve_parity.py`, 11 tests, 8 min), with the frozen slice's adapter_out_full_step (below): run
    9's server command is the recorded one; both servers logged reading the one-order LoRA kernel config; vLLM's
    runtime LoRA routes answer 404 on both, so no HTTP client can swap the served LoRA; before the first push
    `main_lora` answers 503; the 8 prompts render to run 9's captured ids; (a) the 8 greedy requests, 1,736 tokens,
    are bitwise identical on both servers (tokens, log-probs with the top 5, messages, finish reasons), with vLLM's
    LoRA kernel summing in one order on both (2.2: with the default kernel run 9's server does not repeat itself);
    after a sleep and a second push the same again; with every lora_B on the actor set to 0 (258 tensors) the next
    push serves exactly the base model's answers, so a push sends the weights as they are; (b) 4 agent calls sampled
    one at a time with run 9's settings, uncut and with V5's cut, one seed each, at most 128 tokens: 990 positions,
    kept sets of 1 to 17 tokens (mean 1.87), each list a complete kept set (distinct ids, the sampled token inside
    with its own log-prob, kept probabilities summing to 1 within 1.4e-7, then -9999: the 65th entry uncut, the entry
    after S cut); the cut answers equal the uncut ones but for the lists, 1,419 of 32,175 entries sent; 8 requests in
    flight, half of them cut, so vLLM runs its Triton top-k/top-p as in training: 1,024 positions, kept sets of 1 to
    9 (mean 1.34), every list complete. Log: `runs/logs/serve_parity_gpu_fixes.log` (2026-11-09). The first run (7
    tests, step-13 adapter, 1,654 greedy tokens identical): `runs/logs/serve_parity_gpu.log`, its results in
    `runs/logs/serve_parity/run_2026-11-09T1712Z/`.
  - Measure (`ref/serve_cost.py`, run 9's server at `gpu_memory_utilization` 0.84, step-13 adapter): K = 65 cost
    45.5% of its output tokens per second at 32 in flight and 52.8% at 200; with V5 2.7% at 32 and 0.4% at 200, the
    latter within the 0.4% the first run moved when repeated (2.2). K stays 65, set in `recipe/sc_tis.yaml` with that
    cost. verl's colocated replica cannot hold 200 in flight; its cost is not measured.
  - Adapter: run 9's step-13 adapter, the frozen slice's adapter_in, was deleted from disk in a cleanup on 2026-11-09
    (its sha256 2203e338... is nowhere on the machine). Every check that read it now reads the slice's
    adapter_out_full_step (step 14's output, b68e0a08..., pinned by the same manifest): each compares two servers, or
    two scorers, on one adapter, so any pinned adapter serves. `ref/freeze.py check` checks the groups a caller
    reads; `ref/replay.py --adapter adapter_out_full_step --labels verl_a` scores the step under it for phase 1's
    actor parity (`replays/verl_a_out`).
  - (c) on one adapter is answered by phases 0 and 1: on the frozen slice vLLM's log-probs against our trainer's give
    k3 0.0517, and 0.00094 without the 215 `<channel|>` targets of risk 14; verl's actor reproduces our trainer's
    scores bitwise (`test_actor_parity.py` pass 1). How it grows over an adapter's life: read the run metrics again
    once those targets are masked (risk 14).
  - (d) `test_actor_wiring.py test_push_sends_lora_only` (CPU), and (a) end to end.
  - Found at the first live start: verl gives the actor a rollout weight quantizer for our compressed-tensors base,
    which its FSDP engine refuses (new patch W2).
  - Memory: the actor keeps 10.57 GiB on the GPU while vLLM is awake (no param offload, T12). Next to it verl's vLLM
    ran at `gpu_memory_utilization` 0.50: 4.26-4.27 GiB of KV cache over three starts, 46,576 tokens. At 0.55 it ran
    out in its sampler's warm-up at 18.89 GiB, 1.66 GiB over its budget: vLLM 0.19 leaves its CUDA graphs (0.88 GiB)
    out of the budget. The colocated topologies now carry 0.50; on a bigger GPU, and against the actor's memory after
    a training step (AdamW states), it is set again in phase 4.
  - For phase 5: calls that arrive during a push (H2); a stale prefix-cache test (push A, prompt P, push B, P again
    must equal a fresh B): in the hybrid mode verl's wake-up resets the cache (`vllm_async_server.py:930`), the other
    modes push without a wake-up.

### Phase 3. `SweAgentLoop` replays recorded tries

- **Goal:** our harness runs inside verl's agent loop and yields the same rows as our sampler.
- **Files:** `training/verl_ext/agent_loop.py` (registered by `agent_loops.yaml`), `rows.py`, `proxy.py` (log_proxy's
  capture format, its own code: `log_proxy.py` reads its arguments at import), `sandbox.py`, `deck.py`,
  `patches/agent_loop.py`.
- **Patches:** T6, T9, D1, H3.
- **Test first:** `test_agent_loop_replay.py`: at least 50 recorded run 9 tries (with nudges, dropped replies,
  channel shifts and long rows) through `SweAgentLoop`'s post-processing: rows equal `segments.py`'s output in ids,
  masks, rollout log-probs, kept sets and reward.
- **Asserts in the loop** (review 2026-11-09): every row it emits trains at least one token (verl's loss raises on a
  micro-batch without one); a try's last row trains a token and carries the reward (verl reads a try's advantage from
  its last row at the first trained position, `v1/utils.py:149-216`, so a fully masked last row zeroes the whole try);
  `<channel|>` targets after a template newline are masked on both sides of the replay (risk 14); an incomplete kept
  set is masked and counted (2.2); no row over 28,672 tokens reaches the batch.
- **Then live:** one task x 8 tries through a verl replica and local Docker.
- **Done when:** replay equality holds on every case; the live group finishes with captures and rows on disk.
- **Status 2026-11-10 (block D):**
  - Replay passed (CPU, `test_agent_loop_replay.py`): run 9's step 14, the 256 tries of its 32 kept groups, through
    `rows.build` and `outputs`: 487 rows, equal to `training/rl/batch.make`'s segments (every valid try trained) in
    ids, masks, `back`, old log-probs, turn floors and heads, except at the targets the off-context rule flags (risk 14:
    1,306 `<channel|>` and 76 `<|tool_call>` targets over these tries; on the frozen slice 222, holding all 207 targets
    where run 9's trainer and vLLM differ by more than 5 nats). Every row passes verl's `as_dict` with T9 and keeps its
    turn count. Planted defects (a head with no entry outside S, a head without the sampled token) are masked and
    counted; a try with a row over `max_train_tokens` is left out.
  - Live passed (`test_agent_loop_live.py`, runs/logs/agent_loop_live_blocke.log, 2026-11-10 after the review's
    fixes; pytest 216 s, the 8 tries 65 s): mapbox__mapbox-sdk-py-192 x 8 tries through a verl replica on this GPU
    (topology sync_2gpu on one GPU, the base agent's adapter pushed as step 0) and `SweAgentLoop`, called as verl's
    worker calls it, with a stand-in for verl's server client. All 8 harnesses exit 0; every model call is captured
    (79 calls) and on every try the harness's own count (`kaggle_llm_calls` + `kaggle_summary_calls`) equals the
    proxy's; every sampled token is in its kept set once with vLLM's log-prob (0 masked outside S, 0 incomplete
    heads); the off-context rule masks 3-7 targets per try; 11 rows (28,572 trained tokens); no try left out, no
    container left; each ledger row pins the try's own server note (`engine: verl_ext`, its replica, the step).
    Solved 6 of 8. Earlier runs of the same task: 0 of 8 (83 calls; its log is runs/logs/agent_loop_live.log, its try folders were replaced by this run's)
    and 3 of 8 with 1 compaction summary (captured, never trained; runs/logs/agent_loop_live.try2). Run 9 solved 4 of
    8 at step 14, with its own adapter and agent folder (rl_start_e4b_zero; this run's base agent is
    rl_start_e4b_pe05).
  - CPU tests for the rest: the proxy (`test_proxy.py`: a chat call captured, H1's 503 held, a dead engine and a
    refused connection stop the try, a reply without token ids leaves it out), the harness process
    (`test_agent_loop_harness.py`: the task file, a hung harness killed with its children on a dead engine or at the
    timeout), the sandbox (`test_sandbox.py`) and the deck (`test_tasks.py`).
  - Found while building: (1) the harness takes a bare task id only for tasks in tasks/manifest.csv; outside tasks go
    in a file of ids (`<try>/task.ids`), as run 9's sampler passed them (the first live run failed on it at once);
    (2) `agent.yaml` carries `!include` tags, read with `kits/swe-agent/run/pin.py`'s rule; (3) the harness's RAM and
    disk gates run only in its stream mode (`outside.py:625`), which training does not use, so the loop's `Slots`
    read the Docker host's free RAM and disk itself: this machine's, or a remote host's over ssh.
  - For phase 4: (a) run 9's group baseline counts every try `rollouts.build` kept, a try too long to train included
    (its reward stays in RLOO; the advantage is computed before that cut, `batch.py:54-96`), while verl's group sees
    only tries that return rows: a too-long or nothing-to-train try must still bring its reward (a reward-only row,
    which block B's zero loss for untrained rows allows), or the advantage is computed outside verl; (b) the loop
    emits rows for every try, so zero-advantage tries reach the batch, where run 9 trains only their nudged spans
    (`train_step.py:65`, `trained`; T20); (c) `back` and `turn_floor` must be in the fields the trainer reads for the
    actor update: without `back`, `kept_step` falls back to zeros silently (T6, T20). Handled in block E: (a) a try
    left out as too long or with nothing to train sends a reward row (`rows.COUNTED`: 128 EOS tokens, mask 0), and T7
    computes run 9's RLOO over every try of the group; (b) verl runs the zero-advantage rows with a zero gradient
    (the same update, some wasted compute); (c) T9 lifts `turn_floor` to a row field, and T4 now raises without
    `back` (T9 and T19 put one on every row).
  - Review (three Opus reviewers, 2026-11-10) and the fixes, each checked at the source first:
    - Harness RAM: each try's harness parsed the whole 206 MB pool file (run_tasks.py `_all_outside`, `load_tasks`,
      `outside.load_specs`, swegemma's `Evaluator.run`): measured, 546 MB on top of its 342 MB after imports, 0 MB
      with a one-row file. Each try now gets its own one-row task file (`sandbox.TaskRows`); the harness's lookups
      next to its task file (setup script, wheels, `secret/`) find nothing for either file and fall back to `data/`,
      as before (`test_task_file_folder_changes_nothing`).
    - Capacity: one reading of the Docker host's free RAM and disk shared by all of a worker's tries for 10 s (a
      burst of tries makes one ssh call, not one each); each try let in takes `try_ram_gb` off the reading until the
      next, so a burst cannot all pass on one reading; a failed read (timeout, ssh exit 255, a non-zero exit, output
      that is not two numbers) keeps the last good reading for 5 min, then counts as no room; with a remote host
      this machine's free RAM has its own floor (`local_ram_free_gb`: the harness runs here); disk is read on `/`,
      where Docker keeps its images, as run 9's sampler read it (`sandbox.Room`, `Slots`).
    - Tunnel: one slow `docker info` no longer kills a working ssh that every running try uses. The check is
      Docker's `/_ping` through the socket, up to 3 tries 5 s apart while the ssh lives; the tunnel reopens when the
      ssh has exited or all 3 failed. Socket files left by dead processes are removed when a tunnel starts.
    - Proxy: a dead engine only on a refused connection or vLLM's EngineDeadError; any other upstream failure (a
      connect timeout, no free file descriptor, a dropped call) answers that call 502 and records it, and
      `rows.build` leaves the try out (tito_missing). Parsing a reply, cutting it for the harness and writing the
      record run in a thread (gzip level 1: 13x faster than 9 on a 7.7 MB call, 11% larger); no deep copy of the
      reply; calls with another try's X-Rollout-Id are counted (`foreign_calls` in rows.json).
    - Each try's harness gets its own server note (`SERVER_JSON`): the ledger copied `runs/logs/current_server.json`,
      serve_model.py's note of whatever model was served last.
    - `main.py` makes `trainer.default_local_dir` absolute: verl writes checkpoints there from Ray workers.
    - New CPU tests: `SweAgentLoop.run` around a stand-in harness and a fake replica (a dead engine stops the try at
      once and raises; a try with no ledger row is left out; either way the replica, the container slot and the
      try's containers are given back), the harness env against run 9's settings, the sandbox (a burst, failed and
      remote reads, the tunnel kept and reopened, stale sockets, the ping, task rows) and the proxy (a dropped call,
      a connect error that is not a refusal, the harness's reply as a copy).
    - Left for later blocks, with the reason: the Docker host's disk fills, since nothing removes pulled images (run
      9's prefetch evicts the oldest at 15 GB pulled ahead): block F with D1's prefetch. A raise in one try fails its
      group but does not stop the run: block F (a fatal tag the trainer raises on). Groups are taken in finish order
      and `ext.tasks.max_groups_per_step` is not read yet: block F with `filter_groups`. Captures are ~25 MB per try
      (~6 GB per step at 256 tries) and need a prune rule, and the slot share per worker (`slots // workers`) needs
      the real worker count: block G. An agent-loop worker killed with SIGKILL leaves its harness running until the
      harness's own wall guard (30 min).
    - Also closed: the unread `ext.sandbox.cleanup` key is removed (each try removes its own containers; a sweep by
      run label is phase 6); a non-finite gradient norm stops the run, as run 9 (T8, 2.7); the replay's counts are
      pinned (256 tries, 487 rows, 34 nudge spans, 290 rows with `back`, 173 forced closes masked, 105 rows over 16k
      tokens; the off-context rule flags 1,306 `<channel|>` and 76 `<|tool_call>` targets); the live test checks the
      harness's own call count against the proxy's.
    - Mutation checks: 36 of 36 for block D, then 9 of 9 for the tunnel (scratchpad `blockd/mutate_d.py`,
      `mutate_tunnel.py`). After the review's fixes, 53 over the sandbox, proxy, agent loop, `main.py`, T7's
      advantage and T8 (`blocke/mutate_fixes.py`): 51 caught; the 2 missed could not change a result at the values in
      use (RLOO ignores the std flag, now removed from the call; with `min_group_size` 2 a one-try group is already 0
      by the equal-rewards rule; a `min_group_size` 3 test is added), and 3 more on those lines were caught
      (`blocke/mutate_adv2.py`). CPU suite after all of it: 267 passed, 21 skipped (GPU and live tests).

### Phase 4. Sync mode end to end equals our loop

- **Goal:** verl's sync mode on 2 GPUs reproduces a step of our loop.
- **Patches:** T7, T8 (T7 was planned as config only; it became a patch, see the status below).
- **Test first:** `test_config_defaults.py` (every row of 2.7 on the composed config). `test_equivalence.py`: the
  frozen batch through verl's update with TIS and score centering off, Adam started fresh (as the phase 0 replay):
  - gradient norm within **1e-3 relative** (phase 0 floor: 4.3e-4 same env, 3.4e-4 across envs);
  - gradient **direction**: cosine between verl's and our full LoRA gradient vectors, cosine distance (1 - cos) at most
    2x the same-env floor. Two gradients can share a norm and point different ways; the norm alone misses that;
  - adapter after the step: diff l2 at most **10% of the update's own l2** (phase 0: 6.4% same env, 6.0% across).
  Bars set 2026-11-08 (user, option (a)): from the measured noise, about 1.5-2x it, in place of the unmeasured 1e-4.
  The cosine floor is not measured yet: the phase 0 replay saved no gradient vectors, so `replay.py` must first dump
  each run's LoRA gradient and record the same-env and across-env cosine in `noise.json` (one GPU rerun, ~20 min).
  Compare gradients, not loss values: PPO's ratio form and
  REINFORCE have different loss values but the same gradient at one step (2.5). Then with TIS and score centering on:
  equal to verl's own functions called on our tensors.
- **Then:** 3 live sync steps on a small pool (8 groups per step).
- **Done when:** both tests pass; the 3 steps run; metrics land in the run dir.
- **Status 2026-11-10 (block E, in progress):**
  - T7 is a patch, not config: `adv_estimator: try_rloo` (`ops/advantage.py`, `patches/trainer.py`) computes run 9's
    advantage once per try with run 9's own function, so short groups are exact; `loss_scale_factor` is run 9's 4096.
    T8 sends verl's worker one mini-batch of every row and the tries as the divisor, and pads the batch only to the
    data-parallel size. `test_advantage.py`: on the frozen slice (32 tries, 4 mixed groups) the advantages and turn
    floors equal `batch.json.gz` bit for bit; short groups, the outcome rule under the thinking cap, rows of a try
    that disagree, T7's reward check against `rm_scores`, T8's divisor and step.
  - Gradient bars, from the measured noise (`replays/grads/noise.json`: run 9's trainer twice in one env, the same
    log-probs bit for bit, the backward not deterministic): norm gap 1.95e-3 relative, 1 - cos 4.54e-5, the
    gradient difference 0.97% of its norm, adapter difference 5.6% of the update. The 1e-3 norm bar above is under
    that noise, so by the 2026-11-08 rule (about 2x the measured noise): norm gap at most **4e-3**, 1 - cos at most
    **9.1e-5**, adapter difference at most **10%** of the update.
  - Reference for verl's gradients: `replays/grads/venv_a_out`. The one `--grads` run in the verl env differed from
    every other run at 400 positions of segment 46 (log-probs, max 0.27); a rerun in the same env without `--grads`
    equals the earlier reference and the venv runs bit for bit. Seen in 1 of 3 runs in that env; reopen if it recurs.
  - `test_equivalence.py` test 2 (TIS and score centering on, 2026-11-10) passes on segments 46 and 52: verl's own
    functions on our tensors give the same loss (3.27e-2 both sides on 46), log-prob gap at most 1.24e-5, correction
    gap at most 1.9e-6; gradient norm gap 6.5e-4 / 3.0e-4, 1 - cos 7.3e-5 / 5.2e-5. Two test bugs found on the way:
    the kept sets must come from the whole segment (not the 2,048-token slice), and the gradients must be zeroed
    between the two sides. One trap found for any new code path: verl's own forward calls the model with
    `attention_mask=None`, and our custom attention then builds no masks, so the sliding layers lose their 512-token
    window (log-probs off by up to 10.8 nats on a long segment). The test builds the masks as T4 does; any new verl
    path that calls the module directly must pass `gemma_lora.attention_masks`.
  - Test 1's lower layers (2026-11-10): the first run failed the norm bar on side (a) only (0.95% norm gap; upper
    layers 0.008%, lower layers 0-16 the rest). Cause: `kept_head_logp` gathered the hidden states in bf16 and cast
    after, so its backward rounded every kept entry's term to bf16 and summed in bf16; run 9's backward sums in fp32
    and rounds once. On segment 0, dL/dh then differed from run 9's in 42.5% of entries; with the gather in fp32,
    0.37%. On a float64 toy the old order is off the correctly rounded value in ~45% of entries, the new one in 0.12%
    (`test_kept_scorer.py` now checks the bf16 case). Lower layers are also more sensitive to rounding than upper ones:
    run 9's own pass repeated in one process (dL/dh equal bit for bit) moved layer 0's gradient by 0.5%.
  - Test 1 passes with the fp32 gather (2026-11-10, 18 min with test 2, `runs/logs/equivalence_blocke4.log`). Against
    run 9's `venv_a_out` gradients: pass 1 (run 9's step on verl's module) norm gap 3.4e-3, 1 - cos 4.5e-5; side (a)
    (verl's update, run 9's head rounding) 2.2e-3 and 4.4e-5 (was 9.5e-3); pass 1 against (a) 1.2e-3 and 6.2e-5. The
    adapter after (b)'s step is 9.1% of the update away from run 9's (bar 10%, run 9's own repeat 5.6%). Printed, not a
    bar: (b) (T4's fp32 head, with the step) 4.3e-3 and 8.3e-5 against `venv_a_out` (first run 9.2e-3 and 8.2e-5).
    Peak 24.5 GB.
  - Built for the live run (block E review fixes included): `main.py` refuses at launch the settings under which T7
    and T8 would train something other than run 9's step (`check_try_rloo`: a KL term, PPO's clip outside bypass mode,
    more than one pass, another loss aggregation, a token veto); writes each launch's own `config_<UTC>.yaml` and
    `metrics_<UTC>.jsonl` in the run folder (verl's file logger would write under the Ray worker's working directory
    and truncate it at start) and hydra's files in `<run>/hydra`; prunes old launches' checkpoints past
    `max_actor_ckpt_to_keep` (verl counts only the current launch's saves), never the step the tracker names
    (`test_main.py`). T8 skips a step with no token of nonzero advantage (T7's `signal_tokens` 0), as run 9's loop
    does: verl would step and Adam's moments would move every weight (67% of the last step's size on a toy at lr
    2e-5); logged as `verl_ext/skipped_no_signal`. `export.py` turns a checkpoint's LoRA into an adapter folder like
    run 9's `adapter_out`. The model YAMLs start from the agent's own adapter (`${ext.harness.base_agent}/adapters/
    main_lora`). The first smoke run stalled: the sandbox's free-RAM floor could not be met with the trainer and vLLM
    loaded, and the tries waited without end; now the local floor is 8 GB (run 9's gate), a waiting worker logs once a
    minute, and a try that waits `wait_max_s` (1800 s) raises. `sync_1gpu` is listed in `test_serve_setup.py`.
  - First live step (2026-11-10, `runs/logs/blocke_smoke2.log`, 1 task x 8 tries on this GPU and local Docker):
    173.8 s (generation 88.8 s, actor update 75.6 s, weight push 0.75 s), 1 mixed group, 30,622 tokens with signal,
    ppo_kl 4.84e-4, k3 5.6e-4, IS ratio 0.74-1.37, ESS 0.9989, grad norm 0.097, peak 22.4 GB on the GPU, 57.3 GB of
    RAM. The step's exported adapter equals the checkpoint bit for bit. Found: `trajectory_staleness` -1 on every row
    (fixed by H4, the change list); at shutdown Ray killed verl's 8 dataloader workers ("DataLoader worker ... killed
    by signal: Killed", no out-of-memory in the kernel log), so the tasks YAML sets `dataloader_num_workers: 0`.
  - The 3-step run passed (`blocke_sync3`, 2026-11-10 07:38Z to 08:46Z, `runs/logs/blocke_sync3.log`; 8 tasks x 8
    tries per step from the outside pool on this GPU and local Docker; a snapshot from before H4, so staleness reads
    -1). Per step: solved 30, 31, 25 of 64; 8, 7, 7 mixed groups; 376,207, 300,694 and 344,765 tokens with signal;
    step 1,339, 1,249 and 1,480 s (generation 692, 665, 750 s; actor update 639, 582, 729 s; push 0.6 s); grad norm
    0.043, 0.045, 0.045; k3 6-7e-4, ESS 0.999, no IS ratio over the cap; peak 23.1 GB on the GPU. No harness errors,
    one Kaggle-clock cut, no containers left. Checkpoints 1-3 saved. Step 3's exported adapter passes serve parity
    (11 tests, `runs/logs/blocke_after.log`: verl's replica with it pushed and run 9's server reading it from disk give
    8 greedy answers, 1,631 tokens, identical). `python3 training/verl_ext/ref/run_report.py runs/rl/<run>` prints
    these per step from the run's files.
  - Known and left for later (block E review): the L4 harness is left running when the trainer is SIGKILLed; each
    worker's RAM check can over-commit (bounded by the slots); tries that raise are not counted; the deck drops the
    last len % BS tasks, and a pool smaller than BS raises ZeroDivisionError; `critic/score` is per row; MIN_GROUP_SIZE
    is hard-coded; the empty-batch raise is kept, as is verl's `replay_buffer.py:506` raise.

### Phase 5. Async on 2 GPUs

- **Goal:** `colocate_async` and `separate_async` 1+1 run; staleness, filters and metrics are right.
- **Patches:** H2, H4, T10, M1; retire in D1.
- **Test first:** `test_staleness.py` (threshold 5 keeps staleness 4 and drops 5, on verl's replay buffer with fake
  steps); `test_abort_resend.py` (an aborted call stitched from exact ids equals prefix + continuation, and the capture
  stays token-exact); `test_filter_groups.py` (all-pass and all-fail groups never reach the actor).
- **Then:** 3 steps in each async mode.
- **Done when:** the tests pass; the staleness histogram holds only 0-4; per-bucket metrics are logged; the re-prefill
  time after a push is measured and written into section 7.
- **Status 2026-11-10 (block F, done on one GPU):**
  - Built: H2, H4, M1 (section 6 rows). Versions: verl's server starts at version 0 with the push at the trainer's
    init (`on_init_end`, all three modes), and step g pushes version g at its end, so a token sampled for step g's
    batch under the newest policy has staleness (g - 1) - version = 0; sync rows are all 0.
  - CPU tests pass (2026-11-10, after the review fixes: the whole suite 376 passed, 28 GPU tests skipped):
    `test_abort_resend.py` (60), `test_agent_loop_replay.py` (versions per token), `test_proxy.py`,
    `test_agent_loop_harness.py`, `test_advantage.py`, `test_staleness.py` (verl's async buffer: threshold 5 keeps
    staleness 4, drops 5; M1's numbers), `test_filter_groups.py`, `test_actor_wiring.py`.
  - Reviewed by three reviewers (H2, H4, M1; 2026-11-10); fixes in the change list. The review found H2's first
    budget fix wrong: vLLM's budget processor counts down once per engine step, prefill steps included, so a part
    with a smaller budget and a long prompt ended thinking early (budget 64, cut 10 tokens in, 5 prefill steps: 4
    tokens early).
  - `test_abort_resend_gpu.py` passes (2026-11-10, `runs/logs/h2_gpu.log`, 77 s): greedy calls on vLLM's engine with
    the served prefill chunk (2048), its engine process spawned with verl's worker extension as in verl's replica,
    cut inside thinking, after it and at the first token, on a 67-token and a 5,097-token prompt (the part's prefill
    takes 1 and 3 steps). Each call's tokens are the uncut call's; each resent part equals a fresh request of the same
    prefix bit for bit (log-prob gap 0); thinking ends at the uncut call's token. Against the uncut call the
    log-probs after a cut differ by up to 0.19 nats on the long prompt: prefill against decode rounding, the same for
    the fresh request.
  - On one GPU the async mode runs as `topology=colocate_2gpu trainer.n_gpus_per_node=1` with two agent workers
    (`runs/rl/blockf_async3/run.sh`); verl's config checks pass on it. `separate_async` 1+1 needs two GPUs (block G).
  - Paused time counts on two wall clocks: the harness's hang guard (`ext.harness.wall_guard_minutes`, 30) and the
    sandbox's wait for room (`ext.sandbox.wait_max_s`, 1800 s; tries queued behind paused ones wait too). In
    `colocate_async` a try waits through the whole actor update (the smoke run: 75.6 s for 8 tries, so ~10 min for
    64 and ~40 min for 256 on one GPU), so both must cover it; the 3-step run raises them to 60 min and 7200 s. The
    Kaggle clock, which cuts a try, counts tokens and is not affected.
  - Known and left (block F close review): a group trained at step k comes back from checkpoint k as trajectories
    without a prompt key and stays in the queue (one batch per restart; nothing samples it); an empty
    latest_checkpointed_iteration.txt (a kill during its write) stops prune_checkpoints and verl; a partial
    global_step folder from a kill counts among the newest kept; a stale group still running keeps its sandbox slot
    until it ends and is dropped then; under asynchronous scheduling H2's forced end can differ from the uncut call
    when the model closes thinking itself in the budget's last ~3 tokens (vLLM does the same to fresh calls).
  - Async runs on this machine's Docker (2026-11-10). `blockf_async3` (setsid) died at 09:15Z when systemd-oomd
    killed the Claude session's scope under memory pressure (the whole cgroup, the run included); runs are systemd
    user units since. `blockf_async3b` lost both agent workers and a vLLM worker to Ray's memory monitor (async warmup:
    16 groups x 8 = 128 tries in flight, 93 GB RAM) and then hung, logging "running: 16" each minute, which kept the
    watchdog quiet. `blockf_async3c` (64 slots) trained step 1: 128 tries, 47 solved, 22 harness errors, 26 tries
    spanning two versions with 26 calls resent (281,910 re-prefill tokens), staleness all 0 (step 1 is fresh),
    gen 1,154 s, actor update 623 s. At 14:01Z in step 2 vLLM's HTTP server segfaulted (native trace in
    `PyFloat_FromDouble` under uvloop; cause not found, reopen if it repeats); the agent loop then ran 1,168 tries
    that each failed at once on the refused connection, each with a container, until the machine hard-reset at
    14:14Z (journal ends with no shutdown). Fixes: `main.watch_actors` (a DEAD or RESTARTING actor of the job stops
    the run within 30 s; it was not in that run's snapshot), containers on revideo only, and the launch guard above.
    `blockf_async3d` on revideo stopped in its first minutes: the harness does not pull images ("image ... is not
    local; pull it first", `outside.py:158`) and revideo held none of the pool's; every try crashed, and a group
    with no rows stopped verl's filter (T21 now). The pool's 8 images and the resume test's 16 were pulled on
    revideo by hand (195 s; list in `runs/rl/blockf_async3/revideo_pulled.txt`, removed after block F). Image
    prefetch on the Docker host (D1's phase-5 part, run 9's sampler has one) is needed before any run whose pool is
    not pulled ahead, block G's included. `blockf_async3e` reruns the 3 steps.
  - Review of the remote-Docker path, image prefetch, T21 and the guards (3 reviewers, 2026-11-10); fixed:
    images.py (pulls reserve disk for every pull in flight, so they cannot take the host under the tries' floor; a
    worker re-checks an image the other worker may have removed; only "No such image" counts as missing, so a failed
    inspect never records the host's own image as ours; timeouts come back as failed calls; a failed image is not
    pulled again for 30 min; eviction claims each image in the record before removing it; docker calls go through
    the worker's tunnel and disk readings are the slots' shared reading); T22 (32 failed or rowless groups in a row
    stop the run: verl refills failed groups for ever, and a dead engine process or Docker host leaves every actor
    alive); `watch_actors` ignores actors Ray lists DEAD after their handles were dropped (OUT_OF_SCOPE,
    REF_DELETED); the end of a run shuts Ray down before it clears, and a failed clear no longer hides the run's
    error; `clear_run` matches whole try ids (`sandbox.try_label`), not a prefix, and skips empty labels; worker
    warnings reach the run's log (`agent_loop.worker_logs`; none did before); a try during which the worker's ssh
    tunnel dropped or reopened is left out (`infra_tunnel`: a test run cut by the drop parses as failed tests); a
    keeper thread reopens a dead tunnel; revideo's local_ram_free_gb 32 -> 12 (it held blockf_async3e at 11
    tries). Known and left: one worker can admit tries on the other's reading of revideo's RAM, and nothing guards
    the VM's RAM once tries run (20 x up to 4 GB on 31 GB shared): measure per-try RAM there before the long run.
    A lone try left in a group is kept by verl when it has one row and dropped with more (T7 gives it advantage 0
    either way).
  - Second review of those fixes (2026-11-10), fixed: T22's threshold 32 -> 64 (one tunnel drop on EC2 can leave up
    to 200/8 = 25 groups rowless), its seen set pruned to the uids the buffer holds, bad groups seen in the same poll
    as a group with rows stay counted; `try_label` takes 5-digit steps; `watch_actors` also ignores RAY_KILL
    (verl's transfer_queue.close() kills its actors at every run end); main's cleanup survives a late
    KeyboardInterrupt; the tunnel keeper stops for good at exit only, ssh gets ConnectTimeout=20.
  - Results (2026-11-10, colocate_async on one RTX 5090, containers on revideo, 8 tasks x 8 tries a step):
    `blockf_async3e` ran 3 steps clean: 0 harness errors, 0 containers left on revideo. Step 1: 136 tries started,
    55 solved, 10 tries spanning two versions with 6 calls resent (41,097 re-prefill tokens); step 2: 64 trained, 23
    solved, 2 spanning, 1 resent (12,687 tokens). Staleness held 0-1: tokens from the previous version were 20.7% of
    step 2's batch and 12.8% of step 3's, with k3 0.000604 / 0.000598 and ESS 0.99879 / 0.99881 against 0.000599 /
    0.000620 and 0.99882 / 0.99878 for current-version tokens (one LoRA update moves the policy less than the
    trainer-vLLM numeric gap). Step times 1,686 / 2,176 / 3,033 s (generation 949 / 1,394 / 2,244, actor update
    734 / 781 / 786): generation was held at 11 tries by the old local RAM floor (32 GB). Live resume
    (`test_resume.py -k live`, 27 min): killed 20 s after checkpoint 1 with 10 containers running; the relaunch
    trained step 2 on the next deck task with 1 in-flight group restored, and left no container. `separate_async`
    1+1 needs two GPUs and moves to block G. Phase 5 is done on one GPU.
  - Caveat for phase 6: when a hybrid replica of `separate_async` switches to training, verl aborts its calls with
    `reject_request=True` (`_rejecting`), so verl's own calls are turned away and go to another replica; ours wait at
    the gate, so a try pinned to a hybrid replica waits until that replica serves again.

### Phase 6. External Docker and 4 GPUs

- **Goal:** Docker on our EC2 host; the 2+2 layout on a 4-GPU box; the long-run topology chosen from numbers.
- **Test first:** `test_sandbox_host.py`: slots are respected; the RAM and disk gates stop launches; the tunnel
  reopens after a drop; cleanup leaves no containers of this run and touches nothing else.
- **Measure:** rollout and train minutes per step at 1, 2 and 4 GPUs; the trainer's RAM reserve.
- **Done when:** a 3-step `separate_2p2` run with Docker on the EC2 host; cleanup by run label leaves no containers; measured
  times replace the estimates in 4.1.
- **Needs:** a rented 4-GPU box and the EC2 Docker host (both pre-approved 2026-11-09; price stated when renting).
- **Status 2026-11-10 (block G):** one rented Vast box (4x RTX 5090, 384 vCPU, 1 TB RAM, Taiwan, $2.92/h; the
  first rent, a $2.24/h box, failed with a host Docker error and was destroyed), task containers on revideo (the
  user's choice for block G, reversing EC2), reached over an ssh key added to revideo for this run only.
  - Setup is one script: `training/verl_ext/env/vast_setup.sh <user@host> <port>` (code, harness env, envs/verl, the
    sandbox hook, the E4B weights and the start adapter from this machine, the outside rows, a static docker client,
    the revideo socket check). The first `blockg_s4` launch had no sandbox hook (`kits/swe-agent/sandbox/setup.py`
    is gitignored and built by `build_hook.py`): every try exited at once with `harness_exit` 0 and no container.
    The script now builds it, and `agent_loop.check_harness` refuses to start without it.
  - `blockg_s4` (`sync_4gpu`, 3 steps): 0 harness errors, 0 containers left. Tries 80 / 64 / 80, solved 37 / 32 /
    29; k3 0.0006 and ESS 0.9988-0.9989 every step (all tokens current, as sync must be).
  - `blockg_2p2` (`separate_2p2`, 3 steps) first stopped at the first push: verl's disaggregated push sends every
    weight (W1 refused it). Patch W3 (section 6) sends the LoRA alone; two live fixes followed: the config goes to
    vLLM as a dict (`PEFTHelper.from_dict`; the naive push sends `peft_config.to_dict()`), and the merge flag is read
    from the engine's model config (a trainer-only `DetachActorWorker` has no `peft_merge`). Then 3 steps clean: 0
    harness errors, 0 containers left (8 in-flight tries of the last step removed at the end). Tries 128 / 80 / 64,
    solved 54 / 38 / 24; step 2 had 15 tries spanning two versions, 8 calls resent (63,649 re-prefill tokens).
    Tokens one version old were 72.7% of step 2's batch and 82.5% of step 3's, k3 0.0006 / 0.0007 and ESS 0.9989 /
    0.9987, against 0.0005 / 0.0006 for current tokens.
  - The push is real (`blockg_2p2_lr`, 2026-11-10): the start adapter is all zeros (lora_B max 0.0) and one step at
    lr 2e-5 moves the policy less than the trainer-vLLM gap, so k3 cannot tell a pushed adapter from a stale one.
    With lr 2e-3 (100x), step 1 (zero adapter) solved 56 of 136 tries; every step-2 try sampled after the push of
    version 1 broke: 224 tries, 0 solved, 153 at the Kaggle clock cut, 8.1M tokens. vLLM served the pushed LoRA.
  - Stopping a run: a SIGTERM to the watchdog used to kill it alone (the job ran on, no marker). Now it stops the
  job's process group with SIGINT, then SIGTERM after 120 s, then SIGKILL, and touches the marker. SIGINT first,
  because Ray's crash handler in the driver takes SIGTERM and dies without main's finally (`blockg_sigterm`: 20
  containers left on revideo); and the watchdog gives its job SIGINT back, as a job started under `nohup ... &` from
  a script inherits it ignored (the second try: 18 left). Leftovers of all three were removed by run label. Test:
  `test_main.py` (watchdog started with SIGINT ignored); live, the third try stopped in 60 s and its own clear
  removed all 20 containers ("verl_ext: at the end: 0 harness(es) killed, 20 container(s) removed").
  - revideo held up: spot reads during the runs showed 14-20 of our containers at ~2 GB used of 31 GB (most tries
    sit idle waiting for the model), so `try_ram_gb: 1.0` is generous; not measured under a full test load.
  - Not run in block G: `sync_2gpu`, `colocate_2gpu` and `separate_1p1` on GPU pairs, trainer sharded vs replicated.
    Reopen if the long run's box has 2 GPUs. Resume on the box ran live in the long run (phase 7, 2026-11-11).
  - `test_memory_at_max_train_tokens` passed on this machine's RTX 5090 on 2026-11-11, with the desktop down to
    590 MiB (31,385 MiB free): verl's actor peaks at 30.25 GB allocated and 31.29 GB reserved at the 28,672-token
    row (our trainer: 29.97 / 30.56), 0.01 GB to spare (runs/logs/memtest_max_tokens_20261111.log). A one-GPU
    run, so no NCCL weight sync was on; a trainer GPU in `separate_2p2` also holds the sync's buffers. Block G's
    runs set max_train_tokens 28,672 and none ran out of memory (no row at the cap was checked for); if the long
    run does, cap rows lower.
  - For the long run (the user's go): `separate_2p2`, ~12-14 min a step at 8 x 8 tries on this box (~$0.65 a step);
    more revideo slots or tries per step move the generation side, more trainer GPUs the update side.

### Phase 7. Resume, evals, the long run

- **Test first:** `test_resume.py`: kill the driver mid-step and restart with `resume_mode: auto`: same step counter
  and deck position, optimizer state restored (sha256), no group trained twice.
- **Evals:** test_v4 on saved adapters, loaded at startup as on Kaggle, outside the training run.
- **Done when:** resume passes; an eval of a saved adapter matches the startup-LoRA path; the long run starts on the
  user's go.
- **Long run `e4b_long1` (user's go 2026-11-11, in progress):** started 2026-11-11 05:03Z on a rented 4x RTX 5090 Vast
  box (instance 60158454, $2.30/h), Docker on revideo (20 slots). `separate_2p2`, config `e4b_async_v1` + recipe
  `sc_tis` (try_rloo, n=8, temperature 0.7, lr 2e-5, no KL, token TIS 2.0, filter_groups on solved), 8 groups x 8
  tries a step, 60 steps asked, pool `outside_train_v3_v1_l12` (train_v3 difficulty 1-2), start adapter
  `agents/rl_start_e4b_pe05`. Reward 1 if resolved inside the 330 s Kaggle clock; nudge_mode turn (-0.5 on the
  answer text of each nudge-drawing reply before the first submit_patch). Copies land in `runs/rl/e4b_long1_box/`
  every 20 min (`runs/rl/longrun/minder.sh`), which stops the run at $3 of credit and destroys the box after.
  - First 4 steps (metrics_20261111T050352Z.jsonl): step time 3,560 / 3,158 / 2,521 / 2,177 s (generation 3,032 /
    2,399 / 1,870 / 1,641 s); score mean on the trained groups 0.39 / 0.26 / 0.45 / 0.27; response length mean
    5,284 / 5,741 / 4,947 / 4,563 tokens; evicted 14 / 9 / 9 / 6; tokens from the previous policy 0 / 23 / 18 / 46%.
    Step 1 needed 240 tries to fill 8 mixed groups. Generation is GPU-bound (rollout GPUs at 90-100%, revideo ~10
    containers, load ~3).
  - Step time is 3-5x phase 6's ~12-14 min estimate: that estimate came from 3-step runs that did not have to search
    the pool for mixed groups (most d1-d2 tasks are all-pass or all-fail for this policy). At $2.30/h the credit on
    hand covers ~15-20 steps, not 60.
  - Steps 1-7 (2026-11-11 10:50Z): step time 3,560 / 3,158 / 2,521 / 2,177 / 2,526 / 1,549 / 2,052 s, of which the
    trainer's update is 516-750 s; the rest is the wait for the batch. Staleness: only lag 0 and 1 occur (limit 5),
    lag 1 is 18-46% of a step's tokens, ESS 0.999 and TIS cap share 0.0 on every step. A 90 s GPU sample: all four
    at 92-95% (trainers 350-400 W, vLLM 230-260 W); over a step the trainer GPUs work ~10 of ~34 min. The vLLM GPUs
    generate without pause, so a higher staleness limit would not shorten a step: generation is the bottleneck.
  - Why generation takes long: of the first 149 tasks with 8 scored tries, difficulty 1 came back mixed 64% (43/67;
    all-fail 17, all-pass 7) and difficulty 2 32% (26/82; all-fail 55, all-pass 1). Next run's pool:
    `training/verl_ext/pools/outside_train_v3_d1.txt` (`training/verl_ext/make_pool.py`: the l12 pool's difficulty 1
    tasks minus those this run found uniform; 2,183 tasks on 2026-11-11, rebuilt when the run ends), passed by
    `POOL=` to the launch. Expected: ~12.5 tasks dealt per 8 mixed groups instead of ~17.
  - Stop and resume after step 11 (2026-11-11): a pool-switch job started in error (the user had kept the pool as is)
    stopped the run at 13:40Z, right after step 11's checkpoint; the job was cancelled before it relaunched. The run
    was resumed at 13:43Z on the same pool (`RESUME=1`, verl `resume_mode: auto`): rank 0 and 1 loaded the step-11
    LoRA, optimizer, rng and lr scheduler, and the TransferQueue state; step 12 took 2,313 s with the restart in it.
    Lost: step 12's in-flight tries (72 try folders from before the stop). This is the first resume on the box.
  - Test probes (user, 2026-11-11): `runs/rl/longrun/probe.sh` scores steps 10, 20, 30, 40, 50 on test_v4 (200 tasks
    x 2 tries, Kaggle clock, `agents/rl_start_e4b_pe05`, model on this machine's 5090, sandboxes on revideo, 32 at
    once); step 60 is `after.sh`. Monitor only, no checkpoint is picked by them. Comparator: sub09 = step 0, 80/400.
    Speed: 34 tries in the first 40 min, so ~8 h a probe at 32 at once.
  - Step 10 probe (2026-11-11T16:05Z, 3 h): the 162 outside tries all ended "image ... is not local": revideo holds
    none of the 81 outside test images and the eval does not pull (the run's image manager does, for train tasks
    only). Kaggle half, 119 tasks x 2: step 10 43/238 (18.1%) vs sub09 55/236 (23.3%, runs/rl/pe_05_gate); paired
    per task, delta -5.0 pts, 90% CI [-8.8, -1.3], P(step 10 > sub09) = 0.01, 8 tasks better, 18 worse. Same gap
    without the clock (resolved at any time 18.1% vs 23.1%); tries run longer (mean 148 vs 120 Kaggle-s, 17.8 vs 15.3
    tool calls). The run trains on outside tasks only (kaggle_frac 0). Monitor only; the run continues as agreed.
  - Outside half (user, 2026-11-11: pull the images now, finish step 10's outside test): the 81 images are 132 GB
    compressed and revideo keeps >= 150 GB free (235 GB free with the run's images there), so
    `runs/rl/longrun/outside_eval.py` runs them in 7 chunks of <= 20 GB compressed: wait for free disk >= 175 GB +
    1.5-3x the chunk, pull its images, run its tries with the eval's own rollout, remove the images it pulled (never
    one that was there before). First chunk: 15 images in 2 min, 26 GB on disk (x1.5). Each probe and after.sh now run
    the Kaggle part (eval.sh, OIDS=) then the outside part (`<name>_out`); sub09's halves: 55/236 Kaggle, 25/164 outside.
  - Step 10 outside half (2026-11-11T18:33Z, 2 h, 0 pulls failed, 0 excluded, every pulled image removed): 23/162
    (14.2%) vs sub09 25/164 (15.4% per task); paired delta -1.2 pts, 90% CI [-6.8, +4.3], 10 tasks better, 11 worse.
    Both halves, 200 tasks: step 10 66/400 (16.5%) vs sub09 80/400 (20.0%); paired delta -3.5 pts, 90% CI [-6.8, -0.3],
    P(step 10 > sub09) = 0.03. The drop is on the Kaggle repos (-5.0); the outside tasks, the kind the run trains on,
    are level.
  - Step 20 probe (2026-11-12T00:2xZ, Kaggle 3 h + outside 2 h, 0 excluded, every pulled image removed): Kaggle 45/238
    (18.9%), outside 28/162 (17.3%), both 73/400 (18.2%). Paired vs sub09: Kaggle -4.2 pts [-8.4, +0.0], outside
    +1.9 [-3.7, +7.4], both -1.8 [-5.0, +1.5], P(step 20 > sub09) = 0.18. Paired vs step 10: both +1.8 [-1.8, +5.5],
    P = 0.78 (outside +3.1, Kaggle +0.8). Kaggle repos still below step 0; outside tasks drifting up, within noise.
  - Step 30 probe (2026-11-12T04:18-08:43Z, Kaggle 2.6 h + outside 1.8 h, 0 excluded, 0 pulls failed, every pulled
    image removed): Kaggle 53/238 (22.3%), outside 26/162 (16.0%), both 79/400 (19.8%). Paired vs sub09: Kaggle -0.8
    pts [-5.0, +3.4], outside +0.6 [-4.3, +6.2], both -0.2 [-3.5, +3.0], P(step 30 > sub09) = 0.42, 22 tasks better,
    23 worse. Paired vs step 10: Kaggle +4.2 [+0.4, +8.0] P 0.95 (19 better, 9 worse), outside +1.9 [-3.1, +7.4],
    both +3.2 [+0.0, +6.5] P 0.95. The Kaggle-repo dip of steps 10-20 has closed; step 30 is level with step 0.
  - Step 40 probe (2026-11-12T13:08-17:39Z, Kaggle 2.6 h + outside 1.9 h, 0 excluded, 0 pulls failed, all 81 pulled
    images removed): Kaggle 48/238 (20.2%), outside 31/162 (19.1%), both 79/400 (19.8%). Paired vs sub09: Kaggle -2.9
    pts [-6.3, +0.8] P 0.08, outside +3.7 [-2.5, +10.5] P 0.81, both -0.2 [-3.5, +3.2] P 0.42 (23 tasks better, 29
    worse). Vs step 30: Kaggle -2.1 [-5.0, +0.8], outside +3.1 [-2.5, +8.6], both +0.0 [-3.0, +3.0]. Vs step 10: both
    +3.2 [+0.0, +6.8] P 0.94. Totals level with step 0 for a second probe; the outside tasks (the kind the run trains
    on) lead, the Kaggle repos trail, both within noise. Step 40 needed 280 tries to fill its mixed groups (~2 h; a
    typical step ~130 tries, 30-45 min).
  - Nudges and the thinking cap over the training tries (steps 1-60, 7,875 scored tries; rows 31-60 added 2026-11-13; thinking penalty = outcome
    minus training reward from each try's rows.json, forced closes = its `forced_masked`, nudges = the trace's
    continuation-nudge events, before and after the first submit_patch):

    | steps | tries | solved | tries with a thinking penalty | tries with a forced close | tries nudged | nudges / try |
    |---|---|---|---|---|---|---|
    | 1-5 | 768 | 23% | 7.0% | 2.6% | 7.2% | 0.10 |
    | 6-10 | 644 | 28% | 5.3% | 1.9% | 13.0% | 0.29 |
    | 11-15 | 733 | 26% | 8.1% | 3.6% | 27.0% | 0.57 |
    | 16-20 | 484 | 33% | 4.3% | 1.7% | 28.5% | 0.55 |
    | 21-24 | 504 | 30% | 2.0% | 0.6% | 24.0% | 0.40 |
    | 25-30 | 847 | 30% | 2.6% | 0.8% | 5.3% | 0.06 |
    | 31-35 | 538 | 29% | 3.0% | 1.9% | 3.4% | 0.04 |
    | 36-40 | 838 | 22% | 0.7% | 0.1% | 1.9% | 0.02 |
    | 41-45 | 590 | 32% | 1.0% | 0.7% | 3.4% | 0.04 |
    | 46-50 | 636 | 29% | 0.6% | 0.3% | 3.1% | 0.05 |
    | 51-56 | 747 | 29% | 1.1% | 0.5% | 2.8% | 0.03 |
    | 57-60 | 514 | 25% | 1.4% | 0.4% | 3.9% | 0.05 |

    Nudges rose to 40% of tries at step 14 and fell to ~2% by steps 29-30 (the trainer's floored-token count: up to
    7,084 at step 9, 0 on 11 of steps 17-30). Thinking-cap hits stay low. The run uses run 9's cap (0.2 at 4,096,
    ramp from 3,280, try max 0.5), not v9h's harsher one (0.3, ramp from 2,048, try max 0.6: forced-close tries
    34.9% -> 11.9% and clock cuts 34 -> 5 on test, solve rate flat); v9h's values are an option for the next run,
    on the user's go.
  - Slow copy link (2026-11-12 from ~19:45Z): rsync from the box to this machine fell to ~17-25 KB/s (route RTT
    ~310-326 ms across the China border), while each end alone was fast (box -> Cloudflare R2 ~7 MB/s, R2 -> here
    ~10 MB/s). A 0.6 GB actor checkpoint would take ~8 h by rsync. Fix without touching the run:
    `runs/rl/longrun/relay.sh` sends checkpoints and try folders through R2. The box tars an item (the actor without
    its optimizer state, ~0.6 GB, `fsdp_config.json` last so the probe sees a whole actor), uploads it with a
    presigned PUT URL made on this machine (the box never holds the R2 keys), and this machine downloads it, checks
    sha256, unpacks it with mtimes kept (so rsync skips those files) and deletes both copies. The minder relays each
    new actor and the finished tries folders every round, and the log plus the last 3 steps' tries at the end.
    Actors 49-53 came this way (step 52: saved on the box 22:32Z, here and checked 22:41Z).
  - Step 50 probe (2026-11-12T20:54Z-2026-11-13T01:29Z, Kaggle 2.7 h + outside 1.8 h, 0 excluded, 0 pulls failed,
    all 81 pulled images removed): Kaggle 41/238 (17.2%), outside 23/162 (14.2%), both 64/400 (16.0%), the lowest
    since step 10. Paired vs sub09: Kaggle -5.9 pts [-10.1, -1.7] P 0.01 (8 tasks better, 20 worse), outside -1.2
    [-6.2, +3.1], both -4.0 [-7.2, -1.0] P(step 50 > sub09) = 0.01. Vs step 40: both -3.8 [-7.2, -0.5] P 0.02
    (outside -4.9, Kaggle -2.9). Vs step 30: both -3.8 [-7.0, -0.5] P 0.02. Vs step 10: both -0.5 [-3.5, +2.5].
    Not the clock alone: resolved at any time equals resolved in clock (41 Kaggle, 23 outside). What moved is how
    long the tries run. Test tries per probe:

    | probe | tool calls / try (Kaggle, outside) | mean Kaggle-s (Kaggle, outside) | clock cuts (Kaggle, outside) |
    |---|---|---|---|
    | sub09 | 15.3, 15.0 | 120, 121 | 8, 2 |
    | step 30 | 22.9, - | 152, - | 25, - |
    | step 40 | 27.2, 25.2 | 161, 150 | 26, 12 |
    | step 50 | 27.8, 29.4 | 155, 170 | 25, 19 |

    The training tries do not show the drop: solved (in clock) per 5 steps 23 / 28 / 27 / 32 / 32 / 28 / 29 / 22 /
    32 / 28% (steps 1-50; 29% on steps 51-54), clock cuts 3-8%, tool calls 15.5 -> 25.0 a try. So the policy learned
    to take more tool calls; on the train pool (difficulty 1-2) that costs little, on the test tasks it costs solves
    and clock cuts. Monitor only: the run continues unchanged to step 60 as agreed; the final adapter gets the same
    test (after.sh). Six bare "Traceback (most recent call last):" lines in the outside log's first chunk, with no
    body; every try was scored.
  - Step 60, the final adapter (after.sh, on this machine, 2026-11-13T06:10Z-11:22Z, Kaggle 2.7 h + outside 2.5 h, 0
    excluded, 0 pulls failed, all 81 pulled images removed, 0 sandboxes left on revideo). A first try at 64
    sandboxes at once stalled (the repo uploads through the one ssh tunnel never finished, GPU idle 20 min); it was
    stopped, cleaned by label and rerun at 32 (`runs/rl/test_v4_e4b_long1_stalled64/` holds the stalled copy).
    Kaggle 44/238 (18.5%), outside 30/162 (18.5%), both 74/400 (18.5%); sub09 80/400. Paired vs sub09: Kaggle -4.6
    pts [-8.8, -0.8] P 0.02 (8 tasks better, 18 worse), outside +3.1 [-1.9, +8.0] P 0.83, both -1.5 [-4.5, +1.5] P
    0.20. Vs step 50: both +2.5 [-0.2, +5.5] P 0.92 (Kaggle +1.3, outside +4.3). Vs step 40: both -1.2; vs step 30:
    both -1.2. Test tries: tool calls 30.4 / 30.6 a try (Kaggle / outside), mean Kaggle-s 159 / 162, clock cuts 28 /
    12; resolved at any time equals resolved in clock again. Reading: no checkpoint of the run beats sub09 on the
    Kaggle tasks; sub09 stays the E4B submission. Six bare Traceback lines again in the outside log, every try
    scored. (90% intervals, 5,000 paired bootstraps over tasks.)
  - Checks from published RL-debugging guidance (2026-11-13; sources: verl rollout-correction docs, DAPO, DeepSWE,
    ScaleRL, Arctic-SWE, Hugging Face TITO), on this run's metrics and tries through step 58:
    - Trainer/vLLM mismatch and staleness: rollout_corr kl ~0.0004-0.001 a step (verl: look if > 0.1), ESS 0.999
      (verl: warn below 0.3-0.5), lag 0-1, TIS cap share 0; grad norm flat 0.04-0.06. Nothing to fix here.
    - Token-in token-out: rows are built from vLLM's returned prompt and sampled ids (proxy.py), a segment breaks
      where the re-rendered template stops extending what was sampled (Gemma drops past thinking), and the join
      tokens are masked (risk 14). Already covered.
    - Not logged: policy entropy (the usual early sign of collapse). Next run: log it.
    - Turns per try 40 -> 62 (5-step means, steps 1-5 vs 56-58), tool calls 15.5 -> 25 on train tries and 28 on
      the step-50 test: the length drift the sources warn about, and the step-50 test drop. Options for the next
      run, on the user's go: a cost per tool call past a budget, or a turn budget that opens up over training; a
      pool nearer test difficulty; pick or stop by the probes.
    - Weak tests: of 2,072 solved train tries (511 tasks), 0 have an empty patch, 0 touch only test files, 0 are
      under 200 chars. 563 of the 934 dealt tasks check a single FAIL_TO_PASS test, and they solve most (31% vs
      24 / 20 / 17% for 2-3 / 4-10 / >10 tests): either easier tasks or weaker checks (Arctic-SWE found ~1/3 of
      SWE tasks accept a wrong patch). Not separable from these logs; a held-out-test recheck would tell.
  - What the extra tool calls are (2026-11-13, traces of the test probes, 400 tries each, both halves; per try):

    | probe | tool calls | read_file | run_command (of which grep) | edit_file | first edit at call | calls after it | tool errors | repeated calls | thinking chars |
    |---|---|---|---|---|---|---|---|---|---|
    | sub09 | 16.5 | 6.9 | 5.0 (1.9) | 3.3 | 7.8 | 8.8 | 2.7 | 1.3 | 24,324 |
    | step 30 | 24.7 | 11.1 | 9.2 | 3.1 | 12.9 | 11.7 | 3.7 | 2.2 | 22,534 |
    | step 40 | 28.1 | 12.5 | 10.7 | 3.3 | 14.1 | 13.8 | 4.3 | 3.5 | 19,856 |
    | step 50 | 29.9 | 13.7 | 11.2 (6.3) | 3.7 | 14.9 | 14.7 | 4.7 | 4.2 | 18,636 |

    The growth is searching and reading (grep 1.9 -> 6.3 a try, read_file x2), not editing (3.3 -> 3.7) and barely
    test runs (0.8 -> 1.5). The first edit comes twice as late (call 7.8 -> 14.9), the same call repeated 3x as
    often, thinking a quarter shorter. Solved tries 11.6 -> 19.4 calls, unsolved 17.7 -> 31.9. Tries ended by the
    clock: 10 -> 32.

## 10. Open questions (recommended default first)

1. **If verl cannot run on vLLM 0.19.1 (phase 0):** (ii) our own loop with verl's loss functions: the first version's
   design (a queue directory, an adapter directory, vLLM runtime LoRA loading, no Ray, multi-box by rsync), keeping
   serving identical to Kaggle. Or (i): move rollouts and the Kaggle notebook to vLLM 0.29, which needs a new Kaggle
   wheelhouse and a re-check of Kaggle scores. User's call; (ii) is recommended because of serve like prod.
2. **K for the kept set:** 65, unless phase 2 shows a throughput cost above ~5%; then 20 with verl's auto mode.
   Phase 2 (2026-11-09, run 9's server): with patch V5, 65 costs at most 2.7%; without it 45.5-52.8%, and K = 20
   already 19.0-25.7% (2.2). So 65, with V5.
3. **TIS cap:** 2.0 (verl's default) to start; revisit from the phase 5 per-bucket metrics.
4. **Staleness strategy:** `drop`; `wait` if the length bias (risk 3) shows.
5. **Hardware for the long run:** chosen from the phase 6 measurements; price quote before renting.
6. **Trainer box + rollout box on different machines:** deferred (4.3).
7. **Docker for the sandboxes when the GPU box cannot run it** (2026-11-15, e4b_m2). A Vast GPU rental is itself an
   unprivileged container: no Docker daemon, and `unshare -U`/`unshare -m` are refused, so rootless Docker/Podman,
   Apptainer, enroot and SWE-MiniSandbox (arXiv 2602.11210, mount namespaces + chroot) do not work there. `chroot` and
   ptrace do (tested on box 60670128), so udocker/PRoot could run the task images on the box, but there is no overlay
   or `/dev/fuse` for copy-on-write: each try needs its own image copy (median image 2.37 GB, p90 4.27 GB on the Docker
   VM) or a shared read-only image where `pip install` fails, unlike the Kaggle Docker scorer. Not pursued.
   A command server on the Docker host (SWE-ReX style, one request per command): not pursued (user, 2026-11-15).
   **Default for the next run (user, 2026-11-15): GPU box and Docker host in the same region, or a Vast full-VM GPU
   box with Docker on it.** e4b_m2 paired a California box with a Quebec VM; the link fell to 255-400 ms round trip and
   about 2 MB/s and was part of the step-26 stop (T22, 05:04Z).
