<!-- docs/distillation_research.md contract
WHAT: how industry distills from open models, and which routes fit us. Research snapshot 2026-11-02 from five parallel
web-research agents (SWE trajectories, OPD/logit methods, lab recipes, licences + rules, teacher cost). Update in place;
numbers are the sources' own claims unless marked "ours" or "estimate". Not legal advice.
-->
# Distillation from open models: what industry does and what fits us (2026-11-02)

## The short answer

There are three ways to distill, and two of them fit us:

1. **On-policy distillation (OPD) from Gemma 4 31B.** This is the best fit. The student runs the task itself, and the 31B
   scores each token the student wrote. That score becomes an extra reward inside our GRPO loop. It works because
   Gemma models all share one tokenizer.
2. **SFT on recorded runs from an open teacher.** This also fits. Either download existing datasets (CC-BY) or record a
   teacher solving our outside tasks inside our own 8-tool setup.
3. **Logit distillation from a different model family** (Qwen, DeepSeek, GLM, ...). This does not fit. Gemma's
   262K-token vocabulary overlaps too little with theirs, so in practice it turns back into plain SFT on their text.

**Why OPD is worth trying:**
- On our tasks the gap is large. The 31B + adapter solves 49% of the 123 tasks, E4B 15%, E2B 6%
  (ours, `bench_report.md`).
- Qwen3-8B: OPD reached 74.4 AIME vs 67.6 for RL, at about 1/10 of the GPU hours.
- Orchard, a SWE agent task: GRPO + OPD 69.3% vs base 61.4% vs OPD alone 65–66%.

## 1. What labs do (measured by the sources)

| recipe | what it is | headline |
|---|---|---|
| Qwen3 small models (2505.09388) | SFT on teacher text, then **on-policy** logit KL to Qwen3-32B/235B | 8B: OPD 74.4 AIME / 60.3 LCB in 1,800 GPU-h vs RL 67.6 / 52.9 in 17,920 GPU-h |
| Thinking Machines OPD blog (2025-10) | student samples, teacher scores each token, reverse KL as advantage | SFT 60% → 70% AIME in ~150 steps; LoRA gap to full FT 13% → 6% |
| Gemma 2 / 3 (Google) | logit distillation in pretraining (top-256 logits per token), then distill + RL in post-training | 2B: 67.7 distilled vs 60.3 from scratch. The Gemma 4 report gives no distillation details |
| DeepSeek-R1-Distill, OpenThoughts, OpenCodeReasoning | SFT only on teacher reasoning text | big LCB gains at 7B; RL on top adds +5–8 |
| Orchard (2605.15040) | OPD on SWE-bench with mini-swe-agent, Qwen3.5-35B-A3B student, 397B teacher | base 61.4 → OPD 65–66 → GRPO+OPD **69.3** |
| ATOD (2606.27814) | OPD weight high early, RL weight annealed up | +4.2 over OPD alone, +23.6 over GRPO alone (ALFWorld/WebShop/Search) |
| MOPD (2606.30406) | after RL, offline imitation vs OPD | imitation closes 65% of the gap to the teacher, OPD ~95% |

## 2. SWE trajectory datasets we could use

| dataset | size | teacher / scaffold | licence | note |
|---|---|---|---|---|
| `nebius/SWE-rebench-openhands-trajectories` | 67k runs, 32k resolved | Qwen3-Coder-480B / OpenHands | CC-BY-4.0 | same SWE-rebench tasks and images we use; has a resolved flag and failed runs |
| `nvidia/Open-SWE-Traces` | 207k, thinking + non-thinking | MiniMax-M2.5, Qwen3.5-122B / OpenHands, SWE-agent | CC-BY-4.0 | keeping filtered failed runs beat resolved-only (58.1 vs 55.3) |
| `nvidia/Nemotron-SFT-SWE-v3` | 238k | several scaffolds incl. mini-swe-agent | CC-BY-4.0 | teacher not named |
| `AweAI-Team/Scale-SWE` | 71k trajectories | DeepSeek-V3.2 | — | 30B-A3B student 22% → 64% |
| `SWE-bench/SWE-smith-trajectories` | 5k | **Claude 3.7** | MIT | **avoid**: made with a closed API whose terms ban training competing models |
| `SWE-Gym/OpenHands-Sampled-Trajectories` | — | **gpt-4o** | none stated | **avoid** |

Measured results under 10B:
- Qwen3-4B: SFT 33.6 → shortest-path SFT 37.8 → RL 38.9 (SWE-TRACE, 2604.14820).
- 7B: 36–53% across SWE-Star and SWE-Zero2Hero.
- 8B: 42–43% across SWE-Lego and SWE-Fuse.
- No measured SWE distillation result at 1–3B was found.

## 3. Recipe lessons the sources agree on

- **Keep filtered failed runs, don't keep only resolved ones.** Drop the junk: runs that hit the turn cap, empty
  patches, edits to tests, malformed tool calls, and runs that read the fix from git history. Three studies found
  +3 to +7 points from this.
- **Cap repeats at 2–3 runs per task.** More distinct repos and tasks beats more repeats of the same task.
- **Small students need short traces.**
  - Under ~3B they degrade into repetition on long chains of thought (the "learnability gap", 2502.12143).
  - Mixing long and short traces 1:4 helped Qwen2.5-3B by more than 8 points.
  - Shortest-path pruning cut tokens 22% *and* raised scores.
- **Thinking mode loses to non-thinking on SWE.** 61.7 vs 59.3 (Open-SWE-Traces), even though thinking used fewer
  turns. Our Kaggle clock (output tokens/32 + ~2 s per call) adds a second reason to prefer non-thinking traces.
- **Scaffold mismatch costs points.** Recording the teacher inside our own 8 tools avoids it. Downloaded OpenHands runs
  need their tool calls remapped to ours.
- **Bigger teacher isn't always better.** QwQ-32B beat R1 as a teacher. A 30B teacher was as good as a 235B one for
  a 4B student.
- **Watch for git hacking.** Strip future history from the sandbox and scan trajectories for it.

## 4. Rules and licences

- **Kaggle allows distillation.** Host answer in forum #742807 (2026-09-29): models may be used "in accordance with their
  model license terms". Rules §6.b: outside data and models must be "reasonably accessible to all", at minimal cost.
- **Open question, forum #746251, no reply yet:** sending the 129 *competition* tasks to an outside API may break
  rule 4.b ("not transmit the Competition Data"). **Keep competition tasks off outside APIs.** Using our outside
  tasks (SWE-rebench, Scale-SWE) avoids the question.
- **Safe teachers** (permissive licence, outputs unrestricted): Qwen Apache-2.0 models, DeepSeek (MIT), GLM-4.7/5/5.1
  (MIT), gpt-oss (Apache), Devstral Small 2 (Apache), Nemotron, and Gemma 4 itself (Apache-2.0).
- **Fine in practice:** Kimi K2.x and MiniMax M2. Their attribution clauses only apply above 100M users.
- **Avoid:**
  - Llama-generated data: the trained model's name must start with "Llama".
  - MiniMax M2.7: non-commercial licence.
  - Anything made with Claude, GPT or Gemini.
- **Log every teacher, dataset and licence per adapter.** Rules §8 requires a reproducible write-up if we win.

## 5. Teacher choice and cost (estimates, verify before spending)

The cost agent read live prices from OpenRouter and the vendor docs on 2026-11-02. The newest model names and scores
are vendor claims we haven't checked, and some licence labels differ between agents (GLM-5.3 shows as "other" on HF).
**Re-check a model's licence and price before using it.**

Job assumed: 5,000 tasks × 4 attempts × 30 turns × ~40k context. That is ~13B input tokens, ~85% of them cache hits.

| teacher | why | estimated cost |
|---|---|---|
| DeepSeek-V4.1-Flash (MIT) | best reported open DeepSWE score (77.0), non-thinking mode, very cheap cached input | ~$220–440 (thinking off) |
| Qwen3.8-27B (Apache-2.0) | dense, closest in size to our students, fits one H200 | ~$1.1k API, ~$400–900 self-hosted |
| MiniMax-M3.1-Flash / MiMo-V2.6-Flash (MIT) | second model family, for data diversity | ~$360–830 |
| Gemma 4 31B (ours) | same tokenizer, no format conversion, the only teacher that allows OPD | GPU time only |

Notes:
- **API vs GPUs:** for the big MoE teachers an API is cheaper than renting 8×B200 (~$2.5–4k).
- **The real bottleneck is our Docker host, not the model.** 128 containers at ~10 min per run is ~26 h for 20k runs.
- **Pin providers.** Pin the provider and quantization (fp8/bf16, no fallbacks), validate every tool call against our
  schemas, and re-render turns into the Gemma template.

## 6. What this means for us (proposed, not started)

1. **OPD inside the RL loop (cheapest test).**
   - Score each finished E2B/E4B rollout with the 31B: one prefill over the token IDs, logprobs for student tokens only.
   - Add λ·(log p_teacher − log p_student) to the GRPO advantage, with λ annealed down. Mask tool-output tokens.
   - Hardware: the 31B is ~62 GB in bf16, so it needs its own rented GPU. It doesn't fit beside the student on the
     32 GB 5090 unless quantized, which would slightly shift the targets.
2. **Record teacher runs on our outside tasks** in our scaffold, using the clean judge+gold pool: V2 145 and Scale-SWE
   118 usable per 250 sampled, larger once the Scale-SWE gold run ends.
   - Teacher: DeepSeek-V4.1-Flash with thinking off, or the 31B.
   - Apply the filters from section 3, then SFT before RL.
   - Pilot 50–100 tasks per candidate first: pass rate, tokens per turn, malformed-call rate.
3. **Free data now:** `nebius/SWE-rebench-openhands-trajectories`. Dedup by repo against our eval sets, drop
   holdout-like repos, and remap the OpenHands tools to ours.

## Sources

The agent reports list full URLs. Key ones:
- Thinking Machines on-policy distillation, 2025-10-27: https://thinkingmachines.ai/blog/on-policy-distillation/
- Qwen3 report: https://arxiv.org/abs/2505.09388
- Orchard: https://arxiv.org/abs/2605.15040
- HF GOLD cross-tokenizer write-up: https://huggingfaceh4-on-policy-distillation.hf.space/
- TRL distillation trainer (31B → E2B example): https://huggingfacetb-trl-distillation-trainer.hf.space/
- Open-SWE-Traces: https://arxiv.org/abs/2606.16038
- SWE-TRACE: https://arxiv.org/abs/2604.14820
- Learnability gap: https://arxiv.org/abs/2502.12143
- Nebius trajectories: https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories
- Host answer on distillation: Kaggle forum #742807
- Rules: `refs/pages/rules.md`
