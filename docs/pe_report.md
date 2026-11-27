<!-- docs/pe_report.md contract
WHAT: the plain-language report of the prompt and skill work on base E4B, 2026-11-15 to 2026-11-16, written when the
user stopped the loop. A snapshot. The detailed tables and statistics are in docs/pe_rounds.md, the event history in
journal_opd.md. All arms were compared on the test set (test_v4); Kaggle test tasks appear only as counts.
-->
# Prompt and skill work on E4B: what we tried and what we learned

## In one paragraph

Over 12 runs we changed the prompt, added helper scripts ("skills") and changed sampling settings for the base E4B
model, and scored each version on the same 200 test tasks, 2 tries each. **No version beat the prompt we already
had.** The current start prompt (`rl_start_e4b_merge2`) and my best prompt (the "bundle" prompt) both solve about
22% of tries. Two changes made things clearly worse. The traces say the model mostly fails because it writes the
wrong fix or an incomplete fix, not because the prompt is unclear.

## How each version was scored

- Base E4B weights, no trained adapter (checked every run on the files, the server and every request).
- 200 test tasks: 119 Kaggle + 81 outside. 2 tries per task, so 400 tries per run.
- Same time limit as Kaggle (330 Kaggle-seconds per task).
- One run can only see differences larger than about 3.5 points. Smaller gaps are noise.

## What was tried

| # | change | solved (of 400) | verdict |
|---|---|---|---|
| 0 | **Current start prompt** (`rl_start_e4b_merge2`) | 84 | the reference you use today |
| 1 | **Bundle prompt**: start prompt plus a call plan, a verify step and a submit checklist | 83 (second sample: 88) | same as the start prompt |
| 2 | Bundle + a skill that runs the tests before submit | 84 | no change |
| 5 | Lean prompt: a much shorter prompt | 73 | **worse** (about 3 points, confirmed with 800 tries each) |
| 6 | Bundle, but the model's earlier thoughts removed from the history | 65 | **clearly worse**: the model re-thinks everything and runs out of time in 43% of tries |
| 7 | Lean + a skill that repairs failed edits | 73 | no change over lean |
| 8 | Bundle at temperature 0.2 instead of 0.7 | 84 | no change |
| 9 | Bundle + "write down what the issue asks for" in call 1 + a static check skill | 80 | no change |
| 10 | Bundle + "print the file outline before your first edit" | 88 | the model ignored the step |
| 11 | Bundle + a worked example of a two-file fix | 88 | no change |
| 12 | Bundle with a smaller thinking budget (1024) | not run | built; the loop was stopped first |

Rounds 3 and 4 were skill variants I stopped early; they give no usable number.

Head to head, bundle prompt against start prompt: bundle 171 of 800 (21.4%), start 84 of 400 (21.0%). The gap is
+0.4 points, well inside the noise (the bundle prompt is ahead in 58% of resamples; 90% would be needed to call it).

One more comparison, on the Kaggle tasks only: the **trained `e4b_m2` step-20 adapter solves 19.7%** (47 of 238)
against 23.9% for base E4B with either prompt. The trained adapter runs out of time in 34% of tries; base E4B in
about 5%.

## How the model behaved

- **It follows instructions tied to a fixed moment, and ignores the rest.** "In call 1, do X" was followed in about
  63% of tries. "Before you submit, run Y" also about 62%. "Right before your first edit, do Z" was followed in 1 of
  399 tries, however I worded it.
- **It uses skills when told to at those fixed moments, but the skills did not rescue tries.** The edit-repair skill
  halved the number of rejected edits; the same number of tasks got solved. The check skill reported "OK" on 186
  patches; most of those patches were still wrong.
- **A worked example changes small habits only.** After seeing one, the model tested its change with `python -c`
  more often (18% of tries, up from 7%). It did not start fixing a second file more often, which was the point.
- **It is fast and short.** A typical try is 12 tool calls and about 100 of the 330 allowed seconds. Only about 5%
  of tries hit the time limit. Extra time is not what it is missing.
- **It needs its own earlier thinking.** 85% of what it writes is thinking. Removing that from the history was the
  worst change we made.
- **Temperature does not matter** between 0.2 and 0.7.

## Why tries fail

- **Fixes that need several places are the big gap.** When the real fix is one block of code, E4B solves about 37%
  of tries. When it needs several blocks, about 9%. Six tasks in ten are the second kind.
- **Many patches change nothing that is tested.** In 3 of 4 failed tries with a patch, exactly as many tests fail
  as with no patch at all.
- **Small details from the issue get dropped.** When the patch contains every exact name and message the issue
  asks for, 36% of tries are solved. With one missing, 6%.
- **It does not look things up.** In 58% of failed tries that edited the right file, a helper or constant the real
  fix uses was never shown to the model, although it usually sits in that same file.
- **Long sessions go badly.** Once the history has been summarised once, the solve rate drops from 37% to 14%.
  This is partly because hard tasks take longer.

## What this means

- Prompt and skill changes on base E4B did not move the score in 11 measured runs. The start prompt stays.
- The failures are about what the model writes, which is what training is for. The numbers above say what training
  should target: multi-place fixes, copying exact details from the issue, and looking up helpers before writing.
- The step-20 adapter got slower and worse than base, so the next training run needs the time limit kept in view.

## Where things are

- Detailed tables and statistics: `docs/pe_rounds.md`. Every event: `journal_opd.md`.
- Agents: `agents/e4b_pe_r0` to `e4b_pe_r12` (rounds 2, 4, 7 and 9 are in `agents/`; the others are in git at the tag `pre-cleanup-2026-11-27`). Analysis scripts: `analysis/pe/`.
- Run data (ledgers, traces, request captures) copied from the rented VM to `runs/pe_vm/` on this machine.
- Both rented machines of this session were destroyed on 2026-11-16.
