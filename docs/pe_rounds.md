<!-- docs/pe_rounds.md contract
WHAT: the prompt and skill rounds on base E4B (zero adapter), 2026-11-15 to 2026-11-16: what each round changed, its
score, the paired statistics, and what the traces showed. Updated in place while the rounds run; the event history is
journal_opd.md. Every arm is compared on the test set (test_v4), so a difference here is a screen, not a held-out
result. Kaggle test tasks appear only as counts. Scripts: analysis/pe/ (README there).
-->
# Prompt and skill rounds on base E4B

## Setup

- **Model:** Gemma 4 E4B, base weights (a zero LoRA adapter, checked on files, server and request capture every round).
- **Tasks:** test_v4, 200 tasks (119 Kaggle + 81 outside), 2 tries each, so 400 tries per round.
- **Clock:** the Kaggle clock (profile `l4x4_e4b_nolora`, cut at 330 Kaggle-seconds), 100 tool calls at most.
- **Sampler:** temperature 0.7, top_p 0.95, top_k 64, thinking budget 4096, thoughts kept in the history.
- **Lane:** model on the local RTX 5090, harness and task containers on a rented Docker VM. One round takes 70-90 minutes.
- **Comparison:** paired bootstrap over tasks (5,000 resamples), `analysis/pe/paired.py`. "P(better)" is the share of
  resamples where the arm beats its reference.

## How much one round can tell

One 400-try round against another resolves about ±3.5 points (90% interval). Against the pooled bundle prompt
(800 tries) it resolves about ±3. A single round is therefore a kill-filter; a keep needs a second sample.

## Rounds

Reference is the bundle prompt: round 1 alone (83 of 400) for rounds 2-10, rounds 1 + 10 pooled (171 of 800) from
round 11 on.

| round | agent | change | Kaggle | outside | both | paired difference | P(better) | reading |
|---|---|---|---|---|---|---|---|---|
| 0 | `e4b_pe_r0` | start prompt (= `rl_start_e4b_merge2`) | 57 of 238 | 27 of 162 | 84 of 400 | bundle pooled +0.4 against it | 0.58 | bundle = start prompt (Kaggle +0.0, outside +0.9) |
| 1 | `e4b_pe_r1` | bundle prompt | 54 of 238 | 29 of 162 | 83 of 400 | reference | - | - |
| 2 | `e4b_pe_r2` | bundle + `check` skill that runs tests | 46 of 238 | 38 of 162 | 84 of 400 | +0.2 | 0.53 | no difference; lanes disagree (Kaggle -3.4, outside +5.6) |
| 3, 4 | `e4b_pe_r3`, `r4` | check-skill variants | 25 of 124, 10 of 62 | - | - | - | - | stopped early by me, not readable |
| 5 | `e4b_pe_r5` | lean prompt, short context | 48 of 237 | 25 of 162 | 73 of 399 | -2.5 | 0.12 | worse (see pooled row) |
| 6 | `e4b_pe_r6` | bundle, thoughts dropped from the history | 40 of 238 | 25 of 162 | 65 of 400 | -4.5 | 0.01 | clear loss; 43% of tries cut by the clock |
| 7 | `e4b_pe_r7` | lean + `retry-edit` skill | 50 of 238 | 23 of 162 | 73 of 400 | +0.0 against round 5 | 0.46 | skill inert on the solved count |
| 8 | `e4b_pe_r8` | bundle at temperature 0.2 | 58 of 238 | 26 of 162 | 84 of 400 | +0.2 | 0.53 | no difference; sampler stays 0.7 |
| 9 | `e4b_pe_r9` | bundle + spec list in call 1 + static `check` skill + outline bullet | 54 of 238 | 26 of 162 | 80 of 400 | -0.8 | 0.32 | no difference |
| 10 | `e4b_pe_r10` | bundle + file outline as a fixed call | 60 of 238 | 28 of 162 | 88 of 400 | +1.2 | 0.71 | step not followed (1 of 399 tries): a second sample of the bundle |
| 11 | `e4b_pe_r11` | bundle + worked example | 52 of 238 | 36 of 162 | 88 of 400 | +0.6 | 0.63 | no difference; lanes disagree (Kaggle -2.1, outside +4.6) |
| 12 | `e4b_pe_r12` | bundle, thinking budget 1024 | not run | not run | - | - | - | built; the user stopped the loop before it ran |

Pooled at 4 tries per task: bundle prompt (rounds 1 + 10) 171 of 800 against lean prompt (rounds 5 + 7) 146 of 800,
+3.1 points (90% interval +0.6 to +5.6), P(better) 0.98. The bundle prompt is kept over the lean prompt.

Against the trained `e4b_m2` step-20 adapter (start prompt, main's Kaggle-lane ledger, 47 of 238, 82 tries cut): the
bundle prompt on base weights is +4.2 points (90% interval +1.1 to +7.6), P(better) 0.99.

## What the model does with instructions

- **Followed:** a step tied to a fixed slot. "Call 1: write the spec list" ran in 251 of 400 tries; "run the check
  before submit" in 246 of 400.
- **Not followed:** a step tied to a later moment. "The call right before your first edit is the file outline" ran
  in 1 of 399 tries, as a bullet (round 9) and as a call-plan line (round 10).
- **A worked example shifts habits it shows early, not the late ones:** `python -c` checks rose from 7% to 18% of
  tries and the two-grep opening from 12% to 24%; tries that edit two or more files stayed at 44 against 47.
- **Skills run when called from a followed slot, without moving the score:** `retry-edit` cut not-found edit
  rejections from 297 to 137 and solved the same number; the static check ended in CHECK_OK in 186 tries and tries
  whose last check passed solved 35 of 170.

## Why tries go unsolved (bundle prompt traces)

| finding | number | source |
|---|---|---|
| Gold patch is one hunk / several hunks | about 37% / 9% of tries solved; 61% of tasks are several hunks | `fail_bins.py`, `missed_hunks.py` |
| Failed patched tries that fail as many tests as no patch | 195 of 259 | `journal_opd.md` (failing-tests NOTE) |
| Tries with every issue string the gold patch adds / one missing | 36% / 6% solved | `spec_adherence.py` |
| Wrong-file tries that never saw a gold file | 230 of 332 | `wrong_file_diag.py` |
| Failed right-file tries where a name the gold patch relies on was never shown | 179 of 306 (outside lane) | `info_gap2.py` |
| Missed gold hunks that mention a function the try changed | 735 of 2,942 | `reach_eval.py` |
| Tries with 0 / 1 / 2+ history summaries | 37.5% / 13.8% / 4.3% solved | `compaction_diag.py` |
| Thinking share of output tokens; calls that reach the 4096 budget | 85%; under 1% | request captures |

These are correlations inside one prompt, not effects of a change.

## Measured by replay and not built

| idea | replay result |
|---|---|
| File ranker fed by issue terms (regex) | gold file ranked first in 28 of 81 outside tasks; in 7 of 153 wrong-file tries |
| File ranker fed by the model's own list (round 9 `_spec.txt`) | ranks nothing in 77 of 100 lists (the list holds new strings) |
| "Other places" finding in the check skill (twins and callers of a changed function) | points at a missed gold place in 17 of 459 tries, covers all missed places in 0 |
| Reproduce-first step | 0 Kaggle tasks and 13 of 81 outside tasks carry a runnable-looking example |
| Pick the better of two attempts by own tests | last check passed solves 25%, failed 14%: a weak selector |

## Where this leaves the choice of prompt

- Bundle prompt against start prompt: not told apart (171 of 800 against 84 of 400, +0.4 points, 90% interval -2.2
  to +2.9). The start prompt stays the E4B start agent.
- No prompt or skill variant has beaten the bundle prompt beyond what a round resolves.
- The failure counts above point at what the model writes at the right place (several-hunk fixes, wrong fix at the
  gold lines, names it never looked up) more than at what the prompt tells it to do.
