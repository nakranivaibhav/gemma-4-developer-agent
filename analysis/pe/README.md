# analysis/pe

Trace-reading scripts behind the E4B prompt and skill rounds of 2026-11-15 (numbers in `journal_opd.md` and `docs/opd.md`).
They run on the Docker VM from the repo root, read `runs/rl/<name>/ledger.jsonl` and its traces, and print counts only.

| script | question |
|---|---|
| `locate_stats.py` | how wrong-file tries searched, against right-file tries |
| `edit_kinds.py` | `edit_file` rejections by message; solved rate by rejection streak |
| `notfound_diag.py` | why `old_string` was not found, against what the try had read |
| `compaction_diag.py` | edit rejections before and after the history summary, by prompt size and distance from the read |
| `context_budget.py` | where prompt tokens go before the first history summary |
| `thoughts_share.py` | how much of the prompt growth is the model's own earlier output (thinking) |
| `fail_bins.py` | unsolved tries against the gold patch: no patch, wrong file, other lines, or the gold lines with a wrong fix |
| `missed_hunks.py` | what the untouched parts of the gold patch are, for tries that touched only some of them |
| `undefined_eval.py` | patches that use a name bound nowhere in the file, or that stop the file parsing (outside tasks) |
| `spec_adherence.py` | whether a try's patch carries the strings and names that the issue spells out and the gold patch adds |
| `retry_edit_use.py` | how a run used the retry-edit skill: calls, APPLIED / NOT APPLIED kinds, what followed a not-found rejection, solved by use |
| `wrong_file_diag.py` | for tries that edited none of the gold files: did the model read, see listed, or never see a gold file |
| `locate.py`, `locate_eval.py` | a lexical file ranker (terms from a list, weighted by rarity, definitions and path) and its replay on the outside tasks: rank of the gold file |
| `reach_eval.py` | whether the gold hunks a try missed mention a function or class the try changed |
| `within_task2.py` | screen of try behaviours within tasks solved in some tries only |
| `paired.py` | paired comparison of two arms over shared tasks: bootstrap over tasks, P(A > B), by lane |
| `info_gap.py`, `info_gap2.py` | do the existing names a gold patch relies on reach the model (tool results, issue); `info_gap2.py` looks each name up in the task image (outside lane) |
| `r9_use.py` | how a run of e4b_pe_r9 / r10 used the spec list, the static check skill and the file outline command |
| `locate_eval2.py` | the file ranker replayed on the term lists the model itself wrote (`_spec.txt` of a round 9 run) |
| `check_places.py`, `places_eval.py` | a check script with an OTHER_PLACES finding (other definitions and callers of a changed function) and its replay on final patches in the task images, scored against the gold hunks |
| `sft_data_audit.py` | the E4B SFT pool (minimax takeover): which tasks reach training by the shape of their reference fix, clock fit of the training tries, what teacher turns and student turns do |
| `rl_by_date.py`, `familiarity.py` | solve rate by the year of the task and by fix shape: early RL tries of e4b_m2, and the base-E4B test runs |
| `within_task.py` | solved against unsolved tries of the same task |
| `retrieval_eval.py` | how often the `search-code` script ranks the gold file on top (outside tasks) |
| `misquote_diag.py` | what is wrong with the lines of a rejected `old_string`, and what the model does next |
| `func_size.py` | how long the function around each edit is (outside tasks) |
| `rescue_eval.py` | the `retry-edit` skill script (`agents/e4b_pe_r7/skills/retry-edit/scripts/apply.py`) replayed on real rejected edits |
| `behaviour_stats.py`, `skill_names.py`, `skill_out.py` | how skill scripts were called and what they printed |
