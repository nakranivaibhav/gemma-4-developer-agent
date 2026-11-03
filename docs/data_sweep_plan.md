<!-- contract: a PLAN for the user to approve. Nothing in it has been moved or deleted yet. Edit freely until approved;
after that, record what was done at the bottom with a date. -->
# data/ sweep plan (2026-11-03)

`data/` is a symlink to `/home/vaibhav/data/gemma4/repo/data` (local only, never committed). It holds 15 entries at
the top and 77 loose files in `data/outside/`, most of them one-off batch lists. Goal: one obvious place that names
the current train and test sets, every other file either live, archived or gone.

## 1. The one place: `tasks/SETS.md` (new, committed)

A short table, one row per set version, pointing at the files. Each frozen set also carries its own `FROZEN.json`
(inputs and outputs with sha256, counts, date).

| role | version | table (committed) | rows (local) |
|---|---|---|---|
| train, outside | **train_v1** (2026-11-03, 6,229 tasks, hint-free) | `tasks/train_v1.csv` | `data/outside/train_v1/` |
| train, Kaggle | Kaggle `tune` split (77) | `tasks/manifest.csv` (split=tune) | `data/tasks.jsonl` |
| test | **test_v3** (2026-11-02, 42 Kaggle + 78 outside) | `tasks/test_v3.csv` | `data/outside/test_v3/` |
| old test | test_v1, test_v2 | `tasks/test_v2.csv` | `data/outside/test_v1/`, `test_v2/` |

The sets stay under `data/outside/`: three readers find test sets by the pattern `data/outside/test_v*/*.ids`
(`training/rl/sampler.py`, `screen_rl.sh`, `push_outside.py`) to keep test repos out of training. Old test sets stay
for the same reason: removing test_v1/test_v2 would weaken that guard.

## 2. What stays where it is (live)

| path | size | why |
|---|---|---|
| `data/tasks.jsonl`, `sample_submission/` | 2 MB | the 129 Kaggle tasks |
| `data/external/` (models, wheelhouse) | 51 GB | model weights for serving and training |
| `data/snapshots/` | 21 GB | fastapi repo snapshots the Kaggle sandbox mounts |
| `data/graphs/`, `data/outside/graphs/` | 0.4 + 19 GB | code graphs the agent's tools read |
| `data/docker/`, `sandbox/`, `wheels/`, `lt/` | small | sandbox build and load-test inputs |
| `data/outside/candidates/` | 1.2 GB | source parquets the exporter reads |
| `data/outside/test_v1..v3/`, `train_v1/` | 100 MB | the frozen sets |
| `approved_addenda.json` | 1 MB | repair notes, read by the manifest and the freeze |
| `pass1.jsonl`, `formab*.{ids,jsonl}`, `screen_rl_deck.ids` | 100 MB | in use by the data session's jobs (asked to leave) |
| `screen_rl_promoted.ids`, `holdout_like_drop.ids` | small | RL screen output and drop list |
| `scale_scaleswe.*` | 76 MB | live: the paused Scale-SWE gold chain (batch 16 of 53) reads it on resume |
| `trial_newsrc.*` | 14 MB | gold check done, but the paused `runs/judge/scale_newsrc/gold.sh` re-reads it on resume: archive only after the Scale-SWE chain finishes |

## 3. Archive: move to `data/outside/archive/` (nothing lost)

About 70 files, ~25 MB: the batch lists of past passes and screens, which no code reads by name.
- `pass1_*.ids` (main, pilot, resume, resume2-6, retry63), `pass1.ids`
- `pass50*.{ids,jsonl}`, `pass50.addenda.json`, `pilot6.*`, `revideo_t3.*`
- `screen001..008.*`, `screen_bf1.*`, `screenrl0001..0011.*`
- `trialsmoke.jsonl`, `v1regress.jsonl`, `base_anchor.txt`
- top level: `tasks_fixed_pilot.jsonl`, `tasks_fixed_pilot_v2.jsonl`, `tasks_notes_v2.jsonl`, `HARNESS_README.md`
  (old Kaggle text fixes, superseded by the repaired texts; 2 scripts still name the pilot files, both one-off)

**One code change first:** `kits/swe-agent/outside/manifest.py next` treats every `data/outside/*.ids` as "already
handed to a batch". Moving the batch lists away would make it hand those tasks out again. Change it to also read
`data/outside/archive/*.ids` before moving anything.

## 4. Delete (needs your yes)

| path | size | reason |
|---|---|---|
| `data/outside/pass1.jsonl.bak_20261029` | 99 MB | backup from the 2026-10-29 rewrite of `pass1.jsonl` |
| `data/outside/embeddings/` | 18 GB | vectors for `search_similar_code`, which is OFF for training, RL and subs since 2026-10-24. `build_graphs.py` still writes them: archive to cold storage if you may turn search back on |

## 5. After the sweep

- RL run 6 points `sampling.outside_jsonl` at `data/outside/train_v1/train_v1.jsonl` (hint-free, newest repair
  notes) in place of `pass1.jsonl`; its pool file drops the 4 tasks train_v1 removed.
- The PR-text form comes in as `train_v2` through the same script (`training/judge/train_freeze.py`), with its own
  `FROZEN.json`; `tasks/SETS.md` gets one more row.

## Done
(nothing yet)

## Open (user, 2026-11-03): revisit by evening
- train_v1 is provisional. Coming from the data/judge session: the no-hints re-judge of the 2,104 tasks whose hints
  were blanked (what happens to the ones that fail without hints), and PR text (Kaggle's form) in place of the issue
  text, with the E2B issue-vs-PR A/B (`runs/outside/formab/`). The outcome becomes train_v2.
- The sweep itself waits for the user's yes (sections 3 and 4).
