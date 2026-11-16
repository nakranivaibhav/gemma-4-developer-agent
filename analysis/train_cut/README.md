# analysis/train_cut: the train tasks as one table, and a Kaggle-shaped cut of them

| file | what it does |
|---|---|
| `pool.py` | every train task that is ready to use (judged fair, repo not a test repo, PR-form text on hand) as `runs/analysis/train_cut/pool.csv`, and the judged train set with two additions as `data/outside/relevant_judged_v3/` |
| `kaggle_target.py` | Kaggle's 119 sample tasks on the same measures, counts only, as `runs/analysis/train_cut/kaggle_target.json` |
| `difficulty_profile.py` | what a difficulty 4 or 5 label means next to a 3: features per label on train and on Kaggle (same labeller), and base E4B's solve rate per label |
| `cut.py` | the cut of 1,100 tasks of `relevant_judged_v3` picked to match Kaggle's profile (`data/outside/cut_v1/`, table in `runs/analysis/train_cut/cut_v1.csv`) |

`runs/` and `data/` are local only. Run each script with `python3 -I <script> <main checkout>`.
| `vague_scan.py` | how many more vague texts the cut and the test lane would need to reach Kaggle's share, and where they could come from (swap, rewrite) |
| `noplace.py`, `noplace_prompt.md`, `noplace_check_prompt.md` | rewrite of hard texts so they no longer say where the change goes: writer, checker with planted-error tests, then the fair judge and the labeller on each new text. Run r1 (94 texts): 7 passed every check, so the texts are not used (`results/noplace_r1.csv`) |
| `freeze.py` | freezes `relevant_judged_v3` and `cut_v1` as they are: checks them against test_v5, writes `FROZEN.json` with file hashes; `pool.py` and `cut.py` do not run after that |
