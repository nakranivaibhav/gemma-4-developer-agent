# analysis/test_v5: the test set test_v5

Work toward a test set that reads closer to the leaderboard than test_v4 does. Frozen on 2026-11-16 (docs/test_v5.md); the draft
lists are in `runs/analysis/test_v5/draft_rl/` (local only). Every script takes the main checkout as its first
argument and prints counts only.

| script | what it answers |
|---|---|
| `repo_meta.py` | GitHub facts (created, stars, size) for every repo with a task dated 2025-02 or later; cached |
| `touched.py` | every task id in any run ledger on disk, with the runs that hold it |
| `funnel.py` | how many train_v3 tasks pass each rule: dated after the cutoff, judged fair, in no run |
| `what_predicts.py` | base E4B on test_v4 (8 runs): solve rate by task date, repo stars, repo age, difficulty |
| `sft_seen.py` | which candidate tasks have rows in an SFT training file |
| `repo_cost.py` | how many train tasks leave train if no repo may sit on both sides |
| `build.py` | the draft: outside lane from the clean pool, Kaggle tasks kept and sent to train |
| `freeze.py` | writes data/outside/test_v5/, data/outside/relevant_judged_v2/ and tasks/test_v5.csv from the draft, and counts the earlier runs that overlap |
| `score.py` | one run on test_v5 from its ledger: solved inside the clock per lane and per difficulty level, a bootstrap interval over tasks, the outside lane at Kaggle's level mix; appends to `results/test_v5_scores.csv` |
