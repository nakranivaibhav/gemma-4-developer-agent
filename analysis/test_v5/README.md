# analysis/test_v5: a new test set (draft)

Work toward a test set that reads closer to the leaderboard than test_v4 does. Nothing is frozen yet; the draft
id lists are in `runs/analysis/test_v5/draft/` (local only). Every script takes the main checkout as its first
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
