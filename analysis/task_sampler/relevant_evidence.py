"""Evidence for a Kaggle-shaped train set (docs/train_set_relevant.md sections 2 and 6). Read-only.

  1. E4B on the Kaggle test tasks, by difficulty label: solved per try and the chance that 8 tries come back mixed.
     Tries: sub09 and the e4b_long1 checkpoints (steps 10-60), 14 per task. Also by size of the fix, and what a
     note changes on difficulty 3-5 tasks with a small fix.
  2. E4B on PR-text training rows: the 59 dev tasks of tasks/pe_dev_train.csv, 8 prompt variants x 2 tries.
  3. Task text shape: words per text, Kaggle against our issue rows and PR rows.
  4. What Kaggle similarity selects: the PR rows by fifth of the similarity score.
  5. Did e4b_long1 help a test task more when it was close to the tasks trained on?
  6. The 31B model on the Kaggle test tasks shown without a note, by difficulty (one run, 2 tries a task).
  7. Fix size by difficulty in our PR rows without a note (parts 1 and 2 print the same split for Kaggle and dev).

Similarity: Qwen3-Embedding-8B vectors in runs/task_similarity_qwen8b_pr_test (local only, analysis/task_similarity.py).
A training task's score is the mean of its 3 highest cosines to the 119 Kaggle test tasks; the script writes the scores
to runs/analysis/train_relevant/sim.json for relevant_set.py.
usage: uv run --no-project --with numpy python analysis/task_sampler/relevant_evidence.py
"""
import collections, csv, glob, json, math, os, re, sys

import numpy as np

from common import ROOT, groups, meta

sys.path.insert(0, str(ROOT))
from training.rl.reward import classify  # noqa: E402

OUT = ROOT / "runs/analysis/train_relevant"
VEC = ROOT / "runs/task_similarity_qwen8b_pr_test"
NOT_GIVEN = ("behaviour_only", "none")
SMALL = ("<=50", "51-200")
FAMILY = ["runs/rl/pe_05_gate"] + [f"runs/rl/test_v4_e4b_long1_s00{s}" for s in (10, 20, 30, 40, 50)] + ["runs/rl/test_v4_e4b_long1"]


def solved_by_task(paths, keep=None):
    """{task: [1 or 0 per scored try]} over ledgers."""
    got = collections.defaultdict(list)
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            o = classify(r)
            if not o.excluded and (keep is None or r["id"] in keep):
                got[r["id"]].append(int(o.reward > 0))
    return got


def p_mixed(k, n, m=8):
    """Chance that m tries drawn from a task's n tries (k solved) hold both a solve and a fail."""
    return 1 - math.comb(n - k, m) / math.comb(n, m) - math.comb(k, m) / math.comb(n, m)


def line(name, tasks, tries):
    if not tasks:
        return
    flat = [x for t in tasks for x in tries[t]]
    once = sum(1 for t in tasks if sum(tries[t]))
    mixed = np.mean([p_mixed(sum(tries[t]), len(tries[t])) for t in tasks if len(tries[t]) >= 8])
    print(f"{name:44s} tasks {len(tasks):3d}  tries {len(flat):4d}  solved {100 * np.mean(flat):5.1f}%"
          f"  solved at least once {once:3d}  mixed in 8 tries {100 * mixed:3.0f}%")


def kaggle_test():
    print("== 1. E4B on the Kaggle test tasks (sub09 + e4b_long1 steps 10-60)")
    ids = set(open(ROOT / "data/outside/test_v4/test_v4_kaggle.ids").read().split())
    label = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "results/task_map/labels.jsonl")}
    row = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/test_v4.csv"))}
    note = {}
    for l in open(ROOT / "data/outside/test_v4/test_v4_kaggle.jsonl"):
        r = json.loads(l)
        note[r["instance_id"]] = "\nRequirements:" in r["problem_statement"]
    tries = solved_by_task([ROOT / p / "ledger.jsonl" for p in FAMILY], ids)
    diff = lambda t: str(label[t]["difficulty"])
    for name, levels in (("1", "1"), ("2", "2"), ("3", "3"), ("4-5", "45")):
        share = 100 * sum(diff(t) in levels for t in tries) / len(tries)
        print(f"difficulty {name}: {share:.0f}% of the Kaggle tasks")
        line("  all", [t for t in tries if diff(t) in levels], tries)
        line("  shown without a note", [t for t in tries if diff(t) in levels and not note[t]], tries)
        line("  without a note, fastapi and rich only",
             [t for t in tries if diff(t) in levels and not note[t] and row[t]["repo"] != "psf/requests"], tries)
        line("  shown with a note", [t for t in tries if diff(t) in levels and note[t]], tries)
    for name, keep in (("fix of 200 tokens or less", True), ("fix above 200 tokens", False)):
        line(name, [t for t in tries if (row[t]["size_bin"] in SMALL) == keep], tries)
    hard = [t for t in tries if diff(t) in "345" and row[t]["size_bin"] in SMALL]
    line("difficulty 3-5, small fix, without a note", [t for t in hard if not note[t]], tries)
    line("difficulty 3-5, small fix, with a note", [t for t in hard if note[t]], tries)
    for name, levels in (("1", "1"), ("2", "2"), ("3", "3"), ("4-5", "45")):      # is it the size or the difficulty?
        at = [t for t in tries if diff(t) in levels]
        small = [t for t in at if row[t]["size_bin"] in SMALL]
        print(f"difficulty {name}: {len(small)} of {len(at)} fixes are 200 tokens or less")
        line(f"  difficulty {name}, small fix, without a note", [t for t in small if not note[t]], tries)
        line(f"  difficulty {name}, larger fix, without a note", [t for t in at if t not in small and not note[t]], tries)


def dev_rows(m):
    print("== 2. E4B on PR-text training rows (tasks/pe_dev_train.csv, 8 prompt variants x 2 tries)")
    dev = {r["id"] for r in csv.DictReader(open(ROOT / "tasks/pe_dev_train.csv"))}
    ledgers = [p for p in sorted(glob.glob(str(ROOT / "runs/rl/pe_*_tr/ledger.jsonl"))) if "e2b" not in p]
    tries = solved_by_task(ledgers, dev)
    for d in "1234":
        line(f"difficulty {d}", [t for t in tries if m[t]["difficulty"] == d], tries)
        line("  no note", [t for t in tries if m[t]["difficulty"] == d and m[t]["note"] == "none"], tries)
        line("  with a note", [t for t in tries if m[t]["difficulty"] == d and m[t]["note"] != "none"], tries)
    for name, keep in (("fix of 200 tokens or less", True), ("fix above 200 tokens", False)):
        line(name, [t for t in tries if (m[t]["size_bin"] in SMALL) == keep], tries)
    for d in "123":
        at = [t for t in tries if m[t]["difficulty"] == d and m[t]["note"] == "none"]
        line(f"  difficulty {d}, small fix, no note", [t for t in at if m[t]["size_bin"] in SMALL], tries)
        line(f"  difficulty {d}, larger fix, no note", [t for t in at if m[t]["size_bin"] not in SMALL], tries)
    hard = [t for t in tries if m[t]["difficulty"] in "345"]
    print(f"difficulty 3-5 dev tasks: {len(hard)}, with a fix above 200 tokens: {sum(m[t]['size_bin'] not in SMALL for t in hard)}")


def words(text):
    cut = text.rfind("\nRequirements:")
    text = re.sub(r"<!--.*?-->", "", text if cut < 0 else text[:cut], flags=re.S)
    return len(text.split())


def text_shape(m):
    print("== 3. words per task text (our note cut off)")
    ids = set(open(ROOT / "data/outside/test_v4/test_v4_kaggle.ids").read().split())
    kaggle = [json.loads(l) for l in open(ROOT / "data/outside/test_v4/test_v4_kaggle.jsonl")]
    sets = {"Kaggle test tasks": [r["problem_statement"] for r in kaggle if r["instance_id"] in ids],
            "our issue rows": [], "our PR rows": []}
    count = {}
    for l in open(ROOT / "data/outside/train_v3/train_v3.jsonl"):
        r = json.loads(l)
        count[r["instance_id"]] = words(r["problem_statement"])
        sets["our issue rows" if m[r["instance_id"]]["text_form"] == "issue" else "our PR rows"].append(r["problem_statement"])
    for name, texts in sets.items():
        w = np.array([words(t) for t in texts])
        print(f"{name:18s} n={len(w):5d}  median {np.median(w):4.0f} words  25 words or fewer {100 * np.mean(w <= 25):3.0f}%"
              f"  with a code block {100 * np.mean(['```' in t for t in texts]):3.0f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(count, open(OUT / "words.json", "w"))
    return count


def top3(sims):
    return np.sort(sims, axis=1)[:, -3:].mean(axis=1)


def similarity(m, count):
    print("== 4. PR rows by fifth of the Kaggle-similarity score (1 = least like a Kaggle task)")
    items = [json.loads(l) for l in open(VEC / "items.jsonl")]
    vec = np.load(VEC / "vectors.npy")
    test = set(open(ROOT / "data/outside/test_v4/test_v4_kaggle.ids").read().split())
    kag = [i for i, x in enumerate(items) if x["group"].startswith("kaggle") and x["id"] in test]
    out = [i for i, x in enumerate(items) if x["group"] == "outside_train"]
    sims = vec[out] @ vec[kag].T
    score = dict(zip((items[i]["id"] for i in out), top3(sims).tolist()))
    json.dump(score, open(OUT / "sim.json", "w"))
    repo = np.array([items[i]["repo"] for i in kag])
    rank = lambda a: np.argsort(np.argsort(a))
    per_repo = {r: top3(sims[:, repo == r]) for r in ("fastapi/fastapi", "Textualize/rich")}
    print(f"rank correlation of the score against fastapi tasks and against rich tasks:"
          f" {np.corrcoef(rank(per_repo['fastapi/fastapi']), rank(per_repo['Textualize/rich']))[0, 1]:.2f}")
    rows = [r for r in m.values() if r["text_form"] == "pr" and r["base_id"] in score]
    s = np.array([score[r["base_id"]] for r in rows])
    fifth = np.searchsorted(np.percentile(s, [20, 40, 60, 80]), s)
    print("fifth  score      bug_fix  location not given  vague  fix<=200 tok  difficulty 3-5  median words")
    for k in range(5):
        rs = [r for r, f in zip(rows, fifth) if f == k]
        share = lambda f: 100 * sum(f(r) for r in rs) / len(rs)
        print(f"{k + 1}      {s[fifth == k].min():.2f}-{s[fifth == k].max():.2f}  {share(lambda r: r['category'] == 'bug_fix'):6.0f}%"
              f"  {share(lambda r: r['location_given'] in NOT_GIVEN):17.0f}%  {share(lambda r: r['fix_spec'] == 'vague'):4.0f}%"
              f"  {share(lambda r: r['size_bin'] in SMALL):11.0f}%  {share(lambda r: r['difficulty'] in '345'):13.0f}%"
              f"  {np.median([count[r['id']] for r in rs]):11.0f}")
    return items, vec


def premise(items, vec):
    print("== 5. e4b_long1: change on a test task (steps 30-60 minus sub09) by closeness to the trained tasks")
    at = {x["id"]: i for i, x in enumerate(items)}
    trained = sorted({g["task"] for g in groups() if g["trained_step"] is not None and g["task"] in at})
    kaggle = set(open(ROOT / "data/outside/test_v4/test_v4_kaggle.ids").read().split())
    outside = set(open(ROOT / "data/outside/test_v4/test_v4_outside.ids").read().split())
    mean = lambda tries: {t: np.mean(v) for t, v in tries.items()}
    base = mean(solved_by_task([ROOT / "runs/rl/pe_05_gate/ledger.jsonl"]))
    late = []
    for p in FAMILY[3:]:
        late += [f for f in (ROOT / p / "ledger.jsonl", ROOT / (p + "_out") / "ledger.jsonl") if os.path.exists(f)]
    late = mean(solved_by_task(late))
    tasks = sorted(t for t in kaggle | outside if t in base and t in late)
    near = top3(vec[[at[t] for t in tasks]] @ vec[[at[t] for t in trained]].T)
    delta = np.array([late[t] - base[t] for t in tasks])
    rng = np.random.default_rng(0)
    for name, mask in (("Kaggle half", np.array([t in kaggle for t in tasks])),
                       ("outside half", np.array([t in outside for t in tasks])), ("both", np.ones(len(tasks), bool))):
        x, y = near[mask], delta[mask]
        gap = lambda x, y: y[x >= np.median(x)].mean() - y[x < np.median(x)].mean()
        boot = np.sort([gap(x[j], y[j]) for j in rng.integers(0, len(x), (5000, len(x)))])
        print(f"{name:13s} n={len(x):3d}  near half {100 * y[x >= np.median(x)].mean():+5.1f} pts  far half"
              f" {100 * y[x < np.median(x)].mean():+5.1f} pts  gap {100 * gap(x, y):+5.1f} [{100 * boot[250]:+.1f}, {100 * boot[4749]:+.1f}]")


def bigger_model():
    print("== 6. Kaggle test tasks shown without a note: solved tries, sub09 (E4B) and 31B with the same prompt")
    ids = set(open(ROOT / "data/outside/test_v4/test_v4_kaggle.ids").read().split())
    label = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "results/task_map/labels.jsonl")}
    note = {json.loads(l)["instance_id"]: "\nRequirements:" in json.loads(l)["problem_statement"]
            for l in open(ROOT / "data/outside/test_v4/test_v4_kaggle.jsonl")}
    for name, path in (("E4B sub09", "runs/rl/pe_05_gate"), ("31B", "runs/rl/test_v4_31b_pe05")):
        tries = solved_by_task([ROOT / path / "ledger.jsonl"], ids)
        cells = []
        for d, levels in (("1", "1"), ("2", "2"), ("3", "3"), ("4-5", "45")):
            v = [x for t in tries if str(label[t]["difficulty"]) in levels and not note[t] for x in tries[t]]
            cells.append(f"difficulty {d}: {sum(v)}/{len(v)} ({100 * np.mean(v):.0f}%)")
        print(f"{name:10s} " + "   ".join(cells))


def size_stock(m):
    print("== 7. our PR rows without a note: fixes of 200 tokens or less, by difficulty")
    pr = [r for r in m.values() if r["text_form"] == "pr" and r["note"] == "none"]
    for name, levels in (("1", "1"), ("2", "2"), ("3", "3"), ("4-5", "45")):
        at = [r for r in pr if r["difficulty"] in levels]
        small = sum(r["size_bin"] in SMALL for r in at)
        print(f"difficulty {name}: {small} of {len(at)} ({100 * small / len(at):.0f}%);"
              f" 201-1k tokens: {sum(r['size_bin'] == '201-1k' for r in at)}")


if __name__ == "__main__":
    m = meta()
    kaggle_test()
    dev_rows(m)
    count = text_shape(m)
    premise(*similarity(m, count))
    bigger_model()
    size_stock(m)
