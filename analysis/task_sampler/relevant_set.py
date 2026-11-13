"""A Kaggle-shaped train set (docs/train_set_relevant.md sections 3-5). Writes a pool file only with --out.

Filter the PR-text rows of tasks/train_v3.csv, then take N tasks at a difficulty mix and Kaggle's task-type mix with
a cap per repo. Prints: the filter funnel, the set next to Kaggle and to what e4b_long1 trained on, the expected
mixed groups, and what is left over for later runs. The picked ids go to runs/analysis/train_relevant/ (local only).

Needs sim.json and words.json from relevant_evidence.py and posterior.json from posterior.py (past E4B tries).
usage: uv run --no-project --with numpy python analysis/task_sampler/relevant_set.py [--n 1000] [--cap 5]
       [--mix 30,55,15] [--mid 0,10,0] [--drop-far-fifth] [--prefer-similar] [--out POOL.txt]
--out: also write the picked ids as a pool file (training/verl_ext/pools/outside_train_v3_pr_relevant_1000.txt is
the default set, built 2026-11-13); the deck shuffles it.
--mid: percent of each difficulty taken from fixes of 201-1k tokens. Kaggle has 0, 10 and 23; the default follows it
at difficulty 2 only, because no difficulty-3 task with such a fix was ever solved by E4B (relevant_evidence.py).
"""
import argparse, collections, csv, json, random

import numpy as np

from common import HERE, ROOT, groups, meta
from relevant_evidence import words as count

OUT = ROOT / "runs/analysis/train_relevant"
NOT_GIVEN = ("behaviour_only", "none")
SMALL = ("<=50", "51-200")
RELATIVES = {"encode/starlette", "Textualize/textual", "getsentry/responses", "encode/uvicorn", "urllib3/urllib3",
             "encode/httpcore"}                                  # relatives of the Kaggle test repos
TYPE_SHARE = {"bug_fix": 0.68, "feature": 0.22, "other": 0.10}   # Kaggle's task types
# Chance that a first group of 8 comes back mixed, per difficulty: low = PR training rows without a note (59 dev
# tasks), high = Kaggle test tasks without a note from fastapi and rich (relevant_evidence.py parts 1 and 2).
MIXED = {"low": {"1": 0.43, "2": 0.20, "3": 0.00}, "high": {"1": 0.63, "2": 0.42, "3": 0.06}}
ALL_PASS = {"low": {"1": 0.09, "2": 0.0, "3": 0.0}, "high": {"1": 0.24, "2": 0.0, "3": 0.0}}   # same sources as MIXED
# Chance that a task dealt again comes back mixed, by its last result: older E4B runs against e4b_long1, issue text
# (docs/task_sampler_study.md: mixed 74-81%, all 8 solved 66%, all-fail 12-21%).
AGAIN = {"mixed": 0.78, "all_pass": 0.66, "all_fail": 0.16}
LARGER = 0.57         # mixed chance of a 201-1k fix against a small one: dev rows at difficulty 2, 13% against 23%


def kind(category):
    return "bug_fix" if category == "bug_fix" else "feature" if category in ("feature", "enhancement") else "other"


def funnel(rows, sim, past, drop_far, sizes=SMALL, show=True):
    """The rows that pass every filter, printing how many each filter leaves."""
    far = np.percentile([sim[r["base_id"]] for r in rows if r["text_form"] == "pr"], 20)
    never = {t for t, p in past.items() if p["n"] >= 16 and p["k"] == 0}   # issue text, 16+ tries, never solved
    steps = [("PR text (Kaggle shows PR text)", lambda r: r["text_form"] == "pr"),
             ("no note (Kaggle shows none)", lambda r: r["note"] == "none"),
             ("fix of 200 tokens or less" if sizes == SMALL else "fix of 201-1k tokens", lambda r: r["size_bin"] in sizes),
             ("difficulty 1-3", lambda r: r["difficulty"] in "123"),
             ("not a relative of a test repo", lambda r: r["repo"] not in RELATIVES),
             ("label confidence not low", lambda r: r["confidence"] != "low"),
             ("not failed 16+ times on the easier issue text", lambda r: r["base_id"] not in never)]
    if drop_far:
        steps.append(("not in the far fifth by Kaggle similarity", lambda r: sim[r["base_id"]] >= far))
    if show:
        print("== filter funnel")
    for name, keep in steps:
        rows = [r for r in rows if keep(r)]
        by = collections.Counter(r["difficulty"] for r in rows)
        if show:
            print(f"{name:46s} {len(rows):5d} tasks   difficulty 1/2/3: {by['1']}/{by['2']}/{by['3']}")
    return rows


def pick(rows, n, mix, cap, per_repo, sim=None, seed=0):
    """n tasks: difficulty shares `mix`, task types at Kaggle's shares, at most `cap` tasks per repo (`per_repo`
    counts them across calls). Inside a class the order is random, or most Kaggle-similar first when `sim` is given.
    A cell short of stock passes what it lacks to bug_fix at the same difficulty."""
    rng = random.Random(seed)
    cells = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        cells[(r["difficulty"], kind(r["category"]))].append(r)
    for cell in cells.values():
        rng.shuffle(cell)
        if sim:
            cell.sort(key=lambda r: -sim[r["base_id"]])
    taken = []
    for d, share in zip("123", mix):
        total, missing = round(n * share), 0
        want_of = {k: round(total * TYPE_SHARE[k]) for k in ("other", "feature")}
        want_of["bug_fix"] = total - sum(want_of.values())
        for k in ("other", "feature", "bug_fix"):
            want = want_of[k] + (missing if k == "bug_fix" else 0)
            got = 0
            for r in cells[(d, k)]:
                if got == want:
                    break
                if per_repo[r["repo"]] < cap:
                    per_repo[r["repo"]] += 1
                    taken.append(r)
                    got += 1
            missing += want - got if k != "bug_fix" else 0
    return taken


def profile(name, rows, words, sim):
    share = lambda f: f"{100 * sum(f(r) for r in rows) / len(rows):3.0f}%"
    d = collections.Counter(r["difficulty"] for r in rows)
    k = collections.Counter(kind(r["category"]) for r in rows)
    pct = lambda c, keys: "/".join(f"{100 * c[x] / len(rows):.0f}" for x in keys)
    print(f"{name:30s} {len(rows):5d}  {share(lambda r: r['text_form'] == 'pr'):>4s}  {share(lambda r: r['note'] != 'none'):>4s}"
          f"  {pct(d, '123'):>9s}  {pct(k, ('bug_fix', 'feature', 'other')):>9s}  {share(lambda r: r['size_bin'] in SMALL):>4s}"
          f"  {share(lambda r: r['location_given'] in NOT_GIVEN):>4s}  {share(lambda r: r['fix_spec'] == 'vague'):>4s}"
          f"  {np.median([words[r['id']] for r in rows]):5.0f}  {len({r['repo'] for r in rows}):5d}"
          + (f"  {np.median([sim[r['base_id']] for r in rows]):.3f}" if all(r.get("base_id") in sim for r in rows) else ""))


def kaggle_rows():
    """The 119 Kaggle test tasks in the same fields as a train_v3 row."""
    ids = set(open(ROOT / "data/outside/test_v4/test_v4_kaggle.ids").read().split())
    size = {r["id"]: r["size_bin"] for r in csv.DictReader(open(ROOT / "tasks/test_v4.csv"))}
    rows, words = [], {}
    text = {json.loads(l)["instance_id"]: json.loads(l) for l in open(ROOT / "data/outside/test_v4/test_v4_kaggle.jsonl")}
    for l in open(ROOT / "results/task_map/labels.jsonl"):
        r = json.loads(l)
        if r["id"] in ids:
            t = text[r["id"]]
            rows.append({"id": r["id"], "text_form": "pr", "note": "none", "difficulty": str(min(r["difficulty"], 3)),
                         "category": r["category"], "size_bin": size[r["id"]], "location_given": r["location_given"],
                         "fix_spec": r["fix_spec"], "repo": t["repo"]})
            words[r["id"]] = count(t["problem_statement"])
    return rows, words


def deals_for(n, mixed, passed, need, skip_fail, passes=3):
    """(deals, trained groups) when the set is dealt in passes until `need` groups are trained. Pass 1 gives `mixed`
    mixed and `passed` all-pass tasks out of n; a later pass deals every task again, or all but the all-fail ones."""
    if mixed >= need:
        return n * need / mixed, need
    deals, trained, failed = n, mixed, n - mixed - passed
    for _ in range(passes - 1):
        dealt = mixed + passed + (0 if skip_fail else failed)
        again = AGAIN["mixed"] * mixed + AGAIN["all_pass"] * passed + (0 if skip_fail else AGAIN["all_fail"] * failed)
        take = min(1.0, (need - trained) / again)            # stop inside the pass that fills the run
        deals, trained = deals + take * dealt, trained + take * again
        if take < 1:
            break
        mixed, passed, failed = again, 0.0, n - again        # kept simple: after a second deal a task is mixed or not
    return deals, trained


def yield_model(taken, steps=60, per_step=8):
    """Mixed groups to expect from pass 1, and the deals a 60-step run needs with and without the all-fail tasks."""
    print("== expected mixed groups: every task once, then again from the start (all tasks | all-fail tasks skipped)")
    n, need = len(taken), steps * per_step
    by = collections.Counter()
    for r in taken:
        by[r["difficulty"]] += 1 if r["size_bin"] in SMALL else LARGER
    mixes = [("the proposed set", {d: by[d] for d in "123"}),
             ("same size at Kaggle's own mix 13/26/61", {"1": 0.13 * n, "2": 0.26 * n, "3": 0.61 * n}),
             ("same size at difficulty 1-2 only, 50/50", {"1": 0.5 * n, "2": 0.5 * n, "3": 0})]
    for name, tasks_at in mixes:
        for case in MIXED:
            first = {d: tasks_at[d] * MIXED[case][d] for d in "123"}
            mixed, passed = sum(first.values()), sum(tasks_at[d] * ALL_PASS[case][d] for d in "123")
            ends = []
            for skip_fail in (False, True):
                deals, trained = deals_for(n, mixed, passed, need, skip_fail)
                ends.append(f"{deals:.0f} deals" if trained >= need - 1 else f"only {trained:.0f} groups in {deals:.0f} deals")
            print(f"{name:40s} {case:4s} first pass {mixed:4.0f} mixed, {passed:3.0f} all-pass of {n}, trained difficulty"
                  f" 1/2/3 = {'/'.join(f'{100 * first[d] / mixed:.0f}' for d in '123')}; {need} trained groups after"
                  f" {ends[0]} | {ends[1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--cap", type=int, default=5)
    ap.add_argument("--mix", default="30,55,15")
    ap.add_argument("--mid", default="0,10,0", help="percent of each difficulty taken from fixes of 201-1k tokens")
    ap.add_argument("--drop-far-fifth", action="store_true")
    ap.add_argument("--prefer-similar", action="store_true", help="inside a class, most Kaggle-similar first")
    ap.add_argument("--out", help="also write the picked ids to this pool file (repo-relative)")
    a = ap.parse_args()
    mix = [int(x) / 100 for x in a.mix.split(",")]
    mid = [int(x) / 100 for x in a.mid.split(",")]
    m = meta()
    sim, words = json.load(open(OUT / "sim.json")), json.load(open(OUT / "words.json"))
    past = json.load(open(HERE / "posterior.json"))
    passed = funnel(list(m.values()), sim, past, a.drop_far_fifth)
    order, per_repo = sim if a.prefer_similar else None, collections.Counter()
    taken = pick(passed, a.n, [s * (1 - k) for s, k in zip(mix, mid)], a.cap, per_repo, order)
    larger = funnel(list(m.values()), sim, past, a.drop_far_fifth, sizes=("201-1k",), show=False)
    mid_taken = pick(larger, a.n, [s * k for s, k in zip(mix, mid)], a.cap, per_repo, order)
    taken += mid_taken
    by = collections.Counter(r["difficulty"] for r in larger)
    got = collections.Counter(r["difficulty"] for r in mid_taken)
    print(f"the same filters with a fix of 201-1k tokens   {len(larger):5d} tasks   difficulty 1/2/3:"
          f" {by['1']}/{by['2']}/{by['3']}; taken: {got['1']}/{got['2']}/{got['3']}")

    print("== the set next to Kaggle (difficulty 3 = 3-5 for Kaggle)")
    print(f"{'':30s} tasks  PR    note  diff 1/2/3  bug/feat/other  fix<=200  loc not given  vague  words  repos  similarity")
    krows, kwords = kaggle_rows()
    profile("Kaggle test tasks", krows, kwords, sim)
    trained = [m[g["task"]] for g in groups() if g["trained_step"] is not None and g["task"] in m]
    profile("e4b_long1 trained groups", trained, words, sim)
    profile("all rows passing the filters", passed, words, sim)
    profile(f"proposed set ({a.n}, cap {a.cap})", taken, words, sim)
    repos = collections.Counter(r["repo"] for r in taken)
    print(f"largest repos in the set: {repos.most_common(5)}; source v1/v2: "
          f"{sum(r['source'] == 'v1' for r in taken)}/{sum(r['source'] == 'v2' for r in taken)};"
          f" with past E4B tries on the issue text: {sum(r['base_id'] in past for r in taken)}")
    yield_model(taken)

    print("== left over for later runs")
    ids = {r["id"] for r in taken}
    rest = [r for r in passed if r["id"] not in ids]
    by = collections.Counter(r["difficulty"] for r in rest)
    print(f"same filters, fix <= 200 tokens, not picked: {len(rest)} (difficulty 1/2/3: {by['1']}/{by['2']}/{by['3']})")
    mid_rest = [r for r in larger if r["id"] not in ids]
    by = collections.Counter(r["difficulty"] for r in mid_rest)
    print(f"same filters, fix of 201-1k tokens, not picked: {len(mid_rest)} (difficulty 1/2/3: {by['1']}/{by['2']}/{by['3']})")
    pr = [r for r in m.values() if r["text_form"] == "pr" and r["repo"] not in RELATIVES]
    note = [r for r in pr if r["note"] != "none" and r["size_bin"] in SMALL and r["difficulty"] in "123"]
    seen = ids | {r["id"] for r in larger}
    big = [r for r in pr if r["size_bin"] not in SMALL and r["difficulty"] in "123" and r["id"] not in seen]
    print(f"PR text with a note, fix <= 200 tokens: {len(note)}; other PR rows with a fix above 200 tokens: {len(big)};"
          f" difficulty 4-5: {sum(r['difficulty'] in '45' for r in pr)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "proposed_set.txt").write_text("\n".join(r["id"] for r in taken) + "\n")
    (OUT / "reserve_same_filters.txt").write_text("\n".join(r["id"] for r in rest) + "\n")
    if a.out:
        (ROOT / a.out).write_text("\n".join(r["id"] for r in taken) + "\n")
        print(f"pool file: {a.out} ({len(taken)} ids)")


if __name__ == "__main__":
    main()
