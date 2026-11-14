"""Pick the second block of the Kaggle-shaped train set from the fair + match judge's answers
(docs/train_set_relevant.md section 11; the judge is training/judge/run_fair_match.py).

  block 1   the current 1,000, minus the unfair tasks
  similar   candidates that are fair and the same kind of change as at least one Kaggle task they were shown with
            (the sets `similar`, `similar2`, `similar3` and `noted`: the three rounds of judging)
  hard      hard candidates (difficulty 3 with a fix over 200 tokens, difficulty 4-5) that are fair
            (the sets `hard` and `noted_hard`)

Fair: the judge says so, or a teacher model solved the task from the same text (results/teacher_traces.jsonl): that
is the yardstick the judge was calibrated against, and the judge, which has no repository, cannot see what the code
already settles. The Kaggle tasks take turns: each takes its closest matching task not yet taken, until none is left.
A repo gives at most CAP tasks to the new block, the similar part first. Nothing is padded. A task shown as issue
text has no PR row: its issue row is left out (why_not issue_text), and the PR text written for it
(analysis/task_sampler/written_pr.py, the set `written`) is judged and picked like any other candidate of its part.
A PR row that needs its "Requirements:" note (`noted`, `noted_hard`) is judged with the note, and is kept only when
the note was worked into its text (analysis/task_sampler/folded_pr.py, results/folded_pr_texts.jsonl).

usage: python3 analysis/task_sampler/second_block_pick.py --run prod1 prod2 prod_pr prod3 [--cap 5] [--write]
--write: the three pool files in training/verl_ext/pools/ and results/second_block_judge.csv (one row per judged task)
The judge's answers (runs/judge/fair_match/<run>/) and the teacher ledger are local files: the csv is the record.
"""
import argparse, collections, csv, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / "runs/judge/fair_match"
POOLS = ROOT / "training/verl_ext/pools"
FIRST = POOLS / "outside_train_v3_pr_relevant_1000.txt"        # the current 1,000
FILES = {"block1": "outside_train_v3_pr_relevant_fair.txt", "similar": "outside_train_v3_pr_similar.txt",
         "hard": "outside_train_v3_pr_hard.txt"}
FOLDED = ROOT / "results/folded_pr_texts.jsonl"
SETS = ("current", "similar", "hard", "similar2", "written", "similar3", "noted", "noted_hard")
NOTED = ("noted", "noted_hard")
PART = {"current": "block1", "similar": "similar", "similar2": "similar", "hard": "hard", "similar3": "similar",
        "noted": "similar", "noted_hard": "hard"}


def load(runs):
    """The judge's inputs by key, each with the part it is a candidate for, and its answers by key over the runs
    (a task without an answer is absent). A written PR row names the set its task came from in `from`."""
    inp = {}
    for s in SETS:
        f = J / f"inputs/{s}.jsonl"
        for r in map(json.loads, open(f)) if f.exists() else ():
            r["part"] = PART[r.get("from", r["set"])]
            inp[r["key"]] = r
    got = {}
    for run in runs:
        for f in (J / run).glob("*.json"):
            o = json.loads(f.read_text())
            if o.get("answer") and o.get("key") in inp:
                got[o["key"]] = o["answer"]
    return inp, got


def teacher_solved():
    """Ids a teacher model solved from the row's own text."""
    rows = map(json.loads, open(ROOT / "results/teacher_traces.jsonl"))
    return {r["task"] for r in rows if str(r["solved"]) == "True"}


def matched(r, a):
    """(Kaggle id, cosine) of every Kaggle task the judge called the same kind of change, closest first."""
    return [(k["id"], k["sim"]) for k, m in zip(r["kaggle"], a["match"]) if m["same"] == "yes"]


def folded_ids():
    """Ids of the with-note PR rows whose note was worked into the text."""
    return {json.loads(l)["id"] for l in open(FOLDED)} if FOLDED.exists() else set()


def pick(inp, got, solved, cap, seed=0, folded=None):
    """-> kept {key: part}, picked_for {key: Kaggle id}, why_not {key: reason} for every judged task.
    folded: ids of the with-note rows that have a text with the note worked in (None: do not ask for one)."""
    kept, picked_for, why_not = {}, {}, {}
    for k, r in inp.items():
        a = got.get(k)
        if a is None:
            why_not[k] = "no_answer"
        elif a["fair"] != "yes" and r["id"] not in solved:
            why_not[k] = "unfair"
        elif r["part"] == "similar" and not matched(r, a):
            why_not[k] = "no_match"
        elif r["part"] != "block1" and r["text_form"] == "issue":
            why_not[k] = "issue_text"
        elif folded is not None and r["set"] in NOTED and r["id"] not in folded:
            why_not[k] = "no_folded_text"
    for k, r in inp.items():                     # block 1: a current task goes only when it is judged unfair
        if r["part"] == "block1" and why_not.get(k) != "unfair":
            kept[k] = "block1"
            why_not.pop(k, None)

    # the similar part: each Kaggle task's matching tasks, closest first; the Kaggle tasks take turns
    lists = collections.defaultdict(list)
    for k, r in inp.items():
        if r["part"] == "similar" and k not in why_not:
            for kid, sim in matched(r, got[k]):
                lists[kid].append((-sim, k))
    per_repo = collections.Counter()
    queue = {kid: sorted(l) for kid, l in sorted(lists.items())}
    while any(queue.values()):
        for kid, l in queue.items():
            while l:
                _, k = l.pop(0)
                if k in kept or why_not.get(k) == "repo_cap":
                    continue
                if per_repo[inp[k]["repo"]] >= cap:
                    why_not[k] = "repo_cap"
                    continue
                kept[k], picked_for[k] = "similar", kid
                per_repo[inp[k]["repo"]] += 1
                break

    # the hard part: fair ones, a task that also matched a Kaggle task first, then a seeded shuffle
    hard = sorted(k for k, r in inp.items() if r["part"] == "hard" and k not in why_not)
    random.Random(seed).shuffle(hard)
    hard.sort(key=lambda k: not matched(inp[k], got[k]))
    for k in hard:
        if per_repo[inp[k]["repo"]] >= cap:
            why_not[k] = "repo_cap"
            continue
        kept[k] = "hard"
        per_repo[inp[k]["repo"]] += 1
    return kept, picked_for, why_not


def report(inp, got, solved, kept, picked_for, why_not):
    n = lambda s, f=lambda k: True: sum(inp[k]["set"] == s and f(k) for k in inp)
    fair = lambda k: k in got and got[k]["fair"] == "yes"
    same = lambda k: k in got and bool(matched(inp[k], got[k]))
    print("== what the judge said")
    sets = [s for s in SETS if n(s)]
    for s in sets:
        print(f"{s:8s} tasks {n(s):5d}  answered {n(s, lambda k: k in got):5d}  fair {n(s, fair):5d}"
              f"  same kind as a Kaggle task {n(s, same):4d}  fair and same kind {n(s, lambda k: fair(k) and same(k)):4d}")
    gaps = collections.Counter((inp[k]["set"], got[k]["fair_gap"]) for k in got if got[k]["fair"] != "yes")
    for s in sets:
        unfair = [k for k in got if inp[k]["set"] == s and not fair(k)]
        print(f"{s:8s} called unfair {len(unfair):3d} (" + ", ".join(f"{g} {c}" for (t, g), c in gaps.most_common() if t == s)
              + f"); a teacher solved {sum(inp[k]['id'] in solved for k in unfair)} of them from the same text: those count as fair")
    print("== what is kept")
    for part in ("block1", "similar", "hard"):
        ks = [k for k, p in kept.items() if p == part]
        by = collections.Counter(inp[k]["difficulty"] for k in ks)
        repos = collections.Counter(inp[k]["repo"] for k in ks)
        print(f"{part:8s} {len(ks):5d} tasks  {len(repos):4d} repos  difficulty " + " ".join(f"{d}:{by[d]}" for d in sorted(by)))
    for s in ("similar", "hard"):
        why = collections.Counter(w for k, w in why_not.items() if inp[k]["part"] == s)
        print(f"{s:8s} left out: " + ", ".join(f"{w} {c}" for w, c in why.most_common()))
    anchors = sorted({k["id"] for r in inp.values() if r["part"] == "similar" for k in r["kaggle"]})
    has = collections.Counter(kid for k, p in kept.items() if p == "similar" for kid, _ in matched(inp[k], got[k]))
    counts = sorted(has.get(a, 0) for a in anchors)
    print(f"== Kaggle tasks: {len(anchors)} shown; kept similar tasks matching one: min {counts[0]} median "
          f"{counts[len(counts) // 2]} max {counts[-1]}; Kaggle tasks with none {sum(c == 0 for c in counts)}")
    by_repo = collections.defaultdict(lambda: [0, 0])
    for a in anchors:
        by_repo[a.rsplit("_", 1)[0]][0] += 1
        by_repo[a.rsplit("_", 1)[0]][1] += has.get(a, 0) > 0
    print("   with at least one, by Kaggle repo: " + ", ".join(f"{r} {c[1]}/{c[0]}" for r, c in sorted(by_repo.items())))


def write(inp, got, solved, kept, picked_for, why_not):
    order = {t: i for i, t in enumerate(FIRST.read_text().split())}     # block 1 keeps the first pool's order
    for part, name in FILES.items():
        ids = sorted((inp[k]["id"] for k in inp if kept.get(k) == part), key=lambda t: (order.get(t, 0), t))
        (POOLS / name).write_text("\n".join(ids) + "\n")
        print(f"wrote {POOLS / name}: {len(ids)} ids")
    out = ROOT / "results/second_block_judge.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "id", "repo", "difficulty", "text_form", "fair", "fair_gap", "teacher_solved", "same_kind_as",
                    "kept", "picked_for", "why_not"])
        for k, r in sorted(inp.items()):
            a = got.get(k)
            w.writerow([r["set"], r["id"], r["repo"], r["difficulty"], r["text_form"], a["fair"] if a else "",
                        a["fair_gap"] if a else "", "yes" if r["id"] in solved else "",
                        " ".join(kid for kid, _ in matched(r, a)) if a else "",
                        kept.get(k, ""), picked_for.get(k, ""), why_not.get(k, "")])
    print(f"wrote {out}: {len(inp)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--cap", type=int, default=5)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    inp, got = load(a.run)
    solved = teacher_solved()
    kept, picked_for, why_not = pick(inp, got, solved, a.cap, folded=folded_ids())
    report(inp, got, solved, kept, picked_for, why_not)
    if a.write:
        write(inp, got, solved, kept, picked_for, why_not)
