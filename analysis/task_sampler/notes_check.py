"""Text form and notes: how the RL pool's task text differs from Kaggle's, and what our "Requirements:" notes add.

Prints the tables of docs/task_sampler.md section 7:
  1. labels (location not given, vague / exact spec) by text form, difficulty and note, next to Kaggle's;
  2. the same task as issue row and as PR row;
  3. e4b_long1 group outcomes by note;
  4. where the names a note adds come from: the hidden tests, only the gold fix, or neither;
  5. local solve rate on the Kaggle test tasks with and without a note.
usage: uv run --no-project python analysis/task_sampler/notes_check.py
"""
import collections, json, re, statistics, sys

from common import ROOT, groups, meta

sys.path.insert(0, str(ROOT))
from training.rl.reward import classify  # noqa: E402

POOL = ROOT / "training/rl/pools/outside_train_v3_v1_l12.txt"
NOT_GIVEN = ("behaviour_only", "none")


def label_row(name, rows):
    n = len(rows)
    if n:
        share = lambda f: 100 * sum(f(r) for r in rows) / n
        print(f"{name:34s} n={n:5d}  location not given {share(lambda r: r['location_given'] in NOT_GIVEN):5.1f}%"
              f"  vague {share(lambda r: r['fix_spec'] == 'vague'):5.1f}%  exact {share(lambda r: r['fix_spec'] == 'exact'):5.1f}%")


def labels(rows, pool):
    print("== 1. labels by text form, difficulty and note")
    test = set(open(ROOT / "data/outside/test_v4/test_v4_kaggle.ids").read().split())
    kaggle = [json.loads(l) for l in open(ROOT / "results/task_map/labels.jsonl")]
    label_row("Kaggle (the 119 in test_v4)", [r for r in kaggle if r["id"] in test])
    sets = [("pool (issue text, difficulty 1-2)", [r for r in rows if r["id"] in pool])]
    for d, name in (("12", "PR rows, difficulty 1-2"), ("345", "PR rows, difficulty 3-5")):
        sets.append((name, [r for r in rows if r["text_form"] == "pr" and r["difficulty"] in d]))
    for name, rs in sets:
        label_row(name, rs)
        label_row("  with note", [r for r in rs if r["note"] != "none"])
        label_row("  no note", [r for r in rs if r["note"] == "none"])


def pairs(rows):
    print("== 2. the same task as issue row and as PR row")
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["base_id"]][r["text_form"]] = r
    both = [v for v in by.values() if len(v) == 2]
    for form in ("issue", "pr"):
        k = sum(v[form]["location_given"] in NOT_GIVEN for v in both)
        print(f"{form:5s} rows: location not given {k} of {len(both)} ({100 * k / len(both):.1f}%)")


def outcomes(m):
    print("== 3. e4b_long1 group outcomes by note")
    c = collections.defaultdict(collections.Counter)
    for g in groups():
        r = m.get(g["task"])
        if r and g["kind"] != "short":
            c[(r["difficulty"], "note" if r["note"] != "none" else "no note")][g["kind"]] += 1
    for k in sorted(c):
        n = sum(c[k].values())
        print(f"difficulty {k[0]} {k[1]:8s} groups {n:4d}  mixed {100 * c[k]['mixed'] / n:.0f}%"
              f"  all fail {100 * c[k]['all_fail'] / n:.0f}%  all pass {100 * c[k]['all_pass'] / n:.0f}%")


def note_names(pool):
    print("== 4. names a note adds to the issue text: in the hidden tests, only in the gold fix, or neither")
    tot, notes, words = collections.Counter(), collections.Counter(), []
    for l in open(ROOT / "data/outside/train_v3/train_v3.jsonl"):
        r = json.loads(l)
        if r["instance_id"] not in pool or r.get("note") == "none":
            continue
        text = r["problem_statement"]
        cut = text.rfind("Requirements:")
        body, note = text[:cut], text[cut + len("Requirements:"):]
        words.append(len(note.split()))
        gold = "\n".join(x[1:] for x in r["patch"].splitlines() if x.startswith("+") and not x.startswith("+++"))
        fixed = set(re.findall(r"^\+\+\+ b/(\S+)", r["patch"], re.M))
        names = {w for t in re.findall(r"`([^`\n]{2,80})`", note) for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", t)}
        new = [w for w in names if w not in body]
        gold_only = [w for w in new if w not in r["test_patch"] and w in gold]
        tot["new"] += len(new)
        tot["tests"] += sum(w in r["test_patch"] for w in new)
        tot["gold only"] += len(gold_only)
        notes["all"] += 1
        notes["with a gold-only name"] += bool(gold_only)
        notes["names a fixed file the issue did not"] += any(
            (f in note or f.split("/")[-1] in note) and not (f in body or f.split("/")[-1] in body) for f in fixed)
    n = notes["all"]
    print(f"notes {n}; words per note: median {statistics.median(words):.0f}, p90 {sorted(words)[int(.9 * n)]}")
    print(f"new names {tot['new']}: in the hidden tests {100 * tot['tests'] / tot['new']:.0f}%,"
          f" only in the gold fix {100 * tot['gold only'] / tot['new']:.0f}%")
    for k in ("with a gold-only name", "names a fixed file the issue did not"):
        print(f"notes {k}: {notes[k]} ({100 * notes[k] / n:.1f}%)")


def kaggle_test():
    print("== 5. Kaggle test tasks (test_v4) with and without a note, local solve rate")
    ids = set(open(ROOT / "data/outside/test_v4/test_v4_kaggle.ids").read().split())
    note = {}
    for l in open(ROOT / "data/outside/test_v4/test_v4_kaggle.jsonl"):
        r = json.loads(l)
        if r["instance_id"] in ids:
            note[r["instance_id"]] = "\nRequirements:" in r["problem_statement"]
    print(f"tasks {len(note)}, with a note {sum(note.values())}")
    for name, path in (("sub09", "runs/rl/pe_05_gate/ledger.jsonl"), ("step 60", "runs/rl/test_v4_e4b_long1/ledger.jsonl")):
        got = collections.defaultdict(list)
        for l in open(ROOT / path):
            r = json.loads(l)
            o = classify(r)
            if not o.excluded and r["id"] in note:
                got[note[r["id"]]].append(o.reward > 0)
        for flag in (True, False):
            v = got[flag]
            print(f"{name:8s} {'note' if flag else 'no note':8s} solved {sum(v)} of {len(v)} tries ({100 * sum(v) / len(v):.1f}%)")


if __name__ == "__main__":
    m = meta()
    pool = set(open(POOL).read().split())
    labels(list(m.values()), pool)
    pairs(list(m.values()))
    outcomes(m)
    note_names(pool)
    kaggle_test()
