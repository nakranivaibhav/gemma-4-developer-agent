"""Second block of the Kaggle-shaped train set: who gets judged, and what the judge is shown
(docs/train_set_relevant.md section 11). Writes runs/judge/fair_match/inputs/<set>.jsonl, one line per task:

  similar  training tasks among the DEPTH nearest of any Kaggle anchor (the fastapi / requests / httpx tasks of test_v4)
  similar2 the second round (2026-11-14): the MORE closest tasks that no anchor listed, by cosine to their nearest anchor
  similar3 the third round (2026-11-14): every task of that pool still unjudged after similar2
  hard     difficulty 3 with a fix over 200 tokens, and difficulty 4-5
  noted    not-hard tasks whose PR text needs its "Requirements:" note, shown WITH the note (third round). The pool has
           its own lists: each anchor lists its DEPTH nearest tasks of this pool
  noted_hard  the hard tasks whose PR text needs its note, shown with the note (third round)
  current  the current 1,000 (the audit)
  unfair   tasks that needed a "Requirements:" note, shown WITHOUT it: the judge should call these unfair

A line holds the text the agent sees, the reference fix, the hidden tests, and the Kaggle texts to compare with:
the task's 3 nearest anchors first, then every other anchor that listed it, closest first, SHOWN at most.
A Kaggle fix or test is never shown. Also writes known_fair.ids: tasks of the current 1,000 that a teacher model
solved from this exact text (the judge should call these fair).

usage: uv run --no-project --with numpy python analysis/task_sampler/second_block.py [--depth 50] [--unfair 100]
           [--more 1000] [--only similar3 noted noted_hard]
--only: write only these sets and leave every other file as it is (the judge's answers belong to the files as judged).
"""
import argparse, collections, csv, json, random, re

import numpy as np

from common import ROOT
from relevant_set import RELATIVES, SMALL

VEC = ROOT / "runs/task_similarity_qwen8b_pr_test"
OUT = ROOT / "runs/judge/fair_match/inputs"
POOL = ROOT / "training/verl_ext/pools/outside_train_v3_pr_relevant_1000.txt"
SHOWN = 10                                              # Kaggle texts in one judge call, at most
CUT = {"text": 20_000, "fix": 30_000, "tests": 40_000, "kaggle": 6_000}   # characters kept of each part
NOTE = "Requirements:"


def is_hard(r):
    return r["difficulty"] in "45" or (r["difficulty"] == "3" and r["size_bin"] not in SMALL)


def clip(s, part):
    return s if len(s) <= CUT[part] else s[:CUT[part]] + "\n[... cut ...]"


def note_names(text, fix, tests):
    """Code names a note adds that the text lacks, the hidden tests use, and the fix introduces (in an added line,
    in no removed line). Only names that look like code count: an underscore or an inner capital, 5+ characters."""
    cut = text.rfind(NOTE)
    body, note = text[:cut].lower(), text[cut + len(NOTE):]
    added = "\n".join(l[1:] for l in fix.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = "\n".join(l[1:] for l in fix.splitlines() if l.startswith("-") and not l.startswith("---"))
    names = {w for t in re.findall(r"`([^`\n]{2,80})`", note) for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{4,}", t)
             if "_" in w.strip("_") or re.search(r"[a-z][A-Z]", w)}
    return sorted(w for w in names if w.lower() not in body and w in tests and w in added and w not in removed)


def main(a):
    items = [json.loads(l) for l in open(VEC / "items.jsonl")]
    vec = np.load(VEC / "vectors.npy").astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    at = {it["id"]: i for i, it in enumerate(items) if it["group"] == "outside_train"}   # base id -> vector row
    rows = list(csv.DictReader(open(ROOT / "tasks/train_v3.csv")))
    by_id = {r["id"]: r for r in rows}
    forms = collections.defaultdict(dict)
    for r in rows:
        forms[r["base_id"]][r["text_form"]] = r
    current_ids = open(POOL).read().split()
    current = {by_id[i]["base_id"] for i in current_ids}

    # the two pools: tasks not in the current 1,000, shown as the PR row without a note, or as the issue row when
    # the task has no PR row (a PR text is written for those later)
    # a PR row that needs its note goes to the with-note pools
    regular, hard, noted, noted_hard = [], [], [], []
    for base, f in sorted(forms.items()):
        r = f.get("pr") or f["issue"]
        if base in current or base not in at or r["repo"] in RELATIVES or r["confidence"] == "low":
            continue
        if "pr" in f and r["note"] != "none":
            (noted_hard if is_hard(r) else noted).append(r)
        else:
            (hard if is_hard(r) else regular).append(r)

    test_v4 = {r["id"] for r in csv.DictReader(open(ROOT / "tasks/test_v4.csv"))}
    anchors = [i for i, it in enumerate(items) if it["group"] == "kaggle_tune" and it["id"] in test_v4]
    kaggle_text = {}
    for l in open(ROOT / "data/outside/test_v4/test_v4_kaggle.jsonl"):
        r = json.loads(l)
        kaggle_text[r["instance_id"]] = r["problem_statement"].split("\n" + NOTE)[0].strip()   # Kaggle shows no note

    def lists_of(pool):
        """Row id -> the anchors that have it among their DEPTH nearest tasks of the pool."""
        cols = [at[r["base_id"]] for r in pool]
        near = np.argsort(-(vec[anchors] @ vec[cols].T), axis=1)[:, :a.depth]
        out = collections.defaultdict(list)
        for k, js in enumerate(near):
            for j in js:
                out[pool[j]["id"]].append(k)
        return out

    listed = lists_of(regular)                                   # each anchor lists its DEPTH nearest regular tasks
    listed.update(lists_of(noted))                               # and its DEPTH nearest of the with-note pool

    def view(r):
        """Anchors the judge sees next to task r: its 3 nearest, then the others that listed it, closest first."""
        s = vec[anchors] @ vec[at[r["base_id"]]]
        order = [int(k) for k in np.argsort(-s)]
        lists = set(listed.get(r["id"], ()))
        picked = (order[:3] + [k for k in order[3:] if k in lists])[:SHOWN]
        return [{"id": items[anchors[k]]["id"], "sim": round(float(s[k]), 3), "listed": k in lists,
                 "text": clip(kaggle_text[items[anchors[k]]["id"]], "kaggle")} for k in picked]

    rest = [r for r in regular if r["id"] not in listed]        # the second round: no anchor listed these
    top = (vec[anchors] @ vec[[at[r["base_id"]] for r in rest]].T).max(axis=0)
    by_top = [rest[j] for j in np.argsort(-top, kind="stable")]
    more = by_top[:a.more]

    unfair_pool = [r for r in rows if r["text_form"] == "pr" and r["note"] == "note" and r["difficulty"] in "123"
                   and r["repo"] not in RELATIVES and r["base_id"] in at]
    sets = {"similar": [r for r in regular if r["id"] in listed], "hard": hard,
            "current": [by_id[i] for i in current_ids], "unfair": unfair_pool, "similar2": more,
            "similar3": by_top[a.more:], "noted": noted, "noted_hard": noted_hard}
    want = {r["id"] for rs in sets.values() for r in rs}
    task = {}
    for l in open(ROOT / "data/outside/train_v3/train_v3.jsonl"):
        r = json.loads(l)
        if r["instance_id"] in want:
            task[r["instance_id"]] = r

    # unfair: keep only notes with mechanical proof (a name the tests use, the fix introduces and the text lacks)
    proof = {r["id"]: note_names(task[r["id"]]["problem_statement"], task[r["id"]]["patch"], task[r["id"]]["test_patch"])
             for r in unfair_pool}
    with_proof = sorted(i for i, names in proof.items() if names)
    random.Random(0).shuffle(with_proof)
    keep_unfair = set(with_proof[:a.unfair])
    sets["unfair"] = [r for r in unfair_pool if r["id"] in keep_unfair]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rs in sets.items():
        if a.only and name not in a.only:
            continue
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in sorted(rs, key=lambda r: r["id"]):
                t = task[r["id"]]
                text = t["problem_statement"]
                if name == "unfair":
                    text = text[:text.rfind(NOTE)].rstrip()
                rec = {"key": f"{name}.{r['id']}", "set": name, "id": r["id"], "base_id": r["base_id"], "repo": r["repo"],
                       "text_form": r["text_form"], "note": r["note"], "difficulty": r["difficulty"],
                       "text": clip(text, "text"), "fix": clip(t["patch"], "fix"), "tests": clip(t["test_patch"], "tests"),
                       "required": str(t["FAIL_TO_PASS"])[:3000], "kaggle": view(r),
                       "cut": [p for p, s in (("text", text), ("fix", t["patch"]), ("tests", t["test_patch"])) if len(s) > CUT[p]]}
                if name == "unfair":
                    rec["note_names"] = proof[r["id"]]
                f.write(json.dumps(rec) + "\n")
        issue_only = sum(r["text_form"] == "issue" for r in rs)
        print(f"{name:8s} {len(rs):5d} tasks  ({issue_only} shown as issue text)")

    if a.only:
        return
    solved = set()
    for l in open(ROOT / "results/teacher_traces.jsonl"):
        r = json.loads(l)
        if str(r["solved"]) == "True":
            solved.add(r["task"])
    known_fair = sorted(set(current_ids) & solved)
    (OUT / "known_fair.ids").write_text("\n".join(known_fair) + "\n")

    # calibration: 100 known-fair + every known-unfair + 60 candidates; 100 of them are judged a second time
    rng = random.Random(0)
    fair100 = [f"current.{i}" for i in rng.sample(known_fair, 100)]
    similar60 = [f"similar.{i}" for i in rng.sample(sorted(r["id"] for r in sets["similar"]), 60)]
    unfair = [f"unfair.{r['id']}" for r in sets["unfair"]]
    (OUT / "cal.keys").write_text("\n".join(fair100 + unfair + similar60) + "\n")
    (OUT / "repeat.keys").write_text("\n".join(similar60 + fair100[:40]) + "\n")
    print(f"anchors {len(anchors)}  regular pool {len(regular)}  hard pool {len(hard)}  list entries {sum(map(len, listed.values()))}")
    print(f"unfair check: {len(unfair_pool)} noted PR rows, {len(with_proof)} with proof, {len(keep_unfair)} kept")
    print(f"known fair (current 1,000, teacher solved the same text): {len(known_fair)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--unfair", type=int, default=100)
    ap.add_argument("--more", type=int, default=1000)
    ap.add_argument("--only", nargs="+")
    main(ap.parse_args())
