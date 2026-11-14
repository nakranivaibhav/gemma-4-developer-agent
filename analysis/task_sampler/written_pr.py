"""PR texts written for tasks that have only an issue row (docs/train_set_relevant.md section 12).

A task that passed the judge on its issue text has no PR row in train_v3: its real PR text was not solvable, or no PR
text exists. Kaggle shows a PR text, so one is written for it (training/judge/run_pr_text.py) from the issue, the
issue row's "Requirements:" note and the real PR text. The writer never sees the fix or the tests.

  inputs  who gets a text, and what the writer sees          -> runs/judge/pr_text/inputs.jsonl
  judge   the texts that passed the checker's three questions, as inputs of the fair + match judge
          (the issue row's input with the new text)          -> runs/judge/fair_match/inputs/written.jsonl
  freeze  the texts of the rows the pick kept                -> results/written_pr_texts.jsonl (id, base_id, text)
          An e-mail address in a text (copied from an issue's example) is replaced by user@example.com: the
          file is public. The judge saw the text before that replacement.

usage: python3 analysis/task_sampler/written_pr.py inputs --run prod1 prod2 --pr-texts <folder of <id>.json>
       python3 analysis/task_sampler/written_pr.py judge --texts w1 w2     (w2: a second draw for the texts w1 failed)
       python3 analysis/task_sampler/written_pr.py freeze
The real PR texts are training/judge/fetch_pr_texts.py's files (title + body from GitHub), kept outside the repo.
"""
import argparse, collections, csv, json, re
from pathlib import Path

import second_block_pick as pick

ROOT = pick.ROOT
W = ROOT / "runs/judge/pr_text"
NOTE = "Requirements:"
OUT = ROOT / "results/written_pr_texts.jsonl"
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def inputs(a):
    inp, got = pick.load(a.run)
    _, _, why_not = pick.pick(inp, got, pick.teacher_solved(), a.cap)
    recs = []
    for k in sorted(k for k, w in why_not.items() if w == "issue_text"):
        r = inp[k]
        issue, note = r["text"], ""
        if r["note"] != "none":
            assert "\n" + NOTE in r["text"], k
            issue, _, note = r["text"].rpartition("\n" + NOTE)
        f = Path(a.pr_texts) / f"{r['id']}.json"
        pr = (json.loads(f.read_text()).get("problem_statement") or "") if f.exists() else ""
        recs.append({"key": r["id"], "source_key": k, "from": r["set"], "repo": r["repo"], "issue": issue.strip(),
                     "requirements": note.strip(), "original_pr": pr.strip()})
    W.mkdir(parents=True, exist_ok=True)
    (W / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    n = len(recs)
    print(f"{n} tasks get a PR text: " + ", ".join(f"{s} {c}" for s, c in collections.Counter(r["from"] for r in recs).items()))
    print(f"with a requirements note {sum(bool(r['requirements']) for r in recs)}, with a real PR text {sum(bool(r['original_pr']) for r in recs)}")


def answers(run, stage):
    out = {}
    for f in (W / run / stage).glob("*.json"):
        o = json.loads(f.read_text())
        if o.get("answer"):
            out[o["key"]] = o["answer"]
    return out


def code_names(note):
    """The backticked pieces of a requirements note (every second piece of a line split at the backticks)."""
    return {c for line in note.splitlines() for c in line.split("`")[1::2] if len(c) > 1}


def judge(a):
    recs = {r["key"]: r for r in map(json.loads, open(W / "inputs.jsonl"))}
    ok = lambda c: (c["added"], c["lost"], c["pr_form"]) == ("no", "no", "yes")
    text, check = {}, {}
    for run in a.texts:                 # a task's text: the first draw that passed, else its last draw
        t, c = answers(run, "write"), answers(run, "check")
        for k in t:
            if k not in check or not ok(check[k]):
                text[k], check[k] = t[k]["title"].strip() + "\n\n" + t[k]["body"].strip(), c.get(k, {})
        print(f"{run}: texts {len(t)}, passed all three {sum(ok(c[k]) for k in c)}")
    check = {k: c for k, c in check.items() if c}
    src = {r["key"]: r for s in pick.PART for f in [pick.J / f"inputs/{s}.jsonl"] if f.exists() for r in map(json.loads, open(f))}
    passed = [k for k in sorted(text) if k in check and ok(check[k])]
    with open(pick.J / "inputs/written.jsonl", "w") as f:
        for k in passed:
            s = src[recs[k]["source_key"]]
            f.write(json.dumps({**s, "key": f"written.{k}_pr", "set": "written", "from": s["set"], "id": f"{k}_pr",
                                "text_form": "pr_written", "note": "none", "text": text[k]}) + "\n")
    print(f"tasks {len(recs)}  texts written {len(text)}  checked {len(check)}  passed all three {len(passed)}")
    for q, bad in (("added", "yes"), ("lost", "yes"), ("pr_form", "no")):
        ks = [k for k in sorted(check) if check[k][q] == bad]
        print(f"  {q} = {bad}: {len(ks)}")
        for k in ks:
            print(f"    {k}: {check[k][q + '_evidence'][:200]}")
    # a mechanical second look at "lost": every backticked piece of the note should be in the text
    names = {k: code_names(recs[k]["requirements"]) for k in text}
    gone = {k: sorted(n for n in names[k] if n not in text[k]) for k in text}
    print(f"backticked pieces of the notes: {sum(map(len, names.values()))}, not in the text word for word: "
          f"{sum(map(len, gone.values()))} in {sum(bool(v) for v in gone.values())} texts "
          f"({sum(bool(gone[k]) and check.get(k, {}).get('lost') == 'no' for k in text)} of those the checker passed)")
    lens = sorted(len(t) for t in text.values())
    print(f"text length in characters: median {lens[len(lens) // 2]}, max {lens[-1]}")


def freeze(a):
    kept = {r["id"]: r["kept"] for r in csv.DictReader(open(ROOT / "results/second_block_judge.csv")) if r["set"] == "written" and r["kept"]}
    rows = [r for r in map(json.loads, open(pick.J / "inputs/written.jsonl")) if r["id"] in kept]
    assert len(rows) == len(kept)
    masked = sorted(r["id"] for r in rows if EMAIL.search(r["text"]))
    OUT.write_text("".join(json.dumps({"id": r["id"], "base_id": r["base_id"], "part": kept[r["id"]],
                                       "text": EMAIL.sub("user@example.com", r["text"])}) + "\n"
                           for r in sorted(rows, key=lambda r: r["id"])))
    print(f"wrote {OUT}: {len(rows)} texts ({dict(collections.Counter(kept.values()))}); "
          f"an e-mail address replaced in {masked or 'none'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["inputs", "judge", "freeze"])
    ap.add_argument("--run", nargs="+")       # inputs: the judge runs
    ap.add_argument("--pr-texts")             # inputs: the folder of fetched PR texts
    ap.add_argument("--texts", nargs="+")     # judge: the writer's runs, in order
    ap.add_argument("--cap", type=int, default=5)
    a = ap.parse_args()
    {"inputs": inputs, "judge": judge, "freeze": freeze}[a.step](a)
