"""PR texts with the "Requirements:" note worked into them (docs/train_set_relevant.md section 13).

A PR row of train_v3 with a note shows the author's PR text and then a "Requirements:" list. Kaggle shows a PR text
and no such list, so the list's facts are worked into the author's text (training/judge/run_pr_text.py --task fold)
and a checker answers four yes/no questions on each text. The writer never sees the fix or the tests.

  inputs  every with-note PR row the judge was shown (the sets noted and noted_hard): the author's text and the note
          -> runs/judge/pr_fold/inputs.jsonl, and two key files: main.keys (the rows the pick can keep: fair, and
          for a not-hard row the same kind of change as a Kaggle task) and rest.keys (the other rows)
  texts   the report: per row its first draw that passed the checker, and what a script can check without a model
  freeze  the texts that passed -> results/folded_pr_texts.jsonl (id, base_id, text). An e-mail address in a text
          (an author's sign-off line, mostly) is replaced by user@example.com: the file is public. An address that
          the task's note, tests or fix use is test data and stays.

usage: python3 analysis/task_sampler/folded_pr.py inputs --run prod3
       python3 analysis/task_sampler/folded_pr.py texts --texts f1 f2     (f2: a second draw for the texts f1 failed)
       python3 analysis/task_sampler/folded_pr.py freeze --texts f1 f2
"""
import argparse, collections, json, re

import second_block_pick as pick
from written_pr import EMAIL, code_names

ROOT = pick.ROOT
W = ROOT / "runs/judge/pr_fold"
ROWS = ROOT / "data/outside/train_v3/train_v3.jsonl"
OUT = ROOT / "results/folded_pr_texts.jsonl"
NOTE = "\nRequirements:"
SETS = ("noted", "noted_hard")
QUESTIONS = ("added", "lost", "kept", "woven")
PASS = ("no", "no", "yes", "yes")
HEADING = re.compile(r"^[\s#*_>-]*requirements?[\s:*_]*$", re.I | re.M)      # a line that is only that word


def inputs(a):
    inp, got = pick.load(a.run)
    solved = pick.teacher_solved()
    rows = {k: r for k, r in inp.items() if r["set"] in SETS}
    ids = {r["id"] for r in rows.values()}
    text = {}
    for l in open(ROWS):
        t = json.loads(l)
        if t["instance_id"] in ids:
            text[t["instance_id"]] = t["problem_statement"]       # the whole text: the judge's input may be cut
    main, rest, recs = [], [], []
    for k, r in sorted(rows.items()):
        pr, sep, note = text[r["id"]].rpartition(NOTE)
        assert sep and pr.strip() and note.strip(), r["id"]
        recs.append({"key": r["id"], "base_id": r["base_id"], "set": r["set"], "repo": r["repo"], "pr_text": pr.strip(),
                     "requirements": note.strip()})
        ans = got.get(k)
        fair = ans and (ans["fair"] == "yes" or r["id"] in solved)
        ok = fair and (r["set"] == "noted_hard" or pick.matched(r, ans))
        (main if ok else rest).append(r["id"])
    W.mkdir(parents=True, exist_ok=True)
    (W / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (W / "main.keys").write_text("\n".join(main) + "\n")
    (W / "rest.keys").write_text("\n".join(rest) + "\n")
    print(f"{len(recs)} with-note PR rows ({dict(collections.Counter(r['set'] for r in recs))}); "
          f"main.keys {len(main)}, rest.keys {len(rest)}")
    lens = sorted(len(r["pr_text"]) for r in recs)
    print(f"author's text in characters: median {lens[len(lens) // 2]}, under 200: {sum(n < 200 for n in lens)}, "
          f"over 5,000: {sum(n > 5000 for n in lens)}")


def answers(run, stage):
    out = {}
    for f in (W / run / stage).glob("*.json"):
        o = json.loads(f.read_text())
        if o.get("answer"):
            out[o["key"]] = o["answer"]
    return out


def passed(c, text):
    """The checker's four answers are the passing ones, and no line of the text is a "Requirements" heading."""
    return tuple(c.get(q) for q in QUESTIONS) == PASS and not HEADING.search(text)


def gather(runs):
    """-> text {key: its first draw that passed, else its last draw}, check {key: that draw's answers}."""
    text, check = {}, {}
    for run in runs:
        t, c = answers(run, "write"), answers(run, "check")
        for k in t:
            if k not in check or not passed(check[k], text[k]):
                text[k], check[k] = t[k]["title"].strip() + "\n\n" + t[k]["body"].strip(), c.get(k, {})
        print(f"{run}: texts {len(t)}, checked {len(c)}")
    return text, check


def texts(a):
    recs = {r["key"]: r for r in map(json.loads, open(W / "inputs.jsonl"))}
    text, check = gather(a.texts)
    done = [k for k in sorted(text) if check[k]]
    ok = [k for k in done if passed(check[k], text[k])]
    print(f"rows {len(recs)}  texts written {len(text)}  checked {len(done)}  passed {len(ok)}")
    for q, bad in zip(QUESTIONS, ("yes", "yes", "no", "no")):
        ks = [k for k in done if check[k][q] == bad]
        print(f"  {q} = {bad}: {len(ks)}")
        for k in ks[:a.show]:
            print(f"    {k}: {check[k][q + '_evidence'][:200]}")
    print(f"  a line that is a Requirements heading: {sum(bool(HEADING.search(text[k])) for k in done)}")
    # what a script can check: the note's backticked pieces, the title, the author's lines, the length
    names = {k: code_names(recs[k]["requirements"]) for k in ok}
    gone = {k: [n for n in names[k] if n not in text[k]] for k in ok}
    print(f"passed texts: backticked pieces of the notes {sum(map(len, names.values()))}, not in the text word for word "
          f"{sum(map(len, gone.values()))} in {sum(bool(v) for v in gone.values())} texts")
    title = sum(text[k].split("\n", 1)[0].strip() == recs[k]["pr_text"].split("\n", 1)[0].strip() for k in ok)
    kept_lines, grew, tail = [], [], 0
    for k in ok:
        lines = [l.strip() for l in recs[k]["pr_text"].splitlines() if len(l.strip()) > 20]
        if lines:
            kept_lines.append(sum(l in text[k] for l in lines) / len(lines))
        grew.append(len(text[k]) - len(recs[k]["pr_text"]))
        note_lines = [l.strip("-* \t") for l in recs[k]["requirements"].splitlines() if len(l.strip()) > 20]
        tail += bool(note_lines) and all(l in text[k] for l in note_lines)      # the note copied line for line
    mid = lambda v: sorted(v)[len(v) // 2] if v else 0
    print(f"  title is the author's: {title} of {len(ok)}; author's lines (over 20 characters) still word for word: "
          f"median {mid(kept_lines):.0%}; characters added: median {mid(grew)}; note copied line for line: {tail}")


def freeze(a):
    recs = {r["key"]: r for r in map(json.loads, open(W / "inputs.jsonl"))}
    text, check = gather(a.texts)
    ok = [k for k in sorted(text) if check[k] and passed(check[k], text[k])]
    mail = {k for k in ok if EMAIL.search(text[k])}
    used = {}                                   # what the task itself uses: its note, its tests and its fix
    for l in open(ROWS):
        t = json.loads(l)
        if t["instance_id"] in mail:
            used[t["instance_id"]] = recs[t["instance_id"]]["requirements"] + t["test_patch"] + t["patch"]
    masked = set()

    def mask(k):
        def one(m):
            if m.group(0) in used[k]:
                return m.group(0)
            masked.add(k)
            return "user@example.com"
        return EMAIL.sub(one, text[k]) if k in mail else text[k]

    OUT.write_text("".join(json.dumps({"id": k, "base_id": recs[k]["base_id"], "set": recs[k]["set"],
                                       "text": mask(k)}) + "\n" for k in ok))
    print(f"wrote {OUT}: {len(ok)} texts ({dict(collections.Counter(recs[k]['set'] for k in ok))}), "
          f"{OUT.stat().st_size / 2**20:.1f} MB; an e-mail address replaced in {len(masked)} texts, "
          f"kept as test data in {len(mail - masked)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["inputs", "texts", "freeze"])
    ap.add_argument("--run", nargs="+")       # inputs: the judge runs
    ap.add_argument("--texts", nargs="+")     # texts, freeze: the writer's runs, in order
    ap.add_argument("--show", type=int, default=5)
    a = ap.parse_args()
    {"inputs": inputs, "texts": texts, "freeze": freeze}[a.step](a)
