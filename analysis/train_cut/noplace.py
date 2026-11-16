"""Rewrite hard train texts so they no longer say where the change goes, and check every rewrite four ways.

Why: at difficulty 4, 76% of Kaggle's sample texts give no place for the change; the cut has 42% (vague_scan.py).
A text without the place is still fair as long as it keeps what the hidden tests need, so this gap can be closed.

Stages, in order (each one resumes; a task with an answer file is skipped):
  inputs   the cut's tasks at --difficulty whose text names a file or a symbol -> inputs.jsonl
  write    one Opus call a task: old text + fix + tests -> the text without the place (noplace_prompt.md)
  check    one Opus call a text: added / lost / place (noplace_check_prompt.md)
           --tamper add     a made-up fact is put into every text, so the checker should answer added = yes
           --tamper rename  a name the tests use is altered in every text, so it should answer added or lost = yes
  export   the changed texts as inputs for the two judges that already exist:
               fair.jsonl   -> training/judge/run_fair_match.py   (is the task still fair on the new text)
               rows.jsonl   -> training/judge/triage_packets.py + run_triage.py   (the labels of the new text)
  report   joins all of it: one row a task in results.csv (no text) and the accepted texts in accepted.jsonl.
           A text is accepted when the checker says nothing added, nothing lost; every backticked name of the old
           text that the tests use is still there; the fair judge says fair; the labeller says no place.

Everything is written under <main>/runs/judge/noplace/<run>/ (local). The Opus calls are training/judge/opus_run.py's:
the local Claude Code login, no tools, the weekly usage cap.

usage: <main>/envs/judge/bin/python analysis/train_cut/noplace.py <main> --run r1 --stage inputs|write|check|export|report
         [--difficulty 45] [--tamper add|rename] [--keys-file F] [--concurrency 24] [--model claude-opus-5-5] [--effort medium]
"""
import argparse
import asyncio
import collections as C
import csv
import glob
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STR, YES_NO = {"type": "string"}, {"type": "string", "enum": ["yes", "no"]}
ANSWERS = ("added", "lost", "place")
ADDED = "It also adds a `strict` keyword argument, `False` by default, that turns the new behaviour off."
TICK = re.compile(r"`([^`\n]{2,80})`")


def schema(stage):
    if stage == "write":
        props = {"title": STR, "body": STR, "removed": STR, "changed": YES_NO}
    else:                                         # evidence before each answer
        props = {k: t for a in ANSWERS for k, t in ((a + "_evidence", STR), (a, YES_NO))}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def text_of(answer):
    return (answer["title"].strip() + "\n\n" + answer["body"].strip()).strip()


def given(r):
    return (f"<reference_fix>\n{r['fix']}\n</reference_fix>\n\n"
            f"<hidden_tests>\nTests that must pass: {r['required']}\n\n{r['tests']}\n</hidden_tests>")


def names_needed(r):
    """Backticked names of the old text that the test changes use: the script's own check that none is lost."""
    names = {m.strip("()") for m in TICK.findall(r["text"])}
    return sorted(n for n in names if n and (n in r["tests"] or n.split("(")[0] in r["tests"]))


def rename(r, text):
    """The text with one name the tests use altered, or None when it has none."""
    for n in names_needed(r):
        if "`%s" % n in text and re.fullmatch(r"[\w.]+", n):
            return text.replace("`%s" % n, "`%s_v2" % n)
    return None


def answer_of(f):
    return json.loads(f.read_text()).get("answer") if f.exists() else None


def stage_inputs(a, out):
    main = a.main
    rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(f"{main}/data/outside/{a.cut}/{a.cut}.jsonl")}
    judged = C.defaultdict(list)                  # the fix, tests and Kaggle texts each task was judged with
    for f in sorted(glob.glob(f"{main}/runs/judge/fair_match/inputs/*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            judged[r["id"]].append(r)
            judged[r["base_id"]].append(r)
    n = 0
    with open(out / "inputs.jsonl", "w") as f:
        for c in csv.DictReader(open(f"{main}/runs/analysis/train_cut/{a.cut}.csv")):
            if c["difficulty"] not in a.difficulty or c["location_given"] not in ("symbol", "file"):
                continue
            j = (judged.get(c["id"]) or judged[c["base_id"]])[-1]
            f.write(json.dumps({"key": c["id"], "id": c["id"], "base_id": c["base_id"], "repo": c["repo"], "text_form": c["text"],
                                "difficulty": c["difficulty"], "location_given": c["location_given"], "fix_spec": c["fix_spec"],
                                "needs_new_api": c["needs_new_api"], "text": rows[c["id"]]["problem_statement"],
                                "fix": j["fix"], "tests": j["tests"], "required": j["required"], "kaggle": j["kaggle"]}) + "\n")
            n += 1
    print("inputs: %d tasks -> %s" % (n, out / "inputs.jsonl"))


async def stage_calls(a, out):
    sys.path.insert(0, a.main + "/training/judge")
    from opus_run import ask, run
    recs = [json.loads(l) for l in open(out / "inputs.jsonl")]
    if a.keys_file:
        keep = set(open(a.keys_file).read().split())
        recs = [r for r in recs if r["key"] in keep]
    name = "check_" + a.tamper if a.tamper else a.stage
    out_dir, cwd = out / name, out / "_cwd"       # an empty folder: the model has no files to look at
    out_dir.mkdir(exist_ok=True)
    cwd.mkdir(exist_ok=True)
    prompt = HERE / ("noplace_prompt.md" if a.stage == "write" else "noplace_check_prompt.md")
    sysp = prompt.read_text()
    (out_dir / "prompt.md").write_text(sysp)      # the prompt as it was for this run
    (out_dir / "run.json").write_text(json.dumps({"kind": "noplace_" + name, "model": a.model, "effort": a.effort, "n": len(recs),
                                                  "started": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}, indent=1))
    if a.stage == "write":
        async def one(r):
            msg = f"Repository: {r['repo']}\n\n<task_text>\n{r['text']}\n</task_text>\n\n{given(r)}\n\nWrite the text without the place."
            return await ask(msg, sysp, schema("write"), a, cwd,
                             lambda o: o if o and str(o.get("title", "")).strip() and o.get("changed") in ("yes", "no") else None)

        def show(o):
            v = o.get("answer") or {}
            return "changed=%s chars=%d" % (v.get("changed"), len(text_of(v)) if v else 0)
    else:
        texts = {}
        for r in recs:
            w = answer_of(out / "write" / (r["key"] + ".json"))
            if w and w["changed"] == "yes":
                t = text_of(w)
                t = t + "\n\n" + ADDED if a.tamper == "add" else rename(r, t) if a.tamper == "rename" else t
                if t:
                    texts[r["key"]] = t
        recs = [r for r in recs if r["key"] in texts]

        async def one(r):
            msg = (f"Repository: {r['repo']}\n\n<old_text>\n{r['text']}\n</old_text>\n\n<new_text>\n{texts[r['key']]}\n</new_text>\n\n"
                   f"{given(r)}\n\nAnswer the questions.")
            return await ask(msg, sysp, schema("check"), a, cwd, lambda o: o if o and all(o.get(k) in ("yes", "no") for k in ANSWERS) else None)

        def show(o):
            return " ".join("%s=%s" % (k, (o.get("answer") or {}).get(k)) for k in ANSWERS)
    await run("noplace %s/%s" % (a.run, name), recs, out_dir, a, one, show)
    print("NOPLACE_DONE", a.run, name, flush=True)


def stage_export(a, out):
    pool = {}
    for l in open(a.main + "/runs/analysis/train_cut/pool.jsonl"):
        t = json.loads(l)
        pool[t["instance_id"]] = t
    n = 0
    with open(out / "fair.jsonl", "w") as fair, open(out / "rows.jsonl", "w") as rows, open(out / "changed.keys", "w") as keys:
        for l in open(out / "inputs.jsonl"):
            r = json.loads(l)
            w = answer_of(out / "write" / (r["key"] + ".json"))
            if not w or w["changed"] != "yes":
                continue
            new = text_of(w)
            fair.write(json.dumps({"key": r["key"], "set": "noplace", "id": r["id"], "base_id": r["base_id"], "repo": r["repo"], "text": new,
                                   "fix": r["fix"], "tests": r["tests"], "required": r["required"], "kaggle": r["kaggle"]}) + "\n")
            rows.write(json.dumps(dict(pool[r["id"]], problem_statement=new, hints_text="")) + "\n")
            keys.write(r["key"] + "\n")
            n += 1
    print("export: %d changed texts -> %s, %s, %s" % (n, out / "fair.jsonl", out / "rows.jsonl", out / "changed.keys"))


def stage_report(a, out):
    fair_dir = Path(a.main) / "runs/judge/fair_match" / ("noplace_" + a.run)
    label_dir = Path(a.main) / "runs/judge" / ("noplace_%s_label" % a.run)
    recs = [json.loads(l) for l in open(out / "inputs.jsonl")]
    res, accepted = [], []
    for r in recs:
        w = answer_of(out / "write" / (r["key"] + ".json"))
        row = {"id": r["id"], "difficulty": r["difficulty"], "text": r["text_form"], "needs_new_api": r["needs_new_api"],
               "old_location": r["location_given"], "old_fix_spec": r["fix_spec"], "old_words": len(r["text"].split()),
               "changed": w["changed"] if w else "", "new_words": "", "added": "", "lost": "", "place": "", "names_kept": "",
               "fair": "", "fair_gap": "", "new_location": "", "new_fix_spec": "", "new_difficulty": "", "new_names_stated": "", "accepted": "no"}
        if w and w["changed"] == "yes":
            new = text_of(w)
            c = answer_of(out / "check" / (r["key"] + ".json")) or {}
            fj = answer_of(fair_dir / (r["key"] + ".json")) or {}
            lf = label_dir / (r["key"] + ".json")
            lab = (json.loads(lf.read_text()).get("label") or {}) if lf.exists() else {}
            row.update(new_words=len(new.split()), added=c.get("added", ""), lost=c.get("lost", ""), place=c.get("place", ""),
                       names_kept="yes" if all(n in new for n in names_needed(r)) else "no",
                       fair=fj.get("fair", ""), fair_gap=fj.get("fair_gap", ""), new_location=lab.get("location_given", ""),
                       new_fix_spec=lab.get("fix_spec", ""), new_difficulty=str(lab.get("difficulty", "")), new_names_stated=lab.get("names_stated", ""))
            if (row["added"], row["lost"], row["names_kept"], row["fair"]) == ("no", "no", "yes", "yes") and row["new_location"] in ("none", "behaviour_only"):
                row["accepted"] = "yes"
                accepted.append({"id": r["id"], "text": new, "label": lab})
        res.append(row)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    with open(out / "accepted.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in accepted)
    ch = [x for x in res if x["changed"] == "yes"]
    med = lambda k, g: sorted(int(x[k]) for x in g)[len(g) // 2] if g else 0
    print("tasks %d | writer changed %d, left as it is %d, no answer %d" % (
        len(res), len(ch), sum(x["changed"] == "no" for x in res), sum(x["changed"] == "" for x in res)))
    print("changed texts: words (median) %d -> %d" % (med("old_words", ch), med("new_words", ch)))
    for k in ("added", "lost", "place", "names_kept", "fair", "fair_gap", "new_location", "new_fix_spec", "new_difficulty", "new_names_stated", "accepted"):
        print("  %-17s %s" % (k, dict(C.Counter(x[k] or "(none yet)" for x in ch).most_common())))
    for d in sorted({x["difficulty"] for x in res}):
        g = [x for x in ch if x["difficulty"] == d]
        print("  difficulty %s: changed %d | accepted %d | by tests need a new name: %s" % (
            d, len(g), sum(x["accepted"] == "yes" for x in g),
            {k: "%d of %d" % (sum(x["accepted"] == "yes" for x in g if x["needs_new_api"] == k), sum(x["needs_new_api"] == k for x in g)) for k in ("no", "yes")}))
    for name in ("add", "rename"):
        d = out / ("check_" + name)
        if d.exists():
            got = [answer_of(f) for f in d.glob("*.json") if f.name != "run.json"]
            got = [g for g in got if g]
            hit = sum(g["added"] == "yes" or (name == "rename" and g["lost"] == "yes") for g in got)
            print("checker test '%s': caught %d of %d" % (name, hit, len(got)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", choices=["inputs", "write", "check", "export", "report"], required=True)
    ap.add_argument("--cut", default="train_small_v4")
    ap.add_argument("--difficulty", default="45")
    ap.add_argument("--tamper", choices=["add", "rename"])
    ap.add_argument("--keys-file")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--pause-minutes", type=float, default=3)
    ap.add_argument("--cap-7d", type=float, default=0.92)     # user 2026-11-04: weekly cap at most 92%
    ap.add_argument("--probe-seconds", type=float, default=60)
    a = ap.parse_args()
    out = Path(a.main) / "runs/judge/noplace" / a.run
    out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("write", "check"):
        asyncio.run(stage_calls(a, out))
    else:
        {"inputs": stage_inputs, "export": stage_export, "report": stage_report}[a.stage](a, out)
