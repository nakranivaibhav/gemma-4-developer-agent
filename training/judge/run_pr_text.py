"""Write a PR text for a task, and check each text (docs/train_set_relevant.md sections 12 and 13).

  --task pr     a task that has only an issue row: the text is written from the issue, its requirements and the real
                PR text. Inputs: analysis/task_sampler/written_pr.py inputs. Output under runs/judge/pr_text/.
  --task fold   a PR row that needs its "Requirements:" note: the note is worked into the author's PR text
                (pr_fold_prompt.md). Inputs: analysis/task_sampler/folded_pr.py inputs. Output under runs/judge/pr_fold/.

  --stage write   one Opus call per task: the issue, its requirements and the real PR text -> {title, body}
                  (training/judge/pr_text_prompt.md). The writer never sees the fix or the tests.
  --stage check   one Opus call per written text: yes/no answers, each with a line of evidence. pr
                  (pr_text_check_prompt.md): added a fact, lost a requirement, reads as a PR text. fold
                  (pr_fold_check_prompt.md): added, lost, the author's text is kept, the facts are part of the description.
  --tamper add    a test of the checker: a made-up fact is put into every text, so it should answer added = yes
  --tamper lost   a made-up line is put into the requirements, so it should answer lost = yes
  --tamper block  fold only: the text is the author's text with the note's list under it, so it should answer woven = no

usage: envs/judge/bin/python training/judge/run_pr_text.py --run w1 --stage write|check [--task fold]
         [--tamper add|lost|block] [--hint "..."] [--keys-file F] [--concurrency 24] [--model claude-opus-5-5] [--effort medium]
Output: runs/judge/<pr_text | pr_fold>/<run>/<write | check | check_<tamper>>/<key>.json {key, answer, cost_usd, ...}
A task with an answer file is skipped, so a stopped run resumes where it left off.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from opus_run import add_args, ask, run
from run_judge import sha

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / "training/judge"
OUT = {"pr": ROOT / "runs/judge/pr_text", "fold": ROOT / "runs/judge/pr_fold"}
PROMPT = {("pr", "write"): J / "pr_text_prompt.md", ("pr", "check"): J / "pr_text_check_prompt.md",
          ("fold", "write"): J / "pr_fold_prompt.md", ("fold", "check"): J / "pr_fold_check_prompt.md"}
SOURCES = {"pr": ("issue", "requirements", "original_pr"), "fold": ("pr_text", "requirements")}
ANSWERS = {"pr": ("added", "lost", "pr_form"), "fold": ("added", "lost", "kept", "woven")}
PASS = {"pr": ("no", "no", "yes"), "fold": ("no", "no", "yes", "yes")}    # the answers of a text that passed
STR, YES_NO = {"type": "string"}, {"type": "string", "enum": ["yes", "no"]}
ADDED = "It also adds a `strict` keyword argument, `False` by default, that turns the new behaviour off."
LOST = "- The change must add a module-level constant `MAX_RETRY_BACKOFF_SECONDS` equal to `30`."


def schema(task, stage):
    props = {"title": STR, "body": STR}
    if stage == "check":                          # evidence before each answer
        props = {k: t for a in ANSWERS[task] for k, t in ((f"{a}_evidence", STR), (a, YES_NO))}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def sources(r, task):
    return f"Repository: {r['repo']}\n\n" + "\n\n".join(
        f"<{name}>\n{r[name] or '(none)'}\n</{name}>" for name in SOURCES[task])


def text_of(answer):
    """The PR text as a task shows it: title, blank line, description."""
    return answer["title"].strip() + "\n\n" + answer["body"].strip()


def written(out):
    return out if out and str(out.get("title", "")).strip() and str(out.get("body", "")).strip() else None


def check_message(r, text, tamper, task):
    if tamper == "add":
        text = text + "\n\n" + ADDED
    if tamper == "lost":
        r = {**r, "requirements": (r["requirements"] + "\n" + LOST).strip()}
    if tamper == "block":
        text = r["pr_text"].strip() + "\n\n" + r["requirements"].strip()
    return sources(r, task) + f"\n\n<written_text>\n{text}\n</written_text>\n\nAnswer the questions."


async def main(a):
    name = f"check_{a.tamper}" if a.tamper else a.stage
    out, answers = OUT[a.task], ANSWERS[a.task]
    a.inputs = a.inputs or str(out / "inputs.jsonl")
    out_dir = out / a.run / name
    cwd = out / a.run / "_cwd"                    # an empty folder: the model has no files to look at
    cwd.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    recs = [json.loads(l) for l in open(a.inputs)]
    if a.keys_file:
        keep = set(open(a.keys_file).read().split())
        recs = [r for r in recs if r["key"] in keep]
    prompt = PROMPT[a.task, a.stage]
    sysp = prompt.read_text()
    (out_dir / "prompt.md").write_text(sysp)   # the prompt as it was for this run
    (out_dir / "run.json").write_text(json.dumps({
        "kind": f"{out.name}_{name}", "model": a.model, "effort": a.effort, "prompt_sha": sha(prompt),
        "inputs": a.inputs, "hint": a.hint, "n": len(recs), "started": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}, indent=1))

    if a.stage == "write":
        async def one(r):
            return await ask(sources(r, a.task) + "\n\nWrite the pull request text." + (" " + a.hint if a.hint else ""),
                             sysp, schema(a.task, "write"), a, cwd, written)

        def show(o):
            return f"chars={len(text_of(o['answer'])) if o.get('answer') else 0}"
    else:
        texts = {}
        for r in recs:
            f = out / a.run / "write" / f"{r['key']}.json"
            if f.exists() and json.loads(f.read_text()).get("answer"):
                texts[r["key"]] = text_of(json.loads(f.read_text())["answer"])
        recs = [r for r in recs if r["key"] in texts]

        def checked(o):
            return o if o and all(o.get(k) in ("yes", "no") for k in answers) else None

        async def one(r):
            return await ask(check_message(r, texts[r["key"]], a.tamper, a.task), sysp, schema(a.task, "check"),
                             a, cwd, checked)

        def show(o):
            return " ".join(f"{k}={(o.get('answer') or {}).get(k)}" for k in answers)

    await run(f"{a.run}/{name}", recs, out_dir, a, one, show)
    print("PR_TEXT_DONE", a.run, name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", choices=["write", "check"], required=True)
    ap.add_argument("--task", choices=["pr", "fold"], default="pr")
    ap.add_argument("--tamper", choices=["add", "lost", "block"])
    ap.add_argument("--inputs")               # default: the task's inputs.jsonl
    ap.add_argument("--hint")                 # write: a sentence put after the request (a later draw of a failed text)
    ap.add_argument("--keys-file")
    add_args(ap)
    asyncio.run(main(ap.parse_args()))
