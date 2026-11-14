"""Write a PR text for each task that has only an issue row, and check each text (docs/train_set_relevant.md
section 12). Inputs: analysis/task_sampler/written_pr.py inputs.

  --stage write   one Opus call per task: the issue, its requirements and the real PR text -> {title, body}
                  (training/judge/pr_text_prompt.md). The writer never sees the fix or the tests.
  --stage check   one Opus call per written text: three yes/no answers, each with a line of evidence
                  (training/judge/pr_text_check_prompt.md): added a fact, lost a requirement, reads as a PR text.
  --tamper add    a test of the checker: a made-up fact is put into every text, so it should answer added = yes
  --tamper lost   a made-up line is put into the requirements, so it should answer lost = yes

usage: envs/judge/bin/python training/judge/run_pr_text.py --run w1 --stage write|check [--tamper add|lost]
         [--keys-file F] [--concurrency 24] [--model claude-opus-5-5] [--effort medium]
Output: runs/judge/pr_text/<run>/<write | check | check_add | check_lost>/<key>.json {key, answer, cost_usd, ...}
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
OUT = ROOT / "runs/judge/pr_text"
PROMPT = {"write": ROOT / "training/judge/pr_text_prompt.md", "check": ROOT / "training/judge/pr_text_check_prompt.md"}
STR, YES_NO = {"type": "string"}, {"type": "string", "enum": ["yes", "no"]}
ANSWERS = ("added", "lost", "pr_form")
CHECK_KEYS = [k for a in ANSWERS for k in (f"{a}_evidence", a)]          # evidence before each answer
SCHEMA = {"write": {"title": STR, "body": STR}, "check": {k: STR if k.endswith("_evidence") else YES_NO for k in CHECK_KEYS}}
ADDED = "It also adds a `strict` keyword argument, `False` by default, that turns the new behaviour off."
LOST = "- The change must add a module-level constant `MAX_RETRY_BACKOFF_SECONDS` equal to `30`."


def schema(stage):
    props = SCHEMA[stage]
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def sources(r):
    return f"Repository: {r['repo']}\n\n" + "\n\n".join(
        f"<{name}>\n{r[name] or '(none)'}\n</{name}>" for name in ("issue", "requirements", "original_pr"))


def text_of(answer):
    """The PR text as a task shows it: title, blank line, description."""
    return answer["title"].strip() + "\n\n" + answer["body"].strip()


def written(out):
    return out if out and str(out.get("title", "")).strip() and str(out.get("body", "")).strip() else None


def checked(out):
    return out if out and all(out.get(k) in ("yes", "no") for k in ANSWERS) else None


def check_message(r, text, tamper):
    if tamper == "add":
        text = text + "\n\n" + ADDED
    if tamper == "lost":
        r = {**r, "requirements": (r["requirements"] + "\n" + LOST).strip()}
    return sources(r) + f"\n\n<written_text>\n{text}\n</written_text>\n\nAnswer the three questions."


async def main(a):
    name = f"check_{a.tamper}" if a.tamper else a.stage
    out_dir = OUT / a.run / name
    cwd = OUT / a.run / "_cwd"                    # an empty folder: the model has no files to look at
    cwd.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    recs = [json.loads(l) for l in open(a.inputs)]
    if a.keys_file:
        keep = set(open(a.keys_file).read().split())
        recs = [r for r in recs if r["key"] in keep]
    sysp = PROMPT[a.stage].read_text()
    (out_dir / "prompt.md").write_text(sysp)   # the prompt as it was for this run
    (out_dir / "run.json").write_text(json.dumps({
        "kind": f"pr_text_{name}", "model": a.model, "effort": a.effort, "prompt_sha": sha(PROMPT[a.stage]),
        "inputs": a.inputs, "n": len(recs), "started": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}, indent=1))

    if a.stage == "write":
        async def one(r):
            return await ask(sources(r) + "\n\nWrite the pull request text.", sysp, schema("write"), a, cwd, written)

        def show(o):
            return f"chars={len(text_of(o['answer'])) if o.get('answer') else 0}"
    else:
        texts = {}
        for r in recs:
            f = OUT / a.run / "write" / f"{r['key']}.json"
            if f.exists() and json.loads(f.read_text()).get("answer"):
                texts[r["key"]] = text_of(json.loads(f.read_text())["answer"])
        recs = [r for r in recs if r["key"] in texts]

        async def one(r):
            return await ask(check_message(r, texts[r["key"]], a.tamper), sysp, schema("check"), a, cwd, checked)

        def show(o):
            return " ".join(f"{k}={(o.get('answer') or {}).get(k)}" for k in ANSWERS)

    await run(f"{a.run}/{name}", recs, out_dir, a, one, show)
    print("PR_TEXT_DONE", a.run, name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", choices=["write", "check"], required=True)
    ap.add_argument("--tamper", choices=["add", "lost"])
    ap.add_argument("--inputs", default=str(OUT / "inputs.jsonl"))
    ap.add_argument("--keys-file")
    add_args(ap)
    asyncio.run(main(ap.parse_args()))
