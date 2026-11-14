"""Run the fair + match judge (training/judge/fair_match_prompt.md) over the inputs written by
analysis/task_sampler/second_block.py: one Opus call per task, no tools, yes/no answers with a line of evidence each.

usage:
  envs/judge/bin/python training/judge/run_fair_match.py --run v1 --inputs runs/judge/fair_match/inputs/similar.jsonl ...
         [--keys-file F] [--concurrency 24] [--model claude-opus-5-5] [--effort medium]

Output: runs/judge/fair_match/<run>/<key>.json  {key, set, id, kaggle (ids in the order shown), answer, cost_usd, ...}
        runs/judge/fair_match/<run>/run.json     the settings of the run (model, effort, prompt sha)
A task with an answer file is skipped, so a stopped run resumes where it left off.

The calls and the resumable run are training/judge/opus_run.py's (the local Claude Code login, the weekly usage cap).
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from opus_run import add_args, ask, run
from run_judge import sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/judge/fair_match"
YES_NO = {"type": "string", "enum": ["yes", "no"]}
GAPS = ["none", "name", "exact_text", "extra_behaviour", "unclear_text"]


def schema(n):
    """Flat keys, evidence before each answer (a nested object per item broke structured output in run_judge.py)."""
    props = {"fair_evidence": {"type": "string"}, "fair_gap": {"type": "string", "enum": GAPS}, "fair": YES_NO}
    for i in range(1, n + 1):
        props[f"k{i}_reason"] = {"type": "string"}
        props[f"k{i}"] = YES_NO
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def message(r):
    kaggle = "\n\n".join(f"<K{i}>\n{k['text']}\n</K{i}>" for i, k in enumerate(r["kaggle"], 1))
    return (f"Repository: {r['repo']}\n\n<task_text>\n{r['text']}\n</task_text>\n\n"
            f"<reference_fix>\n{r['fix']}\n</reference_fix>\n\n"
            f"<hidden_tests>\nTests that must pass: {r['required']}\n\n{r['tests']}\n</hidden_tests>\n\n"
            f"<kaggle_tasks>\n{kaggle}\n</kaggle_tasks>\n\n"
            f"Answer question 1, then question 2 for each of K1 to K{len(r['kaggle'])}.")


def answer(r, out):
    """The structured output as {fair, fair_gap, fair_evidence, match: [{id, same, reason}]}, None if incomplete."""
    if not out or out.get("fair") not in ("yes", "no"):
        return None
    match = [{"id": k["id"], "same": out.get(f"k{i}"), "reason": out.get(f"k{i}_reason", "")}
             for i, k in enumerate(r["kaggle"], 1)]
    if any(m["same"] not in ("yes", "no") for m in match):
        return None
    return {"fair": out["fair"], "fair_gap": out.get("fair_gap"), "fair_evidence": out.get("fair_evidence", ""),
            "match": match}


async def main(a):
    out_dir = OUT / a.run
    cwd = out_dir / "_cwd"                    # an empty folder: the judge has no files to look at
    cwd.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for p in a.inputs for l in open(p)]
    if a.keys_file:
        keep = set(open(a.keys_file).read().split())
        recs = [r for r in recs if r["key"] in keep]
    sysp = Path(a.prompt).read_text()
    (out_dir / "prompt.md").write_text(sysp)   # the prompt as it was for this run
    (out_dir / "run.json").write_text(json.dumps({
        "kind": "fair_match", "model": a.model, "effort": a.effort, "prompt": a.prompt, "prompt_sha": sha(a.prompt),
        "inputs": a.inputs, "n": len(recs), "started": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}, indent=1))

    async def one(r):
        got = await ask(message(r), sysp, schema(len(r["kaggle"])), a, cwd, lambda out: answer(r, out))
        return {"set": r["set"], "id": r["id"], "kaggle": [k["id"] for k in r["kaggle"]], **got}

    def show(o):
        v = o.get("answer") or {}
        same = "".join("Y" if m["same"] == "yes" else "." for m in v.get("match", []))
        return f"fair={v.get('fair')} gap={v.get('fair_gap')} match={same}"

    await run(a.run, recs, out_dir, a, one, show)
    print("FAIR_MATCH_DONE", a.run, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--keys-file")
    ap.add_argument("--prompt", default=str(ROOT / "training/judge/fair_match_prompt.md"))
    add_args(ap)
    asyncio.run(main(ap.parse_args()))
