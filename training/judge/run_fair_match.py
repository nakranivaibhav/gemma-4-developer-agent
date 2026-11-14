"""Run the fair + match judge (training/judge/fair_match_prompt.md) over the inputs written by
analysis/task_sampler/second_block.py: one Opus call per task, no tools, yes/no answers with a line of evidence each.

usage:
  envs/judge/bin/python training/judge/run_fair_match.py --run v1 --inputs runs/judge/fair_match/inputs/similar.jsonl ...
         [--keys-file F] [--concurrency 24] [--model claude-opus-5-5] [--effort medium]

Output: runs/judge/fair_match/<run>/<key>.json  {key, set, id, kaggle (ids in the order shown), answer, cost_usd, ...}
        runs/judge/fair_match/<run>/run.json     the settings of the run (model, effort, prompt sha)
A task with an answer file is skipped, so a stopped run resumes where it left off.

Same machinery as run_triage.py: the local Claude Code login, no user or project settings, the weekly usage cap
(usage_guard.Cap) before each new task, and a pause of all workers when a call fails on a usage limit.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
from run_judge import looks_like_limit, sha
from usage_guard import Cap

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


async def judge_one(r, a, sysp, cwd):
    opts = ClaudeAgentOptions(
        model=a.model, cwd=str(cwd), system_prompt=sysp, tools=[],   # no tools: everything is in the message
        mcp_servers={}, strict_mcp_config=True,   # nor the account's connectors: their tool list is 64k tokens a call
        setting_sources=[], max_turns=a.max_turns, effort=a.effort,
        output_format={"type": "json_schema", "schema": schema(len(r["kaggle"]))},
    )
    t0, res, err = time.time(), None, None
    try:
        async for m in query(prompt=message(r), options=opts):
            if isinstance(m, ResultMessage):
                res = m
    except Exception as e:  # transport errors, CLI exits
        err = f"{type(e).__name__}: {e}"
    out = {"key": r["key"], "set": r["set"], "id": r["id"], "kaggle": [k["id"] for k in r["kaggle"]],
           "seconds": round(time.time() - t0, 1), "error": err}
    if res is not None:
        out.update(cost_usd=res.total_cost_usd, usage=res.usage, turns=res.num_turns,
                   api_error_status=res.api_error_status, answer=answer(r, res.structured_output))
        if res.is_error and not out["error"]:
            out["error"] = f"result error: {str(res.result)[:500]}"
        if out["answer"] is None and not out["error"]:
            out["error"] = f"no structured output: {str(res.result)[:500]}"
    return out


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
    todo = asyncio.Queue()
    for r in recs:
        f = out_dir / f"{r['key']}.json"
        if not (f.exists() and json.loads(f.read_text()).get("answer")):
            todo.put_nowait(r)
    print(f"{a.run}: {todo.qsize()} to judge ({len(recs) - todo.qsize()} already done)", flush=True)
    gate = asyncio.Event()
    gate.set()
    cap = Cap(1.0, a.cap_7d, every=a.probe_seconds, log=lambda m: print(m, flush=True))
    tries = {}

    async def worker():
        while not todo.empty():
            await gate.wait()
            await cap.wait()
            if todo.empty():
                break
            r = await todo.get()
            o = await judge_one(r, a, sysp, cwd)
            tries[r["key"]] = tries.get(r["key"], 0) + 1
            if looks_like_limit(o):
                print(f"LIMIT {r['key']}: {o['error'][:160]} -> pausing {a.pause_minutes} min", flush=True)
                todo.put_nowait(r)
                if gate.is_set():
                    gate.clear()
                    await asyncio.sleep(a.pause_minutes * 60)
                    gate.set()
                continue
            if o["error"] and tries[r["key"]] < a.retries:   # a failed call (no usable answer) gets another go
                print(f"RETRY {r['key']}: {o['error'][:160]}", flush=True)
                todo.put_nowait(r)
                continue
            (out_dir / f"{r['key']}.json").write_text(json.dumps(o, indent=1))
            v = o.get("answer") or {}
            same = "".join("Y" if m["same"] == "yes" else "." for m in v.get("match", []))
            print(f"DONE {r['key']} fair={v.get('fair')} gap={v.get('fair_gap')} match={same} "
                  f"${o.get('cost_usd') or 0:.3f} {o['seconds']}s turns={o.get('turns')} err={bool(o['error'])}", flush=True)

    await asyncio.gather(*[worker() for _ in range(a.concurrency)])
    print("FAIR_MATCH_DONE", a.run, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--keys-file")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--prompt", default=str(ROOT / "training/judge/fair_match_prompt.md"))
    ap.add_argument("--pause-minutes", type=float, default=3)
    ap.add_argument("--cap-7d", type=float, default=0.92)  # user 2026-11-04: weekly cap at most 92%
    ap.add_argument("--probe-seconds", type=float, default=60)
    asyncio.run(main(ap.parse_args()))
