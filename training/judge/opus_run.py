"""One structured Opus call, and a resumable parallel run of such calls over records. Used by the fair + match
judge (run_fair_match.py) and the PR text writer (run_pr_text.py).

Same machinery as run_triage.py: the local Claude Code login, no tools, no user or project settings, the weekly usage
cap (usage_guard.Cap) before each new record, and a pause of all workers when a call fails on a usage limit.
"""
import asyncio
import json
import time

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
from run_judge import looks_like_limit
from usage_guard import Cap


def add_args(ap):
    """The settings every such run takes."""
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--pause-minutes", type=float, default=3)
    ap.add_argument("--cap-7d", type=float, default=0.92)  # user 2026-11-04: weekly cap at most 92%
    ap.add_argument("--probe-seconds", type=float, default=60)


async def ask(prompt, sysp, schema, a, cwd, parse=lambda out: out):
    """One call. -> {seconds, error, cost_usd, usage, turns, api_error_status, answer}; answer is
    parse(structured output), and None when the call gave no usable one (error then says why)."""
    opts = ClaudeAgentOptions(
        model=a.model, cwd=str(cwd), system_prompt=sysp, tools=[],   # no tools: everything is in the message
        mcp_servers={}, strict_mcp_config=True,   # nor the account's connectors: their tool list is 64k tokens a call
        setting_sources=[], max_turns=a.max_turns, effort=a.effort,
        output_format={"type": "json_schema", "schema": schema},
    )
    t0, res, err = time.time(), None, None
    try:
        async for m in query(prompt=prompt, options=opts):
            if isinstance(m, ResultMessage):
                res = m
    except Exception as e:  # transport errors, CLI exits
        err = f"{type(e).__name__}: {e}"
    out = {"seconds": round(time.time() - t0, 1), "error": err}
    if res is not None:
        out.update(cost_usd=res.total_cost_usd, usage=res.usage, turns=res.num_turns,
                   api_error_status=res.api_error_status, answer=parse(res.structured_output))
        if res.is_error and not out["error"]:
            out["error"] = f"result error: {str(res.result)[:500]}"
        if out["answer"] is None and not out["error"]:
            out["error"] = f"no structured output: {str(res.result)[:500]}"
    return out


async def run(name, recs, out_dir, a, one, show=lambda o: ""):
    """Call `one(record) -> dict` for every record that has no answer yet, a.concurrency at a time, and write each
    result to out_dir/<key>.json. A file with an "answer" is done, so a stopped run resumes where it left off."""
    todo = asyncio.Queue()
    for r in recs:
        f = out_dir / f"{r['key']}.json"
        if not (f.exists() and json.loads(f.read_text()).get("answer")):
            todo.put_nowait(r)
    print(f"{name}: {todo.qsize()} to do ({len(recs) - todo.qsize()} already done)", flush=True)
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
            o = {"key": r["key"], **await one(r)}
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
            print(f"DONE {r['key']} {show(o)} ${o.get('cost_usd') or 0:.3f} {o['seconds']}s turns={o.get('turns')} "
                  f"err={bool(o['error'])}", flush=True)

    await asyncio.gather(*[worker() for _ in range(a.concurrency)])
