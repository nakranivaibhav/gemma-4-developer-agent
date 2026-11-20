"""Send rubric requests to Claude Opus through the local Claude Code login: one single-shot call per request, no
tools, no project or user settings. Same input and output files as run_model.py.

usage: envs/judge/bin/python training/rl/rubric/run_opus.py <requests.jsonl> <answers.jsonl> [--model
       claude-opus-5-5] [--effort high] [--concurrency 4] [--limit N] [--cap-7d 0.92]
  requests.jsonl rows carry {id, messages: [system, user]}; answers.jsonl gets {id, text, usage, cost_usd, seconds,
  error}. An id already answered without an error is skipped, so a stopped run resumes.

The call follows training/judge/run_judge.py (claude_agent_sdk, model + effort). Before each call the weekly usage is
read with training/judge/usage_guard.py; at or above --cap-7d no new call starts until the window resets.
"""
import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "judge"))
from usage_guard import Cap  # noqa: E402

NO_TOOLS = ["Bash", "Read", "Grep", "Glob", "Write", "Edit", "MultiEdit", "NotebookEdit", "WebFetch", "WebSearch",
            "Task", "Agent", "TodoWrite"]


async def one(req: dict, a, cwd: str) -> dict:
    system, user = req["messages"][0]["content"], req["messages"][1]["content"]
    opts = ClaudeAgentOptions(model=a.model, cwd=cwd, system_prompt=system, allowed_tools=[],
                              disallowed_tools=NO_TOOLS, setting_sources=[], max_turns=1, effort=a.effort)
    t0, res, err = time.time(), None, None
    try:
        async for m in query(prompt=user, options=opts):
            if isinstance(m, ResultMessage):
                res = m
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:300]
    row = {"id": req["id"], "text": "", "error": err, "seconds": round(time.time() - t0, 1)}
    if res is not None:
        row.update(text=res.result or "", usage=res.usage, cost_usd=res.total_cost_usd)
        if (res.is_error or not res.result) and not err:
            row["error"] = f"result error: {str(res.result)[:300]}"
    return row


async def main(a) -> None:
    done = set()
    if Path(a.answers).exists():
        done = {r["id"] for r in map(json.loads, open(a.answers)) if not r.get("error")}
    todo = [r for r in map(json.loads, open(a.requests)) if r["id"] not in done]
    todo = todo[: a.limit] if a.limit else todo
    cap, sem = Cap(cap_5h=1.0, cap_7d=a.cap_7d), asyncio.Semaphore(a.concurrency)
    n = {"calls": 0, "errors": 0, "cost_usd": 0.0}
    cwd = tempfile.mkdtemp(prefix="rubric_opus_")          # an empty folder: nothing for the model to look at

    async def work(req: dict) -> None:
        async with sem:
            await cap.wait()
            row = await one(req, a, cwd)
        n["calls"] += 1
        n["errors"] += bool(row["error"])
        n["cost_usd"] += row.get("cost_usd") or 0
        with open(a.answers, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{row['id']} {row['seconds']} s" + (f" ERROR {row['error']}" if row["error"] else ""), flush=True)

    await asyncio.gather(*(work(r) for r in todo))
    print(f"skipped {len(done)} already answered; {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("requests")
    ap.add_argument("answers")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap-7d", type=float, default=0.92)
    asyncio.run(main(ap.parse_args()))
