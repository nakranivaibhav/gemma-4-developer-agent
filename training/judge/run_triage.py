"""Run the Opus triage agent over triage packets (training/judge/triage_packets.py), one JSON label per task
(2026-11-02).

usage:
  envs/judge/bin/python training/judge/run_triage.py --run triage_cal_r1 --ids-file F --packets DIR
         [--concurrency 8] [--model claude-opus-5-5] [--effort medium] [--prompt training/judge/triage_prompt.md]

Output: runs/judge/<run>/<id>.json  {id, label, cost_usd, usage, turns, seconds, error}
        runs/judge/<run>/run.json    the settings of the run (model, effort, prompt sha)
A task with an existing label file is skipped, so a stopped run resumes where it left off.

Same machinery as run_judge.py: the local Claude Code login, tools Read / Grep / Glob inside the packet folder only,
no user or project settings; usage-limit failures pause all workers and requeue the task; the 5-hour / 7-day usage
cap (usage_guard.Cap) gates each new task.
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
CATS = ["bug_fix", "feature", "enhancement", "deprecation_removal", "perf", "refactor", "docs", "tooling_ci",
        "compat_deps", "other"]
ENUMS = {
    "category": CATS,
    "secondary_category": CATS + ["none"],
    "confidence": ["high", "medium", "low"],
    "host_exclusion": ["none", "docs_only", "mechanical_refactor", "large_scale_change"],
    "issue_kind": ["pr_description", "bug_report", "minimal"],
    "location_given": ["file", "symbol", "behaviour_only", "none"],
    "fix_spec": ["exact", "clear", "vague"],
    "needs_new_api": ["yes", "no"],
    "names_stated": ["yes", "no"],
    "fix_scope": ["one_line", "small_local", "multi_place", "large"],
    "domain_knowledge": ["none", "library", "spec"],
    "difficulty": ["1", "2", "3", "4", "5"],
}
TEXT = ["category_reason", "other_category", "exclusion_reason", "summary", "area", "hard_reason"]
ORDER = ["category", "other_category", "category_reason", "secondary_category", "confidence", "host_exclusion",
         "exclusion_reason", "summary", "area", "issue_kind", "location_given", "fix_spec", "needs_new_api",
         "names_stated", "fix_scope", "domain_knowledge", "hard_reason", "difficulty"]
SCHEMA = {
    "type": "object",
    "properties": {k: ({"type": "string", "enum": ENUMS[k]} if k in ENUMS else {"type": "string"}) for k in ORDER},
    "required": ORDER,
    "additionalProperties": False,
}


def system_prompt(path):
    return Path(path).read_text().replace("{TODAY}", time.strftime("%Y-%m-%d", time.gmtime()))


async def triage_one(tid, a, sysp):
    opts = ClaudeAgentOptions(
        model=a.model,
        cwd=str(Path(a.packets) / tid),
        system_prompt=sysp,
        allowed_tools=["Read", "Grep", "Glob"],
        disallowed_tools=["Bash", "Write", "Edit", "MultiEdit", "NotebookEdit", "WebFetch", "WebSearch", "Task",
                          "Agent", "TodoWrite"],
        setting_sources=[],
        max_turns=a.max_turns,
        output_format={"type": "json_schema", "schema": SCHEMA},
        effort=a.effort,
    )
    t0, res, err = time.time(), None, None
    try:
        async for m in query(prompt=f"Triage task {tid}. Start with TASK.md and SIZE.md.", options=opts):
            if isinstance(m, ResultMessage):
                res = m
    except Exception as e:  # transport errors, CLI exits
        err = f"{type(e).__name__}: {e}"
    out = {"id": tid, "seconds": round(time.time() - t0, 1), "error": err}
    if res is not None:
        out.update(cost_usd=res.total_cost_usd, usage=res.usage, turns=res.num_turns,
                   model_usage=res.model_usage, api_error_status=res.api_error_status,
                   label=res.structured_output)
        if res.is_error and not out["error"]:
            out["error"] = f"result error: {str(res.result)[:500]}"
        if out.get("label") is None and not out["error"]:
            out["error"] = f"no structured output: {str(res.result)[:500]}"
    return out


async def main(a):
    out_dir = ROOT / "runs/judge" / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    sysp = system_prompt(a.prompt)
    (out_dir / "run.json").write_text(json.dumps({
        "kind": "triage", "model": a.model, "effort": a.effort, "prompt": a.prompt, "prompt_sha": sha(a.prompt),
        "packets": a.packets, "n": len(ids), "started": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}, indent=1))
    todo = asyncio.Queue()
    for t in ids:
        f = out_dir / f"{t}.json"
        if not (f.exists() and json.loads(f.read_text()).get("label")):
            todo.put_nowait(t)
    print(f"{a.run}: {todo.qsize()} to triage ({len(ids) - todo.qsize()} already done)", flush=True)
    gate = asyncio.Event()
    gate.set()
    cap = Cap(a.cap_5h, a.cap_7d, every=a.probe_seconds, log=lambda m: print(m, flush=True))

    async def worker():
        while not todo.empty():
            await gate.wait()
            await cap.wait()
            if todo.empty():
                break
            t = await todo.get()
            o = await triage_one(t, a, sysp)
            if looks_like_limit(o):
                print(f"LIMIT {t}: {o['error'][:160]} -> pausing {a.pause_minutes} min", flush=True)
                todo.put_nowait(t)
                if gate.is_set():
                    gate.clear()
                    await asyncio.sleep(a.pause_minutes * 60)
                    gate.set()
                continue
            (out_dir / f"{t}.json").write_text(json.dumps(o, indent=1))
            v = o.get("label") or {}
            print(f"DONE {t} cat={v.get('category')} 2nd={v.get('secondary_category')} conf={v.get('confidence')} "
                  f"excl={v.get('host_exclusion')} ${o.get('cost_usd') or 0:.3f} {o['seconds']}s "
                  f"err={bool(o['error'])}", flush=True)

    await asyncio.gather(*[worker() for _ in range(a.concurrency)])
    print("TRIAGE_DONE", a.run, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--packets", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--prompt", default=str(ROOT / "training/judge/triage_prompt.md"))
    ap.add_argument("--pause-minutes", type=float, default=20)
    ap.add_argument("--cap-5h", type=float, default=0.90)
    ap.add_argument("--cap-7d", type=float, default=0.92)  # user 2026-11-04: weekly cap at most 92%
    ap.add_argument("--probe-seconds", type=float, default=60)
    asyncio.run(main(ap.parse_args()))
