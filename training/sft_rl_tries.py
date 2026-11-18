"""The model's own solved tries from an RL run, as input rows for training/sft_takeover.py (rejection samples).

An RL run keeps one folder per try group (runs/rl/<run>_box/tries/step_NNNN/<run_id>/: ledger.jsonl + the captured
requests.jsonl.gz). This writes one row per model call of a solved try in the format of
kits/swe-agent/teacher/takeover.py export ({"state_id", "rollout_id", "task", "step", "author", "hunt", "solved",
"context", "target_thought", "target_full"}), rendered by the same code (sft_build.example_of), so the rows pack
together with the takeover rows. author is "self".

Picked per task (issue row and `_pr` row are one task): the solved tries with the fewest failed calls, then the fewest
tool calls, at most --per-task of them, no two with the same patch.

usage: uv run training/sft_rl_tries.py --tries runs/rl/e4b_small1_box/tries --steps 1-5 --per-task 3 \
           --time-minutes 8.0 --out runs/sft/self_e4b_small1/whole_in.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import sft_self  # noqa: E402  (first: it puts kits/swe-agent/teacher on sys.path)
import convert  # noqa: E402
import manifest  # noqa: E402
import render  # noqa: E402
import sft_build  # noqa: E402


TIME = re.compile(r"- Time allowance: [0-9.]+ minutes")


def solved_tries(tries_dir: Path, steps: range) -> list[dict]:
    out = []
    for led in sorted(glob.glob(str(tries_dir / "step_*" / "*" / "ledger.jsonl"))):
        step = int(re.search(r"step_(\d+)", led).group(1))
        if step not in steps or not Path(led).with_name("requests.jsonl.gz").exists():
            continue
        for line in open(led):
            r = json.loads(line)
            if r.get("resolved_kaggle"):
                out.append({"rid": f"{r['run_id']}/{r['id']}", "task": r["id"], "step": step, "dir": Path(led).parent,
                            "calls": r.get("tool_calls") or 0,
                            "patch": hashlib.sha1((r.get("patch") or "").encode()).hexdigest()})
    return out


def rows_of(try_: dict, counter, minutes: str | None = None) -> tuple[list[dict], int]:
    """One row per model call of the try, in call order; the count of calls whose tool result is an error.
    minutes: the task message's "- Time allowance: N minutes" line is rewritten to this value (the RL run showed its
    wall guard, 30.0; SFT evals and Kaggle show the agent's 8.0)."""
    rows = []
    for line in gzip.open(try_["dir"] / "requests.jsonl.gz", "rt"):
        q = json.loads(line)
        if q.get("rollout_id") != try_["rid"] or not (q.get("request") or {}).get("tools") or q.get("status") != 200:
            continue
        msg = manifest.reply_of(q)
        if not msg.get("tool_calls") and convert.text_of(msg.get("content")).strip() == convert.SENTINEL:
            continue
        q = sft_self.as_reply_with_thought(q)
        thought = (manifest.reply_of(q).get("reasoning_content") or "").strip()
        e = sft_build.example_of(counter, q, "channel")
        n = len(rows) + 1
        rows.append({"state_id": f"{try_['rid']}@{n}", "rollout_id": try_["rid"], "task": try_["task"], "call": n - 1,
                     "step": n, "author": "self", "hunt": False, "solved": True, "rl_step": try_["step"],
                     "context": TIME.sub(f"- Time allowance: {minutes} minutes", e["context"], 1) if minutes else e["context"],
                     "target_thought": sft_build.channel(thought) if thought else None,
                     "target_full": e["target"]})
    failed = 0
    for a, b in zip(rows, rows[1:]):                     # the tool result opens the next row's new text
        head = a["context"] + a["target_full"]
        if b["context"].startswith(head):
            failed += bool(re.search(r'"status":\s*"error"', b["context"][len(head):].split("<tool_response|>", 1)[0][:600]))
    return rows, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", required=True, help="the RL run's tries folder (step_NNNN/<run_id>/...)")
    ap.add_argument("--steps", default="1-5", help="RL steps to read, A-B (step 1 is the start adapter)")
    ap.add_argument("--per-task", type=int, default=3)
    ap.add_argument("--time-minutes", help="rewrite the task message's time allowance to this value, e.g. 8.0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.steps.split("-"))
    tries = solved_tries(ROOT / a.tries, range(lo, hi + 1))
    counter = render.GemmaCounter()
    cnt = collections.Counter(solved_tries=len(tries))
    by_task = collections.defaultdict(list)
    for t in tries:
        try:
            t["rows"], t["failed"] = rows_of(t, counter, a.time_minutes)
        except Exception as exc:  # noqa: BLE001  an odd action the template cannot render
            cnt["render_error_" + type(exc).__name__] += 1
            continue
        if not t["rows"]:
            cnt["no_rows"] += 1
            continue
        by_task[t["task"].removesuffix("_pr")].append(t)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for task, ts in sorted(by_task.items()):
            seen = set()
            for t in sorted(ts, key=lambda t: (t["failed"], t["calls"], t["rid"])):
                if t["patch"] in seen or len(seen) >= a.per_task:
                    continue
                seen.add(t["patch"])
                cnt["tries"] += 1
                cnt["rows"] += len(t["rows"])
                cnt["failed_calls"] += t["failed"]
                for r in t["rows"]:
                    f.write(json.dumps(r) + "\n")
    cnt["tasks"] = len(by_task)
    print(json.dumps(dict(cnt)))


if __name__ == "__main__":
    main()
