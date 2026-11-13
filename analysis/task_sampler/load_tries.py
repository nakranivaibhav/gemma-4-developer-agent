"""Read every try ledger of e4b_long1 into one JSONL table (read-only on the repo; output in runs/analysis/task_sampler)."""
import glob, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.rl.reward import classify  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler/tries.jsonl"
TR = ROOT / "runs/rl/e4b_long1_box/run/tries"
rows = []
n_dirs = n_noledger = 0
for d in sorted(glob.glob(str(TR / "step_*" / "*"))):
    n_dirs += 1
    name = os.path.basename(d)
    m = re.match(r"e4b_long1_s(\d+)_([0-9a-f]{8})_p(\d+)(_a\d+)?$", name)
    if not m:
        print("odd folder", name); continue
    led = os.path.join(d, "ledger.jsonl")
    start = None
    rl = os.path.join(d, "run.log")
    if os.path.exists(rl):
        for line in open(rl, errors="replace"):
            if line.startswith("START "):
                try:
                    start = float(line.split()[-1])
                except ValueError:
                    pass
                break
    rj = os.path.join(d, "rows.json")
    rowsj = json.load(open(rj)) if os.path.exists(rj) else None
    if not os.path.exists(led) or os.path.getsize(led) == 0:
        n_noledger += 1
        rows.append({"dir_step": int(m.group(1)), "uid8": m.group(2), "p": int(m.group(3)), "attempt": m.group(4),
                     "run_id": name, "no_ledger": True, "start": start, "rows_json": rowsj,
                     "task_ids": open(os.path.join(d, "task.ids")).read().split() if os.path.exists(os.path.join(d, "task.ids")) else None})
        continue
    lines = [json.loads(l) for l in open(led) if l.strip()]
    for r in lines:
        s, a = classify(r, "strict"), classify(r, "at_cut")
        ts = r.get("trace_stats") or {}
        o = r.get("outside") or {}
        rows.append({
            "dir_step": int(m.group(1)), "uid8": m.group(2), "p": int(m.group(3)), "attempt": m.group(4),
            "run_id": name, "id": r["id"], "n_ledger_rows": len(lines),
            "queued_at_step": ((r.get("settings") or {}).get("server") or {}).get("queued_at_step"),
            "start": start, "led_mtime": os.path.getmtime(led),
            "resolved": r.get("resolved"), "resolved_kaggle": r.get("resolved_kaggle"),
            "kaggle_cut": r.get("kaggle_cut"), "kaggle_s": r.get("kaggle_s"),
            "strict_reward": s.reward, "strict_kind": s.kind, "atcut_reward": a.reward, "atcut_kind": a.kind,
            "tool_calls": r.get("tool_calls"), "wall_seconds": r.get("wall_seconds"),
            "agent_seconds": r.get("agent_seconds"), "patch_chars": r.get("patch_chars"),
            "llm_calls": ts.get("llm_calls"), "by_tool": ts.get("by_tool"), "repeated_calls": ts.get("repeated_calls"),
            "tool_errors": ts.get("tool_errors"), "completion_tokens": ts.get("completion_tokens"),
            "prompt_tokens": ts.get("prompt_tokens"), "thinking_chars": ts.get("thinking_chars"),
            "ended_with": ts.get("ended_with"), "files_read": len(ts.get("files_read") or []),
            "files_edited": len(ts.get("files_edited") or []),
            "f2p_total": o.get("f2p_total"), "p2p_total": o.get("p2p_total"), "verify_seconds": o.get("verify_seconds"),
            "harness_error": (r.get("harness_error") or "")[:80],
            "rows_reward": (rowsj or {}).get("reward"), "rows_exclude": (rowsj or {}).get("exclude"),
            "rows_solved": (rowsj or {}).get("solved"),
            "trained_tokens": ((rowsj or {}).get("stats") or {}).get("trained_tokens"),
        })
with open(OUT, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print("dirs", n_dirs, "no ledger", n_noledger, "rows", len(rows), "->", OUT)
