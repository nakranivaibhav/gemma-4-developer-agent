"""On the VM: within tasks that were solved in some tries and not in others, how the solved and unsolved tries differ
(history compaction, rejected edits, calls, prompt size). Counts only. usage: python within_task.py <name> [<name> ...]"""
import collections as C
import json
import statistics as st
import sys

by = C.defaultdict(list)
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        ts = r.get("trace_stats") or {}
        try:
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        rej = 0
        for s in steps:
            o = json.dumps(s.get("observation") or {})
            for x in s.get("tool_calls") or []:
                if x.get("function_name") == "edit_file" and ("error_message" in o or '"error' in o[:60]):
                    rej += 1
        by[r["id"]].append(dict(solved=bool(r.get("resolved_kaggle")), summ=int(r.get("kaggle_summary_calls") or 0), rej=rej,
                                calls=int(r.get("tool_calls") or 0), mx=int(ts.get("max_prompt_tokens") or 0),
                                reads=int((ts.get("by_tool") or {}).get("read_file") or 0)))
mixed = {k: v for k, v in by.items() if any(t["solved"] for t in v) and not all(t["solved"] for t in v)}
print("tasks", len(by), "| solved in some tries but not all:", len(mixed))
for label, pick in (("solved tries", True), ("unsolved tries", False)):
    ts = [t for v in mixed.values() for t in v if t["solved"] is pick]
    print("  %s of those tasks: n %d | with a history summary %.0f%% | with a rejected edit %.0f%% | calls median %.0f | "
          "reads median %.0f | max prompt median %.0f"
          % (label, len(ts), 100 * sum(t["summ"] > 0 for t in ts) / len(ts), 100 * sum(t["rej"] > 0 for t in ts) / len(ts),
             st.median(t["calls"] for t in ts), st.median(t["reads"] for t in ts), st.median(t["mx"] for t in ts)))
for label, f in (("never solved tasks", lambda v: not any(t["solved"] for t in v)),
                 ("always solved tasks", lambda v: all(t["solved"] for t in v))):
    ts = [t for v in by.values() if f(v) for t in v]
    print("  %s: tries %d | with a history summary %.0f%% | with a rejected edit %.0f%% | calls median %.0f"
          % (label, len(ts), 100 * sum(t["summ"] > 0 for t in ts) / max(1, len(ts)),
             100 * sum(t["rej"] > 0 for t in ts) / max(1, len(ts)), st.median(t["calls"] for t in ts) if ts else 0))
