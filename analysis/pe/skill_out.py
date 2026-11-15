"""On the VM: what the check skill printed in a run (finding kinds and the syntax-error message lines only, no code),
and what followed a CHECK_FAILED. usage: python skill_out.py <name>"""
import collections as C
import json
import re
import sys

name = sys.argv[1]
led = [json.loads(l) for l in open(f"runs/rl/{name}/ledger.jsonl")]
after, kinds, synt = C.Counter(), C.Counter(), C.Counter()
shape = None
for r in led:
    steps = json.load(open(r["trace"]))["steps"]
    calls = []
    for s in steps:
        for c in s.get("tool_calls") or []:
            calls.append((c.get("function_name"), c.get("arguments") or {}, s.get("observation") or {}))
    seen_fail = False
    for i, (fn, a, o) in enumerate(calls):
        if fn != "run_skill_script":
            continue
        text = json.dumps(o)
        if shape is None:
            shape = text[:260]
        for m in re.finditer(r"SYNTAX_ERROR: \S+ line (\d+): ([^\\]{0,90})", text):
            synt[m.group(2)[:60]] += 1
        ok = "CHECK_OK" in text
        kinds["CHECK_OK" if ok else "CHECK_FAILED"] += 1
        if not ok:
            nxt = calls[i + 1][0] if i + 1 < len(calls) else "(end of try)"
            after[nxt] += 1
    last = [json.dumps(o) for fn, a, o in calls if fn == "run_skill_script"]
    final_ok = bool(last) and "CHECK_OK" in last[-1]
    kinds[f"try: last check {'OK' if final_ok else ('FAILED' if last else 'none')}, solved={bool(r.get('resolved_kaggle'))}, exit={r.get('test_exit_code')}"] += 1
    ts = r.get("trace_stats") or {}
    kinds["by_tool has run_skill_script"] += "run_skill_script" in (ts.get("by_tool") or {})
print("result shape:", shape)
print("kinds:", dict(kinds))
print("syntax messages:", dict(synt))
print("call after a CHECK_FAILED:", dict(after))
r = led[0]
print("clock fields:", {k: r.get(k) for k in ("kaggle_s", "kaggle_llm_calls", "kaggle_out_tokens", "tool_calls")}, (r.get("trace_stats") or {}).get("by_tool"))
