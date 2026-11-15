"""On the VM: edit_file rejections by message, and solved rate by the longest run of rejected edits. usage: edit_kinds.py <name>"""
import collections as C
import json
import re
import sys

kinds, by_streak, by_any = C.Counter(), C.Counter(), C.Counter()
for l in open("runs/rl/%s/ledger.jsonl" % sys.argv[1]):
    r = json.loads(l)
    try:
        steps = json.load(open(r["trace"]))["steps"]
    except Exception:
        continue
    solved = bool(r.get("resolved_kaggle"))
    run = longest = 0
    recovered = None
    for s in steps:
        for x in s.get("tool_calls") or []:
            if x.get("function_name") != "edit_file":
                continue
            o = json.dumps(s.get("observation") or {})
            m = re.search(r'error_message\W+(.{0,48})', o)
            if '"error' in o[:60] or m:
                msg = re.sub(r"\d+", "N", re.sub(r"[\w/.-]+\.py", "<file>", m.group(1) if m else o[:48]))
                kinds[msg[:44]] += 1
                run += 1
                longest = max(longest, run)
            else:
                kinds["(applied)"] += 1
                run = 0
    by_streak["longest run %s: solved=%s" % (min(longest, 5), solved)] += 1
for t, c in (("edit results", kinds), ("tries", by_streak)):
    print(t)
    for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]) if t == "edit results" else (kv[0], 0)):
        print("   ", k, v)
