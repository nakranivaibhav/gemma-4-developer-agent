"""On the VM: skill calls by skill name, the first call of each try, and how search-code calls ended. usage: skill_names.py <name>"""
import collections as C
import json
import sys

c, first, outs, excl = C.Counter(), C.Counter(), C.Counter(), C.Counter()
n = 0
for l in open("runs/rl/%s/ledger.jsonl" % sys.argv[1]):
    r = json.loads(l)
    n += 1
    try:
        steps = json.load(open(r["trace"]))["steps"]
    except Exception as e:
        excl[type(e).__name__ + " | excluded=" + str(r.get("excluded") or r.get("exclude") or r.get("error") or "")[:80]] += 1
        continue
    calls = [(x.get("function_name"), x.get("arguments") or {}, json.dumps(s.get("observation") or {}))
             for s in steps for x in (s.get("tool_calls") or [])]
    if calls:
        first[calls[0][0] + ":" + str(calls[0][1].get("skill_name", ""))] += 1
    used = False
    for fn, a, o in calls:
        if fn != "run_skill_script":
            continue
        args = a.get("args")
        c["%s | %s | args %s" % (a.get("skill_name"), a.get("file_path"), ",".join(sorted(args)) if isinstance(args, dict) else type(args).__name__)] += 1
        if a.get("skill_name") == "search-code":
            used = True
            outs["error" if '"error' in o[:300] or "rror" in o[:200] else "no match" if "no match" in o.lower() else "ran"] += 1
    outs["tries with a search-code call"] += used
print("tries", n, "no trace", dict(excl))
print(dict(c))
print("first call", dict(first))
print("search-code", dict(outs))
