"""On the VM: how the round 4 check skill was called (the code argument) and what its behaviour test printed.
Counts only, no code. usage: python behaviour_stats.py <name>"""
import collections as C
import json
import sys

c, after_ok, per_try = C.Counter(), C.Counter(), C.Counter()
n = 0
for l in open("runs/rl/%s/ledger.jsonl" % sys.argv[1]):
    r = json.loads(l)
    try:
        steps = json.load(open(r["trace"]))["steps"]
    except Exception:
        c["no trace"] += 1
        continue
    n += 1
    solved = bool(r.get("resolved_kaggle"))
    calls = [(x.get("function_name"), x.get("arguments") or {}, json.dumps(s.get("observation") or {}))
             for s in steps for x in (s.get("tool_calls") or [])]
    state, checks = "no check", 0
    for i, (fn, a, o) in enumerate(calls):
        if fn != "run_skill_script":
            continue
        checks += 1
        args = a.get("args")
        code = args.get("code") if isinstance(args, dict) else None
        c["check calls"] += 1
        c["  args: " + ("code string" if isinstance(code, str) and code.strip() else
                        "dict without code (%s)" % ",".join(sorted(args)) if isinstance(args, dict) else type(args).__name__)] += 1
        if isinstance(code, str) and code.strip():
            c["  code has an assert"] += "assert" in code
            c["  code has a newline"] += "\n" in code
            c["  code chars (sum)"] += len(code)
        if a.get("file_path") != "scripts/check.py" or a.get("skill_name") != "check":
            c["  wrong skill_name or file_path"] += 1
        kind = ("did not run" if '"error' in o[:200] and "CHECK_" not in o else
                "BEHAVIOUR not tested" if "BEHAVIOUR: not tested" in o else
                "BEHAVIOUR does not use the module" if "does not use the changed module" in o else
                "BEHAVIOUR FAILED" if "BEHAVIOUR FAILED" in o else
                "BEHAVIOUR ran ok" if "BEHAVIOUR: your code ran" in o else
                "BEHAVIOUR timeout" if "did not finish in 40 s" in o else
                "blocked before behaviour (syntax, import, no change, ...)" if "CHECK_FAILED" in o else "other")
        c["out: " + kind] += 1
        ok = "CHECK_OK" in o
        c["out: CHECK_OK" if ok else "out: CHECK_FAILED"] += 1
        state = kind if not ok else "CHECK_OK"
        nxt = calls[i + 1][0] if i + 1 < len(calls) else "(end)"
        (after_ok if ok else c)[("" if ok else "after CHECK_FAILED: ") + nxt] += 1
    per_try["last check %s: solved=%s" % (state, solved)] += 1
    per_try["checks in the try %s: solved=%s" % (min(checks, 4), solved)] += 1
print("tries", n)
for k, v in sorted(c.items()):
    print("  ", k, v)
print("after CHECK_OK:", dict(after_ok))
for k, v in sorted(per_try.items()):
    print("  ", k, v)
