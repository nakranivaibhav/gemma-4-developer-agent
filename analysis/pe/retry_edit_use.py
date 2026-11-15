"""On the VM: how a run used the retry-edit skill. Counts only.
usage: python retry_edit_use.py <name>"""
import collections as C
import json
import re
import sys

name = sys.argv[1]
c = C.Counter()
calls_per_try = []
for l in open("runs/rl/%s/ledger.jsonl" % name):
    r = json.loads(l)
    solved = bool(r.get("resolved_kaggle"))
    try:
        steps = json.load(open(r["trace"]))["steps"]
    except Exception:
        c["trace unreadable"] += 1
        continue
    calls = []
    for s in steps:
        for t in s.get("tool_calls") or []:
            calls.append((t.get("function_name"), t.get("arguments") or {}, json.dumps(s.get("observation") or {})))
    c["tries"] += 1
    c["tries solved"] += solved
    notfound = [i for i, (fn, a, o) in enumerate(calls) if fn == "edit_file" and "not found" in o]
    multi = [i for i, (fn, a, o) in enumerate(calls) if fn == "edit_file" and re.search(r"occurs \d+ times|multiple", o)]
    skill = [i for i, (fn, a, o) in enumerate(calls) if fn == "run_skill_script"]
    spec = [i for i, (fn, a, o) in enumerate(calls) if fn == "write_file" and "_edit" in json.dumps(a)[:200]]
    c["edit_file calls"] += sum(1 for fn, a, o in calls if fn == "edit_file")
    c["edit_file rejected: not found"] += len(notfound)
    c["edit_file rejected: several places"] += len(multi)
    c["write_file of _edit.txt"] += len(spec)
    c["write_file of _edit.txt with an error result"] += sum(1 for i in spec if '"error' in calls[i][2] or "Error" in calls[i][2][:200])
    k = "used the skill" if skill else "had a not-found rejection, never used the skill" if notfound else "no not-found rejection"
    c["tries: %s" % k] += 1
    c["tries: %s, solved" % k] += solved
    if skill:
        calls_per_try.append(len(skill))
        c["tries: used the skill before any not-found rejection"] += not notfound or skill[0] < notfound[0]
    applied_any = False
    for i in skill:
        o = calls[i][2]
        m = re.search(r"(NOT APPLIED|APPLIED)[^\\\"]{0,60}", o)
        kind = ("did not run" if "not found in skill" in o or '"error' in o[:120] else
                "APPLIED" if m and m.group(1) == "APPLIED" else
                "NOT APPLIED: " + re.sub(r"\d+", "N", m.group(0)[13:60]).strip() if m else "other output")
        applied_any |= kind == "APPLIED"
        c["skill call: %s" % kind] += 1
        nxt = calls[i + 1][0] if i + 1 < len(calls) else "(end of try)"
        c["call after %s: %s" % ("APPLIED" if kind == "APPLIED" else "a skill call that changed nothing", nxt)] += 1
    if skill:
        c["tries with an APPLIED: %s" % ("solved" if solved else "unsolved")] += applied_any
        c["tries with the skill and no APPLIED: %s" % ("solved" if solved else "unsolved")] += not applied_any
    for i in notfound:
        nxt = calls[i + 1] if i + 1 < len(calls) else ("(end of try)", {}, "")
        k = nxt[0]
        if k == "edit_file":
            k = "edit_file " + ("rejected again" if "not found" in nxt[2] or "occurs" in nxt[2] else "applied")
        if k == "write_file":
            k = "write_file " + ("of _edit.txt" if "_edit" in json.dumps(nxt[1])[:200] else "of another file")
        c["call after a not-found rejection: %s" % k] += 1
for k, v in sorted(c.items()):
    print(k + ":", v)
if calls_per_try:
    s = sorted(calls_per_try)
    print("skill calls per try that used it: median %d, p75 %d, max %d" % (s[len(s) // 2], s[3 * len(s) // 4], s[-1]))
