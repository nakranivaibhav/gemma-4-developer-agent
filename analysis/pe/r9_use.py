"""On the VM: how a run of the e4b_pe_r9 agent used its three additions (the _spec.txt list, the static check skill,
the file outline command). Counts only. usage: python r9_use.py <name>"""
import collections as C
import json
import re
import sys

KINDS = ("NO_CHANGE", "TEST_FILE", "STRAY_FILE", "SYNTAX_ERROR", "UNDEFINED_NAME", "DUPLICATE", "NOT_IN_CHANGE")
c = C.Counter()
spec_lines = []
for l in open("runs/rl/%s/ledger.jsonl" % sys.argv[1]):
    r = json.loads(l)
    solved = bool(r.get("resolved_kaggle"))
    try:
        steps = json.load(open(r["trace"]))["steps"]
    except Exception:
        continue
    calls = []
    for s in steps:
        o = json.dumps(s.get("observation") or {})
        for x in s.get("tool_calls") or []:
            calls.append((x.get("function_name"), x.get("arguments") or {}, o))
    c["tries"] += 1
    c["tries solved"] += solved
    spec = [i for i, (fn, a, o) in enumerate(calls) if fn == "write_file" and "_spec.txt" in json.dumps(a)[:400].replace("\\", "")
            or fn == "write_file" and "_spec" in str(a.get("filepath") or a.get("file_path") or a.get("path") or "")]
    outline = [i for i, (fn, a, o) in enumerate(calls) if fn == "run_command" and "async def|def|class" in json.dumps(a)]
    checks = [i for i, (fn, a, o) in enumerate(calls) if fn == "run_skill_script"]
    edits = [i for i, (fn, a, o) in enumerate(calls) if fn == "edit_file" and "error_message" not in o and '"error' not in o[:60]]
    k = "wrote _spec.txt" if spec else "no _spec.txt"
    c["tries: %s" % k] += 1
    c["tries: %s, solved" % k] += solved
    if spec:
        c["_spec.txt is the first call"] += spec[0] == 0
        content = str(calls[spec[0]][1].get("content") or "")
        n = len([x for x in content.splitlines() if x.strip()])
        spec_lines.append(n)
        c["_spec.txt write rejected"] += '"error' in calls[spec[0]][2][:80] or "error_message" in calls[spec[0]][2]
    k = "ran the outline command" if outline else "no outline command"
    c["tries: %s" % k] += 1
    c["tries: %s, solved" % k] += solved
    if outline:
        c["outline before the first applied edit"] += not edits or outline[0] < edits[0]
        c["outline result empty or an error"] += len(calls[outline[0]][2]) < 120
    k = "ran the check" if checks else "no check"
    c["tries: %s" % k] += 1
    c["tries: %s, solved" % k] += solved
    first_fail = None
    for j, i in enumerate(checks):
        o = calls[i][2]
        ok = "CHECK_OK" in o
        c["check calls"] += 1
        c["check calls: %s" % ("CHECK_OK" if ok else "CHECK_FAILED" if "CHECK_FAILED" in o else "did not run")] += 1
        for kind in KINDS:
            if kind + ":" in o:
                c["check finding %s (calls)" % kind] += 1
        if not ok and first_fail is None and "CHECK_FAILED" in o:
            first_fail = [kind for kind in KINDS if kind + ":" in o]
    if checks:
        last = calls[checks[-1]][2]
        k = "OK" if "CHECK_OK" in last else "FAILED"
        c["tries by last check %s" % k] += 1
        c["tries by last check %s, solved" % k] += solved
    if first_fail is not None:
        later_ok = any("CHECK_OK" in calls[i][2] for i in checks)
        for kind in first_fail:
            c["first failed check had %s: tries" % kind] += 1
            c["first failed check had %s: a later CHECK_OK" % kind] += later_ok
            c["first failed check had %s: solved" % kind] += solved
    ts = r.get("trace_stats") or {}
    c["tries cut by the clock"] += bool(r.get("kaggle_cut"))
for k, v in sorted(c.items()):
    print(k + ":", v)
if spec_lines:
    s = sorted(spec_lines)
    print("lines in _spec.txt: median %d, p25 %d, p75 %d, max %d, empty %d" % (s[len(s) // 2], s[len(s) // 4], s[3 * len(s) // 4], s[-1], s.count(0)))
