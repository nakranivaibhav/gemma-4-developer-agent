"""On the VM: how tries that end in the wrong file went about locating code, against tries that hit the right file.
Aggregate counts plus a few compact call sequences (tool + first 90 chars of the argument, no file contents).
usage: python locate_stats.py <n samples> <name> [<name> ...]"""
import collections as C
import json
import re
import sys

sys.path.insert(0, ".")
from analysis import trace_failures as tf  # noqa: E402

tasks = {}
for f in ("data/outside/test_v4/test_v4_kaggle.jsonl", "data/outside/test_v4/test_v4_outside.jsonl"):
    for l in open(f):
        t = json.loads(l)
        tasks[t.get("id") or t.get("instance_id")] = t
nshow = int(sys.argv[1])
agg = {"wrong": C.Counter(), "right": C.Counter()}
shown = 0
for name in sys.argv[2:]:
    for l in open(f"runs/rl/{name}/ledger.jsonl"):
        r = json.loads(l)
        task = tasks.get(r["id"], {})
        gold = tf.src(tf.files(task.get("patch")))
        try:
            pdiff = open(r["patch"]).read() if r.get("patch") else ""
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        mine = tf.src(tf.files(pdiff))
        if not gold or not mine:
            continue
        kind = "right" if gold & mine else "wrong"
        a = agg[kind]
        a["n"] += 1
        calls = []
        for s in steps:
            for c in s.get("tool_calls") or []:
                calls.append((c.get("function_name"), c.get("arguments") or {}, json.dumps(s.get("observation") or {})))
        fe = next((i for i, c in enumerate(calls) if c[0] in ("edit_file", "write_file")), len(calls))
        before = calls[:fe]
        cmds = [str(c[1].get("command") or "") for c in before if c[0] == "run_command"]
        seen_gold = any(any(g in c[2] for g in gold) for c in before)
        read_gold = any(c[0] == "read_file" and any(g in str(c[1].get("filepath") or "") or str(c[1].get("filepath") or "").lstrip("./") == g for g in gold) for c in before)
        a["gold path shown in an output before the first edit"] += seen_gold
        a["gold file read before the first edit"] += read_gold
        a["used grep before the first edit"] += any(re.search(r"\bgrep\b", c) for c in cmds)
        a["used ls/find/tree before the first edit"] += any(re.search(r"\b(ls|find|tree)\b", c) for c in cmds)
        a["first call is a grep"] += bool(before) and before[0][0] == "run_command" and bool(re.search(r"\bgrep\b", cmds[0] if cmds else ""))
        a["first call is ls/find"] += bool(before) and before[0][0] == "run_command" and bool(re.search(r"^\s*(ls|find|tree)\b", cmds[0] if cmds else ""))
        a["a grep output hit the head limit (20+ lines)"] += any(c[0] == "run_command" and "grep" in str(c[1].get("command")) and c[2].count("\\\\n") >= 19 for c in before)
        a["calls before the first edit (sum)"] += fe
        a["searches before the first edit (sum)"] += sum(1 for c in cmds if re.search(r"\b(grep|find|ls)\b", c))
        a["files edited (sum)"] += len(mine)
        a["gold files (sum)"] += len(gold)
        same_dir = any(m.rsplit("/", 1)[0] == g.rsplit("/", 1)[0] for m in mine for g in gold)
        a["edited a file in the same folder as a gold file"] += same_dir
        a["edited file has the same basename as a gold file"] += any(m.rsplit("/", 1)[-1] == g.rsplit("/", 1)[-1] for m in mine for g in gold)
        if kind == "wrong" and shown < nshow:
            shown += 1
            print(f"--- wrong-file try {shown}: gold {len(gold)} file(s), edited {len(mine)}, gold shown before edit {seen_gold}, read {read_gold}, same folder {same_dir}")
            for fn, ar, ob in calls[: fe + 1][:9]:
                arg = str(ar.get("command") or ar.get("filepath") or ar.get("args") or "")[:90].replace("\n", " ")
                print(f"     {fn:14} {arg}")
for kind, a in agg.items():
    n = a.pop("n", 0)
    print(f"\n{kind}-file tries: {n}")
    for k, v in sorted(a.items()):
        print(f"   {k}: {v} ({v / max(1, n):.2f} per try)" if "(sum)" in k else f"   {k}: {v} ({100 * v / max(1, n):.0f}%)")
