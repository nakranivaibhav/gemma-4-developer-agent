"""On the VM: a screen of try-level behaviours within tasks that were solved in some tries and not in others. For each
behaviour: its share among solved and unsolved tries of those tasks, and the per-task difference (share among the
task's solved tries minus share among its unsolved tries), averaged over tasks with a sign count. Counts only.
usage: python within_task2.py <name> [<name> ...]"""
import collections as C
import json
import re
import sys

TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/\"]*\.py|_test\.py|(^|/)conftest\.py")
SEARCH = re.compile(r"\b(grep|rg|find|git grep|ag)\b")
PY = re.compile(r"\b(python3?|pytest|tox|nox)\b")


def feats(r):
    try:
        steps = json.load(open(r["trace"]))["steps"]
    except Exception:
        return None
    try:
        diff = open(r["patch"]).read() if r.get("patch") else ""
    except Exception:
        diff = ""
    calls = []
    for s in steps:
        o = json.dumps(s.get("observation") or {})
        for x in s.get("tool_calls") or []:
            calls.append((x.get("function_name"), json.dumps(x.get("arguments") or {}), o))
    ok_edit = [i for i, (fn, a, o) in enumerate(calls) if fn in ("edit_file", "write_file") and "error_message" not in o and '"error' not in o[:60]]
    bad_edit = [i for i, (fn, a, o) in enumerate(calls) if fn == "edit_file" and i not in ok_edit]
    first = ok_edit[0] if ok_edit else len(calls)
    last = ok_edit[-1] if ok_edit else len(calls)
    before, after = calls[:first], calls[last + 1:]
    read_files = set(re.findall(r'"(?:filepath|file_path|path)": "([^"]+)"', " ".join(a for fn, a, o in calls if fn == "read_file")))
    added = [l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:] for l in diff.splitlines() if l.startswith("-") and not l.startswith("---")]
    files = set(l[6:] for l in diff.splitlines() if l.startswith("+++ b/"))
    return {
        "read a test file before the first edit": any(fn in ("read_file", "run_command") and TESTY.search(a) for fn, a, o in before),
        "searched (grep / find) before the first edit": any(fn == "run_command" and SEARCH.search(a) for fn, a, o in before),
        "3+ read_file calls before the first edit": sum(fn == "read_file" for fn, a, o in before) >= 3,
        "3+ distinct files read": len(read_files) >= 3,
        "read the edited file 2+ times before the first edit": any(sum(1 for fn, a, o in before if fn == "read_file" and f in a) >= 2 for f in files),
        "first applied edit by call 4": first < 4,
        "ran python or pytest before the first edit": any(fn == "run_command" and PY.search(a) for fn, a, o in before),
        "ran python or pytest after the last edit": any(fn == "run_command" and PY.search(a) for fn, a, o in after),
        "read a file after the last edit": any(fn == "read_file" for fn, a, o in after),
        "ran git diff after the last edit": any(fn == "run_command" and "git diff" in a for fn, a, o in after),
        "2+ applied edits": len(ok_edit) >= 2,
        "a rejected edit": bool(bad_edit),
        "patch touches 2+ files": len(files) >= 2,
        "patch adds 15+ lines": len(added) >= 15,
        "patch adds 1-3 lines": 1 <= len(added) <= 3,
        "patch removes nothing (only adds)": bool(added) and not removed,
        "patch adds a def or class": any(re.match(r"\s*(async\s+def|def|class)\s", l) for l in added),
        "patch adds an import": any(re.match(r"\s*(from\s+\S+\s+import|import)\s", l) for l in added),
        "12+ tool calls": len(calls) >= 12,
    }


by = C.defaultdict(list)
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        f = feats(r)
        if f is not None:
            by[r["id"]].append((bool(r.get("resolved_kaggle")), f))
mixed = {k: v for k, v in by.items() if any(s for s, _ in v) and not all(s for s, _ in v)}
ns = sum(1 for v in mixed.values() for s, _ in v if s)
nu = sum(1 for v in mixed.values() for s, _ in v if not s)
print("tasks %d | solved in some tries but not all: %d (solved tries %d, unsolved tries %d)" % (len(by), len(mixed), ns, nu))
rows = []
for k in next(iter(mixed.values()))[0][1]:
    s = sum(f[k] for v in mixed.values() for sv, f in v if sv)
    u = sum(f[k] for v in mixed.values() for sv, f in v if not sv)
    diffs = []
    for v in mixed.values():
        a = [f[k] for sv, f in v if sv]
        b = [f[k] for sv, f in v if not sv]
        diffs.append(sum(a) / len(a) - sum(b) / len(b))
    rows.append((sum(diffs) / len(diffs), k, s, u, sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)))
for d, k, s, u, up, down in sorted(rows, reverse=True):
    print("  %-52s solved %3.0f%% | unsolved %3.0f%% | per-task difference %+5.1f points (higher in %d tasks, lower in %d)"
          % (k, 100 * s / ns, 100 * u / nu, 100 * d, up, down))
