"""On the VM: do rejected edits come after the history compaction (ADK summary at 14,336 prompt tokens)?
Counts only. usage: python compaction_diag.py <name> [<name> ...]"""
import collections as C
import json
import sys

c = C.Counter()
tries = C.Counter()
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        try:
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        solved = bool(r.get("resolved_kaggle"))
        summ = int(r.get("kaggle_summary_calls") or 0)
        tries["tries with %s summary calls: solved=%s" % (min(summ, 2), solved)] += 1
        mx = int((r.get("trace_stats") or {}).get("max_prompt_tokens") or 0)
        tries["max prompt tokens %s: solved=%s" % ("<8k" if mx < 8000 else "8-12k" if mx < 12000 else "12-14.3k" if mx < 14336 else ">=14.3k", solved)] += 1
        prev = 0
        compacted = False
        since_read = {}                         # file -> model calls since its last read
        for s in steps:
            pt = int(((s.get("metrics") or {}).get("prompt_tokens")) or 0)
            if prev and pt and pt < 0.6 * prev:
                compacted = True
                c["compactions seen (prompt tokens fell by 40%+)"] += 1
            if pt:
                prev = pt
            o = json.dumps(s.get("observation") or {})
            for f in since_read:
                since_read[f] += 1
            for x in s.get("tool_calls") or []:
                fn, a = x.get("function_name"), x.get("arguments") or {}
                path = str(a.get("filepath") or a.get("file_path") or "").lstrip("./")
                if fn == "read_file":
                    since_read[path] = 0
                if fn != "edit_file":
                    continue
                rej = "error_message" in o or '"error' in o[:60]
                c["edit %s compaction: %s" % ("after a" if compacted else "before any", "rejected" if rej else "applied")] += 1
                b = "<6k" if pt < 6000 else "6-9k" if pt < 9000 else "9-12k" if pt < 12000 else "12k+"
                c["edit at prompt %s: %s" % (b, "rejected" if rej else "applied")] += 1
                d = since_read.get(path)
                db = "never read" if d is None else "1" if d <= 1 else "2-3" if d <= 3 else "4-6" if d <= 6 else "7+"
                c["edit %s calls after the last read of the file: %s" % (db, "rejected" if rej else "applied")] += 1
                c["%s compaction, edit %s calls after the read: %s" % ("after a" if compacted else "before any", db, "rejected" if rej else "applied")] += 1


def rate(prefix, keys):
    for k in keys:
        a, rj = c["%s%s: applied" % (prefix, k)], c["%s%s: rejected" % (prefix, k)]
        print("   %s%s: %s edits, %.0f%% rejected" % (prefix, k, a + rj, 100 * rj / max(1, a + rj)))


print("compactions seen:", c["compactions seen (prompt tokens fell by 40%+)"])
rate("edit ", ["before any compaction", "after a compaction"])
rate("edit at prompt ", ["<6k", "6-9k", "9-12k", "12k+"])
rate("edit ", ["%s calls after the last read of the file" % d for d in ("1", "2-3", "4-6", "7+", "never read")])
for w in ("before any", "after a"):
    rate(w + " compaction, edit ", ["%s calls after the read" % d for d in ("1", "2-3", "4-6", "7+")])
for k, v in sorted(tries.items()):
    print("  ", k, v)
