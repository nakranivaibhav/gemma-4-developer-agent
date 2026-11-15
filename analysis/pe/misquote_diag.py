"""On the VM: in an "old_string not found" rejection, what is wrong with the lines that are not in the file text the try
had read? Each such line is compared with the closest line read. Counts only. usage: python misquote_diag.py <name> ..."""
import collections as C
import difflib
import json
import re
import sys


def content_of(obs):
    try:
        c = obs.get("content") if isinstance(obs, dict) else None
        d = json.loads(c) if isinstance(c, str) else (c or {})
        return str(d.get("content") or "")
    except Exception:
        return ""


def squash(s):
    return re.sub(r"\s+", "", s)


c, c2, per_edit, nxt = C.Counter(), C.Counter(), C.Counter(), C.Counter()
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        try:
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        reads = C.defaultdict(str)
        rej_new = C.defaultdict(set)         # file -> lines of the new_string of earlier REJECTED edits
        rej_old = C.defaultdict(set)
        n_rej = C.Counter()
        last_nf = reread = pending_reread = None
        for s in steps:
            obs = s.get("observation") or {}
            o = json.dumps(obs)
            calls = s.get("tool_calls") or []
            if last_nf and calls:
                fn0, a0 = calls[0].get("function_name"), calls[0].get("arguments") or {}
                p0 = str(a0.get("filepath") or a0.get("file_path") or "").lstrip("./")
                rej0 = "error_message" in o or '"error' in o[:60]
                nxt["after a not-found rejection, the next call is: %s" % (
                    "read_file of that file" if fn0 == "read_file" and p0 == last_nf else
                    "edit_file of that file, %s" % ("rejected again" if rej0 else "applied") if fn0 == "edit_file" and p0 == last_nf else
                    "submit_patch" if fn0 == "submit_patch" else "something else")] += 1
                if fn0 == "read_file" and p0 == last_nf:
                    reread = p0
            if calls:
                fnc, ac = calls[0].get("function_name"), calls[0].get("arguments") or {}
                pc = str(ac.get("filepath") or ac.get("file_path") or "").lstrip("./")
                if fnc == "edit_file" and pc == pending_reread:
                    nxt["edit right after that re-read: %s" % ("rejected" if ("error_message" in o or '"error' in o[:60]) else "applied")] += 1
            pending_reread, reread, last_nf = reread, None, None
            for x in calls:
                fn, a = x.get("function_name"), x.get("arguments") or {}
                path = str(a.get("filepath") or a.get("file_path") or "").lstrip("./")
                if fn == "read_file":
                    reads[path] += "\n" + content_of(obs)
                if fn != "edit_file":
                    continue
                old, new = str(a.get("old_string") or ""), str(a.get("new_string") or "")
                rejected = "error_message" in o or '"error' in o[:60]
                if not rejected:
                    reads[path] += "\n" + new
                    continue
                earlier_rej = set(rej_new[path]) - set(rej_old[path])
                earlier_old = set(rej_old[path])
                rej_old[path].update(x.strip() for x in old.splitlines() if x.strip())
                if "not found" in o:
                    last_nf = path
                rej_new[path].update(x.strip() for x in new.splitlines() if x.strip())
                n_rej[path] += 1
                if "not found" not in o or not reads.get(path, "").strip() or not old.strip():
                    continue
                per_edit["not-found rejection number %s on this file in the try" % min(n_rej[path], 4)] += 1
                seen = [x.strip() for x in reads[path].splitlines() if x.strip()]
                sset, squ = set(seen), set(squash(x) for x in seen)
                newset = set(x.strip() for x in new.splitlines() if x.strip())
                olds = [x.strip() for x in old.splitlines() if x.strip()]
                bad = [x for x in olds if x not in sset]
                if not bad:
                    per_edit["every line is in the text read (wrong order, skipped lines, or the file changed)"] += 1
                    continue
                kinds = set()
                for x in bad:
                    if squash(x) in squ:
                        k = "spacing inside the line differs"
                    else:
                        best = max(seen, key=lambda y: difflib.SequenceMatcher(None, x, y).quick_ratio()) if seen else ""
                        ratio = difflib.SequenceMatcher(None, x, best, autojunk=False).ratio() if best else 0
                        if x in earlier_old:
                            k = "the same wrong line as in an earlier rejected old_string (repeated without re-reading)"
                        elif x in earlier_rej:
                            k = "the line is the NEW code of an earlier REJECTED edit, treated as if it had been applied"
                        elif x in newset and ratio < 0.6:
                            k = "invented line, repeated in new_string (ratio under 0.6)"
                        elif best.startswith(x) or x.startswith(best):
                            k = "the line is cut short or has extra text at its end"
                        elif x.replace("'", '"') == best.replace("'", '"'):
                            k = "quote style differs"
                        elif x.split("#")[0].strip() == best.split("#")[0].strip():
                            k = "comment at the line end differs"
                        elif ratio >= 0.9:
                            k = "a few characters differ (ratio 0.9+)"
                        elif ratio >= 0.6:
                            k = "the line is reworded (ratio 0.6-0.9)"
                        else:
                            k = "nothing like it was read (ratio under 0.6)"
                    c[k] += 1
                    c2["%s | %s" % ("also in new_string (meant as unchanged context)" if x in newset else "only in old_string (a line to be replaced)", k)] += 1
                    kinds.add(k)
                per_edit["bad lines per rejected edit: %s of %s" % (min(len(bad), 4), "1" if len(olds) == 1 else "2-4" if len(olds) <= 4 else "5+")] += 1
                per_edit["rejected edits with a line from an earlier REJECTED edit" if any("REJECTED" in k for k in kinds) else
                         "rejected edits with only small differences (spacing, quotes, comment, cut, few chars)" if all(
                             any(w in k for w in ("spacing", "quote", "comment", "cut short", "few char")) for k in kinds) else
                         "rejected edits with a reworded or invented line"] += 1
tot = sum(c.values())
print("lines of a rejected old_string that are not in the text read:", tot)
for k, v in c.most_common():
    print("   %s: %s (%.0f%%)" % (k, v, 100 * v / max(1, tot)))
for k, v in c2.most_common():
    print("     %s: %s" % (k, v))
for k, v in sorted(per_edit.items()):
    print("  ", k, v)
for k, v in sorted(nxt.items()):
    print("  ", k, v)
