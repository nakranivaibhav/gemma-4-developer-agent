"""On the VM: why edit_file says "old_string not found". Each rejected old_string is compared with what the try had
read of that file before. Counts only, no code. usage: python notfound_diag.py <name> [<name> ...]"""
import collections as C
import json
import re
import sys


def norm(s):
    return "\n".join(l.strip() for l in s.strip().splitlines())


def content_of(obs):
    """The file text a read_file returned (the tool result is JSON inside the observation)."""
    try:
        c = obs.get("content") if isinstance(obs, dict) else None
        d = json.loads(c) if isinstance(c, str) else (c or {})
        return str(d.get("content") or "")
    except Exception:
        return ""


kinds, by_lines, pos = C.Counter(), C.Counter(), C.Counter()
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        try:
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        reads = C.defaultdict(str)          # file -> every text read of it so far
        applied = C.defaultdict(list)       # file -> old strings already replaced
        n_edit = 0
        for s in steps:
            obs = s.get("observation") or {}
            o = json.dumps(obs)
            for x in s.get("tool_calls") or []:
                fn, a = x.get("function_name"), x.get("arguments") or {}
                path = str(a.get("filepath") or a.get("file_path") or "").lstrip("./")
                if fn == "read_file":
                    reads[path] += "\n" + content_of(obs)
                if fn != "edit_file":
                    continue
                n_edit += 1
                old, new = str(a.get("old_string") or ""), str(a.get("new_string") or "")
                nl = old.count("\n") + 1
                bucket = "1" if nl == 1 else "2-3" if nl <= 3 else "4-6" if nl <= 6 else "7-12" if nl <= 12 else "13+"
                rejected = "error_message" in o or '"error' in o[:60]
                by_lines["old_string %s lines: %s" % (bucket, "rejected" if rejected else "applied")] += 1
                if not rejected:
                    applied[path].append(old)
                    reads[path] += "\n" + new          # the model knows its own new text
                    continue
                if "not found" not in o:
                    kinds["(other rejection: several matches, missing argument, ...)"] += 1
                    continue
                pos["edit number in the try: %s" % min(n_edit, 6)] += 1
                seen = reads.get(path, "")
                lines = [x.strip() for x in old.splitlines() if x.strip()]
                if not old.strip():
                    k = "empty old_string"
                elif not seen.strip():
                    k = "file never read before this edit"
                elif old in seen or old.strip() in seen:
                    k = ("exact text of an earlier read, but an earlier edit already replaced it" if any(
                        p and (p in old or old in p) for p in applied[path]) else
                         "exact text of an earlier read (file differs now, or text is in another file)")
                elif norm(old) in norm(seen):
                    k = "matches a read except for indentation or trailing spaces"
                elif "\\n" in old and old.replace("\\n", "\n") != old and norm(old.replace("\\n", "\n")) in norm(seen):
                    k = "literal backslash-n instead of line breaks"
                elif re.search(r"^\s*(\.\.\.|# \.\.\.|#\s*\.\.\.)\s*$", old, re.M):
                    k = "has an ellipsis line (lines skipped)"
                else:
                    sn = set(x.strip() for x in seen.splitlines())
                    hit = sum(1 for x in lines if x in sn)
                    frac = hit / max(1, len(lines))
                    k = ("every line was read, but not as one block (lines skipped or reordered)" if frac == 1 else
                         "most lines read, some differ (misquoted lines)" if frac >= 0.5 else
                         "few lines match what was read" if hit else "no line matches anything read of this file")
                kinds[k] += 1
print("old_string not found, by cause:")
tot = sum(v for k, v in kinds.items() if not k.startswith("(other"))
for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
    print("   %s: %s (%.0f%%)" % (k, v, 100 * v / max(1, tot)) if not k.startswith("(other") else "   %s: %s" % (k, v))
print("by old_string size:")
for b in ("1", "2-3", "4-6", "7-12", "13+"):
    a, rj = by_lines["old_string %s lines: applied" % b], by_lines["old_string %s lines: rejected" % b]
    print("   %s lines: %s applied, %s rejected (%.0f%% rejected)" % (b, a, rj, 100 * rj / max(1, a + rj)))
print(dict(sorted(pos.items())))
