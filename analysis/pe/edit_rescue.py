"""Apply an edit when edit_file said "old_string not found". Standard library only.

Arguments are the same three values as edit_file: --filepath F --old_string OLD --new_string NEW

The file's block that is closest to OLD is found line by line (leading and trailing spaces ignored). If one block is
clearly the one meant, it is replaced by NEW, with NEW shifted to the block's indentation. A .py file keeps the edit
only if it still compiles. Otherwise nothing is changed and the exact text of the closest block is printed, ready to
copy into old_string.
"""
import difflib
import os
import sys

ROOT = "/workspace" if os.path.isdir("/workspace") else os.getcwd()
ALIASES = {"file_path": "filepath", "path": "filepath", "file": "filepath", "filename": "filepath",
           "old": "old_string", "old_str": "old_string", "old_text": "old_string",
           "new": "new_string", "new_str": "new_string", "new_text": "new_string", "text": "new_string"}
ACCEPT, ACCEPT_ONE_LINE, MARGIN = 0.80, 0.88, 0.04


def opts(argv):
    """--key value pairs, with a few key aliases."""
    out, i = {}, 0
    while i < len(argv):
        a = str(argv[i])
        if a.startswith("--") and i + 1 < len(argv):
            k = a[2:].strip().strip("\"'")
            out[ALIASES.get(k, k)] = str(argv[i + 1])
            i += 2
        else:
            i += 1
    return out


def norm(line):
    return " ".join(line.split())


def indent(line):
    return len(line) - len(line.lstrip(" \t"))


def trim_blank(lines):
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return lines


def find_block(lines, old_lines):
    """-> [(score, start, end)] best first: lines[start:end] are the blocks most similar to old_lines, no two overlapping."""
    want = [norm(l) for l in old_lines]
    have = [norm(l) for l in lines]
    n, wtext = len(want), "\n".join(want)
    where = {}
    for i, h in enumerate(have):
        where.setdefault(h, []).append(i)
    starts = set()
    for j, w in enumerate(want):
        hits = where.get(w, [])
        if len(w) >= 6 and len(hits) <= 30:               # a rare enough line anchors the block
            for i in hits:
                for d in (-2, -1, 0, 1, 2):
                    starts.add(i - j + d)
    if not starts:                                        # no line is quoted exactly: anchor on lines close to the first one
        first = next((w for w in want if len(w) >= 6), want[0])
        for i, h in enumerate(have):
            if h and difflib.SequenceMatcher(None, h, first).quick_ratio() >= 0.75:
                starts.add(i - want.index(first))
    scored = []
    for s in starts:
        if s < 0 or s >= len(have):
            continue
        best = None
        for size in range(max(1, n - 2), n + 3):
            e = s + size
            if e > len(have):
                break
            sc = difflib.SequenceMatcher(None, wtext, "\n".join(have[s:e]), autojunk=False).ratio()
            if best is None or sc > best[0]:
                best = (sc, s, e)
        if best:
            scored.append(best)
    scored.sort(key=lambda t: (-t[0], t[1]))
    out = []
    for sc, s, e in scored:
        if all(e <= s2 or s >= e2 for _, s2, e2 in out):
            out.append((sc, s, e))
        if len(out) == 2:
            break
    return out


def reindent(new_lines, old_lines, block_lines):
    """Shift NEW by the difference between the block's indentation in the file and OLD's indentation."""
    a = next((indent(l) for l in old_lines if l.strip()), 0)
    b = next((indent(l) for l in block_lines if l.strip()), 0)
    d = b - a
    if d == 0:
        return new_lines
    out = []
    for l in new_lines:
        if not l.strip():
            out.append(l)
        elif d > 0:
            out.append(" " * d + l)
        else:
            out.append(l[min(-d, indent(l)):])
    return out


def compiles(src, path):
    try:
        compile(src, path, "exec")
        return None
    except SyntaxError as e:
        return "%s: %s (line %s)" % (type(e).__name__, e.msg, e.lineno)
    except ValueError as e:
        return "ValueError: %s" % e


def show(lines, s, e, pad=0):
    lo, hi = max(0, s - pad), min(len(lines), e + pad)
    return "\n".join(lines[lo:hi])


def plan(text, old, new):
    """-> (new text or None, message). The whole decision, with no file access."""
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    old_lines = trim_blank(old.replace("\r\n", "\n").split("\n"))
    new_lines = new.replace("\r\n", "\n").split("\n")
    if new_lines and new_lines[-1] == "" and len(new_lines) > 1:
        new_lines = new_lines[:-1]
    if not old_lines:
        return None, "NOT APPLIED: old_string is empty. Give the lines to replace."
    if norm(old) == norm(new):
        return None, "NOT APPLIED: old_string and new_string are the same."
    found = find_block(lines, old_lines)
    if not found:
        return None, ("NOT APPLIED: no line of old_string is in the file. Read the lines you want to change with read_file, "
                      "then call edit_file with those exact lines.")
    sc, s, e = found[0]
    second = found[1][0] if len(found) > 1 else 0.0
    need = ACCEPT_ONE_LINE if len(old_lines) == 1 else ACCEPT
    if sc >= need and second >= sc - MARGIN:
        s2, e2 = found[1][1], found[1][2]
        return None, ("NOT APPLIED: old_string fits two places equally, lines %d-%d and lines %d-%d. Add one more line of "
                      "context above or below so that only one place fits.\nFirst place:\n%s\nSecond place:\n%s"
                      % (s + 1, e, s2 + 1, e2, show(lines, s, e), show(lines, s2, e2)))
    if sc < need:
        return None, ("NOT APPLIED: nothing in the file is close enough to old_string. The closest lines are %d-%d; their "
                      "exact text is below. Copy the lines you want to change from it into old_string and call edit_file "
                      "again.\n%s" % (s + 1, e, show(lines, s, e, pad=2)))
    block = lines[s:e]
    put = reindent(new_lines, old_lines, block)
    out = lines[:s] + put + lines[e:]
    msg = ("APPLIED: lines %d-%d replaced. Your old_string was not exact; the closest block was used.\nReplaced text:\n%s\n"
           "New text:\n%s" % (s + 1, e, show(lines, s, e), "\n".join(put)))
    return nl.join(out), msg


def main():
    o = opts(sys.argv[1:])
    rel = o.get("filepath", "").strip().strip("\"'")
    if not rel or "old_string" not in o or "new_string" not in o:
        print('NOT APPLIED, nothing changed. Give the same three values as edit_file: '
              'args={"filepath": "pkg/module.py", "old_string": "lines to replace", "new_string": "new lines"}')
        return
    path = rel if rel.startswith("/") else os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        print("NOT APPLIED: no such file: " + rel)
        return
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        text = f.read()
    new_text, msg = plan(text, o["old_string"], o["new_string"])
    if new_text is None:
        print(msg)
        return
    if path.endswith(".py"):
        before, after = compiles(text, rel), compiles(new_text, rel)
        if after and not before:
            print("NOT APPLIED, file unchanged: with this edit the file no longer compiles: %s. Fix new_string "
                  "(brackets, quotes, indentation) and try again." % after)
            return
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    print(msg[:2500])


if __name__ == "__main__":
    main()
