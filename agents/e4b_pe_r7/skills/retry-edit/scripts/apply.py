"""Apply an edit that edit_file rejected. Standard library only, no arguments.

The edit is read from /workspace/_edit.txt:

    # file: path/to/module.py
    <<<<<<< SEARCH
    the lines to replace, as well as you remember them
    =======
    the new lines
    >>>>>>> REPLACE

The block of the file that is closest to the SEARCH lines is found line by line (spaces at the line ends ignored). If
one block is clearly the one meant, it is replaced by the new lines, shifted to the block's indentation. A line that the
edit keeps unchanged but quotes wrongly keeps the file's real text. A .py file keeps the edit only if it still compiles.
Otherwise nothing changes and the exact text of the closest block is printed. _edit.txt is always deleted.
"""
import difflib
import glob
import os
import re

ROOT = "/workspace" if os.path.isdir("/workspace") else os.getcwd()
ACCEPT, ACCEPT_ONE_LINE, MARGIN = 0.80, 0.88, 0.04
HEADER = re.compile(r"^\s*#?\s*(?:file|path|filepath)\s*[:=]\s*`?([^\s`]+)`?\s*$", re.I)
START = re.compile(r"^\s*(<{5,}.*|(SEARCH|OLD)\s*:?)\s*$", re.I)
MIDDLE = re.compile(r"^\s*(={5,}|(REPLACE|NEW)\s*:)\s*$", re.I)
END = re.compile(r"^\s*>{5,}.*$")
HOW = ("Write _edit.txt again with write_file: line 1 `# file: path/to/module.py`, then `<<<<<<< SEARCH`, the lines to "
       "replace, `=======`, the new lines, `>>>>>>> REPLACE`. Then run this script again.")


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


def parse(text):
    """_edit.txt -> (file path, old lines, new lines), or (None, None, None) when a part is missing."""
    rel, old, new, part = None, [], [], None
    for line in text.replace("\r\n", "\n").split("\n"):
        if part is None and rel is None and HEADER.match(line):
            rel = re.sub(r"^(\./|/workspace/|workspace/)", "", HEADER.match(line).group(1))
        elif part is None and START.match(line):
            part = "old"
        elif part == "old" and MIDDLE.match(line):
            part = "new"
        elif part == "new" and END.match(line):
            break
        elif part == "old":
            old.append(line)
        elif part == "new":
            new.append(line)
    if rel is None or part != "new":
        return None, None, None
    return rel, trim_blank(old), new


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
    """Shift the new lines by the difference between the block's indentation in the file and the SEARCH lines'."""
    a = next((indent(l) for l in old_lines if l.strip()), 0)
    b = next((indent(l) for l in block_lines if l.strip()), 0)
    d = b - a
    if d == 0:
        return list(new_lines)
    return [l if not l.strip() else " " * d + l if d > 0 else l[min(-d, indent(l)):] for l in new_lines]


def keep_real_context(put, old_lines, block):
    """A SEARCH line that is quoted wrongly and comes back unchanged in the new lines is meant as unchanged context:
    give it the file's real text."""
    a, b = [norm(l) for l in old_lines], [norm(l) for l in block]
    real = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            for i, j in zip(range(i1, i2), range(j1, j2)):
                if a[i] and difflib.SequenceMatcher(None, a[i], b[j]).ratio() >= 0.6:
                    real[a[i]] = block[j]
    return [real.get(norm(l), l) for l in put]


def compiles(src, path):
    try:
        compile(src, path, "exec")
        return None
    except SyntaxError as e:
        return "%s: %s (line %s)" % (type(e).__name__, e.msg, e.lineno)
    except ValueError as e:
        return "ValueError: %s" % e


def show(lines, s, e, pad=0):
    return "\n".join(lines[max(0, s - pad):min(len(lines), e + pad)])


def plan(text, old_lines, new_lines):
    """-> (new text or None, message). The whole decision, with no file access."""
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    if new_lines and new_lines[-1] == "" and len(new_lines) > 1:
        new_lines = new_lines[:-1]
    if not old_lines:
        return None, "NOT APPLIED: the SEARCH part is empty. Give the lines to replace."
    if [norm(l) for l in old_lines] == [norm(l) for l in new_lines]:
        return None, "NOT APPLIED: the SEARCH lines and the new lines are the same."
    found = find_block(lines, old_lines)
    if not found:
        return None, ("NOT APPLIED: no SEARCH line is in the file. Read the lines you want to change with read_file, "
                      "then write _edit.txt with those lines.")
    sc, s, e = found[0]
    second = found[1][0] if len(found) > 1 else 0.0
    need = ACCEPT_ONE_LINE if len(old_lines) == 1 else ACCEPT
    if sc >= need and second >= sc - MARGIN:
        s2, e2 = found[1][1], found[1][2]
        return None, ("NOT APPLIED: the SEARCH lines fit two places, lines %d-%d and lines %d-%d. Add one more line "
                      "above or below so that only one place fits." % (s + 1, e, s2 + 1, e2))
    if sc < need:
        return None, ("NOT APPLIED: nothing in the file is close enough to the SEARCH lines. The closest lines are %d-%d; "
                      "their exact text is below. Copy the lines to change from it.\n%s" % (s + 1, e, show(lines, s, e, pad=2)))
    block = lines[s:e]
    put = keep_real_context(reindent(new_lines, old_lines, block), old_lines, block)
    out = lines[:s] + put + lines[e:]
    return nl.join(out), "APPLIED: lines %d-%d replaced.\nOld text:\n%s\nNew text:\n%s" % (s + 1, e, show(lines, s, e), "\n".join(put))


def main():
    paths = [p for p in [os.path.join(ROOT, "_edit.txt")] + sorted(glob.glob(os.path.join(ROOT, "_edit*"))) if os.path.isfile(p)]
    if not paths:
        print("NOT APPLIED: there is no /workspace/_edit.txt. " + HOW)
        return
    with open(paths[0], encoding="utf-8", errors="replace") as f:
        rel, old_lines, new_lines = parse(f.read())
    for p in set(paths):
        os.remove(p)                         # never part of the patch
    if rel is None:
        print("NOT APPLIED: _edit.txt is not in the right form. " + HOW)
        return
    path = rel if rel.startswith("/") else os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        print("NOT APPLIED: no such file: %s. %s" % (rel, HOW))
        return
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        text = f.read()
    new_text, msg = plan(text, old_lines, new_lines)
    if new_text is None:
        print(msg[:2500])
        return
    if path.endswith(".py"):
        before, after = compiles(text, rel), compiles(new_text, rel)
        if after and not before:
            print("NOT APPLIED, file unchanged: with this edit the file does not compile: %s. Fix the new lines "
                  "(brackets, quotes, indentation) and write _edit.txt again." % after)
            return
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    print(msg[:2500])


if __name__ == "__main__":
    main()
