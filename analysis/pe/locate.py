"""Rank the source files of /workspace for the terms in /workspace/_spec.txt (one per line: names, file names and
exact strings from the issue). Standard library and git only, no arguments.

A term counts more when few files contain it, when the file defines it (def / class / assignment) and when it is part
of the file's path. Prints the 5 best files with the lines that matched, then the terms found nowhere.
"""
import math
import os
import re
import subprocess

ROOT = "/workspace" if os.path.isdir("/workspace") else os.getcwd()
SPEC = "_spec.txt"
TESTY = re.compile(r"(^|/)(tests?|testing|docs?|examples?|benchmarks?)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
TOP, MAX_TERMS = 5, 30


def sh(cmd):
    try:
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
        return p.stdout.decode("utf-8", "replace")
    except Exception:  # git missing, or it timed out
        return ""


def terms():
    """The lines of _spec.txt without bullets and quotes, plus the parts of dotted names and call forms."""
    try:
        lines = open(os.path.join(ROOT, SPEC), encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return None
    out = []
    for line in lines:
        item = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", line).strip().strip("`\"'").strip()
        if item.startswith("#"):
            continue
        item = re.sub(r"\(.*\)$", "", item).strip()              # foo(x, y) -> foo
        parts = [item]
        if re.match(r"^[\w.]+$", item) and "." in item:          # pkg.mod.name -> name, mod
            parts += [p for p in item.split(".")[::-1] if len(p) >= 4]
        for p in parts:
            if len(p) >= 3 and p not in out:
                out.append(p)
    return out[:MAX_TERMS]


def main():
    ts = terms()
    if ts is None:
        print("NO_SPEC: write %s first (one line per name, file name or exact string from the issue), then run this again." % SPEC)
        return
    files = [f for f in sh(["git", "ls-files", "*.py"]).splitlines() if not TESTY.search(f)]
    if not files or not ts:
        print("NOTHING_TO_RANK: %d terms, %d source files." % (len(ts), len(files)))
        return
    known = set(files)
    score, shown, missing = {}, {}, []
    for t in ts:
        hits = {}                                                 # file -> [(line number, text)]
        for row in sh(["git", "grep", "-n", "-I", "-F", "-e", t, "--", "*.py"]).splitlines():
            bits = row.split(":", 2)
            if len(bits) == 3 and bits[0] in known and bits[1].isdigit():
                hits.setdefault(bits[0], []).append((int(bits[1]), bits[2]))
        word = re.match(r"^\w+$", t) is not None
        in_path = [f for f in files if word and re.search(r"(^|[/_.])%s([/_.]|$)" % re.escape(t), f[:-3])]
        if not hits and not in_path:
            missing.append(t)
            continue
        if len(hits) > 0.3 * len(files) and len(files) > 20:      # in a third of the repository: says nothing
            continue
        weight = math.log(1.0 + len(files) / (1.0 + len(hits)))
        define = re.compile(r"^\s*(?:async\s+def|def|class)\s+%s\b|^\s*(?:self\.)?%s\s*(?::[^=]+)?=[^=]" % (re.escape(t), re.escape(t))) if word else None
        for f, rows in hits.items():
            defs = [r for r in rows if define is not None and define.search(r[1])]
            score[f] = score.get(f, 0.0) + weight * (2.0 if defs else 1.0)
            best = (defs or rows)[0]
            shown.setdefault(f, []).append("%d: %s" % (best[0], best[1].strip()[:90]))
        for f in in_path:
            score[f] = score.get(f, 0.0) + 2.0 * math.log(1.0 + len(files) / (1.0 + len(in_path)))
            shown.setdefault(f, [])
    ranked = sorted(score, key=lambda f: (-score[f], len(f), f))[:TOP]
    if not ranked:
        print("NO_MATCH: none of the %d terms is in a source file. They may be new names: search for the feature's own words." % len(ts))
        return
    print("FILES most likely to need the change, best first:")
    for i, f in enumerate(ranked):
        print("%d. %s" % (i + 1, f))
        for line in shown[f][:3]:
            print("     %s" % line)
    if missing:
        print("In no source file (new names, or text that must be added): " + ", ".join("`%s`" % m[:50] for m in missing[:10]))
    print("Read file 1 first. Edit the file that defines the behaviour the issue describes, not a file that only calls it.")


main()
