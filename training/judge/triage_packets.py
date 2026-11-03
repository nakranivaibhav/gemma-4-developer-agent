"""Build one read-only packet per task for the triage agent (training/judge/run_triage.py, 2026-11-02).

A triage packet is smaller than a judge packet: no repository, only the text and the two diffs.
    TASK.md             the issue text exactly as the coding agent sees it, plus repo and creation date
    SIZE.md             per-file lines added / removed, and the reference fix's added tokens (Gemma tokenizer)
    REFERENCE_FIX.diff  the reference fix (non-test files)
    TEST_CHANGES.diff   the test changes
    HINTS.md            only with --with-hints: the hints text (the coding agent never sees it). Off by default
                        since 2026-11-03: training rows are hint-free, so labels are made on what the agent gets
    size.json           the same sizes, machine-readable (not mentioned to the agent)

usage: .venv/bin/python -I training/judge/triage_packets.py --rows ROWS.jsonl --out DIR
ROWS.jsonl: one task per line with instance_id, repo, created_at, problem_statement, patch, test_patch, hints_text.
Fix size uses the task map's definition (analysis/task_features.py): tokens of the added lines joined by newlines.
"""
import argparse
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
TOK = Tokenizer.from_file(str(ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct/tokenizer.json"))


def ntok(s):
    return len(TOK.encode(s, add_special_tokens=False).ids) if s else 0


def per_file(p):
    """[(path, added, removed)] from a unified diff; headers are '+++ b/x' (or '--- a/x' for a deleted file)."""
    out, cur, minus = [], None, None
    for l in p.splitlines():
        if l.startswith("--- "):
            minus = l[4:].split("\t")[0]
            continue
        if l.startswith("+++ "):
            plus = l[4:].split("\t")[0]
            path = plus if plus != "/dev/null" else (minus or "?")
            cur = [re.sub(r"^[ab]/", "", path), 0, 0]
            out.append(cur)
            continue
        if cur is None:
            continue
        if l.startswith("+"):
            cur[1] += 1
        elif l.startswith("-"):
            cur[2] += 1
    return out


def stats(p):
    add = [l[1:] for l in p.splitlines() if l.startswith("+") and not l.startswith("+++")]
    rem = [l[1:] for l in p.splitlines() if l.startswith("-") and not l.startswith("---")]
    files = per_file(p)
    return dict(files=len(files), lines_added=len(add), lines_removed=len(rem), tok_added=ntok("\n".join(add)),
                tok_removed=ntok("\n".join(rem)), per_file=files)


def table(files):
    return "\n".join(["| file | lines added | lines removed |", "|---|---|---|"] +
                     [f"| `{f}` | {a} | {r} |" for f, a, r in files]) if files else "(no files)"


TASK_MD = """# Task {id}

Repository: {repo}. Created: {created}.

## Issue text (exactly what the coding agent sees)

{issue}
"""

SIZE_MD = """# Size of task {id}

Reference fix: {f[files]} files, +{f[lines_added]} / -{f[lines_removed]} lines, about {f[tok_added]} tokens added.

{ftable}

Test changes: {t[files]} files, +{t[lines_added]} / -{t[lines_removed]} lines.

{ttable}
"""


def build(r, out, with_hints=False):
    d = out / r["instance_id"]
    d.mkdir(parents=True, exist_ok=True)
    f, t = stats(r.get("patch") or ""), stats(r.get("test_patch") or "")
    (d / "TASK.md").write_text(TASK_MD.format(
        id=r["instance_id"], repo=r["repo"], created=str(r.get("created_at") or "unknown")[:10],
        issue=(r.get("problem_statement") or "").strip() or "(empty)"))
    (d / "SIZE.md").write_text(SIZE_MD.format(id=r["instance_id"], f=f, t=t, ftable=table(f["per_file"]),
                                              ttable=table(t["per_file"])))
    (d / "REFERENCE_FIX.diff").write_text(r.get("patch") or "")
    (d / "TEST_CHANGES.diff").write_text(r.get("test_patch") or "")
    h = (r.get("hints_text") or "").strip() if with_hints else ""
    if h:
        (d / "HINTS.md").write_text("# Hints (the coding agent never sees this)\n\n" + h + "\n")
    elif (d / "HINTS.md").exists():
        (d / "HINTS.md").unlink()
    size = {"id": r["instance_id"], "fix": {k: v for k, v in f.items() if k != "per_file"},
            "tests": {k: v for k, v in t.items() if k != "per_file"},
            "issue_tokens": ntok(r.get("problem_statement") or "")}
    (d / "size.json").write_text(json.dumps(size))
    return size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-hints", action="store_true", help="also write HINTS.md (the pre-2026-11-03 behaviour)")
    a = ap.parse_args()
    out = Path(a.out)
    n = 0
    for l in open(a.rows):
        if l.strip():
            build(json.loads(l), out, a.with_hints)
            n += 1
    print(f"built {n} packets in {out}")
