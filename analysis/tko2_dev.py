"""tko2 lr sweep: score each adapter's dev screen (runs/tko2_dev/<tag>.jsonl) against the paired base E2B rows on the
same tasks (runs/tko2/ledger.jsonl, run tko2_rec_e2b_s1: same agent, model, harness and host), and apply the selection
rule fixed in journal.md before any result (2026-11-08T13:53Z NOTE):
  drop a tag whose dev runs break: clock cuts > base + 15 pts, or submits < base - 15 pts, or run_command share > 40%;
  winner = most dev solves; ties within 2 solves -> the lower lr.
Only tasks with a result in BOTH ledgers count (pairs). McNemar exact p on the discordant pairs.
usage: uv run python -I analysis/tko2_dev.py [tag ...]      (default: every runs/tko2_dev/*.jsonl)
env (2026-11-14, dagger arms on the merge prompt): DEV_BASE_LEDGER (base rows, default runs/tko2/ledger.jsonl),
  DEV_LEDGER_DIR (the tags' ledgers + score files, default runs/tko2_dev)
"""
import collections
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "runs/tko2/dev200/deck.ids"
BASE = Path(os.environ.get("DEV_BASE_LEDGER") or ROOT / "runs/tko2/ledger.jsonl")
LDIR = Path(os.environ.get("DEV_LEDGER_DIR") or ROOT / "runs/tko2_dev")


def load(p, ids):
    out = {}
    for line in open(p):
        r = json.loads(line)
        if r["id"] in ids:
            out[r["id"]] = r          # the last row of a task wins (a resume rerun)
    return out


def stats(rows):
    n = len(rows)
    by = collections.Counter()
    for r in rows:
        by.update((r.get("trace_stats") or {}).get("by_tool") or {})
    calls = sum(by.values()) or 1
    return {"n": n, "solved": sum(bool(r.get("resolved_kaggle")) for r in rows),
            "cut": sum(bool(r.get("kaggle_cut")) for r in rows) / max(n, 1),
            "submit": sum(bool(((r.get("trace_stats") or {}).get("by_tool") or {}).get("submit_patch")) for r in rows)
            / max(n, 1),
            "cmd": by.get("run_command", 0) / calls,
            "med_calls": statistics.median([r.get("tool_calls") or 0 for r in rows]) if rows else None,
            "med_kaggle_s": statistics.median([r.get("kaggle_s") or 0 for r in rows]) if rows else None,
            "mix": {k: round(v / calls, 2) for k, v in by.most_common(5)}}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def lr_of(tag):                     # lr1e4 -> 1e-4; an arm tag (runs/tko2/arm.sh, e.g. mixA) -> nan
    try:
        return float(tag[2:].replace("e", "e-")) if tag.startswith("lr") else float("nan")
    except ValueError:
        return float("nan")


def main(tags):
    ids = set(DEV.read_text().split())
    base = load(BASE, ids)
    tags = tags or sorted(p.stem for p in LDIR.glob("*.jsonl") if p.resolve() != BASE.resolve())
    res = {}
    for t in tags:
        a = load(LDIR / f"{t}.jsonl", ids)
        pairs = sorted(set(a) & set(base))
        sa, sb = stats([a[i] for i in pairs]), stats([base[i] for i in pairs])
        b = sum(bool(a[i].get("resolved_kaggle")) and not base[i].get("resolved_kaggle") for i in pairs)
        c = sum(bool(base[i].get("resolved_kaggle")) and not a[i].get("resolved_kaggle") for i in pairs)
        broken = [w for w, bad in (("clock cuts", sa["cut"] > sb["cut"] + 0.15), ("submits", sa["submit"] < sb["submit"] - 0.15),
                                   ("commands", sa["cmd"] > 0.40)) if bad]
        res[t] = {"pairs": len(pairs), "adapter": sa, "base": sb, "wins": b, "losses": c, "p_mcnemar": mcnemar(b, c),
                  "broken": broken}
        print(f"{t} (lr {lr_of(t):g}): {sa['solved']}/{len(pairs)} vs base {sb['solved']}/{len(pairs)} "
              f"(+{b} -{c}, McNemar p={mcnemar(b, c):.3f}) | cuts {sa['cut']:.0%} (base {sb['cut']:.0%}) "
              f"submits {sa['submit']:.0%} (base {sb['submit']:.0%}) commands {sa['cmd']:.0%} (base {sb['cmd']:.0%}) "
              f"| median calls {sa['med_calls']} (base {sb['med_calls']}) kaggle-s {sa['med_kaggle_s']} "
              f"(base {sb['med_kaggle_s']}) | {'BROKEN: ' + ', '.join(broken) if broken else 'ok'}")
    ok = [t for t in res if not res[t]["broken"]]
    if ok:
        top = max(res[t]["adapter"]["solved"] for t in ok)
        near = sorted((t for t in ok if res[t]["adapter"]["solved"] >= top - 2),
                      key=lambda t: (math.isnan(lr_of(t)), lr_of(t) if not math.isnan(lr_of(t)) else 0, t))
        print(f"winner by the rule: {near[0]} (tags within 2 of the top {top}: {near})")
    else:
        print("no tag passes the break checks")
    out = LDIR / ("score.json" if not sys.argv[1:] or len(tags) > 1 else f"score_{tags[0]}.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
