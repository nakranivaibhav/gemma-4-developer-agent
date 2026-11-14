"""Score a fair + match judge run (run_fair_match.py): the two rates per set, the checks against known answers, the
repeat test, and a blind sheet for checking match answers by hand.

usage: python3 training/judge/score_fair_match.py --run v1 [--repeat v1_repeat] [--sheet 40] [--mine FILE]

Known fair    tasks of the current 1,000 that a teacher model solved from this exact text (inputs/known_fair.ids).
Known unfair  the `unfair` set: tasks that needed a "Requirements:" note, shown without it.
Match on the 3 nearest  a yes for one of the first 3 Kaggle tasks shown. Every set is shown its 3 nearest first, so
              this rate compares like for like between sets (the similar set is shown more Kaggle tasks than that).
--sheet N     write N pairs (half judged yes, half no, shuffled, answers hidden) to <run>/hand_sheet.md.
--sheet-keys F  take the sheet's pairs only from the tasks listed in F (a sample no earlier prompt was tuned on).
--mine FILE   lines "pair-number yes|no": compare those answers with the judge's.
"""
import argparse, collections, json, random, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/judge/fair_match"
SETS = ("current", "similar", "hard", "unfair", "similar2", "written")


def load(run):
    out = {}
    for f in (OUT / run).glob("*.json"):
        o = json.loads(f.read_text())
        if o.get("answer"):
            out[o["key"]] = o
    return out


def inputs():
    files = [f for f in (OUT / f"inputs/{s}.jsonl" for s in SETS) if f.exists()]
    return {r["key"]: r for f in files for r in map(json.loads, open(f))}


def fair(o):
    return o["answer"]["fair"] == "yes"


def same(o, first=None):
    return any(m["same"] == "yes" for m in o["answer"]["match"][:first])


def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "0/0"


def rate(rs, f):
    rs = list(rs)
    return pct(sum(map(f, rs)), len(rs))


def report(got, inp):
    by = collections.defaultdict(list)
    for o in got.values():
        by[o["set"]].append(o)
    cost, secs = [o.get("cost_usd") or 0 for o in got.values()], [o["seconds"] for o in got.values()]
    print(f"answers {len(got)}  cost ${sum(cost):.2f} (${statistics.mean(cost):.3f} a task)  median {statistics.median(secs):.0f} s a task")
    print("== the two rates per set")
    for s in SETS:
        if by[s]:
            print(f"{s:8s} n={len(by[s]):5d}  fair {rate(by[s], fair):16s} match, any shown {rate(by[s], same):16s}"
                  f" match on the 3 nearest {rate(by[s], lambda o: same(o, 3)):16s} fair and match {rate(by[s], lambda o: fair(o) and same(o))}")

    print("== checks against known answers")
    known = set(open(OUT / "inputs/known_fair.ids").read().split())
    kf = [o for o in by["current"] if o["id"] in known]
    print(f"known fair called fair      {rate(kf, fair)}")
    print(f"known unfair called unfair  {rate(by['unfair'], lambda o: not fair(o))}")
    for name, rs, wrong in (("known fair called UNFAIR", kf, lambda o: not fair(o)), ("known unfair called FAIR", by["unfair"], fair)):
        for o in sorted(filter(wrong, rs), key=lambda o: o["key"]):
            print(f"  {name}: {o['id']} [{o['answer']['fair_gap']}] {o['answer']['fair_evidence'][:230]}")
    if by["similar"] and by["current"]:
        k = [100 * sum(same(o, 3) for o in by[s]) / len(by[s]) for s in ("similar", "current")]
        print(f"match on the 3 nearest: similar {k[0]:.0f}% against current {k[1]:.0f}%, a gap of {k[0] - k[1]:+.0f} points (rule: +15 or more)")

    print("== why a task was called unfair")
    for s in SETS:
        gaps = collections.Counter(o["answer"]["fair_gap"] for o in by[s] if not fair(o))
        if gaps:
            print(f"{s:8s} {dict(gaps.most_common())}")

    print("== yes rate of one pair (task, Kaggle task), by how close the two are")
    bands = collections.defaultdict(list)
    for o in got.values():
        for m, k in zip(o["answer"]["match"], inp[o["key"]]["kaggle"]):
            band = "0.70+" if k["sim"] >= 0.7 else "0.60-0.70" if k["sim"] >= 0.6 else "0.50-0.60" if k["sim"] >= 0.5 else "under 0.50"
            bands[band].append(m["same"] == "yes")
            bands["listed by that Kaggle task" if k["listed"] else "not listed by it"].append(m["same"] == "yes")
    for b in ("under 0.50", "0.50-0.60", "0.60-0.70", "0.70+", "not listed by it", "listed by that Kaggle task"):
        print(f"{b:28s} {pct(sum(bands[b]), len(bands[b]))}")

    kept = [o for o in by["similar"] if fair(o) and same(o)]
    if kept:
        cover = collections.Counter(m["id"] for o in kept for m in o["answer"]["match"] if m["same"] == "yes")
        anchors = {k["id"] for o in by["similar"] for k in inp[o["key"]]["kaggle"]}
        c = sorted(cover.get(k, 0) for k in anchors)
        print(f"== coverage: {len(kept)} kept similar tasks; per Kaggle task matched: min {c[0]} median {c[len(c) // 2]} max {c[-1]};"
              f" Kaggle tasks with none: {sum(v == 0 for v in c)} of {len(c)}")


def repeat(got, again):
    both = sorted(set(got) & set(again))
    flips = sum(fair(got[k]) != fair(again[k]) for k in both)
    any_flips = sum(same(got[k]) != same(again[k]) for k in both)
    pairs = [(m["same"], n["same"]) for k in both for m, n in zip(got[k]["answer"]["match"], again[k]["answer"]["match"])]
    pair_flips = sum(x != y for x, y in pairs)
    print(f"== repeat test: {len(both)} tasks judged twice")
    print(f"fair answer changed            {pct(flips, len(both))}")
    print(f"match (any shown) changed      {pct(any_flips, len(both))}")
    print(f"single pair answer changed     {pct(pair_flips, len(pairs))}")


def head(s, n):
    return s if len(s) <= n else s[:n] + " [...]"


def sheet(run, got, inp, n, only=None):
    """A blind sheet: n pairs from the similar set, half judged yes and half no, shuffled; the key in a second file."""
    rng = random.Random(0)
    pairs = [(o["key"], i) for o in got.values() if o["set"] == "similar" and (only is None or o["key"] in only)
             for i in range(len(o["answer"]["match"]))]
    yes = [p for p in pairs if got[p[0]]["answer"]["match"][p[1]]["same"] == "yes"]
    no = [p for p in pairs if got[p[0]]["answer"]["match"][p[1]]["same"] == "no"]
    pick = rng.sample(sorted(yes), min(n // 2, len(yes)))
    pick += rng.sample(sorted(no), n - len(pick))
    rng.shuffle(pick)
    lines, key = [], {}
    for j, (k, i) in enumerate(pick, 1):
        r, m = inp[k], got[k]["answer"]["match"][i]
        key[j] = {"key": k, "kaggle": m["id"], "same": m["same"], "reason": m["reason"]}
        lines += [f"## Pair {j}", f"**Training task** ({r['repo']}):", head(r["text"], 900), "",
                  "**Its fix:**", "```diff", head(r["fix"], 1500), "```", "",
                  "**Kaggle task:**", head(r["kaggle"][i]["text"], 900), ""]
    (OUT / run / "hand_sheet.md").write_text("\n".join(lines))
    (OUT / run / "hand_key.json").write_text(json.dumps(key, indent=1))
    print(f"sheet: {len(pick)} pairs ({sum(v['same'] == 'yes' for v in key.values())} judged yes) -> {OUT / run / 'hand_sheet.md'}")


def compare(run, path):
    key = json.loads((OUT / run / "hand_key.json").read_text())
    mine = dict(l.split()[:2] for l in open(path) if l.strip())
    cells = collections.Counter((key[j]["same"], mine[j]) for j in mine)
    agree = cells[("yes", "yes")] + cells[("no", "no")]
    print(f"== hand check: agree on {pct(agree, len(mine))} pairs")
    print(f"judge yes: I say yes {cells[('yes', 'yes')]}, no {cells[('yes', 'no')]}   judge no: I say no {cells[('no', 'no')]}, yes {cells[('no', 'yes')]}")
    for j in sorted(mine, key=int):
        if key[j]["same"] != mine[j]:
            print(f"  pair {j}: judge {key[j]['same']}, I say {mine[j]} | {key[j]['key']} vs {key[j]['kaggle']} | {key[j]['reason'][:220]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--repeat")
    ap.add_argument("--sheet", type=int)
    ap.add_argument("--sheet-keys")
    ap.add_argument("--mine")
    a = ap.parse_args()
    got, inp = load(a.run), inputs()
    report(got, inp)
    if a.repeat:
        repeat(got, load(a.repeat))
    if a.sheet:
        sheet(a.run, got, inp, a.sheet, set(open(a.sheet_keys).read().split()) if a.sheet_keys else None)
    if a.mine:
        compare(a.run, a.mine)
