"""Check the judge's answers for tries, compute the rubric score, and report the known-answer checks.

usage: python3 training/rl/rubric/check_score.py <requests.jsonl> <answers.jsonl> [--out scored.jsonl] [--show N]
  requests.jsonl = score_requests.py output; answers.jsonl = {id, text} rows with the judge's raw replies.

Form checks, per answer:
  json      one JSON object with place and lines
  lines     every line of the to-do list is answered once, with yes or no
  evidence  a yes on an `add` line, and a no on a `keep`/`unclear` line, quotes a line that is in the try's diff
Known answers (the calibration targets):
  gold      the reference fix must get place yes and every line yes
  solved    a try that passed the tests must get place yes and every line yes
Then the mean answers and score per kind of try (where a failed try stopped, pick_trial.fail_kind).
"""
import argparse
import collections
import json

from check_todo import norm, parse

W_FILE, W_PLACE, W_ADD, W_TARGET = 0.10, 0.15, 0.50, 0.25      # starting weights, to be fitted
W_GEN_ADD, W_GEN_TARGET = 0.65, 0.35                           # genuine-progress mode: add + f2p only, no free place


def score(file: bool, place: bool, add: float, target: float, kept: float) -> float:
    """Rubric score of a failed try, 0 to 1. kept = min(keep lines still true, old tests still passing), 0 when the
    code does not load."""
    return (W_FILE * file + W_PLACE * place + W_ADD * add + W_TARGET * target) * (0.5 + 0.5 * kept)


def genuine_score(add: float, target: float, kept: float) -> float:
    """Genuine-progress rubric score (0 to 1): rewards only real fix progress (add + f2p target tests), with zero
    free credit for merely touching the right file/function."""
    prog = W_GEN_ADD * add + W_GEN_TARGET * target
    return prog * (0.5 + 0.5 * kept) if prog > 0.0 else 0.0


def read(req: dict, text: str) -> tuple[list[str], dict | None]:
    """Form problems and the parsed answers {place, add, keep} of one reply."""
    try:
        a = parse(text)
        place = str(a["place"]["answer"]).strip().lower()
        got = {str(x["id"]): x for x in a["lines"]}
    except Exception as e:
        return [f"json: {type(e).__name__}"], None
    out = []
    if place not in ("yes", "no"):
        out.append("lines: place is not yes or no")
    diff = "\n".join(norm(x[1:] if x[:1] in "+- " else x) for x in req["diff"].splitlines())    # header lines whole
    yes, per_line = {"add": [], "keep": []}, {}
    for lid, kind in req["lines"]:
        x = got.get(lid)
        ans = str((x or {}).get("answer")).strip().lower()
        if ans not in ("yes", "no"):
            out.append(f"lines: {lid} is missing or not yes/no")
            continue
        group = "add" if kind == "add" else "keep"
        yes[group].append(ans == "yes")
        per_line[lid] = ans == "yes"
        if (ans == "yes") == (group == "add"):                  # the two answers that must quote the diff
            ev = norm(str(x.get("evidence") or ""))
            if not ev or ev not in diff:
                out.append(f"evidence: {lid} " + ("is empty" if not ev else f"not in the diff: {ev[:50]!r}"))
    if len(got) != len(req["lines"]):
        out.append(f"lines: {len(got)} answered, {len(req['lines'])} on the list")
    share = lambda v, empty: sum(v) / len(v) if v else empty
    # no keep lines: nothing to lose (1.0); no add lines: nothing shown done (0.0), never the full add weight
    return out, {"place": place == "yes", "add": share(yes["add"], 0.0), "keep": share(yes["keep"], 1.0),
                 "lines": per_line}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("requests")
    ap.add_argument("answers")
    ap.add_argument("--out")
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    reqs = {r["id"]: r for r in map(json.loads, open(a.requests))}
    by_kind, bad, shown, scored = collections.defaultdict(list), collections.Counter(), 0, []
    for row in map(json.loads, open(a.answers)):
        req = reqs[row["id"]]
        probs, ans = read(req, row.get("text") or "")
        for p in probs:
            bad[p.split(":")[0]] += 1
        if probs and shown < a.show:
            shown += 1
            print(f"{row['id']}: " + "; ".join(probs)[:300])
        if ans is None:
            by_kind[req["kind"]].append(None)
            continue
        f = req["facts"]
        if f:
            old = f["p2p_pass"] / f["p2p_total"] if f["p2p_total"] else 1.0
            kept = 0.0 if f["load_fail"] else min(ans["keep"], old)
            ans["score"] = score(f["place_file"], ans["place"], ans["add"],
                                 f["f2p_pass"] / f["f2p_total"] if f["f2p_total"] else 0.0, kept)
        ans.update(id=row["id"], task=req["task"], kind=req["kind"], form_ok=not probs, same_diff=req["same_diff"])
        by_kind[req["kind"]].append(ans)
        scored.append(ans)
    n = sum(len(v) for v in by_kind.values())
    print(f"{n} answers; form problems {dict(bad) or 'none'}")
    for kind in ("gold", "solved"):
        v = [x for x in by_kind.get(kind, []) if x]
        if v:
            full = sum(x["place"] and x["add"] == 1 and x["keep"] == 1 for x in v)
            print(f"{kind}: {full} of {len(v)} get every yes "
                  f"(place yes {sum(x['place'] for x in v)}, all add lines yes {sum(x['add'] == 1 for x in v)}, "
                  f"all keep lines yes {sum(x['keep'] == 1 for x in v)})")
    print("kind         n   place  add    keep   score")
    for kind, v in sorted(by_kind.items()):
        v = [x for x in v if x]
        if v:
            m = lambda k: sum(x.get(k, 0) for x in v) / len(v)
            print(f"{kind:<11} {len(v):>3}   {m('place'):.2f}   {m('add'):.2f}   {m('keep'):.2f}   "
                  + (f"{m('score'):.2f}" if kind != "gold" else "-"))
    if a.out:
        with open(a.out, "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in scored)


if __name__ == "__main__":
    main()
