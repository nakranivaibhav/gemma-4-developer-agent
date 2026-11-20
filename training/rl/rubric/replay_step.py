"""Replay stored RL steps with the rubric: score the tries of every group with no passing try, then show what the
advantages would have been. Nothing is trained and no try is run again.

usage:
  python3 training/rl/rubric/replay_step.py pick <facts.jsonl> <steps, e.g. 25,50,100> <out_prefix>
      writes <out_prefix>_facts.jsonl (the tries of those steps that sit in groups with no passing try) and
      <out_prefix>.ids (their tasks). Then: score_requests.py -> run_model.py -> check_score.py --out scored.jsonl.
  python3 training/rl/rubric/replay_step.py report <facts.jsonl> <steps> <requests.jsonl> <scored.jsonl> [--size 0.5]
      requests.jsonl / scored.jsonl = the score_requests.py and check_score.py outputs for the picked tries.

The replayed reward of a try: its stored reward (rows.json: 1 for a pass, 0 or a small penalty otherwise), plus
size x rubric score when no try of its group passed. A try with an empty patch has rubric score 0. The advantage is
the one the trainer uses (RLOO): a try's reward minus the mean reward of the other tries of its group.
"""
import collections
import json
import sys

from pick_trial import fail_kind


def rloo(rewards: list[float]) -> list[float]:
    n, total = len(rewards), sum(rewards)
    if n < 2 or len(set(rewards)) == 1:
        return [0.0] * n
    return [r - (total - r) / (n - 1) for r in rewards]


def load_steps(facts_path: str, steps: set[int]) -> dict:
    groups = collections.defaultdict(list)                      # (step, gid) -> tries
    for f in map(json.loads, open(facts_path)):
        if f["step"] in steps:
            groups[f["step"], f["gid"]].append(f)
    return groups


def quantiles(v: list[float]) -> str:
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return f"min {v[0]:+.2f}  p25 {q(.25):+.2f}  median {q(.5):+.2f}  p75 {q(.75):+.2f}  max {v[-1]:+.2f}"


def pick(facts_path: str, steps: set[int], prefix: str) -> None:
    groups = load_steps(facts_path, steps)
    keep = [f for v in groups.values() if not any(x["solved"] for x in v) for f in v]
    with open(prefix + "_facts.jsonl", "w") as out:
        out.writelines(json.dumps(f) + "\n" for f in keep)
    tasks = sorted({f["task"] for f in keep})
    open(prefix + ".ids", "w").writelines(t + "\n" for t in tasks)
    print(f"{len(groups)} groups, {len(groups) - len({(f['step'], f['gid']) for f in keep})} with a pass; "
          f"{len(keep)} tries in groups with no pass ({sum(not f['empty'] for f in keep)} with a patch), "
          f"{len(tasks)} tasks")


def report(facts_path: str, steps: set[int], requests_path: str, scored_path: str, size: float) -> None:
    groups = load_steps(facts_path, steps)
    scored = {r["id"]: r for r in map(json.loads, open(scored_path))}
    by_try, gold = {}, []
    for r in map(json.loads, open(requests_path)):
        s = scored.get(r["id"])
        if r["kind"] == "gold":
            gold.append(bool(s and s["place"] and s["add"] == 1 and s["keep"] == 1))
        elif s and "score" in s:
            for t in r["tries"]:
                by_try[t] = s
    print(f"reference fixes of the replayed tasks that get every yes: {sum(gold)} of {len(gold)}")
    before, after, rows, unscored = [], [], [], 0
    n_mixed = n_nopass = flat_after = 0
    for (step, gid), v in sorted(groups.items()):
        old = [json.load(open(f"{f['dir']}/rows.json")) for f in v]
        old = [(o[0] if isinstance(o, list) else o).get("reward") or 0.0 for o in old]
        nopass = not any(f["solved"] for f in v)
        rub = []
        for f in v:
            name = f["dir"].rstrip("/").split("/")[-1]
            s = 0.0 if f["empty"] else (by_try.get(name) or {}).get("score")
            unscored += nopass and s is None
            rub.append(s or 0.0)
        new = [r + size * s for r, s in zip(old, rub)] if nopass else old
        a0, a1 = rloo(old), rloo(new)
        n_mixed, n_nopass = n_mixed + (not nopass), n_nopass + nopass
        flat_after += nopass and not any(a1)
        before += a0
        after += a1
        rows += [dict(step=step, gid=gid, task=f["task"], nopass=nopass, solved=f["solved"], kind=fail_kind(f),
                      old=o, rubric=s, adv0=x, adv1=y) for f, o, s, x, y in zip(v, old, rub, a0, a1)]
    n = len(rows)
    print(f"steps {sorted(steps)}: {len(groups)} groups ({n_mixed} with a pass, {n_nopass} with none), {n} tries; "
          f"tries in no-pass groups without a judge answer: {unscored}")
    print(f"tries with an advantage that is not 0: today {sum(a != 0 for a in before)} ({sum(a != 0 for a in before) / n:.0%})"
          f" -> with the rubric {sum(a != 0 for a in after)} ({sum(a != 0 for a in after) / n:.0%})")
    print(f"no-pass groups where every try still gets the same reward: {flat_after} of {n_nopass}")
    mixed = [r for r in rows if not r["nopass"]]
    nop = [r for r in rows if r["nopass"]]
    print("\nadvantage in groups with a pass (unchanged):")
    print("  passing tries  ", quantiles([r["adv0"] for r in mixed if r["solved"]]))
    print("  failing tries  ", quantiles([r["adv0"] for r in mixed if not r["solved"]]))
    print(f"advantage in groups with no pass, rubric size {size}:")
    print("  all tries      ", quantiles([r["adv1"] for r in nop]))
    best = collections.defaultdict(float)
    for r in nop:
        best[r["step"], r["gid"]] = max(best[r["step"], r["gid"]], r["adv1"])
    print("  best try/group ", quantiles(list(best.values())))
    print("\nrubric score of tries in no-pass groups, by where the try stopped:")
    kinds = collections.defaultdict(list)
    for r in nop:
        kinds[r["kind"]].append(r)
    for k, v in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        m = lambda key: sum(x[key] for x in v) / len(v)
        print(f"  {k:<11} n {len(v):>4}   mean score {m('rubric'):.2f}   mean advantage {m('adv1'):+.3f}")
    json.dump(rows, open(scored_path.replace(".jsonl", "") + "_replay.json", "w"))


if __name__ == "__main__":
    cmd, facts, steps = sys.argv[1], sys.argv[2], {int(x) for x in sys.argv[3].split(",")}
    if cmd == "pick":
        pick(facts, steps, sys.argv[4])
    else:
        size = float(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 0.5
        report(facts, steps, sys.argv[4], sys.argv[5], size)
