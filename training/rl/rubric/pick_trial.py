"""Pick the trial tasks for calibrating the rubric prompts: a small set spread over task shape and over the ways
tries fail, so every rubric question has clear yes and clear no cases among the stored tries.

usage: python3 training/rl/rubric/pick_trial.py <facts.jsonl> <out_prefix> [--per-cell 2] [--seed 0]
  facts.jsonl = try_facts.py output. Writes <out_prefix>.ids (one task id per line) and <out_prefix>.md (the table).

Cells: target tests (1, 2-5, 6+) x gold patch size (1 hunk, 2-4, 5+) x history (sometimes solved, never solved);
`per-cell` tasks from each. Inside a cell the task whose failed tries cover the most kinds of failure wins; ties by
seed. One task per repository. Tasks whose gold patch or test patch is over 15,000 characters are left out (one
prompt must hold both). ANCHORS are always in: tasks already worked through by hand.
"""
import argparse
import collections
import json
import random

ANCHORS = ["enowars__enochecker-82_pr", "psf__pyperf-199_pr"]
KINDS = ["empty", "wrong_file", "load_fail", "broke_old", "clean_zero", "partial"]
MAX_CHARS = 15000


def fail_kind(r: dict) -> str:
    """Where a failed try stopped, first match wins."""
    if r["empty"]:
        return "empty"
    if not r["place_file"]:
        return "wrong_file"
    if r["load_fail"]:
        return "load_fail"
    if r["p2p_total"] and r["p2p_pass"] < r["p2p_total"]:
        return "broke_old"
    return "partial" if r["f2p_pass"] > 0 else "clean_zero"


def bucket(n: int, cuts: tuple[int, int]) -> int:
    return 0 if n <= cuts[0] else 1 if n <= cuts[1] else 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("facts")
    ap.add_argument("out_prefix")
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tries = collections.defaultdict(list)
    for line in open(a.facts):
        r = json.loads(line)
        tries[r["task"]].append(r)
    tasks = {}
    for t, rs in tries.items():
        r0, failed = rs[0], [r for r in rs if not r["solved"]]
        kinds = collections.Counter(fail_kind(r) for r in failed)
        tasks[t] = dict(task=t, repo=r0["repo"], form=r0["text_form"], tests=r0["f2p_total"], hunks=r0["gold_hunks"],
                        gold_chars=r0["gold_chars"], test_chars=r0["test_chars"], tries=len(rs),
                        solved=len(rs) - len(failed), kinds=kinds,
                        cell=(bucket(r0["f2p_total"], (1, 5)), bucket(r0["gold_hunks"], (1, 4)),
                              "sometimes" if 0 < len(failed) < len(rs) else "never" if len(failed) == len(rs) else "always"))
    rng = random.Random(a.seed)
    picked, repos = [], set()
    for t in ANCHORS:
        picked.append(tasks[t])
        repos.add(tasks[t]["repo"])
    cells = sorted({v["cell"] for v in tasks.values() if v["cell"][2] != "always"})
    for cell in cells:
        have = sum(1 for p in picked if p["cell"] == cell)
        pool = [v for v in tasks.values() if v["cell"] == cell and v["repo"] not in repos
                and v["gold_chars"] <= MAX_CHARS and v["test_chars"] <= MAX_CHARS]
        rng.shuffle(pool)
        # most kinds of failure with at least 2 tries each first
        pool.sort(key=lambda v: -sum(1 for k in KINDS if v["kinds"][k] >= 2))
        for v in pool:
            if have >= a.per_cell:
                break
            if v["repo"] in repos:
                continue
            picked.append(v)
            repos.add(v["repo"])
            have += 1
    picked.sort(key=lambda v: (v["cell"], v["task"]))
    with open(a.out_prefix + ".ids", "w") as f:
        f.writelines(v["task"] + "\n" for v in picked)
    tb, hb = ["1", "2-5", "6+"], ["1", "2-4", "5+"]
    total = collections.Counter()
    for v in picked:
        total.update(v["kinds"])
    with open(a.out_prefix + ".md", "w") as f:
        f.write("<!-- trial task table contract\nWHAT: the tasks picked by pick_trial.py for calibrating the rubric "
                "prompts, with the stored tries each one brings.\nGenerated; rerun the script instead of editing. "
                "Train tasks only.\n-->\n")
        f.write(f"# Rubric trial tasks ({len(picked)} tasks, seed {a.seed}, {a.per_cell} per cell)\n\n")
        f.write("Failed tries by where they stopped: " + ", ".join(f"{k} {total[k]}" for k in KINDS)
                + f"; solved tries {sum(v['solved'] for v in picked)}.\n\n")
        f.write("| task | target tests | gold hunks | history | tries | solved | " + " | ".join(KINDS) + " |\n")
        f.write("|---|---|---|---|---|---|" + "---|" * len(KINDS) + "\n")
        for v in picked:
            f.write(f"| {v['task']} | {v['tests']} ({tb[v['cell'][0]]}) | {v['hunks']} ({hb[v['cell'][1]]}) | "
                    f"{v['cell'][2]} | {v['tries']} | {v['solved']} | "
                    + " | ".join(str(v["kinds"][k]) for k in KINDS) + " |\n")
    print(f"{len(picked)} tasks, {len(cells)} cells; failed tries by kind: {dict(total)}; "
          f"solved tries {sum(v['solved'] for v in picked)}; forms {dict(collections.Counter(v['form'] for v in picked))}")


if __name__ == "__main__":
    main()
