"""Choose the test_v3 tasks (2026-11-02): match the Kaggle public tasks' mix of task type x fix size, keep a
bug-report-text slice, cap any one outside repo.

usage: python3 training/judge/test_v3_select.py [--n 130] [--issue-slice 25] [--cap 12] [--seed 0] [--spares 1]
           [--out /home/vaibhav/data/gemma4/judge/triage/v3_plan.json]

Every label comes from the same triage agent and prompt (runs/judge/triage_v2_cal, triage_v2_cand), so the target and
the test are labelled alike. Fix size = tokens added by the reference fix (triage packets' size.json, the task map's
definition).

Target: the Kaggle public tasks that can be scored (results/task_map/task_rows.json tier != unscoreable), minus the
kinds the host says the hidden test set leaves out (category docs / refactor / tooling_ci, or a host_exclusion flag).
Quota per (category, size bin) = Kaggle count x n / target size, largest-remainder rounding.

Blocks, filled in this order:
  A  Kaggle holdout tasks in test_v2 (kept whole; PR text, 16 with our notes)
  B  outside tasks in test_v2 that pass the Kaggle scorer's strict rule (gold_strict != no); a cell over quota drops
     B tasks (the most-represented repo first, then seeded random)
  C  new candidates (cand_rows.jsonl, not in test_v2): fill the cells still short, seeded random, preferring repos
     with fewer picks; plus --spares per pick from the same cell for when a gold or judge check fails
Repo cap: at most --cap tasks per outside repo across B + C.
Form: --issue-slice B tasks keep their bug-report text (spread over repos); every other B task and every C task
shows PR title + body, the way Kaggle builds its tasks.
"""
import argparse
import collections
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import test_v3_checks as chk  # noqa: E402
T = Path("/home/vaibhav/data/gemma4/judge/triage")
PK_ISSUE = Path("/home/vaibhav/data/gemma4/judge/triage_packets")
PK_PR = Path("/home/vaibhav/data/gemma4/judge/triage_packets_pr")
BINS = [(50, "<=50"), (200, "51-200"), (1000, "201-1k"), (2000, "1k-2k"), (10 ** 9, ">2k")]
LEFT_OUT = {"docs", "refactor", "tooling_ci", "other"}


COARSE = [(200, "<=200"), (2000, "201-2k"), (10 ** 9, ">2k")]
FINE_TYPES, COARSE_TYPES = {"bug_fix"}, {"feature", "enhancement"}
DROP = {"rich_3930": "157k tokens added (Unicode tables), 15x the largest other Kaggle fix; not a fair tail sample "
                     "(user agreed 2026-11-02)"}
TAIL_MAX = 11000   # Kaggle's largest fix apart from rich_3930 is 10.6k tokens
# "Add <country> holidays": data entry whose tests check exact holiday names; none, so the tail is code changes
# (user 2026-11-02: "swap holidays for a code task")
REPO_CAP = {"vacanza/holidays": 0}
# hand calls, each with its reason (2026-11-02)
EXCLUDE = {
    "getmoto__moto-8739": "same code as moto-8745 under an unrelated title ('Update project metadata')",
    "aeon-toolkit__aeon-2668": "same change as aeon-2659 (outlier_norm default) under a CI-workflow title; 2659 states it",
    "getmoto__moto-8581": "the diff mixes a whole new securityhub service into a CognitoIDP change",
}
SAME_CHANGE = [{"aeon-toolkit__aeon-2668", "aeon-toolkit__aeon-2659"}]   # one change, two PRs: never both


def size_bin(tok):
    return next(name for top, name in BINS if tok <= top)


def cell_bin(cat, tok):
    """Bug fixes (about 90 Kaggle examples) use the fine bins; features and behaviour changes (9-17 each) coarse
    bins; deprecation / perf / compat (1-3 each) only their count."""
    if cat in FINE_TYPES:
        return size_bin(tok)
    if cat in COARSE_TYPES:
        return next(name for top, name in COARSE if tok <= top)
    return "any"


def labels(run):
    out = {}
    for f in (ROOT / "runs/judge" / run).glob("*.json"):
        if f.name != "run.json":
            o = json.loads(f.read_text())
            if o.get("label"):
                out[o["id"]] = o["label"]
    return out


def tok_added(pk, i):
    return json.loads((pk / i / "size.json").read_text())["fix"]["tok_added"]


def body_words(text):
    """Words the body adds beyond the title: no HTML comments, checklists, headings, links, bare issue refs."""
    title, _, body = text.partition("\n\n")
    b = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    keep = []
    for l in b.splitlines():
        s = l.strip()
        if not s or s.startswith("#") or re.match(r"^[-*] \[[ xX]\]", s) or s == title.strip():
            continue
        keep.append(s)
    b = " ".join(keep)
    b = re.sub(r"https?://\S+", " ", b)
    b = re.sub(r"(?i)\b(fix(es|ed)?|close[sd]?|resolve[sd]?|see|ref)\b\s*:?\s*#\d+", " ", b)
    b = re.sub(r"#\d+", " ", b)
    return len(re.findall(r"\w+", b))


def largest_remainder(counts, n):
    tot = sum(counts.values())
    raw = {k: v * n / tot for k, v in counts.items()}
    q = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - q[k], reverse=True)[: n - sum(q.values())]:
        q[k] += 1
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=130)
    ap.add_argument("--issue-slice", type=int, default=25)
    ap.add_argument("--cap", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spares", type=int, default=1)
    ap.add_argument("--out", default=str(T / "v3_plan.json"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cal, cand = labels("triage_v2_cal"), labels("triage_v2_cand")
    tiers = {r["id"]: r for r in json.load(open(ROOT / "results/task_map/task_rows.json"))}
    v2 = list(csv.DictReader(open(ROOT / "tasks/test_v2.csv")))
    in_v2 = {r["id"] for r in v2}

    def cell(lab, tok):
        return (lab["category"], cell_bin(lab["category"], tok))

    def excluded(lab):
        return lab["category"] in LEFT_OUT or lab["host_exclusion"] != "none"

    # target: scoreable Kaggle public tasks the hidden set would hold
    kag = [i for i in tiers if tiers[i]["tier"] != "unscoreable" and i in cal]
    target = [i for i in kag if not excluded(cal[i])]
    tcount = collections.Counter(cell(cal[i], tok_added(PK_ISSUE, i)) for i in target)
    quota = largest_remainder(tcount, a.n)

    picks, why = {}, {}

    def add(i, block, lab, tok, form, repo, note=""):
        picks[i] = dict(id=i, block=block, category=lab["category"], bin=cell_bin(lab["category"], tok),
                        size_bin=size_bin(tok), tok_added=tok, form=form,
                        repo=repo, confidence=lab["confidence"], secondary=lab["secondary_category"], note=note)

    # A: Kaggle holdout, whole
    for r in v2:
        if r["source"] == "kaggle_holdout":
            i = r["id"]
            if i in DROP:
                continue
            add(i, "A", cal[i], tok_added(PK_ISSUE, i), "pr_text" + ("+note" if r["text"] == "repaired" else ""),
                r["repo"], "excluded kind kept (Kaggle's own task)" if excluded(cal[i]) else "")
    have = collections.Counter((p["category"], p["bin"]) for p in picks.values())

    # B: strict outside test_v2 tasks
    B = [r for r in v2 if r["source"] == "outside_heldout" and "gold_strict=no" not in r["checks"]]
    dropped = {r["id"]: "not strict (fails the Kaggle scorer even with the reference fix)"
               for r in v2 if r["source"] == "outside_heldout" and "gold_strict=no" in r["checks"]}
    bcells = collections.defaultdict(list)
    for r in B:
        i = r["id"]
        lab = cand.get(i) or cal[i]          # PR-text label when present (same category rules either way)
        if excluded(lab):
            dropped[i] = f"left-out kind ({lab['category']}/{lab['host_exclusion']})"
            continue
        bcells[cell(lab, tok_added(PK_ISSUE, i))].append(r)
    repo_n = collections.Counter()
    for c, rs in bcells.items():
        rng.shuffle(rs)
        room = max(0, quota.get(c, 0) - have[c])
        # drop from the most-represented repo first: sort so over-represented repos come last
        rs.sort(key=lambda r: sum(x["repo"] == r["repo"] for x in B))
        for r in rs:
            i = r["id"]
            lab = cand.get(i) or cal[i]
            if room <= 0:
                dropped[i] = f"cell {c} full"
                continue
            if repo_n[r["repo"]] >= a.cap:
                dropped[i] = f"repo cap {a.cap}"
                continue
            add(i, "B", lab, tok_added(PK_ISSUE, i), "pr_text", r["repo"], "repaired in test_v2" if r["text"] == "repaired" else "")
            repo_n[r["repo"]] += 1
            room -= 1
            have[c] += 1

    # issue-text slice: spread over repos, round robin
    byrepo = collections.defaultdict(list)
    for p in picks.values():
        if p["block"] == "B":
            byrepo[p["repo"]].append(p["id"])
    rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(T / "cand_rows.jsonl")}
    for v in byrepo.values():
        rng.shuffle(v)
        v.sort(key=lambda i: -body_words(rows[i]["problem_statement"]))   # pop() takes the fewest words first
    order = []
    while any(byrepo.values()):
        for k in sorted(byrepo, key=lambda k: -len(byrepo[k])):
            if byrepo[k]:
                order.append(byrepo[k].pop())
    forced = [i for i in order if chk.text_status(i)[0] in chk.TEXT_FAIL]
    for i in forced + [i for i in order if i not in forced][: max(0, a.issue_slice - len(forced))]:
        picks[i]["form"] = "issue_text" + ("+note" if picks[i]["note"] == "repaired in test_v2" else "")
        if i in forced:
            picks[i]["note"] += "; PR text failed its text check"

    # C: new candidates
    ccells = collections.defaultdict(list)
    failed_checks = {}
    man_train = {r["id"] for r in csv.DictReader(open(ROOT / "tasks/outside_manifest.csv")) if r["split"] == "train"}
    for i, r in rows.items():
        if i in in_v2 or i not in cand or not r["docker_image"] or i in man_train or i in EXCLUDE:
            continue
        lab = cand[i]
        if excluded(lab) or tok_added(PK_PR, i) > TAIL_MAX:
            continue
        gs, (ts, _) = chk.gold_status(i), chk.text_status(i)
        if gs not in ("ok", "not_checked") or ts in chk.TEXT_FAIL:
            failed_checks[i] = f"gold {gs}, text {ts}"
            continue
        ccells[cell(lab, tok_added(PK_PR, i))].append(r)
    spares = []
    short = {c: quota[c] - have[c] for c in quota if quota[c] > have[c]}
    # scarcest first: the >2k tail cells, then the other non-bug cells, then bug fixes
    for c in sorted(short, key=lambda c: (c[1] != ">2k", c[0] == "bug_fix", c)):
        pool = ccells.get(c, [])
        rng.shuffle(pool)
        for _ in range(short[c]):
            pool.sort(key=lambda r: repo_n[r["repo"]])
            taken = set(picks)
            ok = [r for r in pool if repo_n[r["repo"]] < REPO_CAP.get(r["repo"], a.cap)
                  and not any(r["instance_id"] in g and g & taken for g in SAME_CHANGE)]
            if not ok:
                break
            r = ok[0]
            pool.remove(r)
            add(r["instance_id"], "C", cand[r["instance_id"]], tok_added(PK_PR, r["instance_id"]), "pr_text", r["repo"],
                f"source {r['source']}")
            repo_n[r["repo"]] += 1
            have[c] += 1
        pool = [r for r in pool if REPO_CAP.get(r["repo"], 1) > 0 and repo_n[r["repo"]] < REPO_CAP.get(r["repo"], a.cap) + a.spares
                and not any(r["instance_id"] in g and g & set(picks) for g in SAME_CHANGE)]
        for r in pool[: a.spares * short[c]]:
            spares.append(dict(id=r["instance_id"], category=cand[r["instance_id"]]["category"], bin=c[1],
                               repo=r["repo"], tok_added=tok_added(PK_PR, r["instance_id"])))

    # tail top-up: if fewer >2k tasks than the Kaggle target has, take any checked >2k candidate of another type
    # (the type quotas leave e.g. a >2k behaviour change no cell); user 2026-11-02: cover the tail
    tail_target = sum(size_bin(tok_added(PK_ISSUE, i)) == ">2k" for i in target)
    tail_have = sum(p["size_bin"] == ">2k" for p in picks.values())
    extra = [r for c, pool in ccells.items() if c[1] in (">2k", "any") for r in pool
             if r["instance_id"] not in picks and size_bin(tok_added(PK_PR, r["instance_id"])) == ">2k"
             and repo_n[r["repo"]] < REPO_CAP.get(r["repo"], a.cap)]
    for r in sorted(extra, key=lambda r: r["instance_id"])[: max(0, tail_target - tail_have)]:
        i = r["instance_id"]
        add(i, "C", cand[i], tok_added(PK_PR, i), "pr_text", r["repo"], f"source {r['source']}; tail top-up")
        repo_n[r["repo"]] += 1
    print(f"tail: {sum(p['size_bin'] == '>2k' for p in picks.values())} of the target's {tail_target} >2k tasks "
          f"({[p['id'] for p in picks.values() if p['size_bin'] == '>2k']})")

    # report
    cats = sorted({c for c, _ in quota} | {p["category"] for p in picks.values()})
    print(f"target: {len(target)} of {len(kag)} scoreable Kaggle tasks (left out: "
          f"{collections.Counter(cal[i]['category'] if cal[i]['category'] in LEFT_OUT else cal[i]['host_exclusion'] for i in kag if excluded(cal[i]))})")
    print(f"picked {len(picks)} (A {sum(p['block'] == 'A' for p in picks.values())}, B "
          f"{sum(p['block'] == 'B' for p in picks.values())}, C {sum(p['block'] == 'C' for p in picks.values())}); "
          f"spares {len(spares)}")
    print("\ncell: quota / picked (A+B+C)")
    for c in cats:
        bins = sorted({b for (t, b) in quota if t == c} | {p["bin"] for p in picks.values() if p["category"] == c},
                      key=lambda b: [x for _, x in BINS + COARSE + [(0, "any")]].index(b))
        line = [f"{b}:{quota.get((c, b), 0)}/{sum(1 for p in picks.values() if (p['category'], p['bin']) == (c, b))}"
                for b in bins]
        print(f"  {c:20s} " + "  ".join(line))
    print("size bins overall, Kaggle target vs picks:",
          {b: f"{sum(size_bin(tok_added(PK_ISSUE, i)) == b for i in target)} / "
              f"{sum(p['size_bin'] == b for p in picks.values())}" for _, b in BINS})
    short_left = {f"{c[0]}|{c[1]}": quota[c] - have[c] for c in quota if quota[c] > have[c]}
    print("\nstill short:", short_left or "none")
    print("forms:", collections.Counter(p["form"] for p in picks.values()))
    # how much the text says beyond its title, Kaggle target vs the picks (what the agent will see, before notes)
    kag_text = {json.loads(l)["instance_id"]: json.loads(l)["problem_statement"] for l in open(ROOT / "data/tasks.jsonl")}
    out_text = {json.loads(l)["instance_id"]: json.loads(l)["problem_statement"]
                for l in open(ROOT / "data/outside/test_v2/test_v2_outside.jsonl")}

    def shown(p):
        if p["block"] == "A":
            return kag_text[p["id"]]
        if p["form"].startswith("issue_text"):
            return out_text[p["id"]]
        return rows[p["id"]]["problem_statement"]

    def wbin(w):
        return "0" if w == 0 else "1-30" if w <= 30 else "31-120" if w <= 120 else ">120"
    kt = collections.Counter(wbin(body_words(kag_text[i])) for i in target)
    pt = collections.Counter(wbin(body_words(shown(p))) for p in picks.values())
    print("body words beyond the title, Kaggle target vs picks:",
          {b: f"{kt[b] / len(target):.0%} / {pt[b] / len(picks):.0%}" for b in ["0", "1-30", "31-120", ">120"]})
    for p in picks.values():
        p["body_words"] = body_words(shown(p))
    print("outside repos:", sorted(repo_n.items(), key=lambda x: -x[1]))
    print("dropped from test_v2:", collections.Counter(v.split(" (")[0] for v in dropped.values()))
    print("left out by failed checks:", failed_checks)
    todo = ("no_judge", "rejudge_pending")
    unchecked = [p["id"] for p in picks.values() if p["block"] == "C" and (chk.gold_status(p["id"]) == "not_checked"
                 or chk.text_status(p["id"])[0] in todo)] + [s["id"] for s in spares if chk.gold_status(s["id"]) ==
                 "not_checked" or chk.text_status(s["id"])[0] in todo]
    print("picks/spares still to check:", unchecked)
    json.dump({"settings": vars(a), "drop": DROP, "tail_max": TAIL_MAX, "exclude": EXCLUDE, "repo_cap": REPO_CAP,
               "failed_checks": failed_checks, "unchecked": unchecked, "quota": {f"{c[0]}|{c[1]}": q for c, q in quota.items()},
               "picks": list(picks.values()), "spares": spares, "dropped_from_test_v2": dropped,
               "still_short": short_left}, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
