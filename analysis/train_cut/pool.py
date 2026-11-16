"""Every train task that is ready to use, as one table, and the judged train set after two additions.

A task is in the table when the judge called it fair on every row it read, its repo is not a test repo (test_v5) and
not one of Kaggle's four, and it has a PR-form text on hand:
  pr          the author's PR text, as it is (the judge read it without a note)
  pr+folded   the author's PR text with its note worked in (results/folded_pr_texts.jsonl)
  pr+written  a PR text written from the issue (the judge read the written text and called it fair)
Tasks that still need a text are counted and listed, not in the table.

same_kind: the judge called the task the same kind of change as a Kaggle sample task; same_kind_test: as one
of the 69 Kaggle tasks kept in test_v5. The table has no task text. Labels are the PR row's (tasks/train_v3.csv); a written text has its issue row's labels.
Fix measures (files, hunks) leave out test and doc files.

Additions to relevant_judged_v2 -> relevant_judged_v3:
  step 1   fair difficulty 3-5 tasks left out only by the 20-a-repo limit, sqlglot left out; and the
           difficulty 3-5 tasks whose written text was judged fair
  step 2   fair tasks whose PR text gives no place for the change and a vague spec, at most --cap a repo

usage: python3 -I analysis/train_cut/pool.py <main checkout> [--cap 30]
writes <main>/runs/analysis/train_cut/pool.csv and pool.jsonl (the rows), <main>/data/outside/relevant_judged_v3/
and prints the counts.
"""
import argparse
import collections as C
import csv
import json
import os
import re

KAGGLE = re.compile(r"fastapi|rich|requests|httpx", re.I)
TEST = re.compile(r"(^|/)(tests?|testing|test_utils)/|(^|/)test_[^/]*$|_tests?\.py$|(^|/)conftest\.py$")
DOC = re.compile(r"(^|/)(docs?|examples?|\.github)/|\.(md|rst|txt|cfg|toml|ini|lock|json|ya?ml|ipynb|csv|svg|png)$|(^|/)(CHANGES|CHANGELOG|HISTORY|NEWS)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
COLS = ["id", "base_id", "repo", "text", "in_v2", "in_v3", "added_by", "difficulty", "size_bin", "tok_code", "files", "hunks",
        "category", "location_given", "fix_spec", "names_stated", "needs_new_api", "domain_knowledge", "words", "code_block",
        "created", "teacher_solved", "same_kind", "same_kind_test", "in_sft_file", "in_rl_run"]


def base(i):
    return i[:-3] if i.endswith("_pr") else i


def fix_shape(patch):
    """Source files and hunks of a fix, test and doc files left out. A file starts at its '--- ' / '+++ ' pair."""
    files = hunks = 0
    src, prev = False, ""
    for line in (patch or "").splitlines():
        if line.startswith("+++ ") and prev.startswith("--- "):
            new, old = line[4:].split("\t")[0].strip(), prev[4:].split("\t")[0].strip()
            path = new[2:] if new.startswith("b/") else old[2:] if old.startswith("a/") else new
            src = not TEST.search(path) and not DOC.search(path)
            files += src
        elif line.startswith("@@") and src:
            hunks += 1
        prev = line
    return files, hunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("--cap", type=int, default=30)
    a = ap.parse_args()
    if os.path.exists(a.main + "/data/outside/relevant_judged_v3/FROZEN.json"):
        raise SystemExit("relevant_judged_v3 is frozen (freeze.py); this script builds it, so it does not run. A new set needs a new name")
    M = a.main
    labels = {r["id"]: r for r in csv.DictReader(open(M + "/tasks/train_v3.csv"))}
    rows = {}
    for l in open(M + "/data/outside/train_v3/train_v3.jsonl"):
        t = json.loads(l)
        rows[t["instance_id"]] = t
    judge = C.defaultdict(list)
    for r in csv.DictReader(open(M + "/results/second_block_judge.csv")):
        judge[base(r["id"])].append(r)
    folded = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(M + "/results/folded_pr_texts.jsonl")}
    written = {}
    for l in open(M + "/runs/judge/fair_match/inputs/written.jsonl"):
        w = json.loads(l)
        written[w["base_id"]] = EMAIL.sub("user@example.com", w["text"])
    for l in open(M + "/results/written_pr_texts.jsonl"):
        w = json.loads(l)
        written[w["base_id"]] = w["text"]
    test_repos = {x.strip().lower() for x in open(M + "/data/outside/test_v5/train_drop_repos.txt") if x.strip()}
    v2 = {base(json.loads(l)["instance_id"]): json.loads(l) for l in open(M + "/data/outside/relevant_judged_v2/relevant_judged_v2.jsonl")}
    runs_of = json.load(open(M + "/runs/analysis/test_v5/touched.json"))
    in_rl = {base(k) for k, v in runs_of.items() if any(x.startswith("rl/") or x == "opd" for x in v)}
    in_sft = {base(x) for x in json.load(open(M + "/runs/analysis/test_v5/sft_trained.json"))}
    kaggle_test = set(open(M + "/data/outside/test_v5/test_v5_kaggle.ids").read().split())

    pool, needs = {}, C.Counter()
    for b, js in judge.items():
        if not all(x["fair"] == "yes" for x in js):
            continue
        pr, issue = rows.get(b + "_pr"), rows.get(b)
        any_row = pr or issue
        if not any_row or any_row["repo"].lower() in test_repos or KAGGLE.search(any_row["repo"]):
            continue
        if b in v2:
            t = dict(v2[b])
            form = "pr" + {"none": "", "folded": "+folded", "written": "+written"}[t.get("note") or "none"]
        elif pr and (pr.get("note") or "none") == "none":
            t, form = dict(pr), "pr"
        elif pr and pr["instance_id"] in folded:
            t, form = dict(pr, problem_statement=folded[pr["instance_id"]], note="folded"), "pr+folded"
        elif not pr and b in written and any(x["id"] == b + "_pr" for x in js):
            t = dict(issue, instance_id=b + "_pr", problem_statement=written[b], text_form="pr", note="written", repaired=True)
            form = "pr+written"
        else:
            needs["note to fold in" if pr else "PR text to write"] += 1
            continue
        lab = labels.get(t["instance_id"]) or labels[b]
        text = t["problem_statement"]
        files, hunks = fix_shape(t["patch"])
        pool[b] = dict(
            row=t, id=t["instance_id"], base_id=b, repo=t["repo"], text=form, in_v2=int(b in v2), in_v3=int(b in v2), added_by="",
            difficulty=int(lab["difficulty"]), size_bin=lab["size_bin"], tok_code=lab["tok_code"], files=files, hunks=hunks,
            category=lab["category"], location_given=lab["location_given"], fix_spec=lab["fix_spec"], names_stated=lab["names_stated"],
            needs_new_api=lab["needs_new_api"], domain_knowledge=lab["domain_knowledge"], words=len(text.split()), code_block=int("```" in text),
            created=str(t.get("created_at") or "")[:10], teacher_solved=int(any(x["teacher_solved"] == "yes" for x in js)),
            same_kind=int(any(x["same_kind_as"] for x in js)), same_kind_test=int(any(x["same_kind_as"] in kaggle_test for x in js)), in_sft_file=int(b in in_sft), in_rl_run=int(b in in_rl))

    # --- the two additions
    per_repo = C.Counter(p["repo"] for p in pool.values() if p["in_v2"])
    order = sorted((p for p in pool.values() if not p["in_v2"]), key=lambda p: (-p["difficulty"], p["base_id"]))
    for p in order:
        hard = p["difficulty"] >= 3
        vague = p["location_given"] in ("none", "behaviour_only") and p["fix_spec"] == "vague"
        if hard and p["repo"] != "tobymao/sqlglot":
            p["in_v3"], p["added_by"] = 1, "step 1"
        elif vague and per_repo[p["repo"]] < a.cap:
            p["in_v3"], p["added_by"] = 1, "step 2"
        per_repo[p["repo"]] += p["in_v3"]

    out = M + "/runs/analysis/train_cut/"
    os.makedirs(out, exist_ok=True)
    with open(out + "pool.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(pool.values(), key=lambda p: p["id"]))
    with open(out + "pool.jsonl", "w") as f:        # the same tasks as rows, with the text each one is shown with
        for p in sorted(pool.values(), key=lambda p: p["id"]):
            f.write(json.dumps(p["row"]) + "\n")
    v3 = M + "/data/outside/relevant_judged_v3/"
    os.makedirs(v3, exist_ok=True)
    keep = [p for p in pool.values() if p["in_v3"]]
    # v2 rows that are no longer in the table stay in the set as they are
    extra = [t for b, t in v2.items() if b not in pool]
    with open(v3 + "relevant_judged_v3.jsonl", "w") as f:
        for t in [p["row"] for p in keep] + extra:
            f.write(json.dumps(t) + "\n")
    open(v3 + "relevant_judged_v3.ids", "w").write("".join(t["instance_id"] + "\n" for t in [p["row"] for p in keep] + extra))
    open(v3 + "added.tsv", "w").write("".join("%s\t%s\n" % (p["id"], p["added_by"]) for p in keep if p["added_by"]))

    def mix(ps):
        c = C.Counter(p["difficulty"] for p in ps)
        return " / ".join("%d" % c[d] for d in (1, 2, 3, 4, 5))

    def vague_n(ps):
        return sum(p["location_given"] in ("none", "behaviour_only") and p["fix_spec"] == "vague" for p in ps)

    ps = list(pool.values())
    print("ready tasks in the table: %d in %d repos | text %s" % (len(ps), len({p["repo"] for p in ps}), dict(C.Counter(p["text"] for p in ps))))
    print("  fair but no text yet:", dict(needs), "| v2 rows not in the table (kept as they are):", len(extra))
    print("  difficulty 1 to 5: %s | no place + vague spec: %d" % (mix(ps), vague_n(ps)))
    for name, sel in (("relevant_judged_v2", [p for p in ps if p["in_v2"]]), ("step 1", [p for p in ps if p["added_by"] == "step 1"]),
                      ("step 2", [p for p in ps if p["added_by"] == "step 2"]), ("relevant_judged_v3", keep)):
        small = sum(p["size_bin"] in ("<=50", "51-200") for p in sel)
        print("%-20s %5d tasks | difficulty %s | no place + vague spec %4d | fix of 200 tokens or less %4d | text %s" % (
            name, len(sel), mix(sel), vague_n(sel), small, dict(C.Counter(p["text"] for p in sel))))
    left = [p for p in ps if not p["in_v3"]]
    print("left out of v3: %d | of them difficulty 3-5 (all sqlglot): %d | no place + vague spec, repo at the limit of %d: %d" % (
        len(left), sum(p["difficulty"] >= 3 for p in left), a.cap, vague_n(left)))
    print("repos with the most tasks in v3:", C.Counter(p["repo"] for p in keep).most_common(6))


if __name__ == "__main__":
    main()
