"""Freeze test_v5 from the draft of build.py, write the train lists that go with it, and count which earlier runs
trained on its tasks or its repos.

Reads runs/analysis/test_v5/draft_rl/ (build.py --used rl --max-repo 30). Writes, in the main checkout:
  data/outside/test_v5/           test_v5_outside.{jsonl,ids,images}, test_v5_kaggle.{jsonl,ids}, FROZEN.json,
                                  kaggle_to_train.ids, train_drop.ids, train_drop_repos.txt, sft_drop.ids
  data/outside/relevant_judged_v2/ relevant_judged_v2.{jsonl,ids}: the judged train set without the test repos,
                                  plus every fair difficulty 3-5 task with a ready text (at most HARD_CAP a repo),
                                  hard_added.ids, hard_needs_text.tsv
and tasks/test_v5.csv in the current directory. Prints counts only.
usage: python analysis/test_v5/freeze.py <main checkout> <date> [--hard-cap 20]
"""
import argparse
import collections as C
import csv
import glob
import hashlib
import json
import os
import re

HARD = (3, 4, 5)


def base(i):
    return i[:-3] if i.endswith("_pr") else i


def h(i):
    return hashlib.sha1(i.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def write(path, lines):
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("date")
    ap.add_argument("--hard-cap", type=int, default=20)
    a = ap.parse_args()
    M = a.main
    W = M + "/runs/analysis/test_v5/"
    D = W + "draft_rl/"
    OUT = M + "/data/outside/test_v5/"
    TR = M + "/data/outside/relevant_judged_v2/"
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TR, exist_ok=True)

    train, by_task = {}, C.defaultdict(dict)
    for l in open(M + "/data/outside/train_v3/train_v3.jsonl"):
        t = json.loads(l)
        train[t["instance_id"]] = t
        by_task[base(t["instance_id"])][t.get("text_form") or "issue"] = t["instance_id"]
    judged = {base(json.loads(l)["instance_id"]): json.loads(l) for l in open(M + "/data/outside/relevant_judged/relevant_judged.jsonl")}
    folded = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(M + "/results/folded_pr_texts.jsonl")}
    jrows = C.defaultdict(list)
    for r in csv.DictReader(open(M + "/results/second_block_judge.csv")):
        jrows[base(r["id"])].append(r)
    diff = {b: max(int(x["difficulty"] or 0) for x in js) for b, js in jrows.items()}
    picked = list(csv.DictReader(open(D + "outside.tsv"), delimiter="\t"))
    repos = set(open(D + "train_drop_repos.txt").read().split())
    keep = open(D + "kaggle_keep.ids").read().split()
    send = open(D + "kaggle_to_train.ids").read().split()

    # --- the outside test rows: the judged-set row when the task has one, else its PR row (folded text if on hand)
    rows, text = [], {}
    for p in picked:
        b = p["id"]
        if b in judged:
            t, form = dict(judged[b]), "pr" + {"none": "", "folded": "+folded", "written": "+written"}[judged[b].get("note") or "none"]
        else:
            rid = by_task[b].get("pr") or by_task[b]["issue"]
            t = dict(train[rid])
            form = t.get("text_form") or "issue"
            if (t.get("note") or "none") != "none":
                if rid in folded and form == "pr":
                    t["problem_statement"], t["note"], form = folded[rid], "folded", "pr+folded"
                else:
                    form += "+note"
        rows.append(t)
        text[b] = form
    with open(OUT + "test_v5_outside.jsonl", "w") as f:
        for t in rows:
            f.write(json.dumps(t) + "\n")
    write(OUT + "test_v5_outside.ids", [t["instance_id"] for t in rows])
    write(OUT + "test_v5_outside.images", sorted({t["docker_image"] for t in rows}))
    kag = {json.loads(l)["instance_id"]: l for l in open(M + "/data/outside/test_v4/test_v4_kaggle.jsonl")}
    with open(OUT + "test_v5_kaggle.jsonl", "w") as f:
        for i in keep:
            f.write(kag[i])
    write(OUT + "test_v5_kaggle.ids", keep)
    write(OUT + "kaggle_to_train.ids", send)
    write(OUT + "train_drop_repos.txt", sorted(repos))
    drop = sorted(i for i, t in train.items() if t["repo"] in repos)
    write(OUT + "train_drop.ids", drop)
    drop_tasks = {base(i) for i in drop}
    print("test_v5: outside %d tasks in %d repos | Kaggle kept %d | Kaggle to train %d" % (len(rows), len(repos), len(keep), len(send)))
    print("  text shown:", dict(C.Counter(text.values())))
    print("  train_v3 rows of those repos (train_drop.ids): %d rows, %d tasks" % (len(drop), len(drop_tasks)))

    # --- the judged train set after: minus the test repos, plus hard fair tasks with a ready text
    left = {b: t for b, t in judged.items() if t["repo"] not in repos}
    per_repo = C.Counter(t["repo"] for t in left.values())
    cand = [b for b, js in jrows.items() if diff[b] in HARD and all(x["fair"] == "yes" for x in js) and b not in judged
            and b in by_task and train[next(iter(by_task[b].values()))]["repo"] not in repos]
    cand.sort(key=lambda b: (-diff[b], h(b)))
    added, needs, capped = [], [], []
    for b in cand:
        rid = by_task[b].get("pr")
        if not rid:
            needs.append((b, "issue text only, needs a written PR text"))
            continue
        t = dict(train[rid])
        if (t.get("note") or "none") != "none":
            if rid not in folded:
                needs.append((b, "PR text needs its note folded in"))
                continue
            t["problem_statement"], t["note"] = folded[rid], "folded"
        if per_repo[t["repo"]] >= a.hard_cap:
            capped.append(b)
            continue
        per_repo[t["repo"]] += 1
        added.append(t)
    with open(TR + "relevant_judged_v2.jsonl", "w") as f:
        for t in list(left.values()) + added:
            f.write(json.dumps(t) + "\n")
    write(TR + "relevant_judged_v2.ids", [t["instance_id"] for t in list(left.values()) + added])
    write(TR + "hard_added.ids", [t["instance_id"] for t in added])
    write(TR + "hard_needs_text.tsv", ["%s\t%s" % x for x in needs])
    write(TR + "hard_over_cap.ids", capped)

    def dmix(ids):
        c = C.Counter(diff.get(b, 0) for b in ids)
        n = sum(c.values())
        return "  ".join("%d: %d (%.0f%%)" % (k, c[k], 100 * c[k] / n) for k in sorted(c)) + " | 4-5: %d (%.1f%%)" % (c[4] + c[5], 100 * (c[4] + c[5]) / n)

    after = list(left) + [base(t["instance_id"]) for t in added]
    print("\njudged train set: %d -> %d without the test repos -> %d with %d hard tasks added (at most %d a repo)" % (
        len(judged), len(left), len(after), len(added), a.hard_cap))
    print("  before:", dmix(judged))
    print("  after: ", dmix(after))
    print("  hard tasks added by difficulty:", dict(sorted(C.Counter(diff[base(t["instance_id"])] for t in added).items())),
          "| text: as it is %d, note folded in %d" % (sum((t.get("note") or "none") == "none" for t in added), sum(t.get("note") == "folded" for t in added)))
    print("  not added: over the repo cap %d (%s) | needs a text first %d (%s)" % (
        len(capped), dict(C.Counter(train[by_task[b]["pr"]]["repo"] for b in capped).most_common(3)), len(needs), dict(C.Counter(x[1] for x in needs))))
    print("  repos %d -> %d | Kaggle tasks that join train: %d" % (len({t["repo"] for t in judged.values()}), len(per_repo), len(send)))

    # --- earlier runs against the new test set
    touched = json.load(open(W + "touched.json"))
    test_ids = {p["id"] for p in picked}
    per_run = C.defaultdict(lambda: [0, 0])
    for k, runs in touched.items():
        b = base(k)
        for r in runs:
            per_run[r][0] += b in test_ids
            per_run[r][1] += b in drop_tasks
    seen_task = C.defaultdict(set)
    for k, runs in touched.items():
        for r in runs:
            seen_task[r].add(base(k))
    print("\nruns that hold a test_v5 outside task or a task of its repos (distinct tasks): %d of %d runs" % (
        sum(1 for r in seen_task if seen_task[r] & drop_tasks), len(seen_task)))
    fam = C.defaultdict(lambda: [set(), set(), 0])
    for r, ids in seen_task.items():
        f = "RL/OPD: " + r.split("/")[-1].split("_")[0] if r.startswith("rl/") or r == "opd" else "collection or eval: " + re.split(r"[_\d]", r)[0]
        fam[f][0] |= ids & test_ids
        fam[f][1] |= ids & drop_tasks
        fam[f][2] += 1
    for f, (t, d, n) in sorted(fam.items(), key=lambda kv: -len(kv[1][1])):
        if d:
            print("  %-34s runs %3d | test tasks %3d | tasks of test repos %4d" % (f[:34], n, len(t), len(d)))
    T = re.compile(r'"(?:task|task_id|instance_id|id)": ?"([^"]+)"')
    print("\nSFT training files that hold rows of a test_v5 task or of a test repo (sft_drop.ids lists the tasks)")
    sft_drop, out = set(), []
    for f in sorted(glob.glob(M + "/runs/sft/*/*.jsonl")):
        if f.rsplit("/", 1)[1] not in ("whole_in.jsonl", "packed.jsonl", "train.jsonl"):
            continue
        ids = set()
        with open(f, errors="replace") as fh:
            for line in fh:
                m = T.search(line[:3000])
                if m:
                    ids.add(base(m.group(1)))
        if ids & drop_tasks:
            out.append((len(ids & drop_tasks), len(ids & test_ids), len(ids), f.split("/runs/sft/")[1]))
            sft_drop |= ids & drop_tasks
    for d, t, n, name in sorted(out, reverse=True)[:40]:
        print("  %-44s tasks %4d | test tasks %2d | tasks of test repos %3d" % (name, n, t, d))
    print("  files with any: %d | clean files not listed" % len(out))
    write(OUT + "sft_drop.ids", sorted(sft_drop))

    # --- the task table and the freeze record
    lab = {json.loads(l)["id"]: json.loads(l) for l in open(M + "/results/task_map/labels.jsonl")}
    v4 = {r["id"]: r for r in csv.DictReader(open(M + "/tasks/test_v4.csv"))}
    with open("tasks/test_v5.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "block", "source", "repo", "category", "difficulty", "tok_added", "text", "created", "used_before"])
        for i in keep:
            r = v4[i]
            w.writerow([i, "K", "kaggle_holdout" if r["block"] == "A" else "kaggle_kept", r["repo"], r["category"], lab[i]["difficulty"], r["tok_added"], r["text"], r["created"], "test_v4"])
        for p, t in zip(picked, rows):
            w.writerow([t["instance_id"], "O", "outside_v5", p["repo"], p["category"], p["difficulty"], p["tok_code"], text[p["id"]], p["created"],
                        "no run" if p["in_run"] == "0" else "collection, SFT rows" if p["in_sft"] == "1" else "collection"])
    files = [OUT + n for n in ("test_v5_outside.jsonl", "test_v5_outside.ids", "test_v5_outside.images", "test_v5_kaggle.jsonl", "test_v5_kaggle.ids",
                               "kaggle_to_train.ids", "train_drop.ids", "sft_drop.ids")] + [TR + "relevant_judged_v2.jsonl", TR + "relevant_judged_v2.ids"]
    json.dump({"name": "test_v5", "frozen": a.date, "blocks": {"K": len(keep), "O": len(rows)},
               "rules": {"outside": "dated 2025-02 or later (Gemma 4 training cutoff January 2025); judged fair; difficulty 1-2 in no run ledger, "
                                    "difficulty 3-5 in no RL or OPD run; at most 2 a repo; repos with at most 30 train tasks; Kaggle's difficulty mix as far as supply goes",
                         "kaggle": "block A of test_v4 plus block-T tasks up to Kaggle's difficulty mix; the other block-T tasks go to train",
                         "train": "no repo of the outside lane stays in train (train_drop.ids); SFT rows of sft_drop.ids are dropped"},
               "files": {p.split("/data/outside/")[1]: sha(p) for p in files}}, open(OUT + "FROZEN.json", "w"), indent=1)
    print("\nwrote", OUT, TR, "tasks/test_v5.csv")


if __name__ == "__main__":
    main()
