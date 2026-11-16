"""What a difficulty 4 or 5 label means next to a 3: measurable features of the task per label, on the train table
and on Kaggle's sample tasks (same labeller), and base E4B's solve rate per label. Counts only.

The label is one line of the labeller's prompt (training/judge/triage_prompt.md): "1 (trivial) to 5 (very hard) for
a small coding agent with about 30 tool calls". The labeller reads the text, the reference fix and the tests.

usage: python3 -I analysis/train_cut/difficulty_profile.py <main checkout>
"""
import ast
import collections as C
import csv
import glob
import json
import re
import statistics as S
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # for python3 -I
from pool import fix_shape

M = sys.argv[1]
RUNS = ["e4bpe_r0a", "e4bpe_r1a", "e4bpe_r1a_o", "e4bpe_r2a", "e4bpe_r8a", "e4bpe_r9a", "e4bpe_r10a", "e4bpe_r11a"]
STOP = set("the a an of to in and or is that it for with on be must by as from not no this which are at into its".split())


def run_labels(run):
    out = {}
    for f in glob.glob(M + "/runs/judge/%s/*.json" % run):
        if not f.endswith("run.json"):
            o = json.load(open(f))
            if o.get("label"):
                out[o["id"]] = o["label"]
    return out


def n_tests(v):
    try:
        return len(v if isinstance(v, list) else ast.literal_eval(v))
    except (ValueError, SyntaxError):
        return 0


def show(name, recs):
    print("\n%s" % name)
    hdr = ["tasks", "fix tokens (median)", "files (median)", "hunks (median)", "3+ files %", "fix scope multi_place %", "fix scope large %",
           "needs a new API %", "new names not in the text %", "needs library or spec knowledge %", "text gives no place %",
           "vague spec %", "text words (median)", "tests to pass (median)", "feature or enhancement %"]
    cols = {}
    for d in (1, 2, 3, 4, 5):
        g = [r for r in recs if r["difficulty"] == d]
        if not g:
            cols[d] = ["0"] + ["-"] * (len(hdr) - 1)
            continue
        pct = lambda f: "%.0f" % (100 * sum(1 for r in g if f(r)) / len(g))
        med = lambda k: "%.0f" % S.median(r[k] for r in g)
        cols[d] = [str(len(g)), med("tok"), med("files"), med("hunks"), pct(lambda r: r["files"] >= 3),
                   pct(lambda r: r.get("fix_scope") == "multi_place"), pct(lambda r: r.get("fix_scope") == "large"),
                   pct(lambda r: r["needs_new_api"] == "yes"), pct(lambda r: r["names_stated"] == "no"),
                   pct(lambda r: r["domain_knowledge"] != "none"), pct(lambda r: r["location_given"] in ("none", "behaviour_only")),
                   pct(lambda r: r["fix_spec"] == "vague"), med("words"), med("tests"), pct(lambda r: r["category"] in ("feature", "enhancement"))]
    print("  %-36s %7s %7s %7s %7s %7s" % ("difficulty", 1, 2, 3, 4, 5))
    for i, h in enumerate(hdr):
        print("  %-36s %7s %7s %7s %7s %7s" % ((h,) + tuple(cols[d][i] for d in (1, 2, 3, 4, 5))))


def main():
    # --- train: the ready-task table, with the full label of each row
    full = {}
    for run in ("triage_train", "triage_v1_pr", "triage_v2", "triage_v2_note"):
        full.update(run_labels(run))
    rows = {}
    for l in open(M + "/data/outside/train_v3/train_v3.jsonl"):
        t = json.loads(l)
        rows[t["instance_id"]] = t
    train = []
    for p in csv.DictReader(open(M + "/runs/analysis/train_cut/pool.csv")):
        t = rows.get(p["id"]) or rows[p["base_id"]]
        lab = full.get(p["id"]) or full.get(p["base_id"]) or {}
        train.append(dict(p, difficulty=int(p["difficulty"]), tok=int(p["tok_code"]), files=int(p["files"]), hunks=int(p["hunks"]),
                          words=int(p["words"]), tests=n_tests(t["FAIL_TO_PASS"]), fix_scope=lab.get("fix_scope"), hard_reason=lab.get("hard_reason", "")))
    show("TRAIN: the %d ready tasks (labels of the row we train on)" % len(train), train)

    # --- Kaggle's 119, the same labeller
    kl = run_labels("triage_v2_cal")
    old = {json.loads(l)["id"]: json.loads(l)["difficulty"] for l in open(M + "/results/task_map/labels.jsonl")}
    krows = {r["id"]: r for r in csv.DictReader(open(M + "/tasks/test_v4.csv")) if r["block"] in ("T", "A")}
    kag = []
    for l in open(M + "/data/outside/test_v4/test_v4_kaggle.jsonl"):
        t = json.loads(l)
        i = t["instance_id"]
        if i in krows:
            files, hunks = fix_shape(t["patch"])
            kag.append(dict(kl[i], id=i, difficulty=int(kl[i]["difficulty"]), old=int(old[i]), tok=int(krows[i]["tok_added"] or 0), files=files,
                            hunks=hunks, words=len(t["problem_statement"].split("\nRequirements:")[0].split()), tests=0))
    show("KAGGLE: the 119 sample tasks, same labeller (tests to pass not counted here)", kag)

    # --- which features split 4-5 from 3 on train
    hard = [r for r in train if r["difficulty"] >= 3]
    print("\nTRAIN difficulty 3-5 (%d tasks): share labelled 4 or 5, by one feature at a time" % len(hard))
    tests = [("fix over 500 tokens", lambda r: r["tok"] > 500), ("fix over 1,000 tokens", lambda r: r["tok"] > 1000),
             ("3 or more source files", lambda r: r["files"] >= 3), ("8 or more hunks", lambda r: r["hunks"] >= 8),
             ("fix scope large", lambda r: r["fix_scope"] == "large"), ("needs a new API", lambda r: r["needs_new_api"] == "yes"),
             ("new names not in the text", lambda r: r["names_stated"] == "no"), ("needs library or spec knowledge", lambda r: r["domain_knowledge"] != "none"),
             ("text gives no place", lambda r: r["location_given"] in ("none", "behaviour_only")), ("vague spec", lambda r: r["fix_spec"] == "vague"),
             ("feature or enhancement", lambda r: r["category"] in ("feature", "enhancement"))]
    for name, f in tests:
        y, n = [r for r in hard if f(r)], [r for r in hard if not f(r)]
        print("  %-34s yes: %4d tasks, %4.0f%% are 4-5 | no: %4d tasks, %4.0f%% are 4-5" % (
            name, len(y), 100 * sum(r["difficulty"] >= 4 for r in y) / max(1, len(y)), len(n), 100 * sum(r["difficulty"] >= 4 for r in n) / max(1, len(n))))

    # --- the labeller's own reason, most frequent words per label (train only)
    print("\nTRAIN: most frequent words of the labeller's 'what makes this hard' line")
    for d in (3, 4, 5):
        c = C.Counter()
        g = [r for r in train if r["difficulty"] == d and r["hard_reason"]]
        for r in g:
            c.update({w for w in re.findall(r"[a-z_]+", r["hard_reason"].lower()) if w not in STOP and len(w) > 2})
        print("  difficulty %d (%d): %s" % (d, len(g), ", ".join("%s %d%%" % (w, 100 * v / len(g)) for w, v in c.most_common(22))))

    # --- base E4B on the Kaggle sample (8 zero-adapter runs), by this labeller's difficulty and by the older labels
    per = C.defaultdict(lambda: [0, 0])
    for n in RUNS:
        for l in open(M + "/runs/pe_vm/runs/rl/%s/ledger.jsonl" % n):
            r = json.loads(l)
            per[r["id"]][0] += bool(r.get("resolved_kaggle"))
            per[r["id"]][1] += 1
    print("\nbase E4B on the Kaggle sample, solved tries by label (8 runs)")
    for name, key in (("this labeller", "difficulty"), ("older labels", "old")):
        out = []
        for d in (1, 2, 3, 4, 5):
            g = [k for k in kag if k[key] == d]
            s, n = sum(per[k["id"]][0] for k in g), sum(per[k["id"]][1] for k in g)
            out.append("%d: %d tasks %.1f%%" % (d, len(g), 100 * s / max(1, n)))
        print("  %-14s %s" % (name, " | ".join(out)))
    never = lambda g: sum(per[k["id"]][0] == 0 for k in g)
    for d in (3, 4, 5):
        g = [k for k in kag if k["difficulty"] == d]
        print("  difficulty %d: %d of %d tasks never solved in any try" % (d, never(g), len(g)))


if __name__ == "__main__":
    main()
