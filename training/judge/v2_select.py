"""SWE-rebench V2 (python) intake, step 0: cheap drops and the per-bin quota pick, BEFORE any Docker work
(user 2026-11-03: "SWE-rebench V2 ... the gold and reference checks much faster ... trim >2k to some high-quality
ones before the reference checks, and other bins as well").

usage: envs/judge/bin/python -I training/judge/v2_select.py [--total N] [--over 1.5] [--repo-cap 12] [--write]

Drops (first match wins; no Docker, no model): in_v1 (id in the V1 pool), v2_trial (the 250 already done),
test_repo (test_v3 + held-out repos), kaggle_like_repo, duplicate_change (same code change as a V1 task or an earlier
V2 task: analysis/train_overlap.change_key), no_code_change (the fix adds no source-code tokens), very_large_fix
(> 11k code tokens), no_f2p (no FAIL_TO_PASS test), bulk_tests (> 50 FAIL_TO_PASS: test-suite rewrites).
Pick: Kaggle's fix-size proportions (training/judge/train_filter.KAGGLE_SIZES), times --over to absorb judge and gold
losses, at most --repo-cap per repo; inside a bin a RANDOM sample (seed 0), so files changed, task type and test counts
keep V2's own mix (user 2026-11-03; a first version ranked by files changed and picked no fix touching 3+ files,
against Kaggle's 15%). The bin that runs out first (<=50) sets the total unless --total is given.
Writes (with --write) /home/vaibhav/data/gemma4/judge/v2/{select.tsv, pick.ids}.
"""
import argparse, collections, csv, json, random, re, sys
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "training/judge"))
from code_size import measure  # noqa: E402
from train_overlap import change_key  # noqa: E402
from train_filter import KAGGLE_SIZES, HOLDOUT_LIKE, size_bin  # noqa: E402
OUT = Path("/home/vaibhav/data/gemma4/judge/v2")


def lst(x):
    return x if isinstance(x, list) else json.loads(x) if x else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=0)
    ap.add_argument("--over", type=float, default=1.5)
    ap.add_argument("--repo-cap", type=int, default=12)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = pq.read_table(ROOT / "data/outside/candidates/norm/v2py.parquet",
                         columns=["instance_id", "repo", "problem_statement", "patch", "FAIL_TO_PASS", "PASS_TO_PASS",
                                  "created_at"]).to_pylist()
    v1 = {r["id"] for r in csv.DictReader(open(ROOT / "results/train_triage/labels.tsv"), delimiter="\t")}
    v1_keys = set()
    for l in open(ROOT / "data/outside/train_v1/train_v1.jsonl"):
        k = change_key(json.loads(l)["patch"] or "")
        if k:
            v1_keys.add(k)
    trial = set(open(ROOT / "data/outside/trial_newsrc.ids").read().split())
    test_repos = {r["repo"].lower() for r in csv.DictReader(open(ROOT / "tasks/test_v3.csv")) if "/" in r["repo"]}
    test_repos |= {l.strip().lower() for l in open("/home/vaibhav/data/gemma4/judge/heldout_repos.txt") if l.strip()}
    seen, recs = set(), []
    for r in sorted(rows, key=lambda r: (r["repo"], int(re.sub(r"\D", "", r["instance_id"].rsplit("-", 1)[1]) or 0))):
        i, p = r["instance_id"], r["patch"] or ""
        tok_all, tok, files, _ = measure(p)
        f2p, p2p = lst(r["FAIL_TO_PASS"]), lst(r["PASS_TO_PASS"])
        key = change_key(p)
        reason = ("in_v1" if i in v1 else "v2_trial" if i in trial else
                  "test_repo" if r["repo"].lower() in test_repos else
                  "kaggle_like_repo" if HOLDOUT_LIKE.search(r["repo"]) else
                  "duplicate_change" if key and (key in v1_keys or key in seen) else
                  "no_code_change" if tok == 0 else "very_large_fix" if tok > 11000 else
                  "no_f2p" if not f2p else "bulk_tests" if len(f2p) > 50 else "")
        if key:
            seen.add(key)
        q = (files, 0 if 1 <= len(f2p) <= 20 else 1, 0 if len(p2p) <= 1500 else 1,
             0 if (r["problem_statement"] or "").strip() else 1)
        recs.append(dict(id=i, repo=r["repo"], tok_code=tok, bin=size_bin(tok), files=files, f2p=len(f2p),
                         p2p=len(p2p), created=str(r["created_at"] or "")[:10], drop=reason, q=q))
    drops = collections.Counter(x["drop"] or "eligible" for x in recs)
    print(f"V2 python: {len(recs)} tasks |", ", ".join(f"{k} {v}" for k, v in drops.most_common()))
    el = [x for x in recs if not x["drop"]]
    have = collections.Counter(x["bin"] for x in el)
    share = {b: n / sum(KAGGLE_SIZES.values()) for b, n in KAGGLE_SIZES.items()}
    total = a.total or int(min(have[b] / share[b] for b in share))
    want = {b: round(total * share[b] * a.over) for b in share}
    print("eligible by bin:", dict(have), "| Kaggle-matched total", total, "| pick (x%.1f):" % a.over, want)
    random.seed(0)
    for x in el:
        x["tie"] = random.random()
    per_repo, pick = collections.Counter(), []
    for b in share:
        cand = sorted((x for x in el if x["bin"] == b), key=lambda x: x["tie"])
        got = 0
        for x in cand:
            if got >= want[b]:
                break
            if per_repo[x["repo"]] >= a.repo_cap:
                continue
            per_repo[x["repo"]] += 1; x["pick"] = 1; pick.append(x["id"]); got += 1
        print(f"  {b}: picked {got} of {want[b]} wanted ({len(cand)} eligible)")
    post = sum(x["created"] >= "2025-02" for x in el if x.get("pick"))
    print(f"picked {len(pick)} from {len(per_repo)} repos; created >= 2025-02: {post}")
    if a.write:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "select.tsv", "w") as f:
            f.write("id\trepo\ttok_code\tbin\tfiles\tf2p\tp2p\tcreated\tdrop\tpick\n")
            for x in recs:
                f.write(f"{x['id']}\t{x['repo']}\t{x['tok_code']}\t{x['bin']}\t{x['files']}\t{x['f2p']}\t{x['p2p']}\t"
                        f"{x['created']}\t{x['drop']}\t{x.get('pick', 0)}\n")
        (OUT / "pick.ids").write_text("\n".join(pick) + "\n")
        print("wrote", OUT / "select.tsv", OUT / "pick.ids")


if __name__ == "__main__":
    main()
