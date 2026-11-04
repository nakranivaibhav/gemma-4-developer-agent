"""Filter the outside training pool with the triage labels (2026-11-02): drop very large fixes and the kinds of task
the hidden test set leaves out; report what is left next to the Kaggle public mix.

usage: python3 training/judge/train_filter.py [--core-max 2000] [--tail-max 11000] [--tail-per-repo 3] [--write]
       python3 training/judge/train_filter.py --pool v2 [--write]
--pool v2 (2026-11-04, the V2 intake): pool = J/v2/ready.ids (gold sound, judged, no env problem; the 50% half),
labels runs/judge/triage_v2, code size J/v2/select.tsv (tok_code; no tok_all), diffs J/v2/triage_packets, strictness
from runs/outside/gold_v2pick/*/gold.jsonl. Same rules; duplicate_change also against the kept V1 pool
(results/train_triage/keep.ids), and the tail cap counts the V1 pool's kept tail per repo. Writes
results/train_triage/v2_labels.tsv and v2_keep.ids.

Inputs: runs/judge/triage_train/<id>.json (Opus triage, prompt training/judge/triage_prompt.md v2) and the reference
fix's code size (results/train_triage/code_size.tsv from analysis/code_size.py: tokens added in source-code files
outside docs/ and examples/, blob lines dropped; user 2026-11-02 "yes switch to code size". The all-file count
inflated small fixes with notebooks, lock files and generated code), over the usable pool (tasks/outside_manifest
train & approved & gold valid). Strictness (the Kaggle scorer's rule: exit 0, nothing failed or errored in the whole
run) comes from every runs/outside/*/gold/gold.jsonl and is reported, not filtered on: our own reward reads the
required tests only.

Size tiers (user 2026-11-02: "2k token and also keep some long ones like our test set ... add the tail smoothly"):
  core   fix adds <= --core-max tokens (2000, the test set's tail line): kept unless another rule drops it
  tail   --core-max < tokens <= --tail-max (11000, test_v3's tail ceiling): kept when it is real code (the rules
         below), at most --tail-per-repo per repo (smallest fixes first), so the pool's own tapering tail stays and no
         repo dominates it
  over   > --tail-max: dropped
Drop rules, first match wins (the reason is kept per task):
  no_label            triage gave no label
  very_large_fix      over --tail-max
  host_excluded       the host's own exclusion list (refs/pages/data_description.md, "Filtering & De-noising":
                      mechanical refactors, documentation-only changes, large-scale automated changes; user
                      2026-11-02 "switch to the host's list"): the triage's mechanical_refactor or large_scale_change
                      flag, or docs_only when the reference fix touches no source-code file at all. The host kept
                      runnable docs examples (fastapi_14487/15023/14492, docs_src/*.py under tests) and a release
                      script (fastapi_15661), so a docs flag on code, and the docs / tooling_ci categories, drop nothing
  test_repo           the repo is a test_v3 repo (tasks/test_v3.csv) or a held-out repo
                      (/home/vaibhav/data/gemma4/judge/heldout_repos.txt): test_v3 picked those as never-trained
  kaggle_like_repo    the repo name matches training/rl/sampler.py HOLDOUT_LIKE (fastapi|rich|requests|httpx), which
                      the RL sampler skips anyway (encode/httpx is a Kaggle repo; the rest only share the name)
  duplicate_change    the same code change on the same paths as another kept task (analysis/train_overlap.change_key):
                      the lowest PR number of each group stays (user 2026-11-02 "1. ok" to these three rules)
  tail_repo_cap       a tail task beyond its repo's --tail-per-repo
Kept: everything else, including refactor / compat_deps / other, which are reported for review.

Writes (--write): results/train_triage/labels.tsv (one row per task: id, repo, category, confidence, host_exclusion,
tok_code, tok_all, size_bin, tier, strict, keep, reason; sizes are code tokens) and results/train_triage/keep.ids.
"""
import argparse
import collections
import csv
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINS = [(50, "<=50"), (200, "51-200"), (1000, "201-1k"), (2000, "1k-2k"), (10 ** 12, ">2k")]
# the Kaggle public target (119 scoreable tasks, same triage agent and prompt; docs/test_v3.md)
KAGGLE_TYPES = {"bug_fix": 89, "feature": 16, "enhancement": 8, "deprecation_removal": 3, "perf": 2, "compat_deps": 1}
KAGGLE_SIZES = {"<=50": 48, "51-200": 31, "201-1k": 30, "1k-2k": 4, ">2k": 6}


def size_bin(t):
    return next(n for top, n in BINS if t <= top)


PK = Path("/home/vaibhav/data/gemma4/judge/triage_packets_train")
HOLDOUT_LIKE = re.compile(r"fastapi|rich|requests|httpx", re.I)       # training/rl/sampler.py HOLDOUT_LIKE
sys.path.insert(0, str(ROOT / "analysis"))
from train_overlap import change_key  # noqa: E402

CODE_EXT = (".py", ".pyi", ".pyx", ".pxd", ".c", ".cc", ".cpp", ".h", ".hpp", ".js", ".ts", ".rs", ".go", ".java")


def touches_code(i):
    """Does the reference fix add or remove anything in a source-code file (any path, docs examples included)?"""
    diff = PK / i / "REFERENCE_FIX.diff"
    for line in diff.read_text(errors="replace").splitlines():
        if line.startswith("diff --git ") and line.split(" b/", 1)[-1].lower().endswith(CODE_EXT):
            return True
    return False


def strictness():
    by = collections.defaultdict(list)
    for f in glob.glob(str(ROOT / "runs/outside/*/gold/gold.jsonl")) + glob.glob(str(ROOT / "runs/outside/gold_v2pick/*/gold.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "gold" and r.get("resolved") and r.get("exit") != -1:
                by[r["id"]].append(bool(r.get("strict")))
    return {i: ("yes" if all(v) else "no") for i, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-max", type=int, default=2000)
    ap.add_argument("--tail-max", type=int, default=11000)
    ap.add_argument("--tail-per-repo", type=int, default=3)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--pool", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    global PK
    prior_keys, prior_tail = set(), collections.Counter()
    if a.pool == "v1":
        man = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/outside_manifest.csv"))
               if r["split"] == "train" and r["approved"] == "1" and r["gold"] == "valid"}
        code = {r["id"]: r for r in csv.DictReader(open(ROOT / "results/train_triage/code_size.tsv"), delimiter="\t")
                if r["set"] == "train"}
        trun, prefix = "triage_train", ""
    else:
        V = Path("/home/vaibhav/data/gemma4/judge/v2")
        sel = {r["id"]: r for r in csv.DictReader(open(V / "select.tsv"), delimiter="\t")}
        man = {i: {"repo": sel[i]["repo"]} for i in open(V / "ready.ids").read().split()}
        code = {i: {"tok_code": sel[i]["tok_code"], "tok_all": "-1"} for i in man}
        trun, prefix = "triage_v2", "v2_"
        PK = V / "triage_packets"
        v1 = {r["id"]: r for r in csv.DictReader(open(ROOT / "results/train_triage/labels.tsv"), delimiter="\t")}
        v1pk = Path("/home/vaibhav/data/gemma4/judge/triage_packets_train")
        for i in open(ROOT / "results/train_triage/keep.ids").read().split():
            d = v1pk / i / "REFERENCE_FIX.diff"
            k = change_key(d.read_text(errors="replace")) if d.exists() else None
            if k:
                prior_keys.add(k)
            if v1[i]["tier"] == "tail":
                prior_tail[v1[i]["repo"]] += 1
    labels = {}
    for f in (ROOT / "runs/judge" / trun).glob("*.json"):
        if f.name != "run.json":
            o = json.loads(f.read_text())
            if o.get("label"):
                labels[o["id"]] = o["label"]
    strict = strictness()
    assert set(man) <= set(code), f"{len(set(man) - set(code))} pool tasks have no code size: rerun analysis/code_size.py"
    rows = []
    for i, m in sorted(man.items()):
        tok, tok_all = int(code[i]["tok_code"]), int(code[i]["tok_all"])
        lab = labels.get(i)
        if lab is None:
            reason = "no_label"
        elif tok > a.tail_max:
            reason = "very_large_fix"
        elif lab["host_exclusion"] in ("mechanical_refactor", "large_scale_change") or (
                lab["host_exclusion"] == "docs_only" and not touches_code(i)):
            reason = f"host_excluded:{lab['host_exclusion']}"
        else:
            reason = ""
        rows.append({"id": i, "repo": m["repo"], "category": (lab or {}).get("category", ""),
                     "confidence": (lab or {}).get("confidence", ""), "host_exclusion": (lab or {}).get("host_exclusion", ""),
                     "tok_code": tok, "tok_all": tok_all, "size_bin": size_bin(tok),
                     "tier": "core" if tok <= a.core_max else "tail" if tok <= a.tail_max else "over",
                     "strict": strict.get(i, "unknown"), "keep": "yes" if not reason else "no", "reason": reason})
    t3 = {r["repo"].lower() for r in csv.DictReader(open(ROOT / "tasks/test_v3.csv")) if "/" in r["repo"]}
    held = {l.strip().lower() for l in open("/home/vaibhav/data/gemma4/judge/heldout_repos.txt") if l.strip()}
    for r in rows:
        if r["keep"] == "yes" and r["repo"].lower() in t3 | held:
            r["keep"], r["reason"] = "no", "test_repo"
        elif r["keep"] == "yes" and HOLDOUT_LIKE.search(r["repo"]):
            r["keep"], r["reason"] = "no", "kaggle_like_repo"
    groups = collections.defaultdict(list)
    for r in rows:
        if r["keep"] == "yes":
            k = change_key((PK / r["id"] / "REFERENCE_FIX.diff").read_text(errors="replace"))
            if k in prior_keys:
                r["keep"], r["reason"] = "no", "duplicate_change"
            elif k:
                groups[k].append(r)
    for g in groups.values():
        for r in sorted(g, key=lambda r: int(re.sub(r"\D", "", r["id"].rsplit("-", 1)[-1]) or 0))[1:]:
            r["keep"], r["reason"] = "no", "duplicate_change"
    per_repo = collections.Counter(prior_tail)
    for r in sorted(rows, key=lambda r: r["tok_code"]):           # the tail's smallest fixes first
        if r["tier"] == "tail" and r["keep"] == "yes":
            per_repo[r["repo"]] += 1
            if per_repo[r["repo"]] > a.tail_per_repo:
                r["keep"], r["reason"] = "no", "tail_repo_cap"
    keep = [r for r in rows if r["keep"] == "yes"]
    n, k = len(rows), len(keep)
    print(f"usable pool {n}, labelled {len(labels)}; kept {k} ({k / n:.1%}), dropped {n - k}")
    print("dropped by reason:", dict(collections.Counter(r["reason"].split(":")[0] for r in rows if r["reason"])))
    print("  detail:", dict(collections.Counter(r["reason"] for r in rows if r["reason"] and ":" in r["reason"])))
    kt = sum(KAGGLE_TYPES.values())
    ct = collections.Counter(r["category"] for r in keep)
    print("\nkept type mix vs Kaggle public:")
    for c, v in ct.most_common():
        print(f"  {c:20s} {v:5d} ({v / k:5.1%})   Kaggle {KAGGLE_TYPES.get(c, 0) / kt:5.1%}")
    ks = sum(KAGGLE_SIZES.values())
    cs = collections.Counter(r["size_bin"] for r in keep)
    print("kept fix-size mix vs Kaggle:", {b: f"{cs[b] / k:.0%} / {KAGGLE_SIZES[b] / ks:.0%}" for _, b in BINS})
    tail = [r for r in keep if r["tier"] == "tail"]
    print(f"tail kept: {len(tail)} ({len(tail) / k:.1%} of kept; test_v3 1%, Kaggle 5%, code size) from "
          f"{len({r['repo'] for r in tail})} repos; by size", dict(collections.Counter(
              "2k-4k" if r["tok_code"] <= 4000 else "4k-11k" for r in tail)))
    print("strict (Kaggle scorer rule) among kept:", dict(collections.Counter(r["strict"] for r in keep)))
    print("kept, low/medium confidence:", dict(collections.Counter(r["confidence"] for r in keep)))
    print("kept 'other' categories:", [(r["id"], labels[r["id"]]["other_category"]) for r in keep if r["category"] == "other"][:20])
    if a.write:
        out = ROOT / "results/train_triage"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"{prefix}labels.tsv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        (out / f"{prefix}keep.ids").write_text("\n".join(r["id"] for r in keep) + "\n")
        print(f"wrote {out}/{prefix}labels.tsv ({n}) and {prefix}keep.ids ({k})")


if __name__ == "__main__":
    main()
