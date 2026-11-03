"""Leak and duplicate check of the kept train pool (2026-11-02): does any kept task share an id, a repo or a code
change with a test set, and are some kept tasks the same change twice?

usage: python3 analysis/train_overlap.py

Kept pool: results/train_triage/keep.ids. Test side: every data/outside/test_v*/*.ids file (outside and Kaggle ids),
tasks/test_v3.csv (repos), /home/vaibhav/data/gemma4/judge/heldout_repos.txt (the held-out repos), the Kaggle repos
(fastapi, rich, requests, httpx: training/rl/sampler.py HOLDOUT_LIKE). Same change = identical +/- lines in code files
on the same paths (the reference fix from the triage packets, @@ positions and whitespace ignored).
"""
import collections
import csv
import glob
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PK = Path("/home/vaibhav/data/gemma4/judge/triage_packets_train")
TEST_PK = [Path("/home/vaibhav/data/gemma4/judge/triage_packets_pr"), Path("/home/vaibhav/data/gemma4/judge/triage_packets")]
HOLDOUT_LIKE = re.compile(r"fastapi|rich|requests|httpx", re.I)
CODE = re.compile(r"\.(py|pyi|pyx|pxd|c|cc|cpp|h|hpp|js|ts|rs|go|java)$")


def change_key(diff):
    out, keep = [], False
    for line in diff.splitlines():
        if line.startswith("diff --git ") or line.startswith("+++ "):
            path = line.split(" b/", 1)[-1] if line.startswith("diff") else line[4:].strip().removeprefix("b/")
            keep = bool(CODE.search(path))
            if keep:
                out.append("@" + path)       # same path too: one-line coincidences across repos are not one change
        elif keep and line[:1] in "+-" and not line.startswith(("+++", "---")) and line[1:].strip():
            out.append(line[0] + " ".join(line[1:].split()))
    return hashlib.sha1("\n".join(out).encode()).hexdigest() if any(x[0] in "+-" for x in out) else None


def repo_of(i):
    return i.rsplit("-", 1)[0].removesuffix("_interface")


def main():
    keep = [l.strip() for l in open(ROOT / "results/train_triage/keep.ids") if l.strip()]
    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / "results/train_triage/labels.tsv"), delimiter="\t")}
    repo = {i: rows[i]["repo"].lower() for i in keep}
    test_ids = set()
    for f in glob.glob(str(ROOT / "data/outside/test_v*/*.ids")):
        test_ids |= {l.strip() for l in open(f) if l.strip()}
    t3 = list(csv.DictReader(open(ROOT / "tasks/test_v3.csv")))
    test_repos = {r["repo"].lower() for r in t3 if "/" in r["repo"]}
    held = {l.strip().lower() for l in open("/home/vaibhav/data/gemma4/judge/heldout_repos.txt") if l.strip() and not l.startswith("#")}
    print(f"kept {len(keep)}; test ids {len(test_ids)}; test_v3 outside repos {len(test_repos)}; held-out repos {len(held)}")
    print("kept ids that are test ids:", sorted(set(keep) & test_ids))
    print("kept tasks in a test_v3 repo:", collections.Counter(repo[i] for i in keep if repo[i] in test_repos))
    print("kept tasks in a held-out repo:", collections.Counter(repo[i] for i in keep if repo[i] in held))
    hl = collections.Counter(repo[i] for i in keep if HOLDOUT_LIKE.search(repo[i]))
    print(f"kept tasks whose repo name matches the Kaggle-like pattern (the RL sampler skips these): {sum(hl.values())} in {len(hl)} repos:",
          hl.most_common(12))
    # same change twice inside the kept pool, and kept vs test
    key = {}
    for i in keep:
        f = TRAIN_PK / i / "REFERENCE_FIX.diff"
        if f.is_file():
            k = change_key(f.read_text(errors="replace"))
            if k:
                key[i] = k
    groups = collections.defaultdict(list)
    for i, k in key.items():
        groups[k].append(i)
    dup = [sorted(g) for g in groups.values() if len(g) > 1]
    iface = [g for g in dup if any(x.endswith("_interface") for x in g)]
    print(f"\nsame code change twice in the kept pool: {len(dup)} groups, {sum(len(g) for g in dup)} tasks; "
          f"of them a task + its _interface twin: {len(iface)}; other groups:", [g for g in dup if g not in iface][:12])
    tkey = {}
    for d in TEST_PK:
        for i in test_ids:
            f = d / i / "REFERENCE_FIX.diff"
            if i not in tkey and f.is_file():
                k = change_key(f.read_text(errors="replace"))
                if k:
                    tkey[i] = k
    inv = collections.defaultdict(list)
    for i, k in tkey.items():
        inv[k].append(i)
    print(f"test tasks with a packet: {len(tkey)} of {len(test_ids)}; kept tasks with the same code change as a test task:",
          sorted((i, inv[k]) for i, k in key.items() if k in inv))


if __name__ == "__main__":
    main()
