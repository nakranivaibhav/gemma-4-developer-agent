"""Candidate pool for test_v3 (2026-11-02): every task in the held-out repos and the never-trained repos, created after
Gemma 4's knowledge cutoff, with its PR text fetched from GitHub so it can be shown the way Kaggle builds its tasks.

usage: envs/judge/bin/python -I training/judge/test_v3_candidates.py [--since 2025-02-01] [--out DIR]

Sources: SWE-rebench V1 (filtered + test), the SWE-rebench leaderboard, SWE-rebench V2 (python). Scale-SWE has no
creation date and is not used. A task in several sources keeps the copy that has a docker image (V1 > leaderboard > V2).
Kaggle builds problem_statement as PR title + "\\n\\n" + PR body (129/129 checked 2026-11-02); the same is done here.

Writes (DIR, default /home/vaibhav/data/gemma4/judge/triage):
  cand_rows.jsonl   one row per candidate: the triage-packet fields (problem_statement = PR text), plus issue_text
                    (the dataset's issue text), source, docker_image, in_test_v2, pr_title, pr_created, pr_merged
  cand.ids          the ids, for run_triage.py
  pr_cache.json     the GitHub answers, so a rerun makes no new calls
"""
import argparse
import glob
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from new_sources import v2_python  # noqa: E402

HELD = [l.strip() for l in open("/home/vaibhav/data/gemma4/judge/heldout_repos.txt") if l.strip()]
NEW = ["aws-cloudformation/cfn-lint", "aristanetworks/anta", "aeon-toolkit/aeon", "tatuylonen/wiktextract",
       "vacanza/holidays", "jlowin/fastmcp"]
V1 = "/home/vaibhav/data/gemma4/outside/swe-rebench/data/*.parquet"
LB = "/home/vaibhav/data/gemma4/outside/swe-rebench-leaderboard/data/*.parquet"
KEEP = ["instance_id", "repo", "base_commit", "problem_statement", "hints_text", "patch", "test_patch", "created_at",
        "docker_image", "src"]


def load():
    parts = []
    for name, pat in (("v1", V1), ("lb", LB)):
        d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(pat))])
        d["src"] = name
        parts.append(d)
    v2 = v2_python()
    v2["src"] = "v2"
    parts.append(v2)
    d = pd.concat([p.reindex(columns=KEEP) for p in parts], ignore_index=True)
    d = d[d.repo.isin(HELD + NEW)].copy()
    d["has_image"] = d.docker_image.map(lambda x: isinstance(x, str) and bool(x))
    d["rank"] = d.src.map({"v1": 0, "lb": 1, "v2": 2})
    d = d.sort_values(["instance_id", "has_image", "rank"], ascending=[True, False, True])
    return d.drop_duplicates("instance_id")


def gh_pr(repo, num):
    r = subprocess.run(["gh", "api", f"repos/{repo}/pulls/{num}", "--jq",
                        "{title: .title, body: .body, created: .created_at, merged: .merged_at}"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode:
        return {"error": (r.stderr or r.stdout).strip()[:200]}
    return json.loads(r.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2025-02-01")
    ap.add_argument("--out", default="/home/vaibhav/data/gemma4/judge/triage")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load()
    d["created"] = pd.to_datetime(d.created_at.astype(str), utc=True, format="mixed", errors="coerce")
    assert d.created.notna().all(), d[d.created.isna()].instance_id.tolist()[:5]
    d = d[d.created >= pd.Timestamp(a.since, tz="UTC")]
    test_v2 = set(Path(ROOT / "data/outside/test_v2/test_v2_outside.ids").read_text().split())
    cache_f = out / "pr_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    need = [i for i in d.instance_id if i not in cache or "error" in cache[i]]
    by_id = d.set_index("instance_id")

    def fetch(i):
        num = i.rsplit("-", 1)[1]
        return i, gh_pr(by_id.loc[i, "repo"], num)

    with ThreadPoolExecutor(4) as ex:
        for i, v in ex.map(fetch, need):
            cache[i] = v
    cache_f.write_text(json.dumps(cache, indent=0))
    rows, bad = [], []
    for _, r in d.iterrows():
        pr = cache.get(r.instance_id) or {}
        if "error" in pr or not pr.get("title"):
            bad.append((r.instance_id, pr.get("error")))
            continue
        rows.append({
            "instance_id": r.instance_id, "repo": r.repo, "base_commit": r.base_commit, "created_at": str(r.created_at),
            "problem_statement": pr["title"] + "\n\n" + (pr.get("body") or ""),
            "issue_text": r.problem_statement, "hints_text": r.hints_text if isinstance(r.hints_text, str) else "",
            "patch": r.patch, "test_patch": r.test_patch, "source": r.src,
            "docker_image": r.docker_image if r.has_image else "", "in_test_v2": r.instance_id in test_v2,
            "pr_title": pr["title"], "pr_created": pr.get("created"), "pr_merged": pr.get("merged"),
            "repo_group": "held" if r.repo in HELD else "new"})
    with open(out / "cand_rows.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    (out / "cand.ids").write_text("\n".join(x["instance_id"] for x in rows) + "\n")
    print(f"{len(rows)} candidates written ({sum(x['in_test_v2'] for x in rows)} already in test_v2, "
          f"{sum(not x['docker_image'] for x in rows)} without image); {len(bad)} without PR text: {bad[:10]}")


if __name__ == "__main__":
    main()
