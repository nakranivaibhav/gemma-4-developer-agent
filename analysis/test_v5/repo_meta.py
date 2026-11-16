"""GitHub facts for every repo that has a task dated 2025-02 or later in train_v3 or the test_v4 outside lane:
when the repo was created, stars, size. Cached, one JSON line per repo. usage: python repo_meta.py <main checkout>"""
import concurrent.futures as F
import json
import os
import subprocess
import sys

M = sys.argv[1]
OUT = M + "/runs/analysis/test_v5/repo_meta.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
repos = set()
for name in ("train_v3/train_v3.jsonl", "test_v4/test_v4_outside.jsonl"):
    for l in open(M + "/data/outside/" + name):
        t = json.loads(l)
        if (t.get("created_at") or "") >= "2025-02" and t.get("repo"):
            repos.add(t["repo"])
have = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l)
        have[r["repo"]] = r
todo = sorted(r for r in repos if r not in have)
print("repos", len(repos), "| cached", len(have), "| to fetch", len(todo))


def get(repo):
    p = subprocess.run(["gh", "api", "repos/" + repo, "--jq",
                        "{full_name, created_at, stargazers_count, size, forks_count, fork, archived, pushed_at}"],
                       capture_output=True, text=True, timeout=60)
    if p.returncode:
        return {"repo": repo, "error": (p.stderr or p.stdout)[:120]}
    d = json.loads(p.stdout)
    d["repo"] = repo
    return d


with F.ThreadPoolExecutor(8) as ex, open(OUT, "a") as f:
    for r in ex.map(get, todo):
        f.write(json.dumps(r) + "\n")
        have[r["repo"]] = r
err = [r for r in have.values() if r.get("error")]
print("done", len(have), "| errors", len(err), [e["error"][:60] for e in err[:3]])
