"""Fetch each train task's PR title + body from GitHub, in a priority order, one file per task as it arrives
(2026-11-02). The Kaggle form of a task's text is PR title + blank line + PR body (verified on all 129 public tasks);
SWE-rebench shows the linked issue instead.

usage: envs/judge/bin/python -I training/judge/fetch_pr_texts.py --order /home/vaibhav/data/gemma4/judge/pr/order.ids
         [--out /home/vaibhav/data/gemma4/judge/pr/texts] [--workers 4]

Writes <out>/<id>.json {id, repo, number, http, title, body, problem_statement, fetched_at}; an existing file is
skipped, so a stopped run resumes. problem_statement = title + "\\n\\n" + body (body empty -> title only). An id
ending in "_interface" uses its base task's PR. Repo from results/train_triage/labels.tsv. Auth: the gh CLI token
(gh auth token), read once and never printed. On a rate limit the worker sleeps until the reset time. Prints one
line per 200 tasks and FETCH_DONE at the end.
"""
import argparse
import csv
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = threading.Lock()


def get(url, token):
    while True:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                                   "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "pr-fetch"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (403, 429) and (e.headers.get("X-RateLimit-Remaining") == "0" or e.code == 429):
                reset = int(e.headers.get("X-RateLimit-Reset") or time.time() + 60)
                with LOCK:
                    print(f"RATE_LIMIT sleeping {max(5, reset - time.time()):.0f} s", flush=True)
                time.sleep(max(5, reset - time.time() + 2))
                continue
            return e.code, None
        except Exception:
            time.sleep(5)


def write(out, rec):
    tmp = out / f".{rec['id']}.tmp"
    tmp.write_text(json.dumps(rec))
    tmp.rename(out / f"{rec['id']}.json")


def graphql(todo, repo, token, out, n=50):
    """Same records as the REST path, 50 PRs per query; a PR GitHub cannot return gets http 404."""
    for k in range(0, len(todo), n):
        chunk = todo[k:k + n]
        parts = []
        for j, i in enumerate(chunk):
            owner, name = repo[i].split("/", 1)
            num = int(i.removesuffix("_interface").rsplit("-", 1)[1])
            parts.append(f'p{j}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) '
                         f'{{ pullRequest(number: {num}) {{ title body }} }}')
        q = json.dumps({"query": "query { " + " ".join(parts) + " }"}).encode()
        while True:
            req = urllib.request.Request("https://api.github.com/graphql", data=q, headers={
                "Authorization": f"Bearer {token}", "User-Agent": "pr-fetch"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    d = json.loads(r.read()).get("data") or {}
                break
            except urllib.error.HTTPError as e:
                if e.code in (403, 429, 502):
                    print(f"GRAPHQL {e.code}, waiting 60 s", flush=True); time.sleep(60); continue
                raise
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for j, i in enumerate(chunk):
            pr = ((d.get(f"p{j}") or {}).get("pullRequest")) or None
            title = (pr or {}).get("title") or ""
            body = ((pr or {}).get("body") or "").replace("\r\n", "\n").strip()
            write(out, {"id": i, "repo": repo[i], "number": int(i.removesuffix("_interface").rsplit("-", 1)[1]),
                        "http": 200 if pr else 404, "title": title, "body": body,
                        "problem_statement": (title + "\n\n" + body).strip() if pr else "", "fetched_at": now})
        print(f"FETCHED {min(k + n, len(todo))}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", required=True)
    ap.add_argument("--out", default="/home/vaibhav/data/gemma4/judge/pr/texts")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repo-map", default="", help="TSV with id and repo columns (default results/train_triage/labels.tsv)")
    ap.add_argument("--graphql", action="store_true", help="50 PRs per GitHub GraphQL call (V2 intake, 2026-11-03)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    repo = {r["id"]: r["repo"] for r in csv.DictReader(open(a.repo_map or ROOT / "results/train_triage/labels.tsv"), delimiter="\t")}
    ids = [l.strip() for l in open(a.order) if l.strip()]
    todo = [i for i in ids if not (out / f"{i}.json").exists()]
    token = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()
    done = [0]

    def one(i):
        num = i.removesuffix("_interface").rsplit("-", 1)[1]
        code, pr = get(f"https://api.github.com/repos/{repo[i]}/pulls/{num}", token)
        title = (pr or {}).get("title") or ""
        body = ((pr or {}).get("body") or "").replace("\r\n", "\n").strip()
        rec = {"id": i, "repo": repo[i], "number": int(num), "http": code, "title": title, "body": body,
               "problem_statement": (title + "\n\n" + body).strip() if pr else "",
               "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tmp = out / f".{i}.tmp"
        tmp.write_text(json.dumps(rec))
        tmp.rename(out / f"{i}.json")                       # readers never see a half-written file
        with LOCK:
            done[0] += 1
            if done[0] % 200 == 0:
                print(f"FETCHED {done[0]}/{len(todo)}", flush=True)

    print(f"{len(ids)} ids, {len(todo)} to fetch", flush=True)
    if a.graphql:
        graphql(todo, repo, token, out)
    else:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
    bad = sum(json.loads((out / f"{i}.json").read_text())["http"] != 200 for i in ids)
    print(f"FETCH_DONE {len(ids)} ids, not 200: {bad}", flush=True)


if __name__ == "__main__":
    main()
