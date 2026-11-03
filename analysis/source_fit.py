"""How close is each outside task pool to the Kaggle public set (2026-11-03)? Fix size on code files only
(analysis/code_size.measure), text form (words, and whether the text reads like a PR or an issue), date, and repo
spread. Kaggle = data/tasks.jsonl. Pools: V1 train_v1, Scale-SWE and SWE-rebench V2 (normalised parquets).
usage: .venv/bin/python -I analysis/source_fit.py > results/train_triage/source_fit.txt"""
import collections, json, random, re, sys
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).parent))
from code_size import measure, bin_of  # noqa: E402

R = Path(__file__).resolve().parents[1] if (Path(__file__).resolve().parents[1] / "tasks").exists() else Path.cwd()
BINS = ["<=50", "51-200", "201-1k", "1k-2k", ">2k"]


def sbin(t):
    b = bin_of(t)
    return b if b in BINS[:4] else ">2k"


def pool_rows():
    k = [json.loads(l) for l in open(R / "data/tasks.jsonl")]
    v1 = [json.loads(l) for l in open(R / "data/outside/train_v1/train_v1.jsonl")]
    out = {"Kaggle public": k, "V1 train_v1": v1}
    for name, p in (("Scale-SWE", "scaleswe"), ("SWE-rebench V2 py", "v2py")):
        t = pq.read_table(R / f"data/outside/candidates/norm/{p}.parquet",
                          columns=["instance_id", "repo", "problem_statement", "patch", "created_at"]).to_pylist()
        out[name] = t
    return out


def words(t):
    return len(re.findall(r"\w+", t or ""))


def main():
    random.seed(0)
    for name, rows in pool_rows().items():
        rs = rows if len(rows) <= 3000 else random.sample(rows, 3000)
        b = collections.Counter(sbin(measure(r.get("patch") or "")[1]) for r in rs)
        w = sorted(words(r.get("problem_statement")) for r in rs)
        yrs = collections.Counter(str(r.get("created_at") or "")[:4] for r in rs)
        post = sum(str(r.get("created_at") or "") >= "2025-02" for r in rs)
        repos = collections.Counter(r["repo"] for r in rows)
        top = repos.most_common(1)[0]
        print(f"{name}: {len(rows)} tasks ({len(rs)} sampled), {len(repos)} repos, biggest {top[0]} {top[1]}")
        print("   fix size " + "  ".join(f"{k} {b[k] / len(rs):.0%}" for k in BINS))
        print(f"   text words median {w[len(w) // 2]}, p25 {w[len(w) // 4]}, <=15 words {sum(x <= 15 for x in w) / len(w):.0%}"
              f" | created >= 2025-02: {post / len(rs):.0%} | years {dict(sorted(yrs.items())[-4:])}")


if __name__ == "__main__":
    main()
