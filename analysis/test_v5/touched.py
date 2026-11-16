"""Every task id that appears in any run ledger on disk, with the top-level run names it appears under.
Writes <main>/runs/analysis/test_v5/touched.json. usage: python touched.py <main checkout> <file listing ledgers>"""
import collections as C
import json
import multiprocessing as mp
import re
import sys

M = sys.argv[1]
ID = re.compile(r'"id": ?"([^"]+)"')


def scan(path):
    out = set()
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = ID.search(line[:4000]) or ID.search(line)
                if m:
                    out.add(m.group(1))
    except OSError:
        pass
    key = path.split("/runs/", 1)[-1] if "/runs/" in path else path.split("/gemma4/", 1)[-1]
    parts = key.split("/")
    return "/".join(parts[:2]) if parts[0] == "rl" else parts[0], out


if __name__ == "__main__":
    paths = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    seen = C.defaultdict(set)
    with mp.Pool(12) as pool:
        for run, ids in pool.imap_unordered(scan, paths, chunksize=64):
            for i in ids:
                seen[i].add(run)
    json.dump({k: sorted(v) for k, v in seen.items()}, open(M + "/runs/analysis/test_v5/touched.json", "w"))
    runs = C.Counter(r for v in seen.values() for r in v)
    print("ledgers", len(paths), "| ids", len(seen), "| runs", len(runs))
    print("largest runs by distinct ids:", runs.most_common(12))
