"""Reference-fix size counting real code only (2026-11-02). The triage packets' tok_added counts every added line of the
reference patch, so notebooks with embedded outputs, lock files, generated example code and base64 blobs make small
fixes look huge (NREL__rdtools-152: 293,862 tokens, of which a 19-line change in rdtools/normalization.py is the fix).

usage: .venv/bin/python -I analysis/code_size.py

Code tokens = Gemma-tokenizer tokens of the added lines joined by newline (the tok_added definition), keeping only:
  files with a source-code extension (CODE_EXT), outside docs/ doc/ examples/ example/ path segments,
  lines of at most 1,000 characters (longer lines are blobs or generated data).
Reads REFERENCE_FIX.diff from the train packets (/home/vaibhav/data/gemma4/judge/triage_packets_train) and the
calibration packets (/home/vaibhav/data/gemma4/judge/triage_packets: the 129 Kaggle tasks + 90 outside test tasks).
A fix that only deletes lines has 0 code tokens (26 train tasks), as under tok_added.
Writes results/train_triage/code_size.tsv (id, set, tok_all, tok_code, code_files, blob_lines) and prints the
distribution, the E2B base pass-1 solve rate by code size, and the Kaggle mix on the same basis.
"""
import collections
import csv
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK = Tokenizer.from_file(str(ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct/tokenizer.json"))
PACKETS = {"train": Path("/home/vaibhav/data/gemma4/judge/triage_packets_train"),
           "cal": Path("/home/vaibhav/data/gemma4/judge/triage_packets")}
CODE_EXT = {".py", ".pyi", ".pyx", ".pxd", ".pxi", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".js", ".jsx",
            ".ts", ".tsx", ".mjs", ".rs", ".go", ".java", ".kt", ".scala", ".rb", ".php", ".pl", ".lua", ".jl", ".r",
            ".sql", ".sh", ".bash"}
NOT_CODE_DIR = re.compile(r"(^|/)(docs?|examples?)/", re.I)
MAX_LINE = 1000
BINS = [(50, "<=50"), (200, "51-200"), (1000, "201-1k"), (2000, "1k-2k"), (4000, "2k-4k"), (11000, "4k-11k"),
        (10 ** 12, ">11k")]


def bin_of(t):
    return next(n for top, n in BINS if t <= top)


def measure(diff_text):
    all_lines, code_lines, files, blobs, keep = [], [], set(), 0, False
    path = ""
    for line in diff_text.splitlines():
        if line.startswith("diff --git ") or line.startswith("+++ "):     # Kaggle diffs have only the +++ header
            path = line.split(" b/", 1)[-1] if line.startswith("diff") else line[4:].strip().removeprefix("b/")
            keep = Path(path).suffix.lower() in CODE_EXT and not NOT_CODE_DIR.search(path)
        elif line.startswith("+") and not line.startswith("+++"):
            all_lines.append(line[1:])
            if keep:
                if len(line) - 1 > MAX_LINE:
                    blobs += 1
                else:
                    code_lines.append(line[1:])
                    files.add(path)
    n = lambda xs: len(TOK.encode("\n".join(xs)).ids) if xs else 0
    return n(all_lines), n(code_lines), len(files), blobs


def main():
    out = []
    for name, d in PACKETS.items():
        for p in sorted(d.iterdir()):
            f = p / "REFERENCE_FIX.diff"
            if f.is_file():
                ta, tc, nf, bl = measure(f.read_text(errors="replace"))
                out.append({"id": p.name, "set": name, "tok_all": ta, "tok_code": tc, "code_files": nf, "blob_lines": bl})
    dst = ROOT / "results/train_triage/code_size.tsv"
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), delimiter="\t")
        w.writeheader()
        w.writerows(out)
    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / "results/train_triage/labels.tsv"), delimiter="\t")}
    tr = [r for r in out if r["set"] == "train" and r["id"] in rows]
    print(f"wrote {dst} ({len(out)} rows); train tasks {len(tr)}")
    shrink = [r for r in tr if r["tok_all"] > 2 * max(r["tok_code"], 1) and r["tok_all"] > 200]
    print(f"train tasks whose all-file size is more than 2x their code size (and > 200 tokens): {len(shrink)}; "
          f"with blob lines: {sum(r['blob_lines'] > 0 for r in tr)}; with no code at all: {sum(r['tok_code'] == 0 for r in tr)}")
    t = sorted(r["tok_code"] for r in tr)
    q = lambda f: t[int(f * (len(t) - 1))]
    print(f"code size: median {q(.5)}, p90 {q(.9)}, p99 {q(.99)}, max {t[-1]}; over 1k {sum(x > 1000 for x in t)}, "
          f"2k {sum(x > 2000 for x in t)}, 4k {sum(x > 4000 for x in t)}, 8k {sum(x > 8000 for x in t)}, 11k {sum(x > 11000 for x in t)}")
    print("bins, all files -> code only:", dict(collections.Counter(bin_of(r["tok_all"]) for r in tr)), "->",
          dict(collections.Counter(bin_of(r["tok_code"]) for r in tr)))
    print("the 8 dropped as > 11k (all files -> code):",
          [(r["id"], r["tok_all"], r["tok_code"]) for r in tr if rows[r["id"]]["reason"] == "very_large_fix"])
    # E2B base pass 1 by code size
    res = {}
    for l in open(ROOT / "results/outside_task_runs.jsonl"):
        r = json.loads(l)
        if r["run_id"].startswith("pass1") and r.get("resolved_kaggle") is not None:
            res[r["id"]] = bool(r["resolved_kaggle"])
    print("\nE2B base pass-1 solve rate (one try, Kaggle clock) by code size:")
    for _, b in BINS:
        g = [r for r in tr if bin_of(r["tok_code"]) == b and r["id"] in res]
        if g:
            s = sum(res[r["id"]] for r in g)
            print(f"  {b:>7s}: {s:4d}/{len(g):4d} = {s / len(g):5.1%}")
    # Kaggle, same basis (scoreable, not docs/tooling: the test_v3 target)
    man = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/manifest.csv"))}
    kl = {}
    for f in (ROOT / "runs/judge/triage_v2_cal").glob("*.json"):
        if f.name != "run.json":
            o = json.loads(f.read_text())
            if o.get("label"):
                kl[o["id"]] = o["label"]
    kg = [r for r in out if r["set"] == "cal" and r["id"] in man and man[r["id"]]["split"] != "excluded"
          and r["id"] in kl and kl[r["id"]]["category"] not in ("docs", "tooling_ci")]
    tk = sorted(r["tok_code"] for r in kg)
    print(f"\nKaggle target ({len(kg)} tasks) code size: median {tk[len(tk) // 2]}, max {tk[-1]}; bins all -> code:",
          dict(collections.Counter(bin_of(r["tok_all"]) for r in kg)), "->", dict(collections.Counter(bin_of(r["tok_code"]) for r in kg)))
    print("Kaggle tasks over 2k code tokens:", sorted(((r["tok_code"], r["id"]) for r in kg if r["tok_code"] > 2000), reverse=True))


if __name__ == "__main__":
    main()
