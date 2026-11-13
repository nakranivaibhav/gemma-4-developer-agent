"""Per try: the ordered tool calls (one letter each) from its trace. Read-only on the repo; output seq.jsonl here.
letters: R read_file, G run_command that searches/lists (grep, rg, find, ls, cat, head, tail, sed -n, wc), T run_command
that runs tests or python (pytest, python, tox, make test), C other run_command, E edit_file, W write_file,
S submit_patch, O other tool."""
import glob, json, os, re, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[2] / "runs/analysis/task_sampler"   # outputs: local only
SEARCH = re.compile(r"^\s*(grep|rg|egrep|fgrep|find|ls|cat|head|tail|sed\s+-n|wc|tree|awk|git\s+(grep|ls-files|log|show|diff|status))\b")
TEST = re.compile(r"\b(pytest|py\.test|python3?\b|tox|unittest|make\s+test|nosetests)")


def letter(call):
    fn = call.get("function_name")
    if fn == "read_file":
        return "R"
    if fn == "edit_file":
        return "E"
    if fn == "write_file":
        return "W"
    if fn == "submit_patch":
        return "S"
    if fn == "run_command":
        cmd = str((call.get("arguments") or {}).get("command") or "")
        cmd = re.sub(r"^\s*cd\s+\S+\s*(&&|;)\s*", "", cmd)
        if SEARCH.search(cmd):
            return "G"
        if TEST.search(cmd):
            return "T"
        return "C"
    return "O"


def one(d):
    name = os.path.basename(d)
    fs = glob.glob(os.path.join(d, "traces", "*.json"))
    if not fs:
        return None
    try:
        tr = json.load(open(fs[0]))
    except Exception as e:
        return {"run_id": name, "error": str(e)[:100]}
    seq = []
    for s in tr.get("steps", []):
        for c in s.get("tool_calls") or []:
            seq.append(letter(c))
    return {"run_id": name, "seq": "".join(seq)}


if __name__ == "__main__":
    dirs = sorted(glob.glob(str(ROOT / "runs/rl/e4b_long1_box/run/tries/step_*/*")))
    with Pool(6) as p:
        out = [r for r in p.imap_unordered(one, dirs, chunksize=32) if r]
    with open(HERE / "seq.jsonl", "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    print("dirs", len(dirs), "traces", len(out), "errors", sum(1 for r in out if "error" in r))
