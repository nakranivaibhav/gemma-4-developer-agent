"""On the VM: how often the search-code skill script puts a gold source file on top, for the outside test tasks, with a
query built mechanically from the issue (its first code-like names). Aggregate counts only.
usage: python retrieval_eval.py <agent dir with skills/search-code> [run names whose wrong-file tries to cross with]"""
import collections as C
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from analysis import trace_failures as tf  # noqa: E402

agent = sys.argv[1]
script_dir = "/root/gm/%s/skills/search-code/scripts" % agent
rows = [json.loads(l) for l in open("data/outside/test_v4/test_v4_outside.jsonl")]
COMMON = {"self", "None", "True", "False", "python", "import", "return", "class", "def", "pytest", "pip", "print"}
INNER = ('for d in /testbed "/$R"; do if [ -d "$d/.git" ]; then cd "$d"; break; fi; done; '
         'python -W ignore /s/search_code.py --query "$Q" 2>/dev/null | head -40; echo ===GREP; '
         'for n in $Q; do git grep -l -F "$n" -- "*.py" | head -40; done')


def names(text, repo, k=4):
    """First k distinct code-like names of the issue: backticked names first, then snake_case / CamelCase / dotted."""
    out = []
    junk = {repo.split("/")[0].lower(), repo.split("/")[1].lower()}
    for pat in (r"`([A-Za-z_][\w.]{2,60})(?:\(\))?`", r"\b([a-z]+_[a-z_0-9]+|[A-Z][a-z0-9]+[A-Z]\w+|[a-z_]\w+\.[a-z_]\w+)\b"):
        for m in re.finditer(pat, text or ""):
            w = m.group(1).strip(".")
            if (w not in COMMON and w not in out and not w.startswith(("http", "www")) and w.lower() not in junk
                    and not re.search(r"\.(com|io|ai|org|md|html|json|yaml|yml|txt)$", w)):
                out.append(w)
    return out[:k]


def one(r):
    gold = tf.src(tf.files(r.get("patch")))
    q = names(r.get("problem_statement"), r["repo"])
    if not gold or not q:
        return r["instance_id"], None, gold, q
    cmd = ["docker", "run", "--rm", "--network", "none", "-e", "Q=" + " ".join(q), "-e", "R=" + r["repo"].split("/")[1], "-v", script_dir + ":/s:ro",
           "--entrypoint", "sh", r["docker_image"], "-c", INNER]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return r["instance_id"], "timeout", gold, q
    a, _, g = p.stdout.partition("===GREP")
    files = []
    for m in re.finditer(r"^(\S+?\.py):\d+\s", a, re.M):
        f = m.group(1)
        if f not in files:
            files.append(f)
    grep_files = [l.strip() for l in g.splitlines() if l.strip()]
    return r["instance_id"], (files, grep_files, a[:120]), gold, q


with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(one, rows))
gold_of = {i: g for i, _, g, _ in res}
wrong = C.Counter()
for name in sys.argv[2:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        if r["id"] not in gold_of:
            continue
        try:
            mine = tf.src(tf.files(open(r["patch"]).read())) if r.get("patch") else set()
        except Exception:
            continue
        gold = gold_of[r["id"]]
        if gold and mine:
            wrong[(r["id"], bool(gold & mine))] += 1
c = C.Counter()
for tid, out, gold, q in res:
    c["tasks"] += 1
    if out is None:
        c["no gold source file or no name in the issue"] += 1
        continue
    if out == "timeout":
        c["timeout"] += 1
        continue
    files, grep_files, head = out
    c["ran"] += 1
    c["skill printed no file"] += not files
    rank = next((i for i, f in enumerate(files) if f in gold), None)
    c["gold file is the top hit"] += rank == 0
    c["gold file in the top 3 files"] += rank is not None and rank < 3
    c["gold file anywhere in the output"] += rank is not None
    c["gold file among the grep -l hits of the same names"] += bool(set(grep_files) & gold)
    c["grep -l files (sum)"] += len(set(grep_files))
    c["skill files (sum)"] += len(files)
    if wrong.get((tid, False), 0):
        c["tasks with a wrong-file try in the runs"] += 1
        c["  of those: gold in the skill's top 3"] += rank is not None and rank < 3
        c["  of those: gold anywhere in the skill output"] += rank is not None
        c["  of those: gold in grep -l hits"] += bool(set(grep_files) & gold)
for k, v in c.items():
    print("%s: %s" % (k, v))
