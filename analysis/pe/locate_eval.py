"""On the VM: replay the locate skill script on the outside test tasks. The terms a model would write are stood in for
by a regex pass over the issue text (backticked spans, code-like identifiers, quoted strings, .py paths). Reports the
rank the script gives a gold-patch file, per task and weighted by the tries of the given runs. Counts only.
usage: envs/harness/bin/python locate_eval.py <locate.py> <name> [<name> ...]"""
import collections as C
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

script = open(sys.argv[1]).read().replace('ROOT = "/workspace" if os.path.isdir("/workspace") else os.getcwd()', "ROOT = os.getcwd()")
assert "ROOT = os.getcwd()" in script
tasks = {}
for l in open("data/outside/test_v4/test_v4_outside.jsonl"):
    t = json.loads(l)
    tasks[t["instance_id"]] = t
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
INNER = ('for d in /testbed "/$R"; do if [ -d "$d/.git" ]; then cd "$d"; break; fi; done; '
         'printf "%s" "$TERMS" > _spec.txt; (python3 /tmp/locate.py 2>&1 || python /tmp/locate.py 2>&1); rm -f _spec.txt')
COMMON = set("self None True False return import from class def error Error value values test tests python Python that this with have file line code".split())


def files(diff):
    out = []
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            f = line[4:].strip()
            f = f[2:] if f.startswith("b/") else f
            if f != "/dev/null" and not TESTY.search(f) and f not in out:
                out.append(f)
    return out


def issue_terms(text):
    """What a careful reader would list: in order of first appearance, at most 25."""
    found = []
    pats = [r"`([^`\n]{3,80})`", r"\b([\w/]+\.py)\b", r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b", r"\b([a-z]+(?:_[a-z0-9]+)+)\b",
            r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b", r"\b([A-Za-z_]\w{3,})\(", r"\"([^\"\n]{6,80})\"", r"'([^'\n]{6,80})'"]
    for m in sorted((m for p in pats for m in re.finditer(p, text)), key=lambda m: m.start()):
        t = m.group(1).strip()
        if t and t not in found and t not in COMMON and "site-packages" not in t and not t.startswith(("http", "www.")):
            found.append(t)
    return found[:25]


def run(tid):
    t = tasks[tid]
    ts = issue_terms(t.get("problem_statement") or "")
    cmd = ["docker", "run", "--rm", "-i", "--network", "none", "-e", "TERMS=" + "\n".join(ts) + "\n", "-e", "R=" + t["repo"].split("/")[1],
           "--entrypoint", "sh", t["docker_image"], "-c", "cat > /tmp/locate.py; " + INNER.replace("printf", "true; printf")]
    try:
        out = subprocess.run(cmd, input=script.encode(), capture_output=True, timeout=300).stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return tid, None, len(ts)
    return tid, out, len(ts)


with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(run, sorted(tasks)))
rank, c, nterms = {}, C.Counter(), []
for tid, out, n in res:
    gold = files(tasks[tid].get("patch"))
    nterms.append(n)
    if out is None or not re.search(r"^(FILES|NO_|NOTHING)", out, re.M):
        c["task: script did not run"] += 1
        rank[tid] = None
        continue
    listed = re.findall(r"^(\d)\. (\S+)$", out, re.M)
    r = min([int(i) for i, f in listed if f in gold] or [99])
    rank[tid] = r
    head = re.search(r"^(FILES|NO_SPEC|NO_MATCH|NOTHING_TO_RANK)", out, re.M).group(1)
    c["task: output %s" % head] += 1
    if n == 0:
        c["task: the issue has no code-like term"] += 1
        continue
    c["task: gold file %s" % ("is file 1" if r == 1 else "is file 2-3" if r <= 3 else "is file 4-5" if r <= 5 else "not in the 5")] += 1
    c["task: gold patch has 2+ source files"] += len(gold) > 1
for name in sys.argv[2:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        if r["id"] not in tasks or not r.get("patch"):
            continue
        try:
            mine = files(open(r["patch"]).read())
        except Exception:
            continue
        gold = files(tasks[r["id"]].get("patch"))
        if not mine or not gold or rank.get(r["id"]) is None:
            continue
        k = "solved" if r.get("resolved_kaggle") else "unsolved, edited a gold file" if set(mine) & set(gold) else "unsolved, wrong file"
        g = rank[r["id"]]
        c["try %s | gold file %s" % (k, "is file 1" if g == 1 else "is file 2-3" if g <= 3 else "is file 4-5" if g <= 5 else "not in the 5")] += 1
for k, v in sorted(c.items()):
    print(k + ":", v)
s = sorted(nterms)
print("terms per task: median %d, p25 %d, p75 %d, tasks with none %d" % (s[len(s) // 2], s[len(s) // 4], s[3 * len(s) // 4], sum(1 for x in s if x == 0)))
