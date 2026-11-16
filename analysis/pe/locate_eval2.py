"""On the VM: replay the locate skill script on outside-lane tries with the _spec.txt each try itself wrote (the
model's own term list), and compare the rank it gives a gold-patch file with the file the try went on to edit.
Counts only.
usage: envs/harness/bin/python locate_eval2.py <locate.py> <name of a run whose tries wrote _spec.txt>"""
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




def spec_of(steps):
    for s in steps:
        for x in s.get("tool_calls") or []:
            a = x.get("arguments") or {}
            if x.get("function_name") == "write_file" and "_spec" in str(a.get("filepath") or a.get("file_path") or a.get("path") or ""):
                return str(a.get("content") or "")
    return None


jobs = []
for l in open("runs/rl/%s/ledger.jsonl" % sys.argv[2]):
    r = json.loads(l)
    if r["id"] not in tasks:
        continue
    try:
        steps = json.load(open(r["trace"]))["steps"]
        mine = files(open(r["patch"]).read()) if r.get("patch") else []
    except Exception:
        continue
    jobs.append((r["id"], spec_of(steps), mine, bool(r.get("resolved_kaggle"))))


def run(job):
    tid, spec, mine, solved = job
    if not spec or not spec.strip():
        return None
    t = tasks[tid]
    cmd = ["docker", "run", "--rm", "-i", "--network", "none", "-e", "TERMS=" + spec + "\n", "-e", "R=" + t["repo"].split("/")[1],
           "--entrypoint", "sh", t["docker_image"], "-c", "cat > /tmp/locate.py; " + INNER]
    try:
        return subprocess.run(cmd, input=script.encode(), capture_output=True, timeout=300).stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return None


with ThreadPoolExecutor(4) as ex:
    outs = list(ex.map(run, jobs))
c = C.Counter()
for (tid, spec, mine, solved), out in zip(jobs, outs):
    gold = files(tasks[tid].get("patch"))
    c["outside tries"] += 1
    if spec is None:
        c["tries without a _spec.txt"] += 1
        continue
    if out is None or not re.search(r"^(FILES|NO_|NOTHING)", out, re.M):
        c["tries: script did not run"] += 1
        continue
    listed = re.findall(r"^(\d)\. (\S+)$", out, re.M)
    r = min([int(i) for i, f in listed if f in gold] or [99])
    rk = "gold file is file 1" if r == 1 else "gold file is file 2-3" if r <= 3 else "gold file is file 4-5" if r <= 5 else "gold file not in the 5"
    if not listed:
        rk = "script ranked nothing (no term in a source file)"
    did = "solved" if solved else "edited a gold file, unsolved" if set(mine) & set(gold) else "edited no gold file" if mine else "no patch"
    c["ranker: %s" % rk] += 1
    c["try %s | %s" % (did, rk)] += 1
    c["tries where the model edited one of the 3 files ranked first"] += bool(set(mine) & set(f for i, f in listed if int(i) <= 3))
for k, v in sorted(c.items()):
    print(k + ":", v)
