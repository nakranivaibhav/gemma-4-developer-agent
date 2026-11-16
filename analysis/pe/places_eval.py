"""On the VM, outside lane: replay a check skill script on the final patch of each try (patch applied to the task image
at the base commit) and score its OTHER_PLACES finding against the gold patch: does it fire, and do the places it
lists fall on gold hunks the try missed? Counts only.
usage: envs/harness/bin/python places_eval.py <check.py> <name> [<name> ...]"""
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
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
BOOT = ('import sys, json, os, subprocess\n'
        'd = json.load(sys.stdin)\n'
        'for r in ("/testbed", "/" + d["repo"]):\n'
        '    if os.path.isdir(r + "/.git"):\n'
        '        os.chdir(r); break\n'
        'open("/tmp/check.py", "w").write(d["script"]); open("/tmp/try.patch", "w").write(d["patch"])\n'
        'a = subprocess.run(["git", "apply", "--whitespace=nowarn", "/tmp/try.patch"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n'
        'print("APPLY", a.returncode)\n'
        'sys.stdout.flush()\n'
        'subprocess.run([sys.executable, "/tmp/check.py"])\n')


def hunks(diff):
    """[(file, first old line, last old line, first new line, last new line)] of the .py source part of a diff."""
    out, cur = [], None
    for line in (diff or "").splitlines():
        if line.startswith("+++ "):
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            cur = None if cur == "/dev/null" or TESTY.search(cur) or not cur.endswith(".py") else cur
        elif cur:
            m = HUNK.match(line)
            if m:
                a, n, c, k = int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)
                out.append((cur, a, a + max(n, 1) - 1, c, c + max(k, 1) - 1))
    return out


jobs = []
for name in sys.argv[2:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        if r["id"] not in tasks or not r.get("patch"):
            continue
        try:
            diff = open(r["patch"]).read()
        except Exception:
            continue
        if hunks(diff):
            jobs.append((r["id"], bool(r.get("resolved_kaggle")), diff))


def run(job):
    tid, solved, diff = job
    t = tasks[tid]
    payload = json.dumps({"repo": t["repo"].split("/")[1], "script": script, "patch": diff})
    cmd = ["docker", "run", "--rm", "-i", "--network", "none", "--entrypoint", "sh", t["docker_image"], "-c",
           "cat > /tmp/in.json; (python3 -c '%s' < /tmp/in.json || python -c '%s' < /tmp/in.json) 2>&1" % (BOOT.replace("'", '"'), BOOT.replace("'", '"'))]
    try:
        return subprocess.run(cmd, input=payload.encode(), capture_output=True, timeout=300).stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return ""


with ThreadPoolExecutor(4) as ex:
    outs = list(ex.map(run, jobs))
c = C.Counter()
for (tid, solved, diff), out in zip(jobs, outs):
    c["tries with a source patch"] += 1
    if "APPLY 0" not in out or not re.search(r"CHECK_(OK|FAILED)|NO_CHANGE", out):
        c["replay failed (patch did not apply or the script did not run)"] += 1
        continue
    mine, gold = hunks(diff), hunks(tasks[tid].get("patch"))
    missed = [g for g in gold if not any(m[0] == g[0] and m[1] <= g[2] + 3 and g[1] <= m[2] + 3 for m in mine)]
    k = "solved" if solved else "unsolved, every gold .py hunk touched" if not missed else "unsolved, some gold .py hunk missed"
    c["%s | tries" % k] += 1
    for kind in ("SYNTAX_ERROR", "UNDEFINED_NAME", "DUPLICATE"):
        c["%s | %s" % (k, kind)] += (kind + ":") in out
    lines = [x for x in out.splitlines() if x.startswith("OTHER_PLACES:")]
    if not lines:
        continue
    c["%s | OTHER_PLACES fires" % k] += 1
    c["%s | OTHER_PLACES fires: same name defined elsewhere" % k] += any("also defined at" in x for x in lines)
    c["%s | OTHER_PLACES fires: callers of changed parameters" % k] += any("It is called at" in x for x in lines)
    places = [(f, int(n)) for x in lines for f, n in re.findall(r"([\w./-]+\.py):(\d+)", x.split(". ", 1)[-1])]
    c["%s | places listed" % k] += len(places)
    if missed:
        on = [g for g in missed if any(f == g[0] and g[1] - 10 <= n <= g[2] + 10 for f, n in places)]
        in_file = [g for g in missed if any(f == g[0] for f, n in places)]
        c["%s | a listed place is within 10 lines of a missed gold hunk" % k] += bool(on)
        c["%s | a listed place is in the file of a missed gold hunk" % k] += bool(in_file)
        c["%s | every missed gold hunk has a listed place within 10 lines" % k] += len(on) == len(missed)
for k, v in sorted(c.items()):
    print(k + ":", v)
