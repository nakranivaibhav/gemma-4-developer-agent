"""On the VM, outside lane: where do the existing names a gold patch relies on live, and did the model see them?
Names as in info_gap.py. Each is looked up in the task image at the base commit: defined in a gold-patch file,
used (not defined) in a gold-patch file, defined in another .py file of the repository, only used elsewhere in the
repository, or nowhere in the repository (a library name, or a name the gold patch makes up in a form the
"defined here" pass does not catch). Then, per unsolved try that edited a gold file: of the names missing from its
patch and never in a tool result nor the issue, where they live. Counts only.
usage: envs/harness/bin/python info_gap2.py <name> [<name> ...]"""
import collections as C
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.argv, names_arg = sys.argv[:1], sys.argv[1:]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "info_gap.py")).read().split("\nc = C.Counter()")[0]
exec(compile(src, "info_gap_head", "exec"))                      # tasks, parts, code_words, defined, near, WORD
tasks = {k: v for k, v in tasks.items() if v.get("docker_image")}
INNER = r'''
import os, re, subprocess, json
for d in ("/testbed", "/" + os.environ["R"]):
    if os.path.isdir(d + "/.git"):
        os.chdir(d); break
def sh(cmd):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout.decode("utf-8", "replace")
    except Exception:
        return ""
files = [f for f in os.environ["FILES"].split() if f]
texts = {f: sh(["git", "show", "HEAD:" + f]) for f in files}
out = {}
for n in os.environ["NAMES"].split():
    d = re.compile(r"^\s*(?:async\s+def|def|class)\s+%s\b|^\s*(?:self\.)?%s\s*(?::[^=]+)?=[^=]" % (n, n), re.M)
    w = re.compile(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % n)
    if any(d.search(t) for t in texts.values()):
        out[n] = "defined in a gold-patch file"
    elif any(w.search(t) for t in texts.values()):
        out[n] = "used in a gold-patch file (import, attribute, call)"
    elif sh(["git", "grep", "-l", "-E", r"^\s*(async def|def|class) %s\b|^\s*(self\.)?%s\s*(:[^=]+)?=" % (n, n), "--", "*.py"]).strip():
        out[n] = "defined in another file of the repository"
    elif sh(["git", "grep", "-l", "-w", n, "--", "*.py"]).strip():
        out[n] = "only used in other files of the repository"
    else:
        out[n] = "nowhere in the repository"
print("RESULT " + json.dumps(out))
'''


def need_of(t):
    g_add, g_rem, g_h = parts(t.get("patch"))
    return code_words(g_add) - code_words(g_rem) - defined(g_add), g_h


def look(tid):
    t = tasks[tid]
    need, g_h = need_of(t)
    if not need or not g_h:
        return tid, {}
    cmd = ["docker", "run", "--rm", "-i", "--network", "none", "-e", "NAMES=" + " ".join(sorted(need)), "-e", "FILES=" + " ".join(sorted(g_h)),
           "-e", "R=" + t["repo"].split("/")[1], "--entrypoint", "sh", t["docker_image"], "-c",
           "cat > /tmp/look.py; python3 /tmp/look.py 2>/dev/null || python /tmp/look.py 2>/dev/null"]
    try:
        out = subprocess.run(cmd, input=INNER.encode(), capture_output=True, timeout=600).stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return tid, None
    m = re.search(r"^RESULT (.*)$", out, re.M)
    return tid, json.loads(m.group(1)) if m else None


with ThreadPoolExecutor(4) as ex:
    where = dict(ex.map(look, sorted(tasks)))
c = C.Counter()
for tid, w in where.items():
    if w is None:
        c["task: lookup did not run"] += 1
        continue
    for n, k in w.items():
        c["task-level name: " + k] += 1
for name in names_arg:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        t = tasks.get(r["id"])
        if not t or not where.get(r["id"]) or r.get("resolved_kaggle"):
            continue
        need, g_h = need_of(t)
        try:
            m_add, _, m_h = parts(open(r["patch"]).read() if r.get("patch") else "")
            steps = json.load(open(r["trace"]))["steps"]
        except Exception:
            continue
        if not m_h or not set(m_h) & set(g_h):
            continue
        c["unsolved tries that edited a gold file"] += 1
        missing = need - code_words(m_add)
        seen = set(WORD.findall((t.get("problem_statement") or "") + "\n" + "\n".join(json.dumps(s.get("observation") or {}) for s in steps)))
        unseen = missing - seen
        w = where[r["id"]]
        real_missing = [n for n in missing if w.get(n) != "nowhere in the repository"]
        real_unseen = [n for n in unseen if w.get(n) != "nowhere in the repository"]
        for n in missing:
            c["missing name: %s | %s" % (w.get(n, "?"), "never in front of the model" if n in unseen else "was in front of the model")] += 1
        k = ("no repository name missing" if not real_missing else "missing repository names were all in front of the model" if not real_unseen else
             "a missing repository name was never in front of the model")
        c["try: " + k] += 1
        if real_unseen:
            in_file = [n for n in real_unseen if w[n].endswith("gold-patch file") or w[n].startswith("used in a gold")]
            c["try, unseen names: %s" % ("all live in a gold-patch file" if len(in_file) == len(real_unseen) else
                                         "some live in a gold-patch file" if in_file else "all live in other files")] += 1
for k, v in sorted(c.items()):
    print(k + ":", v)
