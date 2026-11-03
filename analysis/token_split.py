"""Split each agent's output tokens into reasoning text, code, commands, other tool args and leftover (call syntax).
usage: .venv/bin/python -I analysis/token_split.py "$PWD"   (2026-11-02; Gemma tokenizer from data/external/models)
"""
import collections
import json
import os
import re
import statistics as st
import sys

from tokenizers import Tokenizer

ROOT = sys.argv[1]
os.chdir(ROOT)
tok = Tokenizer.from_file("data/external/models/gemma-4-e2b-it-qat-w4a16-ct/tokenizer.json")
n = lambda s: len(tok.encode(s, add_special_tokens=False).ids) if s else 0

GROUPS = {
    "31B+adapter": lambda r: r["run_id"] in ("l100_lean_p1", "l100_lean_p2"),
    "E2B base": lambda r: r["run_id"].startswith(("fixtext_e2b_", "smoke2_e2b", "smoke3_e2b", "smoke4_e2b", "smoke5_e2b")),
    "E2B+adapter": lambda r: r["run_id"].startswith("test_v1_"),
}
SCRATCH = re.compile(r"(^|/)(tests?/|test_[^/]*$|[^/]*_test\.py$|repro|reproduce|scratch|tmp)", re.I)

rows = collections.defaultdict(list)
for l in open("results/task_runs.jsonl"):
    r = json.loads(l)
    g = next((k for k, f in GROUPS.items() if f(r)), None)
    if not g or not os.path.exists(r.get("trace") or ""):
        continue
    t = json.load(open(r["trace"]))
    c = collections.Counter()
    for s in t["steps"]:
        m = s.get("metrics")
        if s.get("source") != "agent" or not m:
            continue
        c["completion"] += m.get("completion_tokens", 0)
        c["reasoning"] += n(s.get("message") or "")
        for tc in s.get("tool_calls") or []:
            a = tc.get("arguments") or {}
            f = tc.get("function_name")
            c["calls"] += 1
            if f == "write_file":
                k = "code_scratch" if SCRATCH.search(a.get("filepath", "")) else "code_src"
                c[k] += n(a.get("content", ""))
                c["args_other"] += n(a.get("filepath", ""))
            elif f == "edit_file":
                k = "code_scratch" if SCRATCH.search(a.get("filepath", "")) else "code_src"
                c[k] += n(a.get("new_string", ""))
                c["code_old"] += n(a.get("old_string", ""))
                c["args_other"] += n(a.get("filepath", ""))
            elif f == "run_command":
                c["command"] += n(a.get("command", ""))
            else:
                c["args_other"] += n(json.dumps(a)) if a else 0
    c["syntax"] = c["completion"] - sum(c[k] for k in ("reasoning", "code_src", "code_scratch", "code_old", "command", "args_other"))
    c["solved"] = bool(r.get("resolved"))
    rows[g].append(c)

KEYS = ["reasoning", "code_src", "code_old", "code_scratch", "command", "args_other", "syntax"]
for g, rs in rows.items():
    for label, sub in (("all", rs), ("solved", [c for c in rs if c["solved"]])):
        if not sub:
            continue
        tot = sum(c["completion"] for c in sub)
        share = {k: sum(c[k] for c in sub) / tot for k in KEYS}
        med = {k: st.median(c[k] for c in sub) for k in ["completion", "calls"] + KEYS}
        print(f"{g:12s} {label:6s} runs={len(sub):4d} median out={med['completion']:.0f} calls={med['calls']:.0f} | share of output: "
              + " ".join(f"{k}={share[k]*100:.1f}%" for k in KEYS)
              + " | median tokens: " + " ".join(f"{k}={med[k]:.0f}" for k in ("reasoning", "code_src", "code_old")))
