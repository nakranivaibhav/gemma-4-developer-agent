"""On the VM: where the context tokens go before the history compaction (threshold 14,336 prompt tokens).
Counts only. usage: python context_budget.py <name> [<name> ...]"""
import collections as C
import json
import statistics as st
import sys

first, growth, comp, think, obs_chars, calls_to_compact = [], C.defaultdict(list), [], [], C.defaultdict(list), []
kept = []
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        try:
            steps = [s for s in json.load(open(r["trace"]))["steps"] if s.get("source") == "agent" and (s.get("metrics") or {}).get("prompt_tokens")]
        except Exception:
            continue
        if not steps:
            continue
        first.append(steps[0]["metrics"]["prompt_tokens"])
        hit = None
        for i in range(len(steps) - 1):
            a, b = steps[i], steps[i + 1]
            pa, pb = a["metrics"]["prompt_tokens"], b["metrics"]["prompt_tokens"]
            ct = a["metrics"].get("completion_tokens") or 0
            tc = a.get("tool_calls") or []
            if pb < 0.6 * pa:
                if hit is None:
                    hit = i + 1
                continue
            if len(tc) != 1:
                continue
            fn = tc[0].get("function_name")
            growth[fn].append(pb - pa)
            comp.append(ct)
            rc = a.get("reasoning_content") or ""
            think.append(len(rc) / 4.0)
            o = a.get("observation") or {}
            oc = len(str(o.get("content") if isinstance(o, dict) else o))
            obs_chars[fn].append(oc)
            kept.append((pb - pa) - oc / 3.6)         # what the step added beyond its tool result: the model's own kept text
        if hit:
            calls_to_compact.append(hit)


def q(v):
    v = sorted(v)
    return "median %.0f, p25 %.0f, p75 %.0f, n %d" % (st.median(v), v[len(v) // 4], v[3 * len(v) // 4], len(v)) if v else "none"


print("first prompt (system prompt + tool list + issue), tokens:", q(first))
print("completion tokens per call:", q(comp), "| thinking est tokens per call:", q(think))
print("growth beyond the tool result per call (tokens the model's own turn keeps in history):", q(kept))
print("prompt growth per call, by tool (tokens):")
for fn, v in sorted(growth.items(), key=lambda kv: -sum(kv[1])):
    print("   %-18s %s | total %.0fk | result chars median %.0f" % (fn, q(v), sum(v) / 1000, st.median(obs_chars[fn])))
print("model calls before the first compaction:", q(calls_to_compact))
