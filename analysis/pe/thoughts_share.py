"""On the VM: how much of the prompt growth between two model calls is the model's own output (mostly thinking) and
how much is the tool result. Counts only. usage: python thoughts_share.py <name> [<name> ...]"""
import collections as C
import json
import statistics as st
import sys

keys = C.Counter()
rows = []          # (delta prompt, completion tokens of the earlier call, thinking chars, result chars)
per_try = []       # (sum completion before first compaction, sum delta before first compaction, calls before it)
for name in sys.argv[1:]:
    for l in open("runs/rl/%s/ledger.jsonl" % name):
        r = json.loads(l)
        try:
            steps = [s for s in json.load(open(r["trace"]))["steps"] if (s.get("metrics") or {}).get("prompt_tokens")]
        except Exception:
            continue
        comp = grow = n = 0
        for a, b in zip(steps, steps[1:]):
            pa, pb = a["metrics"]["prompt_tokens"], b["metrics"]["prompt_tokens"]
            if pb < 0.6 * pa:
                break                                   # the history summary: stop at the first one
            ex = a.get("extra") or {}
            keys.update(ex.keys())
            think = sum(len(str(v)) for k, v in ex.items() if "reason" in k.lower() or "thought" in k.lower() or "think" in k.lower())
            res = len(json.dumps(a.get("observation") or {}))
            ct = int(a["metrics"].get("completion_tokens") or 0)
            rows.append((pb - pa, ct, think, res))
            comp += ct
            grow += pb - pa
            n += 1
        if n:
            per_try.append((comp, grow, n, steps[0]["metrics"]["prompt_tokens"]))
print("extra keys:", dict(keys.most_common(8)))
print("call pairs before the first summary:", len(rows))
print("prompt growth per call: median %.0f | completion tokens of that call: median %.0f | thinking chars median %.0f | result chars median %.0f"
      % (st.median(r[0] for r in rows), st.median(r[1] for r in rows), st.median(r[2] for r in rows), st.median(r[3] for r in rows)))
tot_g, tot_c = sum(r[0] for r in rows), sum(r[1] for r in rows)
print("sum of growth %d | sum of completion tokens %d = %.0f%% of the growth" % (tot_g, tot_c, 100 * tot_c / tot_g))
less = sum(r[0] < r[1] for r in rows)
print("pairs where the prompt grew by LESS than the call's completion tokens (thoughts not re-sent): %d of %d" % (less, len(rows)))
print("tries %d | first prompt median %.0f | growth to the first summary or the end: median %.0f, of it completion tokens median %.0f"
      % (len(per_try), st.median(t[3] for t in per_try), st.median(t[1] for t in per_try), st.median(t[0] for t in per_try)))
room = 14336
ok_now = sum(t[3] + t[1] < room for t in per_try)
print("calls before the first summary or the end: median %.0f" % st.median(t[2] for t in per_try))
# if the model's own output were not re-sent at all (upper bound for dropping thoughts: tool call text is still re-sent)
for keep in (1.0, 0.5, 0.15):
    left = [t[1] - (1 - keep) * t[0] for t in per_try]
    per_call = [x / t[2] for x, t in zip(left, per_try)]
    print("  keeping %.0f%% of completion tokens in history: growth per call median %.0f -> calls until 14,336 from the median first prompt: %.1f"
          % (100 * keep, st.median(per_call), (room - st.median(t[3] for t in per_try)) / max(1, st.median(per_call))))
