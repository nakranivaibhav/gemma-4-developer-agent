"""Task ids of takeover tries that loop: the same tool call three times running.

usage: python3 -I training/sft_loop_ids.py <whole_in.jsonl> [<whole_in.jsonl> ...] > loop.ids
Input: takeover.py export rows (rollout_id, step, task, target_full). A call is the text of target_full from its
"<|tool_call>" on (the thought before it may differ). The ids go to training/sft_takeover.py --drop-ids.
"""
import collections
import json
import sys


def call_of(target_full: str) -> str:
    i = target_full.find("<|tool_call>")
    return target_full[i:] if i >= 0 else target_full


def loop_tasks(rows) -> list[str]:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["rollout_id"]].append((r["step"], call_of(r["target_full"]), r["task"]))
    out = set()
    for rs in by.values():
        rs.sort()
        if any(rs[i][1] == rs[i + 1][1] == rs[i + 2][1] for i in range(len(rs) - 2)):
            out.add(rs[0][2])
    return sorted(out)


if __name__ == "__main__":
    print("\n".join(loop_tasks(json.loads(line) for f in sys.argv[1:] for line in open(f))))
