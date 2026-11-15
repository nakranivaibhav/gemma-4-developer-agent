"""Fast-step (docs/fast_step.md): one line per trained step of an RL run, from its metrics_*.jsonl.

    python3 analysis/fast_step_steps.py <run dir> [first step]

Columns: the step's wall seconds (timing_s/step) and its parts (wait for the batch, update, weight push, checkpoint),
the update's tokens and tokens/s, the tries trained, and how many versions old they were (mean and worst). The last
line is the phase-2 time check: the longest run of consecutive steps under 300 s.
"""
from __future__ import annotations

import glob
import json
import sys


def steps(run: str) -> dict[int, dict]:
    rows = {}
    for path in sorted(glob.glob(f"{run}/metrics_*.jsonl")):
        for line in open(path):
            if line.strip():
                d = json.loads(line)
                rows[d["step"]] = d["data"]
    return rows


def main(run: str, first: int = 1) -> None:
    rows = steps(run)
    print("step  wall  wait  update  push  save   tokens  tok/s  tries  stale_mean  stale_worst  evicted")
    best = streak = 0
    for s in sorted(rows):
        if s < first:
            continue
        x = rows[s]
        t = lambda k: x.get(f"timing_s/{k}", 0) or 0  # noqa: E731
        tokens = x.get("perf/total_num_tokens", 0)
        print(f"{s:4d} {t('step'):5.0f} {t('gen'):5.0f} {t('update_actor'):7.0f} {t('update_weights'):5.0f} "
              f"{t('save_checkpoint'):5.0f} {tokens:8.0f} {tokens / max(t('update_actor'), 1e-9):6.0f} "
              f"{x.get('verl_ext/tries', 0):6.0f} {x.get('training/off_policy/trajectory_staleness/mean', 0):11.2f} "
              f"{x.get('training/off_policy/trajectory_staleness_worst/max', 0):12.0f} "
              f"{x.get('training/filter_groups/evicted_samples', 0):8.0f}")
        streak = streak + 1 if t("step") < 300 else 0
        best = max(best, streak)
    print(f"longest run of consecutive steps under 300 s: {best}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
