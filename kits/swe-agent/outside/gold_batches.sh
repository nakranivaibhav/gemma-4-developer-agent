#!/usr/bin/env bash
# Gold / empty check over many outside tasks without keeping their images: per batch pull -> gold_check -> remove.
# No graphs, no model (pass_pipeline.sh is the full pass with E2B). Local Docker. 2026-11-01, first use: the 500-task
# new-source trial (data/outside/trial_newsrc.*).
# usage: bash kits/swe-agent/outside/gold_batches.sh <name>     reads data/outside/<name>.jsonl, writes runs/outside/gold_<name>/
# env: BATCH (40), PULL_PAR (4), GOLD_PAR (3), GOLD_RUNS (2)
set -u
cd "$(dirname "$0")/../../.."
N=$1; D=data/outside; OUT=runs/outside/gold_$N; mkdir -p "$OUT/batches"
B=${BATCH:-40}
split -l "$B" -d -a 3 "$D/$N.jsonl" "$OUT/batches/b"
for f in "$OUT"/batches/b???; do
  b=$(basename "$f")
  [ -f "$OUT/batches/$b.done" ] && { echo "BATCH $b skip (done)"; continue; }
  envs/judge/bin/python -I -c "import json,sys; [print(json.loads(l)['docker_image']) for l in open(sys.argv[1])]" "$f" | sort -u > "$f.images"
  s=$(date +%s)
  # each pull capped at 15 min (2026-11-01: two pulls hung > 40 min and the watchdog killed the run); every result line
  # goes to the log too, so a long pull phase still shows progress
  xargs -P "${PULL_PAR:-4}" -I{} bash -c 'p() { timeout 900 docker pull -q "$1" >/dev/null 2>&1; }; p {} || { sleep 120; p {}; } || { sleep 300; p {}; } && echo "PULL ok {}" || echo "PULL FAIL {}"' < "$f.images" | tee -a "$OUT/pulls.txt"
  echo "BATCH $b pulled $(grep -c . "$f.images") images in $(( $(date +%s) - s )) s, fails so far $(grep -c 'PULL FAIL' "$OUT/pulls.txt")"
  GOLD_RUNS=${GOLD_RUNS:-2} PAR=${GOLD_PAR:-3} envs/harness/bin/python -I -u kits/swe-agent/outside/gold_check.py "$f" "$OUT/$b" 2>&1 \
    | grep --line-buffered -E "^TASK|GOLD_DONE|Traceback|Error| gold[0-9]| empty[0-9]" | tee -a "$OUT/tasks.txt"
  xargs -r docker rmi -f < "$f.images" > /dev/null 2>&1
  touch "$OUT/batches/$b.done"
  echo "BATCH $b done in $(( $(date +%s) - s )) s; disk $(df -h /home/vaibhav/data | tail -1 | awk '{print $4}') free"
done
echo "GOLD_BATCHES_DONE $(grep -c ' -> SOUND' "$OUT/tasks.txt") sound of $(grep -c "^TASK" "$OUT/tasks.txt") checked"
