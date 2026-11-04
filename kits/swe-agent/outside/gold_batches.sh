#!/usr/bin/env bash
# Gold / empty check over many outside tasks without keeping their images: per batch pull -> gold_check -> remove.
# No graphs, no model (pass_pipeline.sh is the full pass with E2B). 2026-11-01, first use: the 500-task new-source
# trial (data/outside/trial_newsrc.*). 2026-11-03: REMOTE=revideo runs on revideo's Docker (V2 intake).
# usage: bash kits/swe-agent/outside/gold_batches.sh <name>     reads data/outside/<name>.jsonl, writes runs/outside/gold_<name>/
# env: BATCH (40), PULL_PAR (4), GOLD_PAR (3), GOLD_RUNS (2)
#      REMOTE=revideo   Docker = revideo's socket tunnel; removes only images this run pulled (images on revideo before
#                       the run stay); the disk report is revideo's
#      PREFETCH=1       pull the next batch's images while this batch's checks run (pulls are most of the time),
#                       skipped while free disk < MIN_FREE_GB (150)
#      <out>/gold_par, <out>/pull_par   if present, read at the start of every batch (tune a live run without a restart)
set -u
cd "$(dirname "$0")/../../.."
N=$1; D=data/outside; OUT=runs/outside/gold_$N; mkdir -p "$OUT/batches"
B=${BATCH:-40}; MIN_FREE_GB=${MIN_FREE_GB:-150}
if [ "${REMOTE:-}" = revideo ]; then
  export DOCKER_HOST=unix:///home/vaibhav/data/revideo-docker.sock
  docker info > /dev/null 2>&1 || { echo "Error: revideo Docker not reachable"; exit 1; }
  free_gb() { ssh -o BatchMode=yes -o ConnectTimeout=15 revideo "df -BG --output=avail / | tail -1" | tr -dc 0-9; }
else
  free_gb() { df -BG --output=avail /home/vaibhav/data | tail -1 | tr -dc 0-9; }
fi
# images present before the first batch of this run are never removed by it
[ -f "$OUT/images_before.txt" ] || docker images --format '{{.Repository}}:{{.Tag}}' | sort -u > "$OUT/images_before.txt"
[ -n "$(ls "$OUT"/batches/b??? 2>/dev/null)" ] || split -l "$B" -d -a 3 "$D/$N.jsonl" "$OUT/batches/b"

images() { [ -f "$1.images" ] || envs/judge/bin/python -I -c "import json,sys; [print(json.loads(l)['docker_image']) for l in open(sys.argv[1])]" "$1" | sort -u > "$1.images"; }
pull() {  # pull a batch's images once; marker .pulled
  [ -f "$1.pulled" ] && return
  images "$1"
  # each pull capped at 15 min (2026-11-01: two pulls hung > 40 min and the watchdog killed the run); every result line
  # goes to the log too, so a long pull phase still shows progress
  xargs -P "${PULL_PAR:-4}" -I{} bash -c 'p() { timeout 900 docker pull -q "$1" >/dev/null 2>&1; }; p {} || { sleep 120; p {}; } || { sleep 300; p {}; } && echo "PULL ok {}" || echo "PULL FAIL {}"' < "$1.images" | tee -a "$OUT/pulls.txt"
  touch "$1.pulled"
}

all=("$OUT"/batches/b???)
for k in "${!all[@]}"; do
  f=${all[$k]}; b=$(basename "$f"); nxt=${all[$((k + 1))]:-}
  [ -f "$OUT/batches/$b.done" ] && { echo "BATCH $b skip (done)"; continue; }
  s=$(date +%s)
  GP=$(cat "$OUT/gold_par" 2>/dev/null || echo "${GOLD_PAR:-3}"); export PULL_PAR=$(cat "$OUT/pull_par" 2>/dev/null || echo "${PULL_PAR:-4}")
  pull "$f"
  echo "BATCH $b gold_par $GP pull_par $PULL_PAR; pulled $(grep -c . "$f.images") images in $(( $(date +%s) - s )) s, fails so far $(grep -c 'PULL FAIL' "$OUT/pulls.txt")"
  pf=""
  if [ "${PREFETCH:-0}" = 1 ] && [ -n "$nxt" ] && [ ! -f "$nxt.pulled" ]; then
    fg=$(free_gb)
    if [ "${fg:-0}" -ge "$MIN_FREE_GB" ]; then pull "$nxt" > /dev/null & pf=$!; else echo "PREFETCH skipped: ${fg} GB free < $MIN_FREE_GB"; fi
  fi
  GOLD_RUNS=${GOLD_RUNS:-2} PAR=$GP envs/harness/bin/python -I -u kits/swe-agent/outside/gold_check.py "$f" "$OUT/$b" 2>&1 \
    | grep --line-buffered -E "^TASK|GOLD_DONE|Traceback|Error| gold[0-9]| empty[0-9]" | tee -a "$OUT/tasks.txt"
  [ -n "$pf" ] && wait "$pf"
  # remove this batch's images, except ones present before the run or needed by the next batch
  { cat "$OUT/images_before.txt"; [ -n "$nxt" ] && images "$nxt" && cat "$nxt.images"; } | sort -u | comm -23 "$f.images" - \
    | xargs -r docker rmi -f > /dev/null 2>&1
  touch "$OUT/batches/$b.done"
  echo "BATCH $b done in $(( $(date +%s) - s )) s; disk $(free_gb) GB free"
done
echo "GOLD_BATCHES_DONE $(grep -c ' -> SOUND' "$OUT/tasks.txt") sound of $(grep -c "^TASK" "$OUT/tasks.txt") checked"
