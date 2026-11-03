#!/usr/bin/env bash
# Runs ON one rented VM (2026-10-31): how many sandboxes can N vCPUs feed, and what is the first wall?
# Task mix: kits/swe-agent/remote/lt_mixed.ids = the 25-task RL pool (training/rl/pools/e2b_v2_start.txt) + 23 outside
# tasks: the 20 with the most tests (one per repo, gold-valid, gold check <= 400 s) and 5 typical ones (gold ~45 s),
# minus scipy-24454 (gold 910-950 s every time on 2 CPUs: every rung waited on it) and networkx-8369 (gold fails on
# this box even unloaded), both dropped after the first try on 2026-10-31.
# Their rows: data/lt/mixed.jsonl (Kaggle rows as in data/tasks.jsonl, outside rows carry docker_image).
#   phase pull     docker pull the 25 outside images, 8 at once: seconds and GB (the prefetch number for the 6k tasks)
#   phase gold     no model: the reference fix through the real verifier, half Kaggle pool / half outside, at 50, 100,
#                  200, 300, 400, 600 sandboxes at once, with 192 / 128 / 64 / 32 vCPUs online (the rest switched
#                  off, whole cores). A ladder stops at its first wall: throughput below the previous rung, resolved
#                  more than 10 points under the 1x rung, RAM or disk past 85%, the guard, or the 40 min rung cap.
#   phase rollout  real tries (zero-init adapter = RL step 0, plain decoding, Kaggle clock) against vLLM on this box's
#                  GPU 0: 4 / 8 / 12 tries per task (200 / 400 / 600 at once) on all vCPUs, then 4 / 8 on 64.
# The guard (whole run): under 8 GB RAM available or over 92% disk it kills the running step and every container.
# Everything lands in runs/lt/ and runs/lt_r*/ (own ledger, never results/). Numbers: kits/swe-agent/remote/loadtest_summary.py
# usage: bash kits/swe-agent/remote/loadtest.sh pull|gold|rollout|all    (as root, under tools/run_with_watchdog.py; phases
#   can run one call each: sys.csv is appended to)
set -u
cd "$(dirname "$0")/../../.."
PHASE=${1:-all}
IDS=$PWD/kits/swe-agent/remote/lt_mixed.ids
export TJ=$PWD/data/lt/mixed.jsonl OUT=$PWD/runs/lt
export KAGGLE_SANDBOX_DIR=$PWD/kits/swe-agent/sandbox IMAGE=swebench-sandbox-local:latest NETWORK=gemma-tarpit
mkdir -p "$OUT" runs/logs
echo "vcpus=$(nproc --all) ram_gb=$(free -g | awk '/Mem:/{print $2}') disk_gb=$(df -BG --output=size / | tail -1 | tr -dc 0-9) cpu=$(lscpu | sed -n 's/^Model name: *//p')" > "$OUT/box.txt"
say() { echo "$* $(date -u +%H:%M:%SZ)"; }
export KAG=$(python3 -c "import json; print(' '.join(r['instance_id'] for r in map(json.loads, open('$TJ')) if not r.get('docker_image')))")
export OUTS=$(python3 -c "import json; print(' '.join(r['instance_id'] for r in map(json.loads, open('$TJ')) if r.get('docker_image')))")
SUMMARY="python3 kits/swe-agent/remote/loadtest_summary.py"

# ---- vCPUs: switch whole cores off through CPU hotplug; cgroup AllowedCPUs if this VM cannot hotplug
NALL=$(nproc --all)
for d in /sys/devices/system/cpu/cpu[0-9]*; do [ -f $d/online ] && echo 1 > $d/online 2>/dev/null; done
ORDER=($(lscpu -p=CPU,CORE | grep -v '^#' | sort -t, -k2,2n -k1,1n | cut -d, -f1))  # core by core
CPU_MODE=hotplug
set_cpus() {  # $1 = vCPUs to keep online
  local keep=",$(printf '%s\n' "${ORDER[@]:0:$1}" | sort -n | paste -sd,),"
  for d in /sys/devices/system/cpu/cpu[0-9]*; do n=${d##*cpu}; [[ $keep == *",$n,"* ]] && [ -f $d/online ] && echo 1 > $d/online; done
  if [ $CPU_MODE = hotplug ]; then
    for d in /sys/devices/system/cpu/cpu[0-9]*; do n=${d##*cpu}; [[ $keep != *",$n,"* ]] && echo 0 > $d/online 2>/dev/null; done
    [ "$(nproc)" -ne "$1" ] && { CPU_MODE=cgroup; for d in /sys/devices/system/cpu/cpu[0-9]*; do [ -f $d/online ] && echo 1 > $d/online 2>/dev/null; done; }
  fi
  if [ $CPU_MODE = cgroup ]; then
    local list=${keep:1:-1}
    for s in system.slice user.slice init.scope; do systemctl set-property --runtime $s AllowedCPUs=$list; done
  fi
  echo "$1" > "$OUT/vcpus"
  say "LT_CPUS want=$1 mode=$CPU_MODE online=$(nproc) system.slice=$(cat /sys/fs/cgroup/system.slice/cpuset.cpus.effective 2>/dev/null)"
}
restore_cpus() {
  for d in /sys/devices/system/cpu/cpu[0-9]*; do [ -f $d/online ] && echo 1 > $d/online 2>/dev/null; done
  for s in system.slice user.slice init.scope; do systemctl set-property --runtime $s AllowedCPUs=0-$((NALL - 1)) 2>/dev/null; done
}

# ---- sysmon + guard + heartbeat, every 15 s for the whole run: busy cores, RAM, disk, containers
[ -f "$OUT/sys.csv" ] || echo "epoch,utc,vcpus,busy_cores,load1,mem_used_gb,mem_avail_gb,disk_used_pct,containers" > "$OUT/sys.csv"
( read -r _ a b c d e f g _ < /proc/stat; t0=$((a+b+c+d+e+f+g)); i0=$((d+e)); n=0
  while sleep 15; do
    read -r _ a b c d e f g _ < /proc/stat; t1=$((a+b+c+d+e+f+g)); i1=$((d+e))
    busy=$(echo "scale=1; $(nproc) * ($t1 - $t0 - $i1 + $i0) / ($t1 - $t0)" | bc -l); t0=$t1; i0=$i1
    read -r used avail <<< "$(free -m | awk '/Mem:/{printf "%.1f %.1f", $3/1024, $7/1024}')"
    disk=$(df --output=pcent / | tail -1 | tr -dc 0-9); cont=$(docker ps -q 2>/dev/null | wc -l)
    echo "$(date +%s),$(date -u +%H:%M:%SZ),$(cat $OUT/vcpus 2>/dev/null),$busy,$(cut -d' ' -f1 /proc/loadavg),$used,$avail,$disk,$cont" >> "$OUT/sys.csv"
    if [ -f "$OUT/step.pgid" ] && { [ "$(echo "$avail < 8" | bc -l)" = 1 ] || [ "$disk" -gt 92 ]; }; then
      echo "guard: RAM available ${avail} GB, disk ${disk}%" > "$OUT/guard"; say "LT_GUARD ram_avail=${avail}GB disk=${disk}%"
      kill -TERM -"$(cat $OUT/step.pgid)" 2>/dev/null; docker ps -q | xargs -r docker rm -f > /dev/null 2>&1
    fi
    n=$((n + 1)); [ $((n % 20)) = 0 ] && say "LT_HB vcpus=$(cat $OUT/vcpus 2>/dev/null) busy=$busy ram_used=${used}GB avail=${avail}GB disk=${disk}% containers=$cont"
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null; [ -n "${SERVE_PID:-}" ] && kill -TERM -$SERVE_PID 2>/dev/null; restore_cpus' EXIT

step() {  # $1 = cap seconds, the rest = command: own process group so the guard or the cap can kill all of it
  local cap=$1; shift
  rm -f "$OUT/guard"
  setsid "$@" & local p=$!
  echo $p > "$OUT/step.pgid"
  local t=0
  while kill -0 $p 2>/dev/null; do
    sleep 5; t=$((t + 5))
    if [ $t -ge $cap ]; then
      echo "cap ${cap}s" > "$OUT/guard"; kill -TERM -$p 2>/dev/null; sleep 15; kill -KILL -$p 2>/dev/null
      docker ps -q | xargs -r docker rm -f > /dev/null 2>&1
    fi
  done
  wait $p 2>/dev/null; rm -f "$OUT/step.pgid"
}

gold_rung() {  # $1 = rung dir, $2 = copies: each copy = the 25 Kaggle tasks (5 shards x 5) + the 25 outside (5 x 5)
  local d=$1 c=$2 o=($OUTS)
  for k in $(seq 1 $c); do
    SHARDS=5 PAR=5 bash kits/swe-agent/check/gold_run.sh $d/kag_$k $KAG > $d/kag_$k.log 2>&1 &
    for g in 0 1 2 3 4; do
      GOLD_RUNS=1 NO_EMPTY=1 PAR=5 envs/harness/bin/python -I kits/swe-agent/outside/gold_check.py $TJ $d/out_${k}_$g \
        ${o[@]:$((g * 5)):5} > $d/out_${k}_$g.log 2>&1 &
    done
  done
  wait
}
export -f gold_rung

if [ "$PHASE" = pull ] || [ "$PHASE" = all ]; then
  imgs=$(python3 -c "import json; print('\n'.join(r['docker_image'] for r in map(json.loads, open('$TJ')) if r.get('docker_image')))")
  T0=$(date +%s); say "LT_PULL_START images=$(echo "$imgs" | wc -l)"
  echo "$imgs" | xargs -P 8 -n 1 docker pull -q > "$OUT/pull.log" 2>&1
  gb=$(echo "$imgs" | xargs docker image inspect --format '{{.Size}}' 2>/dev/null | awk '{s += $1} END {printf "%.1f", s / 1e9}')
  say "LT_PULL_DONE seconds=$(( $(date +%s) - T0 )) images_ok=$(echo "$imgs" | xargs docker image inspect --format x 2>/dev/null | wc -l) unpacked_gb=$gb"
fi

if [ "$PHASE" = gold ] || [ "$PHASE" = all ]; then
  set_cpus $NALL
  say "LT_WARMUP"; mkdir -p $OUT/gold_warmup; step 2400 bash -c 'gold_rung "$0" 1' $OUT/gold_warmup
  for V in $NALL 128 64 32; do
    [ $V -gt $NALL ] && continue
    set_cpus $V; prev=0; base=""
    for K in 50 100 200 300 400 600; do
      d=$OUT/gold_v${V}_k$K; rm -rf $d; mkdir -p $d
      T0=$(date +%s); say "LT_GOLD_START v=$V k=$K"
      step 2400 bash -c 'gold_rung "$0" "$1"' $d $((K / 50))
      echo "$T0 $(date +%s) $V $K $(cat $OUT/guard 2>/dev/null)" > $d/window.txt
      read -r tpm ok n ram disk <<< "$($SUMMARY rung $d $T0 $(date +%s))"
      say "LT_GOLD_DONE v=$V k=$K seconds=$(( $(date +%s) - T0 )) tasks_per_min=$tpm resolved=$ok/$n ram_max=${ram}% disk_max=${disk}%"
      [ -z "$base" ] && base=$(echo "scale=3; $ok / ($n + 0.001)" | bc -l)
      wall=""
      [ -f $OUT/guard ] && wall="$(cat $OUT/guard)"
      [ -z "$wall" ] && [ "$(echo "$tpm < $prev" | bc -l)" = 1 ] && wall="throughput fell ($prev -> $tpm tasks/min)"
      [ -z "$wall" ] && [ "$(echo "$ok / ($n + 0.001) < $base - 0.10" | bc -l)" = 1 ] && wall="resolved fell to $ok/$n"
      [ -z "$wall" ] && [ "$(echo "$ram > 85 || $disk > 85" | bc -l)" = 1 ] && wall="RAM ${ram}% / disk ${disk}%"
      docker ps -aq | xargs -r docker rm -f > /dev/null 2>&1
      if [ -n "$wall" ]; then say "LT_WALL v=$V k=$K $wall"; break; fi
      prev=$tpm
    done
  done
  set_cpus $NALL
fi

if [ "$PHASE" = rollout ] || [ "$PHASE" = all ]; then
  say "LT_SERVE_START"
  export MODEL_DIR=$PWD/data/external/models/gemma-4-e2b-it-qat-w4a16-ct   # the server and the runner must name the same path
  CUDA_VISIBLE_DEVICES=0 MAX_NUM_SEQS=600 SPEC="" setsid bash kits/swe-agent/serve/serve_fast.sh agents/rl_start_e2b_zero \
    > runs/logs/lt_serve.log 2>&1 &
  SERVE_PID=$!
  for i in $(seq 1 90); do curl -s -m 3 127.0.0.1:8000/v1/models > /dev/null && break; sleep 10; done
  curl -s -m 5 127.0.0.1:8000/v1/models > /dev/null || { say "LT_NO_SERVER"; tail -5 runs/logs/lt_serve.log | cut -c1-200; exit 3; }
  say "LT_SERVE_UP"
  export LEDGER=$OUT/ledger.jsonl TASKS_JSONL=$TJ \
    LOG_PROXY_TITO=1 ROLLOUT_TAG=1 SAMPLE_TAG=p RUN_LABEL=loadtest
  for spec in "$NALL 4" "$NALL 8" "$NALL 12" "64 4" "64 8"; do
    set -- $spec; V=$1; N=$2; K=$((50 * N)); P=lt_r_v${V}_k$K
    set_cpus $V
    if [ $K = 600 ]; then  # 600 at once only if 400 at once peaked under 55% RAM (x1.5 stays under ~85%)
      ram=$($SUMMARY ram $(awk -v p=lt_r_v${NALL}_k400 '$1 == p {print $2, $3}' $OUT/rollouts.txt))
      if [ "$(echo "${ram:-100} > 55" | bc -l)" = 1 ]; then say "LT_SKIP $P: 400 at once peaked at ${ram:-?}% RAM"; continue; fi
    fi
    T0=$(date +%s); say "LT_ROLLOUT_START $P tries=$K at_once=$K"
    step 4500 bash kits/swe-agent/experiments/hist_remote.sh agents/rl_start_e2b_zero $P $IDS $N $K 8000 8001
    docker ps -aq | xargs -r docker rm -f > /dev/null 2>&1
    echo "$P $T0 $(date +%s) $V $K" >> $OUT/rollouts.txt
    say "LT_ROLLOUT_DONE $P seconds=$(( $(date +%s) - T0 )) rows=$(grep -c "\"run_id\": \"${P}_" $LEDGER) $(cat $OUT/guard 2>/dev/null)"
  done
fi
say "LT_DONE"
