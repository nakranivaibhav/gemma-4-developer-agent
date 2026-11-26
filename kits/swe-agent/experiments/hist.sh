#!/usr/bin/env bash
# Per-task pass-count histogram: N independent samples of one agent over a task list, all running side by side
# against ONE model server so the GPU stays fed (no per-run tail). Each sample is its own run_tasks process with
# its own run id <prefix>_s<k> and CONCURRENCY = TOTAL / N. ADK does not forward a seed to the server, so the
# samples are independent random draws at the agent's temperature.
# usage: bash kits/swe-agent/experiments/hist.sh <agent_dir> <prefix> <task_list> [N=8] [TOTAL=128]
# env: MODEL_DIR, SPEC ("" = plain decoding, unset = ngram), GPU_UTIL. Launch it detached under the watchdog.
#      SERVE_PORT (default 8000; the capture proxy listens on SERVE_PORT+1), REMOTE_SERVE=1: the model server runs on a
#      rented box and an ssh tunnel brings it to 127.0.0.1:SERVE_PORT, so this script neither stops nor starts any local
#      vLLM (the local GPU may be someone else's). The remote server must be started with the same settings
#      (serve_fast.sh, same MODEL_DIR / SPEC / MAX_NUM_SEQS=TOTAL / agent at the same path).
#      SERVE_AGENT (default AGENT): agent folder whose adapters the server loads, so a base arm can run on the
#      same server as its adapter arm. SAMPLE_TAG (default s: run ids <prefix>_s1..sN), RUN_LABEL (put first in every row's note, e.g. prompt=lean_v1).
set -u
cd "$(dirname "$0")/../../.."
AGENT=$1; PREFIX=$2; TASKS=$3; N=${4:-8}; TOTAL=${5:-128}
PER=$(( TOTAL / N ))
SP_=${SERVE_PORT:-8000}; PP_=$((SP_ + 1))
if [ "${REMOTE_SERVE:-0}" = 1 ]; then
  trap 'kill $PXPID $CPU_PID 2>/dev/null' EXIT
  curl -s -m 5 127.0.0.1:$SP_/v1/models >/dev/null || { echo "REMOTE_SERVER_DOWN no server at 127.0.0.1:$SP_ (tunnel up?)"; exit 2; }
  echo "REMOTE_SERVE server at 127.0.0.1:$SP_"
else
# stop any leftover server first (a stranded one hijacks port 8000)
sp=$(ps -eo pid,args | grep '[v]llm.entrypoints' | awk '{print $1}')
[ -n "$sp" ] && { echo "CLEAN stopping vLLM $sp"; kill -INT $sp; for i in $(seq 60); do ps -p $sp >/dev/null 2>&1 || break; sleep 2; done; }
MAX_NUM_SEQS=$TOTAL setsid nohup bash kits/swe-agent/serve/serve_fast.sh "${SERVE_AGENT:-$AGENT}" > "runs/logs/serve_${PREFIX}.log" 2>&1 < /dev/null &
SPID=$!
trap 'kill -INT $(ps -eo pid,args | grep "[v]llm.entrypoints" | awk "{print \$1}") 2>/dev/null; kill $PXPID $CPU_PID 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -s -m 2 127.0.0.1:$SP_/v1/models >/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "SERVER_DIED see runs/logs/serve_${PREFIX}.log"; exit 2; }; sleep 5; done
curl -s -m 2 127.0.0.1:$SP_/v1/models >/dev/null || { echo "SERVER_FAILED"; exit 2; }
fi
grep -E 'Maximum concurrency' "runs/logs/serve_${PREFIX}.log" | cut -c40-160
echo "server up $(date -u +%H:%MZ), $N samples x $(envs/harness/bin/python -I kits/swe-agent/run/manifest.py ids "$TASKS" | wc -l) tasks, $PER at once each"
OUT0=runs/${PREFIX}; mkdir -p "$OUT0"
curl -s localhost:$SP_/metrics > "$OUT0/metrics_before.txt"
# one capture proxy for all samples (full request/response pairs for training)
LOG_PROXY_FULL="$OUT0/requests.jsonl.gz" envs/harness/bin/python -I kits/swe-agent/experiments/log_proxy.py "$OUT0/proxy_settings.jsonl" $PP_ $SP_ > "$OUT0/proxy.log" 2>&1 &
PXPID=$!
for i in $(seq 1 20); do curl -s -m 2 127.0.0.1:$PP_/v1/models >/dev/null && break; sleep 1; done
PORT=$PP_; curl -s -m 2 127.0.0.1:$PP_/v1/models >/dev/null || { echo "PROXY_FAILED, running direct"; PORT=$SP_; }
# 2026-11-13: jobs sharing one SERVE_PORT found the FIRST job's proxy answering on $PP_ (theirs had died on bind) and
# sent their traffic through it: their capture landed in the other job's file. Only use the port if OUR proxy is alive.
kill -0 $PXPID 2>/dev/null || { echo "PROXY_FAILED (port $PP_ taken: $(tail -1 "$OUT0/proxy.log" | cut -c1-80)), running direct"; PORT=$SP_; }
# system log every 30 s: CPU busy %, load, RAM GB, GPU util %, GPU MiB, containers
SYS=$OUT0/sys.csv; echo "utc,cpu_busy_pct,load1,mem_used_gb,gpu_util_pct,gpu_mem_mib,containers" > "$SYS"
( read -r _ a b c d e f g _ < /proc/stat; t0=$((a+b+c+d+e+f+g)); i0=$((d+e))
  while sleep 30; do read -r _ a b c d e f g _ < /proc/stat; t1=$((a+b+c+d+e+f+g)); i1=$((d+e))
    echo "$(date -u +%H:%M:%SZ),$(( 100 * ((t1-t0) - (i1-i0)) / (t1-t0) )),$(cut -d' ' -f1 /proc/loadavg),$(free -m | awk '/Mem:/{printf "%.1f", $3/1024}'),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '),$(timeout 10 docker ps -q | wc -l)" >> "$SYS"
    t0=$t1; i0=$i1; done ) &
CPU_PID=$!
PIDS=()
for k in $(seq 1 $N); do
  RUN=${PREFIX}_${SAMPLE_TAG:-s}$k; OUT=runs/$RUN; mkdir -p "$OUT"
  # the runner's heartbeat watches <run dir>/requests.jsonl.gz: point it at the shared capture
  ln -sfn "../${PREFIX}/requests.jsonl.gz" "$OUT/requests.jsonl.gz"
  echo "SAMPLE_START $RUN $(date -u +%H:%MZ)"  # a relaunch resumes: the runner skips tasks this run id already has
  MODEL_PORT=$PORT RUN_ID=$RUN EVAL_TIER=hist EVAL_NOTE="${RUN_LABEL:+$RUN_LABEL; }sample $k of $N: $AGENT on $TASKS, $PER at once ($TOTAL total)" CONCURRENCY=$PER \
    envs/harness/bin/python -I kits/swe-agent/run/run_tasks.py "$AGENT" "$OUT" $TASKS > "$OUT/run.log" 2>&1 &
  PIDS+=($!)
  sleep 20  # stagger the starts so 128 sandboxes do not all build in the same second
done
# relay every runner's heartbeat and results into this log, so the watchdog sees one live log
# (--pid: tail ends with this script; killing $TAILPID alone would stop only the last command of the pipe)
tail -q -F --pid=$$ runs/${PREFIX}_${SAMPLE_TAG:-s}*/run.log 2>/dev/null | grep --line-buffered -E '^(HEARTBEAT|ALL_DONE|Traceback)|^RESULT' | awk '{print substr($0, 1, 160); fflush()}' &  # awk+fflush, not cut: cut block-buffers into a file, so the watchdog saw silence for ~25 lines at a time
TAILPID=$!
RC=0; for p in "${PIDS[@]}"; do wait $p || RC=$?; done
kill $TAILPID 2>/dev/null
curl -s localhost:$SP_/metrics > "$OUT0/metrics_after.txt"
echo "HIST_DONE $PREFIX rc=$RC $(date -u +%H:%MZ)"
exit $RC
