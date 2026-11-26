#!/usr/bin/env bash
# test_v4 under the Kaggle clock for one agent + model on a rented GPU box, sandboxes on the run's Docker VM
# (docs/opd.md, 2026-11-15: the 31B teacher with the run's prompt, before OPD run 2). A vLLM server for the agent
# (serve_fast.sh, plain decoding) on the given GPUs, then kits/swe-agent/remote/box_eval.py, then stop.
# Several can run at once on different GPUs and ports (the capture proxy takes port+1: keep ports 10 apart).
#
# WHERE=dock (default; the Kaggle lane must use it): box_eval runs ON the Docker VM, the server reaches it through a
#   reverse ssh tunnel at the same port. The Kaggle sandbox bind-mounts the harness's data/sandbox/setup.py and
#   data/wheels: driven from the box through a remote DOCKER_HOST those paths resolve on the VM, so the repaired
#   environment never installed (2026-11-15: 67 of 76 31B tries "No module named 'anyio'", pytest exit 2, 1 solved).
#   Same design as kits/swe-agent/remote/dock_kaggle.sh, plus the clock and task-list settings passed to the VM.
#   The VM needs the code (push_code.sh docker), data/outside/test_v4, data/snapshots and the REMOTE_SERVE hist.sh.
# WHERE=box: box_eval on the box, Docker through NTUN ssh tunnels behind tcp_balance.py (the outside lane only).
# WHERE=local: box_eval on this machine against its own Docker (user, 2026-11-26: the e4b_c420_maxrl test_v5
#   re-run on the local 5090 + local Docker). Same command dock mode starts on the VM; DOCKER_DF_PATH (default
#   /home/vaibhav/data) is a path on the disk that holds the images. Needs the gemma-tarpit network, the sandbox hook
#   (kits/swe-agent/sandbox/build_hook.py) and swebench-sandbox-local:latest here.
#
# usage (repo root, on the box): bash training/verl_ext/env/clock_eval.sh <agent_dir> <model_dir> <name> <gpus> <port> [dport]
#   gpus: "1" or "1,2" (with MODEL_EXTRA=--tensor-parallel-size=2). env: LANES (default kaggle), CONC (default 16),
#   DOCK (default gm-dock), KAGGLE_IDS (a task list), KAGGLE_CLOCK / KAGGLE_CLOCK_SPEED (kits/swe-agent/run/kaggle_clock.py,
#   e.g. KAGGLE_CLOCK=l4x4_e4b_nolora KAGGLE_CLOCK_SPEED=0.88 counts a teacher at the E4B student's speed).
#   EXPECT (required): trained | zero | base - what the eval claims to measure. training/verl_ext/env/adapter_guard.py
#   checks it three times (adapter weights before the server, the server's model list, every captured request after)
#   and fails the eval on any mismatch: a zero-init LoRA is the base model, so "an adapter is loaded" is not enough.
#   TEST: the test set, a folder of data/outside (default test_v4 through box_eval.py; any other, e.g. TEST=test_v5,
#   through training/verl_ext/env/test_eval.py, which runs box_eval.py on that set's files).
#   To eval a training checkpoint: an agent folder whose adapters/main_lora holds that checkpoint, EXPECT=trained.
# -> runs/rl/<name>/eval_p0000/eval.json (copied back from the VM in dock mode) and a CLOCK_EVAL done line.
set -uo pipefail
AGENT=$1; MODEL=$2; NAME=$3; GPUS=$4; PORT=$5; DPORT=${6:-0}
cd "$(dirname "$0")/../../.."
GUARD="python3 -I training/verl_ext/env/adapter_guard.py"
$GUARD files "$AGENT" "${EXPECT:-unset}" || exit 1
[ "$EXPECT" = base ] && export ENABLE_LORA=0
WHERE=${WHERE:-dock}; DOCK=${DOCK:-gm-dock}; NTUN=${NTUN:-8}
export CONC=${CONC:-16} LANES=${LANES:-kaggle} OUTSIDE_NO_GRAPH=1
EVALPY=kits/swe-agent/remote/box_eval.py
[ "${TEST:-test_v4}" = test_v4 ] || { export TEST; EVALPY=training/verl_ext/env/test_eval.py; }
mkdir -p runs/logs
say() { echo "CLOCK_EVAL $(date -u +%FT%H:%MZ) $*"; }
R() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$DOCK" "$@"; }

TUN=; SRV=
cleanup() {
  [ -n "$SRV" ] && { kill -TERM -- -"$SRV" 2>/dev/null; sleep 10; kill -KILL -- -"$SRV" 2>/dev/null; }
  [ -n "$TUN" ] && kill -TERM -- -"$TUN" 2>/dev/null
}
trap cleanup EXIT
trap 'exit 143' TERM INT

if [ "$WHERE" = box ]; then
  [ "$DPORT" -gt 0 ] || { say "WHERE=box needs a tunnel port"; exit 1; }
  setsid bash -c '
    for i in $(seq 1 '"$NTUN"'); do
      ( while :; do
          ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
            -L 127.0.0.1:$(('"$DPORT"' + i)):/var/run/docker.sock '"$DOCK"'
          echo "CLOCK_EVAL tunnel $i to '"$DOCK"' dropped; reopening"; sleep 3
        done ) &
    done
    exec python3 -I kits/swe-agent/remote/tcp_balance.py '"$DPORT"' $(seq '"$((DPORT + 1))"' '"$((DPORT + NTUN))"')' &
  TUN=$!
  sleep 8
  DOCKER_HOST=tcp://127.0.0.1:$DPORT docker info >/dev/null 2>&1 || { say "Docker on $DOCK not reachable"; exit 1; }
fi

# another session's server or ssh forward on the port would answer the checks below in our server's place
(exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && { say "port $PORT is already in use on this machine; pass a free port"; exit 1; }
# A base-model run names the model by the harness's own path to it (Path(MODEL_DIR).resolve()), which on the VM is
# /root/gm/<model>, not this machine's path: the server answers to both names (2026-11-16: the first test_v5 run
# lost 127 tries to NotFoundError). An adapter run names the adapter and needs nothing.
VMODEL=
if [ "$WHERE" = dock ] && [ "$EXPECT" = base ]; then
  case $MODEL in /*) VMODEL=$MODEL ;; *) VMODEL=/root/gm/$MODEL ;; esac
  export MODEL_EXTRA="${MODEL_EXTRA:-} --served-model-name $(realpath "$MODEL") $VMODEL"
fi
say "server: $AGENT on $MODEL, GPUs $GPUS, port $PORT"
CUDA_VISIBLE_DEVICES=$GPUS SERVE_PORT=$PORT MAX_NUM_SEQS=$CONC SPEC= MODEL_DIR=$MODEL \
  setsid bash kits/swe-agent/serve/serve_fast.sh "$AGENT" > "runs/logs/serve_$NAME.log" 2>&1 < /dev/null &
SRV=$!
up=0
for _ in $(seq 180); do curl -s -m 2 "127.0.0.1:$PORT/v1/models" >/dev/null && { up=1; break; }
  kill -0 "$SRV" 2>/dev/null || break; sleep 5; done
[ "$up" = 1 ] || { say "server did not start (runs/logs/serve_$NAME.log)"; exit 1; }
$GUARD server "$AGENT" "$PORT" || exit 1
[ -z "$VMODEL" ] || curl -s -m 5 "127.0.0.1:$PORT/v1/models" | grep -qF "\"id\":\"$VMODEL\"" \
  || { say "the server does not answer to $VMODEL"; exit 1; }
AD=; [ -d "$AGENT/adapters/main_lora" ] && AD=$AGENT/adapters/main_lora

if [ "$WHERE" = local ]; then
  say "eval $NAME on local Docker, test ${TEST:-test_v4}, lanes $LANES, $CONC at once"
  rm -f "/tmp/$NAME.done"
  DOCKER_HOST=unix:///var/run/docker.sock DOCK=localhost SERVE_PORT=$PORT MODEL_DIR=$MODEL \
    DOCKER_DF_PATH=${DOCKER_DF_PATH:-/home/vaibhav/data} \
    envs/harness/bin/python tools/run_with_watchdog.py --log "runs/logs/$NAME.log" --marker "/tmp/$NAME.done" \
      --idle-seconds 14400 -- envs/harness/bin/python $EVALPY "$AGENT" "$MODEL" "$NAME" $AD
  rc=$?
  $GUARD capture "$AGENT" runs/rl_"$NAME"_*/requests.jsonl.gz || rc=1
  grep -aq EVAL_DONE "runs/logs/$NAME.log" || rc=1
  say "done exit $rc $(grep -ao 'EVAL_DONE.*' "runs/logs/$NAME.log" 2>/dev/null | tail -1 | cut -c1-300)"
  exit $rc
fi

if [ "$WHERE" = box ]; then
  say "eval $NAME on the box, lanes $LANES, $CONC at once"
  DOCKER_HOST=tcp://127.0.0.1:$DPORT DOCK=$DOCK SERVE_PORT=$PORT MODEL_DIR=$MODEL \
    uv run python $EVALPY "$AGENT" "$MODEL" "$NAME" $AD
  rc=$?
  $GUARD capture "$AGENT" runs/rl_"$NAME"_*/requests.jsonl.gz || rc=1
  say "done exit $rc $(grep -ao 'EVAL_DONE.*' "runs/logs/$NAME.log" 2>/dev/null | tail -1 | cut -c1-300)"
  exit $rc
fi

# dock mode: the agent folder (with its adapter) to the same path on the VM, then a reverse tunnel to the server
R "mkdir -p /root/gm/$AGENT" && rsync -a --delete -e "ssh -o BatchMode=yes" "$AGENT/" "$DOCK:/root/gm/$AGENT/" \
  || { say "copy of $AGENT to $DOCK failed"; exit 1; }
R "cd /root/gm && python3 -I training/verl_ext/env/adapter_guard.py files $AGENT $EXPECT" || exit 1
setsid bash -c 'while :; do
    ssh -N -C -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
      -R 127.0.0.1:'"$PORT"':127.0.0.1:'"$PORT"' '"$DOCK"'
    echo "CLOCK_EVAL reverse tunnel dropped; reopening"; sleep 5
  done' &
TUN=$!
up=0
for _ in $(seq 30); do R "curl -s -m 5 127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { up=1; break; }; sleep 10; done
[ "$up" = 1 ] || { say "$DOCK cannot reach the server through the reverse tunnel"; exit 1; }

say "eval $NAME on $DOCK, test ${TEST:-test_v4}, lanes $LANES, $CONC at once"
PASS="LANES='$LANES' CONC=$CONC OUTSIDE_NO_GRAPH=1 DOCKER_HOST=unix:///var/run/docker.sock DOCK=localhost SERVE_PORT=$PORT"
PASS="$PASS MODEL_DIR=$MODEL ${ENABLE_LORA:+ENABLE_LORA=$ENABLE_LORA} ${KAGGLE_IDS:+KAGGLE_IDS=$KAGGLE_IDS}"
PASS="$PASS ${KAGGLE_CLOCK:+KAGGLE_CLOCK=$KAGGLE_CLOCK} ${KAGGLE_CLOCK_SPEED:+KAGGLE_CLOCK_SPEED=$KAGGLE_CLOCK_SPEED}"
PASS="$PASS ${KAGGLE_CLOCK_CAP_S:+KAGGLE_CLOCK_CAP_S=$KAGGLE_CLOCK_CAP_S}"   # cap in Kaggle-s (kaggle_clock.py default 330)
PASS="$PASS ${KAGGLE_CALL_STOP:+KAGGLE_CALL_STOP=$KAGGLE_CALL_STOP}"   # 1 = the tool-call budget ends the try (kaggle_clock.py)
# CHUNK_GB: outside images per chunk (box_eval.py). With every image already on the VM, a large value runs one chunk.
PASS="$PASS ${CHUNK_GB:+CHUNK_GB=$CHUNK_GB} ${TEST:+TEST=$TEST}"
R "cd /root/gm && mkdir -p runs/logs && rm -f /tmp/$NAME.done && $PASS setsid -f nohup envs/harness/bin/python \
  tools/run_with_watchdog.py --log runs/logs/$NAME.log --marker /tmp/$NAME.done --idle-seconds 14400 -- \
  envs/harness/bin/python $EVALPY $AGENT $MODEL $NAME $AD > /dev/null 2>&1 < /dev/null" \
  || { say "could not start the eval on $DOCK"; exit 1; }
until R "test -f /tmp/$NAME.done" 2>/dev/null; do sleep 60; done

rc=0
R "cd /root/gm && python3 -I training/verl_ext/env/adapter_guard.py capture $AGENT runs/rl_${NAME}_*/requests.jsonl.gz" || rc=1
R "grep -aq EVAL_DONE /root/gm/runs/logs/$NAME.log" || rc=1
mkdir -p "runs/rl/$NAME/eval_p0000"
rsync -a -e "ssh -o BatchMode=yes" "$DOCK:/root/gm/runs/rl/$NAME/ledger.jsonl" "runs/rl/$NAME/" || say "copy ledger failed"
rsync -a -e "ssh -o BatchMode=yes" "$DOCK:/root/gm/runs/rl/$NAME/eval_p0000/eval.json" "runs/rl/$NAME/eval_p0000/" || say "no eval.json"
rsync -a -e "ssh -o BatchMode=yes" "$DOCK:/root/gm/runs/logs/$NAME.log" runs/logs/ || say "copy log failed"
say "done exit $rc $(grep -ao 'EVAL_DONE.*' "runs/logs/$NAME.log" 2>/dev/null | tail -1 | cut -c1-300)"
exit $rc
