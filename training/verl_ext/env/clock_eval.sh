#!/usr/bin/env bash
# test_v4 under the Kaggle clock for one agent + model, on ONE GPU of a rented box, sandboxes on the run's Docker VM
# (docs/opd.md, 2026-11-15: the 31B teacher with the run's prompt, before OPD run 2). A one-shot version of
# kits/swe-agent/remote/box_probe.sh's test step: Docker through NTUN self-reopening ssh tunnels behind tcp_balance.py,
# a vLLM server for the agent (serve_fast.sh, plain decoding), then kits/swe-agent/remote/box_eval.py, then stop.
# Several can run at once on different GPUs, ports and tunnel ports.
# usage (repo root, on the box): bash training/verl_ext/env/clock_eval.sh <agent_dir> <model_dir> <name> <gpu> <port> <dport>
#   env LANES (default "outside"), CONC (default 16), DOCK (default gm-dock), NTUN (default 8); ENABLE_LORA=0 for an
#   agent with no adapter; KAGGLE_CLOCK / KAGGLE_CLOCK_SPEED (kits/swe-agent/run/kaggle_clock.py) pass through, e.g.
#   KAGGLE_CLOCK=l4x4_e4b_nolora KAGGLE_CLOCK_SPEED=0.88 to count a teacher at the E4B student's speed.
#   EXPECT (required): trained | zero | base - what the eval claims to measure. training/verl_ext/env/adapter_guard.py
#   checks it three times (adapter weights before the server, the server's model list, every captured request after)
#   and fails the eval on any mismatch: a zero-init LoRA is the base model, so "an adapter is loaded" is not enough.
#   To eval a training checkpoint: an agent folder whose adapters/main_lora holds that checkpoint, EXPECT=trained.
# -> runs/rl/<name>/eval_p0000/eval.json and a CLOCK_EVAL done line.
set -uo pipefail
AGENT=$1; MODEL=$2; NAME=$3; GPU=$4; PORT=$5; DPORT=$6
cd "$(dirname "$0")/../../.."
GUARD="python3 -I training/verl_ext/env/adapter_guard.py"
$GUARD files "$AGENT" "${EXPECT:-unset}" || exit 1
[ "$EXPECT" = base ] && export ENABLE_LORA=0
DOCK=${DOCK:-gm-dock}; NTUN=${NTUN:-8}; DH=tcp://127.0.0.1:$DPORT
export CONC=${CONC:-16} LANES=${LANES:-outside} OUTSIDE_NO_GRAPH=1
mkdir -p runs/logs
say() { echo "CLOCK_EVAL $(date -u +%FT%H:%MZ) $*"; }

setsid bash -c '
  for i in $(seq 1 '"$NTUN"'); do
    ( while :; do
        ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
          -L 127.0.0.1:$(('"$DPORT"' + i)):/var/run/docker.sock '"$DOCK"'
        echo "CLOCK_EVAL tunnel $i to '"$DOCK"' dropped; reopening"; sleep 3
      done ) &
  done
  exec python3 -I kits/swe-agent/remote/tcp_balance.py '"$DPORT"' $(seq '"$((DPORT + 1))"' '"$((DPORT + NTUN))"')' &
TUN=$!; SRV=
cleanup() {
  [ -n "$SRV" ] && { kill -TERM -- -"$SRV" 2>/dev/null; sleep 10; kill -KILL -- -"$SRV" 2>/dev/null; }
  kill -TERM -- -"$TUN" 2>/dev/null
}
trap cleanup EXIT
trap 'exit 143' TERM INT
sleep 8
DOCKER_HOST=$DH docker info >/dev/null 2>&1 || { say "Docker on $DOCK not reachable through the tunnels"; exit 1; }

say "server: $AGENT on $MODEL, GPU $GPU, port $PORT"
CUDA_VISIBLE_DEVICES=$GPU SERVE_PORT=$PORT MAX_NUM_SEQS=$CONC SPEC= MODEL_DIR=$MODEL \
  setsid bash kits/swe-agent/serve/serve_fast.sh "$AGENT" > "runs/logs/serve_$NAME.log" 2>&1 < /dev/null &
SRV=$!
up=0
for _ in $(seq 180); do curl -s -m 2 "127.0.0.1:$PORT/v1/models" >/dev/null && { up=1; break; }
  kill -0 "$SRV" 2>/dev/null || break; sleep 5; done
[ "$up" = 1 ] || { say "server did not start (runs/logs/serve_$NAME.log)"; exit 1; }
$GUARD server "$AGENT" "$PORT" || exit 1

say "eval $NAME, lanes $LANES, $CONC at once"
AD=; [ -d "$AGENT/adapters/main_lora" ] && AD=$AGENT/adapters/main_lora
DOCKER_HOST=$DH DOCK=$DOCK SERVE_PORT=$PORT MODEL_DIR=$MODEL \
  uv run python kits/swe-agent/remote/box_eval.py "$AGENT" "$MODEL" "$NAME" $AD
rc=$?
$GUARD capture "$AGENT" runs/rl_"$NAME"_*/requests.jsonl.gz || rc=1
say "done exit $rc $(grep -ao 'EVAL_DONE.*' "runs/logs/$NAME.log" 2>/dev/null | tail -1 | cut -c1-300)"
exit $rc
