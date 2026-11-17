#!/usr/bin/env bash
# Test checks during an RL run, ON the rented GPU box, on the one GPU the run leaves free (user, 2026-11-14: the home
# GPU is not available; the 8-GPU box trains on 7 and tests on the 8th). For each step in STEPS:
#   - as soon as runs/rl/<exp>/global_step_<N>/actor is whole, export its LoRA (a loop of its own, every 60 s: the run
#     keeps only its newest 3 checkpoints, and a test takes longer than that); step 0 = the start agent's own adapter;
#   - one test at a time: a vLLM server for that adapter on the probe GPU (serve_fast.sh, plain decoding as the evals),
#     then the test set's two lanes (env TEST, default test_v5, docs/splits.md), then the server stops:
#       Kaggle lane  ON the Docker host (dock_kaggle.sh: the repo snapshots stay there, only model requests cross the
#                    link; 2026-11-15 the box -> Docker host link fell to ~2 MB/s and the snapshot copies starved the
#                    run) -> runs/rl/<test>_<exp>_s<NNNN>k/, marker <adapter>.kaggle_done; KAGGLE_ON_DOCK=0 runs it
#                    here instead (box_eval.py LANES=kaggle, into the outside lane's folder);
#       outside lane here (box_eval.py LANES=outside, images pulled on the Docker host) -> runs/rl/<test>_<exp>_s<NNNN>/,
#                    marker <adapter>.outside_done;
#     <adapter>.scored once both are done (a lane that failed twice: <adapter>.kaggle_failed, counted as done).
# Monitor only: no checkpoint is picked by these scores here. Ends after the last step in STEPS is scored, or when the
# run's marker exists and every exported adapter is scored.
# usage (repo root, on the box): bash kits/swe-agent/remote/box_probe.sh <exp> <agent_dir> <model_dir> <gpu> <steps...>
#   env DOCK (default gm-dock), SERVE_PORT (default 8200), CONC (default 32), RUN_MARKER (default /tmp/<exp>.done),
#       LANES (default "kaggle outside": the lanes each step gets), KAGGLE_ON_DOCK (default 1),
#       TEST (default test_v5; a folder of data/outside with the four files test_eval.py names. test_v4 runs
#       box_eval.py itself, as the runs before 2026-11-16 did)
#       KAGGLE_CLOCK_CAP_S (default 480: the cut of agents/rl_start_e4b_sft50 and of the RL run, 2026-11-17; the
#       harness's own default is 330)
set -uo pipefail
EXP=$1; AGENT=$2; MODEL=$3; GPU=$4; shift 4; STEPS="$*"
cd "$(dirname "$0")/../../.."
DOCK=${DOCK:-gm-dock}; PORT=${SERVE_PORT:-8200}; RUN_MARKER=${RUN_MARKER:-/tmp/$EXP.done}
WANT=" ${LANES:-kaggle outside} "; KDOCK=${KAGGLE_ON_DOCK:-1}; unset LANES
export TEST=${TEST:-test_v5}; EVALPY=training/verl_ext/env/test_eval.py
[ "$TEST" = test_v4 ] && EVALPY=kits/swe-agent/remote/box_eval.py
ls "data/outside/$TEST/${TEST}"_{kaggle,outside}.{ids,jsonl} > /dev/null || { echo "PROBE no test set $TEST here"; exit 2; }
done_k() { [ -f "$1.kaggle_done" ] || [ -f "$1.kaggle_failed" ] || [[ "$WANT" != *" kaggle "* ]]; }
done_o() { [ -f "$1.outside_done" ] || [[ "$WANT" != *" outside "* ]]; }
export KAGGLE_CLOCK_CAP_S=${KAGGLE_CLOCK_CAP_S:-480}
export CONC=${CONC:-32} OUTSIDE_NO_GRAPH=1     # the agents here have no code-graph tools (outside.py stream_graph)
OUT=runs/rl/${EXP}_probe; mkdir -p "$OUT" runs/logs
say() { echo "PROBE $(date -u +%FT%H:%MZ) $*"; }
TUN=; SRV=
# Docker on the VM through NTUN ssh tunnels (local TCP ports DPORT+1..DPORT+NTUN) behind tcp_balance.py on DPORT.
# - several tunnels: the Kaggle lane copies each try's repo snapshot (~165 MB) into its containers twice, and one ssh
#   stream to the VM carried 6.5 MB/s, four 20.7 MB/s (2026-11-14): one tunnel made a Kaggle lane ~5 h;
# - each tunnel reopens itself: on 2026-11-14 the single tunnel dropped mid-test and every Kaggle try after it failed.
# The tunnels and the balancer are one process group (setsid), stopped on exit.
NTUN=${NTUN:-8}; DPORT=${DOCKER_PORT:-23750}; DH=tcp://127.0.0.1:$DPORT
tunnel() {
  if [ -z "$TUN" ] || ! kill -0 "$TUN" 2>/dev/null; then
    [ -n "$TUN" ] && kill -TERM -- -"$TUN" 2>/dev/null   # a balancer that died leaves its tunnels
    setsid bash -c '
      for i in $(seq 1 '"$NTUN"'); do
        ( while :; do
            ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
              -L 127.0.0.1:$(('"$DPORT"' + i)):/var/run/docker.sock '"$DOCK"'
            echo "PROBE $(date -u +%FT%H:%MZ) tunnel $i to '"$DOCK"' dropped; reopening"; sleep 3
          done ) &
      done
      exec python3 -I kits/swe-agent/remote/tcp_balance.py '"$DPORT"' $(seq '"$((DPORT + 1))"' '"$((DPORT + NTUN))"')' &
    TUN=$!; sleep 8
  fi
  DOCKER_HOST=$DH docker info >/dev/null 2>&1
}
stop_server() {
  [ -n "$SRV" ] || return 0
  kill -TERM -- -"$SRV" 2>/dev/null
  for _ in $(seq 30); do kill -0 -- -"$SRV" 2>/dev/null || break; sleep 2; done
  kill -KILL -- -"$SRV" 2>/dev/null; SRV=
}

ad_of() { printf '%s/adapter_s%04d' "$OUT" "$1"; }
export_new() {
  for n in $STEPS; do
    ad=$(ad_of "$n")
    [ -f "$ad/adapter_model.safetensors" ] && continue
    if [ "$n" = 0 ]; then
      mkdir -p "$ad" && cp "$AGENT/adapters/main_lora/"* "$ad/" && say "step 0 = the start adapter"
      continue
    fi
    actor=runs/rl/$EXP/global_step_$n/actor        # whole once verl's latest_checkpointed_iteration.txt reaches n
    [ -d "$actor" ] && [ "$(cat runs/rl/$EXP/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" -ge "$n" ] || continue
    say "export step $n"
    envs/verl/bin/python -m training.verl_ext.export "$actor" "$ad" --like "$AGENT/adapters/main_lora" \
      || { say "export step $n failed"; rm -rf "$ad"; }
  done
}

# the run keeps only its newest 3 checkpoints and a test takes longer than 3 steps: export in a loop of its own
( while :; do export_new; sleep 60; done ) > "$OUT/export.log" 2>&1 &
EXP_LOOP=$!
trap 'stop_server; kill $EXP_LOOP 2>/dev/null; [ -n "$TUN" ] && kill -TERM -- -"$TUN" 2>/dev/null; [ -n "${KJOB:-}" ] && pkill -TERM -P "$KJOB" 2>/dev/null' EXIT
trap 'exit 143' TERM INT                     # so a kill of this loop still runs the EXIT trap

while :; do
  next=
  for n in $STEPS; do
    ad=$(ad_of "$n")
    [ -f "$ad/adapter_model.safetensors" ] && [ ! -f "$ad.scored" ] && { next=$n; break; }
  done
  if [ -n "$next" ]; then
    ad=$(ad_of "$next"); NAME=${TEST}_${EXP}_s$(printf %04d "$next"); agent_dir=$OUT/agent_s$(printf %04d "$next")
    if ! tunnel; then say "Docker host $DOCK not reachable; retry in 5 min"; sleep 300; continue; fi
    rm -rf "$agent_dir"
    uv run python -I -c "import sys; sys.path.insert(0, '.'); from pathlib import Path; from training.rl import publish; \
publish.make_agent(Path('$AGENT').resolve(), Path('$ad').resolve(), Path('$agent_dir').resolve())" \
      || { say "agent for step $next failed"; sleep 300; continue; }
    say "server for step $next on GPU $GPU, port $PORT"
    CUDA_VISIBLE_DEVICES=$GPU SERVE_PORT=$PORT MAX_NUM_SEQS=$CONC SPEC= MODEL_DIR=$MODEL \
      setsid bash kits/swe-agent/serve/serve_fast.sh "$agent_dir" > "runs/logs/serve_$NAME.log" 2>&1 < /dev/null &
    SRV=$!
    up=0
    for _ in $(seq 180); do curl -s -m 2 "127.0.0.1:$PORT/v1/models" >/dev/null && { up=1; break; }
      kill -0 "$SRV" 2>/dev/null || break; sleep 5; done
    if [ "$up" != 1 ]; then say "server for step $next did not start (runs/logs/serve_$NAME.log)"; stop_server; sleep 300; continue; fi
    # quiet for long stretches (hist.sh logs per sample): 4 h idle limit
    here() {   # box_eval.py on this box, one lane
      DOCKER_HOST=$DH DOCK=$DOCK SERVE_PORT=$PORT MODEL_DIR=$MODEL LANES=$1 \
        uv run tools/run_with_watchdog.py --log "runs/logs/$NAME.log" --marker "/tmp/$NAME.done" --idle-seconds 14400 -- \
        uv run python $EVALPY "$agent_dir" "$MODEL" "$NAME" "$ad"
      say "eval step $next $1 lane exit $? $(grep -ao 'EVAL_DONE.*' "runs/logs/$NAME.log" | tail -1 | cut -c1-400)"
      grep -aq EVAL_DONE "runs/logs/$NAME.log"
    }
    kmark() {
      if [ "$1" = 0 ]; then touch "$ad.kaggle_done"
      elif [ -f "$ad.kaggle_tried" ]; then touch "$ad.kaggle_failed"; say "step $next Kaggle lane failed twice: skipped"
      else touch "$ad.kaggle_tried"; fi
    }
    KJOB=
    if ! done_k "$ad"; then
      if [ "$KDOCK" = 1 ]; then   # on the Docker host, side by side with the outside lane here (same model server)
        say "eval step $next Kaggle lane on $DOCK (${NAME}k, log runs/logs/${NAME}k.log)"
        rm -f "runs/logs/${NAME}k.log"
        ( DOCK=$DOCK SERVE_PORT=$PORT CONC=$CONC bash kits/swe-agent/remote/dock_kaggle.sh "$agent_dir" "$ad" "$MODEL" \
            "${NAME}k" >> "$OUT/dock_kaggle.log" 2>&1
          ok=$?; say "eval step $next Kaggle lane exit $ok $(grep -ao 'EVAL_DONE.*' "runs/logs/${NAME}k.log" 2>/dev/null | tail -1 | cut -c1-400)"
          kmark $ok ) &
        KJOB=$!
      else
        say "eval step $next Kaggle lane ($NAME, log runs/logs/$NAME.log)"; here kaggle; kmark $?
      fi
    fi
    if ! done_o "$ad"; then
      say "eval step $next outside lane ($NAME, log runs/logs/$NAME.log)"
      here outside && touch "$ad.outside_done"
    fi
    [ -n "$KJOB" ] && wait "$KJOB"
    stop_server
    done_k "$ad" && done_o "$ad" && touch "$ad.scored"
    continue
  fi
  last=${STEPS##* }
  [ -f "$(ad_of "$last").scored" ] && break
  [ -f "$RUN_MARKER" ] && { sleep 120; ls "$OUT"/adapter_s*/adapter_model.safetensors 2>/dev/null | while read -r f; do
      [ -f "$(dirname "$f").scored" ] || echo x; done | grep -q x || break; }
  sleep 60
done
say "all probes done"
touch "/tmp/${EXP}_probe.done"
