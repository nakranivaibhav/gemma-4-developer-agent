#!/usr/bin/env bash
# The Kaggle lane of a test check, run ON the Docker host (ssh alias DOCK) instead of on the GPU box. Runs on the GPU
# box, after box_probe.sh has started the model server for the adapter at SERVE_PORT.
# Why: each Kaggle try copies its repo snapshot (~165 MB) into two containers. With the harness on the GPU box those
# copies crossed the box -> Docker host link; on 2026-11-15 that link fell to ~2 MB/s (300+ ms round trip, ~7% resent)
# and the copies starved the RL run's own Docker tunnels. With the harness on the Docker host the snapshots are local
# (data/snapshots there, from R2) and only the model's requests cross the link, through a compressed reverse tunnel.
#   1. the agent folder and the adapter go to the same paths on DOCK (rsync, rate-limited: the link is the run's too);
#   2. a reverse tunnel: DOCK's 127.0.0.1:SERVE_PORT -> this box's model server (reopens itself);
#   3. box_eval.py LANES=kaggle on DOCK, detached under its watchdog (an ssh drop does not end it); wait for its marker;
#   4. its results (ledger, eval.json, log) come back to the same paths here.
# The Docker host needs the code (push_code.sh docker), the test set's folder (data/outside/<TEST>) and the Kaggle
# snapshots in data/snapshots.
# usage (repo root, on the GPU box): bash kits/swe-agent/remote/dock_kaggle.sh <agent_dir> <adapter_dir> <model_dir> <name>
#   env KAGGLE_CLOCK_CAP_S (passed on when set; box_probe.sh sets it), DOCK (default gm-dock), SERVE_PORT (default 8200), CONC (default 32), KAGGLE_IDS (default: the 119 test tasks),
#   BWLIMIT (KB/s for the copy, default 500), TEST (default test_v4; any other set runs through
#   training/verl_ext/env/test_eval.py, as clock_eval.sh; box_probe.sh passes its own, default test_v5)
set -uo pipefail
AGENT=$1; AD=$2; MODEL=$3; NAME=$4
cd "$(dirname "$0")/../../.."
DOCK=${DOCK:-gm-dock}; PORT=${SERVE_PORT:-8200}; CONC=${CONC:-32}; BW=${BWLIMIT:-500}
TEST=${TEST:-test_v4}; EVALPY=kits/swe-agent/remote/box_eval.py
[ "$TEST" = test_v4 ] || EVALPY=training/verl_ext/env/test_eval.py
say() { echo "DOCK_KAGGLE $(date -u +%FT%H:%MZ) $*"; }
R() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$DOCK" "$@"; }
retry() { for _ in $(seq 10); do "$@" && return 0; sleep 30; done; return 1; }

say "copy $AGENT and $AD to $DOCK"
retry R "mkdir -p /root/gm/$(dirname "$AGENT") /root/gm/$(dirname "$AD")" || { say "FAILED: $DOCK not reachable"; exit 1; }
# the adapter crosses once: the agent folder's adapters/main_lora (publish.make_agent: the same files) is rebuilt there
retry rsync -a --delete --bwlimit="$BW" -e "ssh -o BatchMode=yes" "$AD/" "$DOCK:/root/gm/$AD/" || { say "FAILED: copy adapter"; exit 1; }
retry rsync -a --delete --exclude adapters -e "ssh -o BatchMode=yes" "$AGENT/" "$DOCK:/root/gm/$AGENT/" \
  || { say "FAILED: copy agent"; exit 1; }
retry R "cd /root/gm && rm -rf $AGENT/adapters && mkdir -p $AGENT/adapters/main_lora && \
  cp $(cd "$AGENT/adapters/main_lora" && printf "$AD/%s " *) $AGENT/adapters/main_lora/ && \
  cmp $AD/adapter_model.safetensors $AGENT/adapters/main_lora/adapter_model.safetensors" \
  || { say "FAILED: agent adapter on $DOCK"; exit 1; }

setsid bash -c 'while :; do
    ssh -N -C -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
      -R 127.0.0.1:'"$PORT"':127.0.0.1:'"$PORT"' '"$DOCK"'
    echo "DOCK_KAGGLE $(date -u +%FT%H:%MZ) reverse tunnel dropped; reopening"; sleep 5
  done' &
TUN=$!
trap 'kill -TERM -- -"$TUN" 2>/dev/null' EXIT
trap 'exit 143' TERM INT
up=0
for _ in $(seq 30); do R "curl -s -m 5 127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { up=1; break; }; sleep 10; done
[ "$up" = 1 ] || { say "FAILED: $DOCK cannot reach the model server through the reverse tunnel"; exit 1; }
say "reverse tunnel up; eval $NAME on $DOCK"

# a relaunch of the test loop while an eval of this name still runs there: wait for that one (a second would share its
# run ids and ledger)
if R "ps -eo args | grep -q '[_]eval.py .* $NAME '" 2>/dev/null; then
  say "an eval of $NAME already runs on $DOCK: waiting for it"
else
retry R "cd /root/gm && mkdir -p runs/logs && rm -f /tmp/$NAME.done && \
  TEST=$TEST LANES=kaggle CONC=$CONC OUTSIDE_NO_GRAPH=1 DOCKER_HOST=unix:///var/run/docker.sock DOCK=localhost SERVE_PORT=$PORT \
  MODEL_DIR=$MODEL ${KAGGLE_IDS:+KAGGLE_IDS=$KAGGLE_IDS} ${KAGGLE_CLOCK_CAP_S:+KAGGLE_CLOCK_CAP_S=$KAGGLE_CLOCK_CAP_S} setsid -f nohup envs/harness/bin/python tools/run_with_watchdog.py \
  --log runs/logs/$NAME.log --marker /tmp/$NAME.done --idle-seconds 14400 -- \
  envs/harness/bin/python $EVALPY $AGENT $MODEL $NAME $AD > /dev/null 2>&1 < /dev/null" \
  || { say "FAILED: could not start the eval on $DOCK"; exit 1; }
fi
until R "test -f /tmp/$NAME.done" 2>/dev/null; do sleep 120; done

say "eval ended; copy results back"
mkdir -p "runs/rl/$NAME/eval_p0000" runs/logs
retry rsync -a -e "ssh -o BatchMode=yes" "$DOCK:/root/gm/runs/rl/$NAME/ledger.jsonl" "runs/rl/$NAME/" || say "copy ledger failed"
retry rsync -a -e "ssh -o BatchMode=yes" "$DOCK:/root/gm/runs/rl/$NAME/eval_p0000/eval.json" "runs/rl/$NAME/eval_p0000/" \
  || say "no eval.json"
retry rsync -a -e "ssh -o BatchMode=yes" "$DOCK:/root/gm/runs/logs/$NAME.log" runs/logs/ || say "copy log failed"
say "done $(grep -ao 'EVAL_DONE.*' "runs/logs/$NAME.log" 2>/dev/null | tail -1 | cut -c1-300)"
grep -aq EVAL_DONE "runs/logs/$NAME.log" 2>/dev/null
