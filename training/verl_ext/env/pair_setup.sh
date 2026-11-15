#!/usr/bin/env bash
# Set up a rented GPU box and its Docker host together, from THIS machine: fast_setup.sh on the GPU box and the Docker
# role of dock_setup.sh on the host run at the same time, then the host lets the GPU box in (dock_setup.sh access).
# One after the other the two took 9 minutes on 2026-11-15; the GPU box alone is the longest job.
# usage: bash training/verl_ext/env/pair_setup.sh <gpu user@host> <gpu port> <dock user@host> <dock port>
#   env POOL, ROWS, AGENT, GRAPHS: passed to fast_setup.sh (see there); LOG: log path prefix (default runs/logs/pair)
set -uo pipefail
GPU=$1; GPORT=$2; DOCK=$3; DPORT=$4
cd "$(dirname "$0")/../../.."
LOG=${LOG:-runs/logs/pair}
say() { echo "PAIR $* $(date -u +%H:%M:%SZ)"; }
say "GPU box and Docker host at once (logs ${LOG}_gpu.log, ${LOG}_dock.log)"
LOG="${LOG}_gpu" bash training/verl_ext/env/fast_setup.sh "$GPU" "$GPORT" > "${LOG}_gpu.log" 2>&1 &
gpu=$!
bash kits/swe-agent/remote/dock_setup.sh "$DOCK" "$DPORT" "$GPU" "$GPORT" role > "${LOG}_dock.log" 2>&1 &
dock=$!
wait $dock || { say "FAILED: Docker host (${LOG}_dock.log)"; exit 1; }
say "Docker host ready"
wait $gpu || { say "FAILED: GPU box (${LOG}_gpu.log)"; exit 1; }
say "GPU box ready"
bash kits/swe-agent/remote/dock_setup.sh "$DOCK" "$DPORT" "$GPU" "$GPORT" access || { say "FAILED: access"; exit 1; }
say "PAIR_SETUP_DONE"
