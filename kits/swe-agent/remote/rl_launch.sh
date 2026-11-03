#!/usr/bin/env bash
# Runs ON the RL box (from /root/gm, after rl_vm_setup.sh): start one RL run detached under the watchdog.
# usage: bash kits/swe-agent/remote/rl_launch.sh <config.yaml> <run name>   -> log runs/logs/<name>.log, marker runs/<name>.done
set -euo pipefail
cd "$(dirname "$0")/../../.."
CFG=$1; NAME=$2
export PATH=$HOME/.local/bin:$PATH
mkdir -p runs/logs data/outside; touch data/outside/screen_rl_promoted.ids
# 2026-11-02: a stopped run's capture proxy kept port 8001; the next run's proxy could not bind, its calls were logged
# into the old run's file and its batch phase found no capture. Refuse to start while the ports are taken.
for port in 8000 8001; do
  if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then
    echo "RL_LAUNCH_REFUSED port $port is in use (a stopped run's vLLM or capture proxy?): ps -eo pid,args | grep -E 'log_proxy|vllm'"; exit 1
  fi
done
rm -f "runs/$NAME.done"
setsid nohup uv run tools/run_with_watchdog.py --log "runs/logs/$NAME.log" --marker "runs/$NAME.done" --idle-seconds 1800 \
  -- uv run python -m training.rl.loop --config "$CFG" > /dev/null 2>&1 < /dev/null &
echo "LAUNCHED $NAME ($CFG) log runs/logs/$NAME.log marker runs/$NAME.done"
