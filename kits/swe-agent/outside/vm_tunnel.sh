#!/usr/bin/env bash
# Keep the SSH-tunnelled Docker socket to a sandbox VM up (2026-10-29, for RL runs whose test check needs revideo
# hours after the start). Every 30 s asks Docker through the socket; when it stops answering, restarts ssh.
# Run it as its OWN systemd unit: a tunnel started inside a job's unit dies with that unit's cgroup.
# Start it only after any other tunnel on the same socket has ended (an ssh that exits unlinks the socket path).
# usage: bash kits/swe-agent/outside/vm_tunnel.sh [host=revideo]        stop: systemctl --user stop <its unit>
set -u
HOST=${1:-revideo}; SOCK=/home/vaibhav/data/${HOST}-docker.sock
pid=""
while true; do
  if ! DOCKER_HOST=unix://$SOCK timeout 20 docker info > /dev/null 2>&1; then
    [ -n "$pid" ] && kill "$pid" 2>/dev/null
    ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 \
      -o StreamLocalBindUnlink=yes -L "$SOCK":/var/run/docker.sock "$HOST" > /dev/null 2>&1 < /dev/null &
    pid=$!
    echo "TUNNEL (re)started ssh pid $pid $(date -u +%H:%MZ)"
    sleep 10
  fi
  sleep 30
done
