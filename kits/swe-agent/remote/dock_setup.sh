#!/usr/bin/env bash
# Runs on YOUR machine: make a rented VM the Docker host of an RL run whose trainer, vLLM and harness sit on a rented
# GPU box (sandbox=vast_dock, ssh alias gm-dock on the GPU box). The VM must be a real VM (a Vast `vms_enabled` offer):
# Docker does not run inside a Vast container.
#   1. code + a .env.box with the R2 and Docker Hub keys (push_code.sh docker), then box_setup.sh docker on the VM:
#      Docker, the Docker Hub login (the login has no pull limit, anonymous pulls stop at 100 an hour), the sandbox
#      image, the offline gemma-tarpit network.
#   2. access: a throwaway key made on the GPU box, one line in the VM's authorized_keys limited to the GPU box's
#      outbound IP and to port forwarding, and the alias gm-dock in the GPU box's ~/.ssh/config.
#   3. check: the GPU box reaches the VM's Docker through an ssh socket forward, as the run will.
# Nothing to undo on the VM: it is destroyed after the run.
# usage: bash kits/swe-agent/remote/dock_setup.sh <dock user@host> <dock port> <gpu user@host> <gpu port>
#   env SSH_KEY (default ~/.ssh/vast_rlbox): the key registered on the Vast account, for both boxes
set -euo pipefail
DOCK=$1; DPORT=$2; GPU=$3; GPORT=$4
cd "$(dirname "$0")/../../.."
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
OPT="-i $KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
D="ssh $OPT -p $DPORT $DOCK"; G="ssh $OPT -p $GPORT $GPU"
say() { echo "DOCK $* $(date -u +%H:%M:%SZ)"; }

say "push code"; bash kits/swe-agent/remote/push_code.sh "$DOCK" "$DPORT" docker
say "box setup (docker role)"
$D "cd /root/gm && bash kits/swe-agent/remote/box_setup.sh docker"
$D 'v=$(systemd-detect-virt 2>/dev/null || true); echo "virt $v, docker $(docker version --format "{{.Server.Version}}"), $(nproc) cores, $(df -BG --output=avail /var/lib/docker | tail -1) free"'

say "access for the GPU box"
PUB=$($G 'test -f ~/.ssh/gm_dock || ssh-keygen -q -t ed25519 -N "" -C gm-dock -f ~/.ssh/gm_dock; cat ~/.ssh/gm_dock.pub')
IP=$($G 'curl -s --max-time 15 https://api.ipify.org')       # the box's outbound address, not the one Vast lists
[[ $IP =~ ^[0-9.]+$ ]] || { say "FAILED: no outbound IP from the GPU box"; exit 1; }
$D "mkdir -p ~/.ssh && grep -qF '${PUB% *}' ~/.ssh/authorized_keys 2>/dev/null || \
    echo 'from=\"$IP\",restrict,port-forwarding $PUB' >> ~/.ssh/authorized_keys"
$G "grep -q '^Host gm-dock\$' ~/.ssh/config 2>/dev/null || printf 'Host gm-dock\n  HostName %s\n  Port %s\n  User root\n  IdentityFile ~/.ssh/gm_dock\n  StrictHostKeyChecking accept-new\n  ServerAliveInterval 30\n' '${DOCK#*@}' '$DPORT' >> ~/.ssh/config"

say "check"
$G 'S=/tmp/dock_check.sock; rm -f $S; ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -L $S:/var/run/docker.sock gm-dock & p=$!
    sleep 5; DOCKER_HOST=unix://$S docker version --format "the GPU box reaches Docker {{.Server.Version}} on gm-dock"; r=$?
    kill $p; rm -f $S; exit $r' || { say "FAILED: the GPU box cannot reach the VM's Docker"; exit 1; }
say "DOCK_SETUP_DONE"
