#!/usr/bin/env bash
# Runs on YOUR machine: make a rented VM the Docker host of an RL run whose trainer, vLLM and harness sit on a rented
# GPU box (sandbox=vast_dock, ssh alias gm-dock on the GPU box). The VM must be a real VM (a Vast `vms_enabled` offer):
# Docker does not run inside a Vast container.
#   1. code + a .env.box with the R2 and Docker Hub keys (push_code.sh docker), then box_setup.sh docker on the VM:
#      Docker, the Docker Hub login (the login has no pull limit, anonymous pulls stop at 100 an hour), the sandbox
#      image, the offline gemma-tarpit network.
#   2. access: a throwaway key made on the GPU box, one line in the VM's authorized_keys limited to the address the
#      VM sees the GPU box at (and its /24) and to port forwarding, and the alias gm-dock in the GPU box's ~/.ssh/config.
#   3. check: the GPU box reaches the VM's Docker through an ssh socket forward, as the run will.
# Nothing to undo on the VM: it is destroyed after the run.
# usage: bash kits/swe-agent/remote/dock_setup.sh <dock user@host> <dock port> <gpu user@host> <gpu port> [all|role|access]
#   role = step 1 only (needs nothing from the GPU box, so it can run while that box is set up); access = steps 2-3
#   env SSH_KEY (default ~/.ssh/vast_rlbox): the key registered on the Vast account, for both boxes
set -euo pipefail
DOCK=$1; DPORT=$2; GPU=$3; GPORT=$4; PART=${5:-all}
cd "$(dirname "$0")/../../.."
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
OPT="-i $KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
D="ssh $OPT -p $DPORT $DOCK"; G="ssh $OPT -p $GPORT $GPU"
say() { echo "DOCK $* $(date -u +%H:%M:%SZ)"; }

if [ "$PART" != access ]; then
say "push code"; bash kits/swe-agent/remote/push_code.sh "$DOCK" "$DPORT" docker
say "box setup (docker role)"
$D "cd /root/gm && bash kits/swe-agent/remote/box_setup.sh docker"
# overlayfs directory renames: with redirect_dir off (the Ubuntu default), `mv` of a directory from an image layer
# copies the whole tree. The harness moves each task's repo (/testbed -> /workspace) at the start of every try: on this
# VM's virtual disk 124 such copies were stuck at once and an 786 MB repo took > 300 s; with redirect_dir on, 0.7 s
# (e4b_m2, 2026-11-14). New containers only; the rename's result is the same.
$D 'echo Y > /sys/module/overlay/parameters/redirect_dir; echo "options overlay redirect_dir=on" > /etc/modprobe.d/gm-overlay.conf'
$D 'v=$(systemd-detect-virt 2>/dev/null || true); echo "virt $v, docker $(docker version --format "{{.Server.Version}}"), $(nproc) cores, $(df -BG --output=avail /var/lib/docker | tail -1) free"'
fi
[ "$PART" != role ] || { say "DOCK_ROLE_DONE"; exit 0; }

say "access for the GPU box"
PUB=$($G 'test -f ~/.ssh/gm_dock || ssh-keygen -q -t ed25519 -N "" -C gm-dock -f ~/.ssh/gm_dock; cat ~/.ssh/gm_dock.pub')
$G "grep -q '^Host gm-dock\$' ~/.ssh/config 2>/dev/null || printf 'Host gm-dock\n  HostName %s\n  Port %s\n  User root\n  IdentityFile ~/.ssh/gm_dock\n  StrictHostKeyChecking accept-new\n  ServerAliveInterval 30\n' '${DOCK#*@}' '$DPORT' >> ~/.ssh/config"
# The address the VM sees: on 2026-11-14 the GPU box reached ipify from one address and the VM from another (a NAT
# pool), so the key line allows what the VM's sshd sees while the GPU box tries to log in, plus that address's /24.
# The GPU box holds a bare TCP connection to the VM's ssh port open while the VM lists its peers: a login attempt is
# refused within one round trip, and on a 41 ms link the VM's listing never caught one (2026-11-15).
( $G "timeout 14 bash -c 'exec 3<>/dev/tcp/${DOCK#*@}/$DPORT; sleep 12'" >/dev/null 2>&1 & )
sleep 3
IPS=$($D 'me=${SSH_CLIENT%% *}; for i in 1 2 3 4 5 6; do ss -tn state established "( sport = :22 )" | awk "NR>1{print \$4}"; sleep 1; done \
          | sed -E "s/:[0-9]+\$//" | sort -u | grep -vxF "$me" || true')
[ -n "$IPS" ] || { say "FAILED: the VM saw no connection from the GPU box"; exit 1; }
FROM=$(for ip in $IPS; do echo "$ip,${ip%.*}.*"; done | paste -sd,)
say "the VM sees the GPU box as: $(echo $IPS)"
$D "mkdir -p ~/.ssh && sed -i '/ gm-dock\$/d' ~/.ssh/authorized_keys 2>/dev/null; \
    echo 'from=\"$FROM\",restrict,port-forwarding $PUB' >> ~/.ssh/authorized_keys"

say "check"
$G 'S=/tmp/dock_check.sock; rm -f $S; ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -L $S:/var/run/docker.sock gm-dock & p=$!
    sleep 5; curl -sf --unix-socket $S http://d/version | grep -o "\"Version\":\"[0-9.]*\"" | head -1 | sed "s/^/the GPU box reaches Docker on gm-dock: /"; r=${PIPESTATUS[0]}
    kill $p; rm -f $S; exit $r' || { say "FAILED: the GPU box cannot reach the VM's Docker"; exit 1; }
say "DOCK_SETUP_DONE"
