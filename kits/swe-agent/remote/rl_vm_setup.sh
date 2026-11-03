#!/usr/bin/env bash
# Runs ON a rented Vast VM (as root, from /root/gm after push_code.sh ... all): everything an RL run needs on one box.
#   1. the RTX 5090 open kernel module (vm_nvidia_open.sh)   2. box_setup.sh all (R2 data, harness env + vLLM, Docker,
#   sandbox image, tarpit network, hook)   3. the trainer env (uv sync, long HTTP timeout, 3 tries)
# The outside rows + graphs come from the home machine afterwards (push_outside.py). Idempotent.
# usage: bash kits/swe-agent/remote/rl_vm_setup.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH=$HOME/.local/bin:$PATH UV_HTTP_TIMEOUT=600 DEBIAN_FRONTEND=noninteractive
say() { echo "RLVM $* $(date -u +%H:%M:%SZ)"; }
v=$(systemd-detect-virt 2>/dev/null || true)       # a host that runs the VM image as a plain container (2026-11-01: image
case "$v" in docker|podman|lxc*|container*) say "RLVM_FAILED this is a container ($v), not a VM: Docker cannot run here"; exit 2;; esac
                                                    # named without docker.io/) has no Docker for the sandboxes
say "nvidia"; bash kits/swe-agent/remote/vm_nvidia_open.sh
say "box_setup all"; bash kits/swe-agent/remote/box_setup.sh all
say "trainer env"
ok=0; for t in 1 2 3; do uv sync --frozen > runs/uv_sync.log 2>&1 && { ok=1; break; }; say "uv sync try $t failed"; done
[ $ok = 1 ] || { say "RLVM_FAILED uv sync"; exit 1; }
mkdir -p runs/logs
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
say "RLVM_SETUP_DONE"
