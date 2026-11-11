#!/usr/bin/env bash
# Block G: set up a rented Vast GPU box from THIS machine (docs/async_rl.md section 9). Docker stays on revideo; the box
# runs the trainer and vLLM only, so it can be a Vast container (no Docker needed on it).
#   1. code + a .env.box with the R2 keys only (push_code.sh gpu)
#   2. on the box: harness env, the E2B weights and zero-init adapter (box_setup.sh gpu), envs/verl (build_env.sh),
#      the sandbox hook (build_hook.py; every try exits at once without it); then from here the E4B weights and
#      the start adapter (on no R2 bucket; the adapter is gitignored)
#   3. the pool's outside rows, test ids and code graphs (push_outside.py)
#   4. the Docker client only (a static build from download.docker.com: the box runs no Docker engine), then a check
#      that the box reaches revideo's Docker through an ssh socket forward. Access: a throwaway key made on the box,
#      one line in revideo's authorized_keys limited to the box's IP (from=..., restrict, port-forwarding), removed
#      after the run (user, 2026-11-10).
# usage: bash training/verl_ext/env/vast_setup.sh <user@host> <ssh port>        env SSH_KEY (default ~/.ssh/vast_rlbox)
# Untested until a box is rented. Idempotent: every step skips what is already there.
set -euo pipefail
HOST=$1; PORT=$2
cd "$(dirname "$0")/../../.."
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
SSH="ssh -i $KEY -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
POOL=training/rl/pools/outside_train_v3_v1_l12.txt         # tasks/outside_v3_l12.yaml data.train_files
ROWS=data/outside/train_v3/train_v3.jsonl                  # ... ext.tasks.outside_jsonl
say() { echo "BLOCKG $* $(date -u +%H:%M:%SZ)"; }

say "push code"; bash kits/swe-agent/remote/push_code.sh "$HOST" "$PORT" gpu
say "box setup + envs/verl"
$SSH "$HOST" "cd /root/gm && bash kits/swe-agent/remote/box_setup.sh gpu && bash training/verl_ext/env/build_env.sh \
  && envs/harness/bin/python -I kits/swe-agent/sandbox/build_hook.py" \
  > runs/logs/blockg_setup.log 2>&1 || { say "FAILED on the box: runs/logs/blockg_setup.log"; exit 1; }
say "E4B weights + start adapter"
for d in data/external/models/gemma-4-e4b-it-qat-w4a16-ct agents/rl_start_e4b_pe05/adapters/main_lora; do
  rsync -aL --partial --mkpath -e "$SSH" "$d/" "$HOST:/root/gm/$d/"
done
say "push outside rows"
envs/harness/bin/python -I kits/swe-agent/remote/push_outside.py --jsonl "$ROWS" --graphs-only "$SSH" "$HOST" /root/gm "$POOL"
say "gpus"; $SSH "$HOST" "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
say "docker client"
$SSH "$HOST" "command -v docker >/dev/null || (curl -fsSL https://download.docker.com/linux/static/stable/x86_64/docker-29.4.2.tgz \
  | tar -xz -C /usr/local/bin --strip-components=1 docker/docker)"
if $SSH "$HOST" 'S=/tmp/revideo_check.sock; rm -f $S; ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes \
     -L $S:/var/run/docker.sock revideo & p=$!; sleep 5; DOCKER_HOST=unix://$S docker version --format "{{.Server.Version}}"; \
     r=$?; kill $p; rm -f $S; exit $r' 2>/dev/null; then
  say "SETUP_DONE: the box reaches revideo's Docker"
else
  say "SETUP_DONE except revideo: the box cannot reach revideo's Docker yet (access is the user's call)"
fi
