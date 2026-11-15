#!/usr/bin/env bash
# Runs ON a rented box (as root, from the repo root, after kits/swe-agent/remote/push_code.sh copied the code and
# a .env.box with only the keys this box needs). Idempotent: a rerun skips what is already done.
#   gpu     model server + trainer: the harness env (vLLM 0.19.1 from the competition wheelhouse) with the Gemma 4
#           parser patch, model weights, zero-init adapter
#   docker  sandboxes + harness (run_tasks, the capture proxy): Docker, the sandbox image, the gemma-tarpit network,
#           the setup hook, tasks, snapshots, wheels, graphs, embeddings, the harness env
#   all     both on one box (the load-test VM: sandboxes + vLLM on its own GPU)
# usage: bash kits/swe-agent/remote/box_setup.sh gpu|docker|all
#   env FETCH_SKIP: R2 key prefixes to leave there (fetch_r2.py); FETCH_ONLY=1: stop after the tools and the R2 fetch
set -euo pipefail
ROLE=${1:?gpu, docker or all}
cd "$(dirname "$0")/../../.."
set -a; . ./.env.box; set +a
export PATH=$HOME/.local/bin:$PATH DEBIAN_FRONTEND=noninteractive
say() { echo "SETUP[$ROLE] $* $(date -u +%H:%M:%SZ)"; }

need=""
for b in zstd pigz rsync curl bc; do command -v $b >/dev/null || need="$need $b"; done
[ -n "$need" ] && { say "apt:$need"; apt-get update -qq && apt-get install -y -qq $need >/dev/null; }
command -v uv >/dev/null || { say "uv"; curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null; }

say "fetch from R2"
uv run --no-project --with boto3 python kits/swe-agent/remote/fetch_r2.py "$ROLE"
[ -z "${FETCH_ONLY:-}" ] || { say "FETCH_ONLY done"; exit 0; }   # the caller builds the envs in parallel jobs

if [ ! -x envs/harness/bin/python ] || ! envs/harness/bin/python -c "import swegemma, vllm" 2>/dev/null; then
  say "harness env"
  uv venv -q --python 3.12 envs/harness
  uv pip install -q --python envs/harness/bin/python --no-deps --index-strategy unsafe-best-match \
    -r kits/swe-agent/requirements.txt
fi

if [ "$ROLE" = gpu ] || [ "$ROLE" = all ]; then
  envs/harness/bin/python -I kits/swe-agent/serve/patch_gemma4_parser.py
  envs/harness/bin/python -I kits/swe-agent/serve/patch_gemma4_parser.py --check
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi
if [ "$ROLE" = docker ] || [ "$ROLE" = all ]; then
  command -v docker >/dev/null || { say "docker"; curl -fsSL https://get.docker.com | sh >/dev/null; }
  systemctl is-active -q docker || systemctl start docker
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USERNAME" --password-stdin >/dev/null
  docker image inspect swebench-sandbox-local:latest >/dev/null 2>&1 || {
    say "load sandbox image"; zstd -dc data/staged/swebench-sandbox-local.tar.zst | docker load -q; }
  docker network inspect gemma-tarpit >/dev/null 2>&1 || docker network create --internal --subnet 10.255.0.0/16 \
    --gateway 10.255.0.1 -o com.docker.network.bridge.enable_icc=false gemma-tarpit >/dev/null
  envs/harness/bin/python -I kits/swe-agent/sandbox/build_hook.py
  docker run --rm --network gemma-tarpit swebench-sandbox-local:latest python -c "print('sandbox ok')"
  echo "cores $(nproc), RAM $(free -g | awk '/Mem:/{print $2}') GB, disk free $(df -BG --output=avail / | tail -1)"
fi
say "SETUP_DONE"
