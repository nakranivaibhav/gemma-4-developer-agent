#!/usr/bin/env bash
# Set up a rented Vast GPU box for an E4B RL run from THIS machine, with the slow steps side by side: 2 min 35 s on a
# fresh box (2026-11-15, one RTX 5090 box wiped and timed) against 6 min 26 s for vast_setup.sh's steps one after the
# other. vast_setup.sh stays as it is (it also sets up the OPD run); this script covers the E4B RL box only.
#   1. code + a .env.box with the R2 keys only (push_code.sh gpu); then the tools and the wheelhouse (box_setup.sh
#      gpu with FETCH_ONLY=1), which both envs install from
#   2. four jobs at once, each with its own log:
#        harness  on the box: box_setup.sh gpu (the harness env, the Gemma 4 parser patch), then the sandbox hook
#                 (build_hook.py; every try exits at once without it)
#        verl     on the box: envs/verl (build_env.sh)
#        weights  on the box: the E4B model folder from R2, sha256 checked (fetch_r2.py trainer: 11.5 GB in under a
#                 minute; Hugging Face gave 24 to 100 MB/s on the same day), and the Docker client (a static build:
#                 the box runs no Docker engine). The E2B folder beside it stays on R2.
#        rows     from here: the start adapter (on no R2 bucket; it is gitignored), the outside rows and test ids,
#                 and the code graphs (push_outside.py) unless GRAPHS=0
#   3. the GPUs are listed. The Docker host is wired after this by kits/swe-agent/remote/dock_setup.sh (pair_setup.sh
#      runs both).
# usage: bash training/verl_ext/env/fast_setup.sh <user@host> <ssh port>        env SSH_KEY (default ~/.ssh/vast_rlbox)
#   env POOL, ROWS: the run's pool files (space-separated) and task file. Default: train_v4 (tasks=train_v4, the
#   config's default). The small set (tasks=train_small_v4): POOL=tasks/test_v5_lists/train_small_v4.ids
#   ROWS=data/outside/train_small_v4/train_small_v4.jsonl. The test ids of every data/outside/test_v*/ go too: the
#   deck's train-only check reads them on the box.
#   env AGENT: the run's start agent folder, default agents/rl_start_e4b_sft50 (the SFT prompt and limits).
#   env GRAPHS=0: send the rows and test ids only, for a run with OUTSIDE_NO_GRAPH=1 (the 2,161 graph files took
#   3 min of upload from here).
#   env LOG: the logs' path prefix, default runs/logs/fast_setup.
# Idempotent: every step skips what is already there.
set -euo pipefail
HOST=$1; PORT=$2
cd "$(dirname "$0")/../../.."
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
SSH="ssh -i $KEY -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
POOL=${POOL:-tasks/test_v5_lists/train_v4.ids}                # tasks/train_v4.yaml data.train_files
ROWS=${ROWS:-data/outside/train_v4/train_v4.jsonl}            # ... ext.tasks.outside_jsonl
AGENT=${AGENT:-agents/rl_start_e4b_sft50}
say() { echo "FAST_SETUP $* $(date -u +%H:%M:%SZ)"; }

say "push code"; bash kits/swe-agent/remote/push_code.sh "$HOST" "$PORT" gpu
E2B=models/gemma-4-e2b-it-qat-w4a16-ct/    # on R2 beside the E4B folder; an E4B box does not read it
LOG=${LOG:-runs/logs/fast_setup}
BOX="cd /root/gm && export PATH=\$HOME/.local/bin:\$PATH"
say "wheelhouse from R2"
$SSH "$HOST" "$BOX && FETCH_SKIP=models/ FETCH_ONLY=1 bash kits/swe-agent/remote/box_setup.sh gpu" > "${LOG}_fetch.log" 2>&1 \
  || { say "FAILED: ${LOG}_fetch.log"; exit 1; }
say "harness env, envs/verl, weights and rows at once (logs ${LOG}_{harness,verl,weights,rows}.log)"
$SSH "$HOST" "$BOX && FETCH_SKIP=models/ bash kits/swe-agent/remote/box_setup.sh gpu \
  && envs/harness/bin/python -I kits/swe-agent/sandbox/build_hook.py" > "${LOG}_harness.log" 2>&1 &
harness=$!
$SSH "$HOST" "$BOX && bash training/verl_ext/env/build_env.sh" > "${LOG}_verl.log" 2>&1 &
verl=$!
$SSH "$HOST" "$BOX && set -a && . ./.env.box && set +a \
  && FETCH_SKIP=$E2B uv run --no-project --with boto3 python kits/swe-agent/remote/fetch_r2.py trainer \
  && { command -v docker >/dev/null || curl -fsSL https://download.docker.com/linux/static/stable/x86_64/docker-29.4.2.tgz \
       | tar -xz -C /usr/local/bin --strip-components=1 docker/docker; }" > "${LOG}_weights.log" 2>&1 &
weights=$!
{ rsync -aL --partial --mkpath -e "$SSH" "$AGENT/adapters/main_lora/" "$HOST:/root/gm/$AGENT/adapters/main_lora/" \
  && if [ "${GRAPHS:-1}" = 0 ]; then
       rsync -az --files-from=<(ls "$ROWS" data/outside/test_v*/*.ids) -e "$SSH" ./ "$HOST:/root/gm/"
     else
       envs/harness/bin/python -I kits/swe-agent/remote/push_outside.py --jsonl "$ROWS" --graphs-only "$SSH" "$HOST" /root/gm $POOL
     fi
} > "${LOG}_rows.log" 2>&1 &
rows=$!
bad=""
for job in harness verl weights rows; do
  wait ${!job} || bad="$bad $job (${LOG}_$job.log)"
  say "$job done"
done
[ -z "$bad" ] || { say "FAILED:$bad"; exit 1; }
say "gpus"; $SSH "$HOST" "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
say "SETUP_DONE"
