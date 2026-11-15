#!/usr/bin/env bash
# Block G: set up a rented Vast GPU box from THIS machine (docs/async_rl.md section 9). Docker stays on revideo; the box
# runs the trainer and vLLM only, so it can be a Vast container (no Docker needed on it).
#   1. code + a .env.box with the R2 keys only (push_code.sh gpu)
#   2. on the box: harness env, the E2B weights and zero-init adapter (box_setup.sh gpu), envs/verl (build_env.sh),
#      the sandbox hook (build_hook.py; every try exits at once without it); the box downloads the E4B weights
#      from Hugging Face (4.5 min vs ~42 min uploading from here, 2026-11-11), sha256 checked; from here the
#      small model files and the start adapter (on no R2 bucket; the adapter is gitignored)
#   3. the pool's outside rows, test ids and code graphs (push_outside.py)
#   4. the Docker client only (a static build from download.docker.com: the box runs no Docker engine), then a check
#      that the box reaches revideo's Docker through an ssh socket forward. Access: a throwaway key made on the box,
#      one line in revideo's authorized_keys limited to the box's IP (from=..., restrict, port-forwarding), removed
#      after the run (user, 2026-11-10). Use the box's outbound IP (curl api.ipify.org on the box): it can differ
#      from the address Vast lists (2026-11-11).
# usage: bash training/verl_ext/env/vast_setup.sh <user@host> <ssh port>        env SSH_KEY (default ~/.ssh/vast_rlbox)
#   env POOL, ROWS: the run's pool files (space-separated) and task file, when it is not the l12 pool. The judged set
#   (tasks=relevant_judged): POOL="$(ls training/verl_ext/pools/outside_train_v3_pr_{relevant_fair,similar,hard}.txt)"
#   ROWS=data/outside/relevant_judged/relevant_judged.jsonl
#   env OPD=1: the OPD run (docs/opd.md) instead of the E4B one: the box downloads the 31B teacher from Hugging Face
#   (23.3 GB, sha256 checked) and copies the E2B start agent's adapter from the zero adapter box_setup.sh fetched
#   (the same file, sha 760298aa); with OPD_AGENT (an OPD start agent at temperature 1.0, e.g. a `_t1` copy) it also
#   copies AGENT's adapter there
#   env SETUP_LOG: where the box step's output goes (default runs/logs/blockg_setup.log)
#   env AGENT: the run's start agent folder (its adapter is gitignored, so it is copied here), default the pe05 one.
#   env DOCK: the ssh alias of the Docker host the last step checks, default revideo; a rented host (gm-dock) is wired
#   by kits/swe-agent/remote/dock_setup.sh after this script, so pass DOCK= (empty) to skip the check.
# Idempotent: every step skips what is already there. Launch it with a watchdog idle limit above ~1 h: the box
# step writes SETUP_LOG, not stdout (a 1,800 s limit cut it, 2026-11-11).
set -euo pipefail
HOST=$1; PORT=$2
cd "$(dirname "$0")/../../.."
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
SSH="ssh -i $KEY -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
POOL=${POOL:-training/rl/pools/outside_train_v3_v1_l12.txt}   # tasks/outside_v3_l12.yaml data.train_files
ROWS=${ROWS:-data/outside/train_v3/train_v3.jsonl}            # ... ext.tasks.outside_jsonl
AGENT=${AGENT:-agents/rl_start_e4b_pe05}
DOCK=${DOCK-revideo}
E4B_SHA=19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d   # model.safetensors, same on Hugging Face and here
T31_SHA=1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20   # the 31B teacher's model.safetensors (Hugging Face)
ZERO_SHA=760298aaeb24c2d3163365f46d18bb78823072645f0a2c9e6a6b80b7367a9e3b  # the zero-init E2B adapter
SETUP_LOG=${SETUP_LOG:-runs/logs/blockg_setup.log}
say() { echo "BLOCKG $* $(date -u +%H:%M:%SZ)"; }

say "push code"; bash kits/swe-agent/remote/push_code.sh "$HOST" "$PORT" gpu
say "box setup + envs/verl"
$SSH "$HOST" "cd /root/gm && bash kits/swe-agent/remote/box_setup.sh gpu && bash training/verl_ext/env/build_env.sh \
  && envs/harness/bin/python -I kits/swe-agent/sandbox/build_hook.py" \
  > "$SETUP_LOG" 2>&1 || { say "FAILED on the box: $SETUP_LOG"; exit 1; }
if [ "${OPD:-0}" = 1 ]; then
  say "31B teacher (the box downloads the 23.3 GB repo from Hugging Face) + E2B start adapter"
  T31=data/external/models/gemma-4-31B-it-qat-w4a16-ct
  A=agents/rl_start_e2b_pe05/adapters/main_lora
  $SSH "$HOST" "cd /root/gm && envs/verl/bin/hf download google/gemma-4-31B-it-qat-w4a16-ct --local-dir $T31 >/dev/null \
    && echo '$T31_SHA  $T31/model.safetensors' | sha256sum -c --quiet \
    && cp agents/rl_start_e2b_zero/adapters/main_lora/adapter_model.safetensors $A/ \
    && echo '$ZERO_SHA  $A/adapter_model.safetensors' | sha256sum -c --quiet"
fi
say "E4B weights (the box downloads the 11.5 GB file from Hugging Face) + start adapter"   # RL and the E4B OPD run
E4B=data/external/models/gemma-4-e4b-it-qat-w4a16-ct
$SSH "$HOST" "cd /root/gm && envs/verl/bin/hf download google/gemma-4-E4B-it-qat-w4a16-ct model.safetensors \
  --local-dir $E4B >/dev/null && echo '$E4B_SHA  $E4B/model.safetensors' | sha256sum -c --quiet"
rsync -aL --partial --mkpath --exclude model.safetensors --exclude .cache -e "$SSH" "$E4B/" "$HOST:/root/gm/$E4B/"
rsync -aL --partial --mkpath -e "$SSH" "$AGENT/adapters/main_lora/" "$HOST:/root/gm/$AGENT/adapters/main_lora/"
if [ "${OPD:-0}" = 1 ] && [ -n "${OPD_AGENT:-}" ]; then   # the OPD start agent: AGENT at temperature 1.0, same adapter
  rsync -aL --partial --mkpath -e "$SSH" "$AGENT/adapters/main_lora/" "$HOST:/root/gm/$OPD_AGENT/adapters/main_lora/"
fi
say "push outside rows"
envs/harness/bin/python -I kits/swe-agent/remote/push_outside.py --jsonl "$ROWS" --graphs-only "$SSH" "$HOST" /root/gm $POOL
say "gpus"; $SSH "$HOST" "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
say "docker client"
$SSH "$HOST" "command -v docker >/dev/null || (curl -fsSL https://download.docker.com/linux/static/stable/x86_64/docker-29.4.2.tgz \
  | tar -xz -C /usr/local/bin --strip-components=1 docker/docker)"
[ -n "$DOCK" ] || { say "SETUP_DONE (no Docker host check: DOCK is empty)"; exit 0; }
if $SSH "$HOST" 'S=/tmp/dock_check.sock; rm -f $S; ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes \
     -L $S:/var/run/docker.sock '"$DOCK"' & p=$!; sleep 5; DOCKER_HOST=unix://$S docker version --format "{{.Server.Version}}"; \
     r=$?; kill $p; rm -f $S; exit $r' 2>/dev/null; then
  say "SETUP_DONE: the box reaches $DOCK's Docker"
else
  say "SETUP_DONE except $DOCK: the box cannot reach $DOCK's Docker yet"
fi
