#!/usr/bin/env bash
# Fast-step item 1a (docs/fast_step.md): set up ONE rented one-GPU Vast box, run both jobs of
# training/verl_ext/ref/gpu_bench.py on it, bring the JSON home and destroy the box. Renting costs money: the user's
# go and a spend cap are in docs/fast_step.md.
#   1. wait for ssh; code + .env.box (push_code.sh gpu); harness env and envs/verl (box_setup.sh gpu, build_env.sh)
#   2. the E4B weights from Hugging Face (sha256 checked), its small files, the frozen slice and the adapter from here
#   3. gpu_bench.py update, then serve, detached on the box; this script waits on their marker
#   4. results -> runs/rl/fast_step/gpu_bench_<name>_{update,serve}.json, logs -> runs/logs/
#   5. destroy the box: at once when both results came home, else after 20 min (time to look), and in any case when
#      the script has run 90 min. KEEP=1 leaves a box with a failed run up.
# usage (here, under systemd-run --user): bash training/verl_ext/env/bench_box.sh <instance id> <user@host> <port> <name>
#   env ADAPTER: the adapter folder (default e4b_m2's step 20). Log: runs/logs/bench_<name>.log. Marker when it
#   ends, whatever the outcome: /tmp/gm_bench_<name>.done
set -uo pipefail
ID=$1; HOST=$2; PORT=$3; NAME=$4
cd "$(dirname "$0")/../../.."
ADAPTER=${ADAPTER:-runs/rl/e4b_m2_box/dock/e4b_m2_probe/adapter_s0020}
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
SSH="ssh -i $KEY -p $PORT -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30"
REF=runs/rl/ref/e4b_v9_s0014_g4
E4B=data/external/models/gemma-4-e4b-it-qat-w4a16-ct
E4B_SHA=19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d   # model.safetensors (vast_setup.sh)
OUT=runs/rl/fast_step; DONE=/tmp/gm_bench_$NAME.done
mkdir -p $OUT runs/logs; rm -f "$DONE"
exec >> runs/logs/bench_$NAME.log 2>&1
set -a; . ./.env; set +a
say() { echo "BENCH[$NAME] $(date -u +%FT%H:%M:%SZ) $*"; }
destroy() { uv run --no-sync vastai destroy instance "$ID" -y 2>&1 | tail -1; say "box $ID destroyed"; }
( sleep 5400; say "90 min: destroying the box whatever its state"; destroy; touch "$DONE" ) &   # the backstop
BACKSTOP=$!
finish() {      # $1 = 0 when both results are home
  if [ "$1" != 0 ] && [ -z "${KEEP:-}" ]; then say "FAILED: $2; the box stays 20 min"; touch "$DONE"; sleep 1200; fi
  [ "$1" != 0 ] && [ -n "${KEEP:-}" ] && { say "FAILED: $2; KEEP=1, the box stays up"; kill $BACKSTOP; touch "$DONE"; exit 1; }
  destroy; kill $BACKSTOP; touch "$DONE"; exit "$1"
}

say "wait for ssh"
for i in $(seq 40); do $SSH "$HOST" true 2>/dev/null && break; sleep 15; done
$SSH "$HOST" "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p" || finish 1 "no ssh"

say "push code"
bash kits/swe-agent/remote/push_code.sh "$HOST" "$PORT" gpu || finish 1 "push_code"
say "box setup + envs/verl"
$SSH "$HOST" "cd /root/gm && bash kits/swe-agent/remote/box_setup.sh gpu && bash training/verl_ext/env/build_env.sh" \
  > runs/logs/bench_${NAME}_setup.log 2>&1 || finish 1 "box setup (runs/logs/bench_${NAME}_setup.log)"
say "E4B weights, slice, adapter"
$SSH "$HOST" "cd /root/gm && envs/verl/bin/hf download google/gemma-4-E4B-it-qat-w4a16-ct model.safetensors \
  --local-dir $E4B >/dev/null && echo '$E4B_SHA  $E4B/model.safetensors' | sha256sum -c --quiet" || finish 1 "E4B download"
rsync -aL --partial --mkpath --exclude model.safetensors --exclude .cache -e "$SSH" "$E4B/" "$HOST:/root/gm/$E4B/" \
  && rsync -a --partial --mkpath -e "$SSH" $REF/step $REF/config.yaml $REF/manifest.json $REF/captures.jsonl.gz "$HOST:/root/gm/$REF/" \
  && rsync -a --partial --mkpath -e "$SSH" "$ADAPTER/" "$HOST:/root/gm/$OUT/adapter/" || finish 1 "rsync of the model files, slice or adapter"

say "bench: update, then serve"
$SSH "$HOST" "cd /root/gm && mkdir -p runs/logs $OUT && rm -f /tmp/bench.done && setsid -f bash -c '
  envs/verl/bin/python -m training.verl_ext.ref.gpu_bench update --adapter $OUT/adapter --out $OUT/gpu_bench_${NAME}_update.json > runs/logs/gpu_bench_update.log 2>&1
  envs/verl/bin/python -m training.verl_ext.ref.gpu_bench serve --adapter $OUT/adapter --out $OUT/gpu_bench_${NAME}_serve.json > runs/logs/gpu_bench_serve.log 2>&1
  touch /tmp/bench.done' > /dev/null 2>&1 < /dev/null" || finish 1 "bench start"
for i in $(seq 140); do $SSH "$HOST" "test -f /tmp/bench.done" 2>/dev/null && break; sleep 30; done
rsync -a -e "$SSH" "$HOST:/root/gm/$OUT/gpu_bench_${NAME}_*.json" $OUT/ 2>/dev/null
for j in update serve; do rsync -a -e "$SSH" "$HOST:/root/gm/runs/logs/gpu_bench_$j.log" runs/logs/gpu_bench_${NAME}_$j.log 2>/dev/null; done
rsync -a -e "$SSH" "$HOST:/root/gm/runs/logs/gpu_bench_server.log" runs/logs/gpu_bench_${NAME}_server.log 2>/dev/null
grep -ah "^UPDATE\|^SERVE" runs/logs/gpu_bench_${NAME}_update.log runs/logs/gpu_bench_${NAME}_serve.log
[ -f $OUT/gpu_bench_${NAME}_update.json ] && [ -f $OUT/gpu_bench_${NAME}_serve.json ] || finish 1 "a result is missing (runs/logs/gpu_bench_${NAME}_*.log)"
say "BENCH_DONE"
finish 0
