#!/usr/bin/env bash
# The measured-fastest local server setup: ngram speculative decoding at GPU memory 0.88. Run tasks 3 at a time against it.
# Measured on 12 real tasks: 19.8 tool calls/min and 38.3 tasks/hour, against 6.8 and 13.0 one at a time on the plain server.
# 4 at a time overflows the 7.11 GiB cache at this setting and is slower (12.1 calls/min).
# usage: bash kits/swe-agent/serve/serve_fast.sh [agent_dir]      then: make run (kits/swe-agent/Makefile)
set -u
cd "$(dirname "$0")/../../.."
NGRAM="--speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":4,\"prompt_lookup_max\":4,\"prompt_lookup_min\":2}'"
# MODEL_DIR / MODEL_EXTRA serve another variant, e.g. the 12B: MODEL_DIR=data/external/models/gemma-4-12b-it-qat-w4a16-ct
# MODEL_EXTRA="--hf-overrides '{\"architectures\":[\"Gemma4ForCausalLM\"],\"model_type\":\"gemma4\"}'" (run_tasks.py reads the same MODEL_DIR)
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-8} GPU_UTIL=${GPU_UTIL:-0.88} VLLM_EXTRA="${SPEC-$NGRAM} ${MODEL_EXTRA:-}"
SERVE=(envs/harness/bin/python -I kits/swe-agent/serve/serve_model.py "${MODEL_DIR:-data/external/model}" "${1:-agents/sample}")
# RL rollout replica (2026-11-02): when runs/rl_replica_gpu holds a GPU index and the agent is an RL step's agent
# (.../step_NNNN/agent), a second server from the SAME agent runs on that GPU at port 8002. The capture proxy
# (log_proxy.py) sends each try to one server for the whole try, and uses 8002 only while it serves the same model and
# adapters as 8000. The replica stops with this script, and sampler.stop_server stops every vLLM server anyway.
if [ -s runs/rl_replica_gpu ] && [[ "$(realpath -m "${1:-x}")" =~ /step_[0-9]+/agent$ ]]; then
  # own process group, so it and its EngineCore stop together; SIGTERM, not SIGINT: a loading vLLM ignored SIGINT and
  # outlived this script in the local test (2026-11-02)
  CUDA_VISIBLE_DEVICES=$(tr -dc 0-9 < runs/rl_replica_gpu) SERVE_PORT=8002 GPU_UTIL=${REPLICA_GPU_UTIL:-$GPU_UTIL} \
    setsid "${SERVE[@]}" > runs/logs/serve_replica.log 2>&1 &
  RP=$!
  stop_replica() {
    kill -TERM -- -$RP 2>/dev/null || return 0
    for _ in $(seq 30); do kill -0 -- -$RP 2>/dev/null || return 0; sleep 2; done
    kill -KILL -- -$RP 2>/dev/null; return 0
  }
  trap stop_replica EXIT
  trap 'exit 143' TERM INT
  "${SERVE[@]}" & MP=$!
  wait $MP
  exit $?
fi
exec "${SERVE[@]}"
