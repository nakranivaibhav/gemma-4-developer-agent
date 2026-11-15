#!/usr/bin/env bash
# One rank of gpu_bench.py under torch.distributed.run --no-python: the rank's own GPU (the LOCAL_RANK-th of
# CUDA_VISIBLE_DEVICES) is set before Python starts, then the benchmark runs with the arguments given.
set -euo pipefail
cd "$(dirname "$0")/../../.."
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?the GPUs of this run, comma-separated}"
CUDA_VISIBLE_DEVICES=${GPUS[$LOCAL_RANK]} exec envs/verl/bin/python -m training.verl_ext.ref.gpu_bench "$@"
