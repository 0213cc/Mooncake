#!/usr/bin/env bash
set -euo pipefail
driver=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$RELAY_ROOT"
: "${RANGE_OUTPUT:?Set RANGE_OUTPUT}" "${RANGE_WORK:?Set RANGE_WORK}" "${RANGE_SHA256:?Set RANGE_SHA256}" "${RANGE_OVERLAY:?Set RANGE_OVERLAY}"
exec 9> "$RELAY_ROOT/replay.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=2,3,0,1 MC_USE_TENT=1 MC_STORE_TENT_NATIVE_RANGE_READS=1
export GLOG_logtostderr=1 GLOG_v=0 MOONCAKE_MASTER="$INFERENCE_IP:$MASTER_PORT"
export MOONCAKE_DEVICE=mlx5_4,mlx5_5,mlx5_6,mlx5_7
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$RANGE_OVERLAY:$RELAY_ROOT:$SGLANG_SOURCE:$SGLANG_SITE"
export LD_LIBRARY_PATH="$SGLANG_SITE/nvidia/cu13/lib:$SGLANG_SITE/nvidia/cudnn/lib:$SGLANG_SITE/nvidia/nccl/lib:$SGLANG_SITE/nvidia/nvshmem/lib:$SGLANG_SITE/nvidia/cusparselt/lib:$TENT_LIBS:$SGLANG_ENV/lib"
exec taskset -c 48,49,70,71 "$SGLANG_ENV/bin/python" -u "$driver/run_bandwidth_ranges.py" "$RANGE_OUTPUT" "$RANGE_WORK" --source "$SHARE_OUTPUT"
