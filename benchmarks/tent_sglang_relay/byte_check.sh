#!/usr/bin/env bash
set -euo pipefail

cd "$RELAY_ROOT"
python3 evidence.py diagnostic holder "$STORAGE_IP" route --route-log > diagnostic/route-evidence.json
export CUDA_VISIBLE_DEVICES=2,3,0,1 MC_USE_TENT=1 MC_STORE_TENT_NATIVE_RANGE_READS=1 GLOG_logtostderr=1
export MOONCAKE_MASTER="$INFERENCE_IP:$MASTER_PORT" MOONCAKE_DEVICE=mlx5_6,mlx5_4
export PYTHONPATH="$RELAY_ROOT/overlay:$SGLANG_SOURCE:$SGLANG_SITE"
export LD_LIBRARY_PATH="$SGLANG_SITE/nvidia/cu13/lib:$SGLANG_SITE/nvidia/cudnn/lib:$SGLANG_SITE/nvidia/nccl/lib:$SGLANG_SITE/nvidia/nvshmem/lib:$SGLANG_SITE/nvidia/cusparselt/lib:$TENT_LIBS:$SGLANG_ENV/lib"
for arm in single relay dual; do
    for rank in 0 1; do
        export MC_TENT_CONF="$RELAY_ROOT/$arm/B-$rank.json"
        "$SGLANG_ENV/bin/python" check_pages.py diagnostic holder/placements.json "$STORAGE_IP" "$rank" \
            > "$arm/check-$rank.json" 2> "$arm/check-$rank.log"
    done
done
