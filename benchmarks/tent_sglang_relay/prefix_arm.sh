#!/usr/bin/env bash
set -euo pipefail

cd "$RELAY_ROOT"
phase=$1
directory=$2
arm=$3
export RELAY_PERCENT=$4
state=$5
if [[ $state == start ]]; then
    bash restore.sh --keep-model-keys seed/keys.txt > "$directory-restore.log" 2>&1
    bash receiver.sh start "$directory" "$arm"
else
    [[ $state == resident && -s $directory/B.pid ]]
fi
if [[ ! -s $directory/byte-1.json ]]; then
    for rank in 0 1; do
        env CUDA_VISIBLE_DEVICES=2,3,0,1 MC_USE_TENT=1 MC_STORE_TENT_NATIVE_RANGE_READS=1 GLOG_logtostderr=1 \
            MOONCAKE_MASTER="$INFERENCE_IP:$MASTER_PORT" MOONCAKE_DEVICE=mlx5_4,mlx5_5,mlx5_6,mlx5_7 \
            PYTHONPATH="${RELAY_OVERLAY:-$RELAY_ROOT/overlay}:$SGLANG_SOURCE:$SGLANG_SITE" MC_TENT_CONF="$RELAY_ROOT/$directory/B-$rank.json" \
            LD_LIBRARY_PATH="$SGLANG_SITE/nvidia/cu13/lib:$SGLANG_SITE/nvidia/cudnn/lib:$SGLANG_SITE/nvidia/nccl/lib:$SGLANG_SITE/nvidia/nvshmem/lib:$SGLANG_SITE/nvidia/cusparselt/lib:$TENT_LIBS:$SGLANG_ENV/lib" \
            "$SGLANG_ENV/bin/python" check_pages.py seed "$RELAY_KV_PLACEMENT" "$STORAGE_IP" "$rank" \
            --from-warmed-manifest --pages "${CHECK_PAGES:-8}" > "$directory/byte-$rank.json" 2> "$directory/byte-$rank.log"
    done
fi
if [[ $phase == probe ]]; then
    exit 0
fi
"$SGLANG_ENV/bin/python" long_prefix.py "$phase" "$directory"
