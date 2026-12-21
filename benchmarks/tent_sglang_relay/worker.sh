#!/usr/bin/env bash
set -euo pipefail

arm=$1
export RELAY_INSTANCE=$2
export RELAY_ARM=$arm RELAY_RUN="$RELAY_ROOT/${RUN_NAME:-$arm}"
export RELAY_BINDING_DIR="$TENT_BUILD/mooncake-integration"
export MC_USE_TENT=1 GLOG_logtostderr=1 GLOG_v=0
export MOONCAKE_LOCAL_HOSTNAME="$INFERENCE_IP" MOONCAKE_MASTER="$INFERENCE_IP:$MASTER_PORT"
export MOONCAKE_PROTOCOL=rdma MOONCAKE_TE_META_DATA_SERVER=P2PHANDSHAKE
export MOONCAKE_GLOBAL_SEGMENT_SIZE=0 MOONCAKE_ENABLE_SSD_OFFLOAD=0 MOONCAKE_CHECK_SERVER=0
export NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0
if [[ $RELAY_INSTANCE == A ]]; then
    export CUDA_VISIBLE_DEVICES=0,1
    port=$PORT_A
else
    export CUDA_VISIBLE_DEVICES=2,3,0,1
    port=$PORT_B
fi
export NCCL_IB_HCA=mlx5_6,mlx5_4
profile_args=()
if [[ $arm == four-offline || $arm == four-queue ]]; then
    profile_args=(--queue-profile "${RELAY_QUEUE_PROFILE:?Set RELAY_QUEUE_PROFILE to the offline queue-profile.json}")
fi
case $arm in
    bandwidth-direct|bandwidth-shared|bandwidth-relay)
        [[ $RELAY_INSTANCE == B && ${MC_STORE_TENT_NATIVE_RANGE_READS:-1} == 1 && ${RELAY_PERCENT:-0} == 0 ]] || exit 2
        export NCCL_IB_HCA=mlx5_4,mlx5_5,mlx5_6,mlx5_7
        default_percent=0
        default_range_reads=1
        config="${RELAY_BANDWIDTH_CONFIG:-$RELAY_ROOT/../tent_gpu_relay_policy/bandwidth_config.py}"
        profile_args=(--profile "${RELAY_BANDWIDTH_PROFILE:?Expected a frozen TENT profile}"
            --relay-depth "${RELAY_DEPTH:?Expected a frozen relay depth}" --staging-chunks 128)
        if [[ $arm != bandwidth-direct ]]; then
            profile_args+=(--rail-path "$RELAY_RUN/rails")
        fi
        if [[ $arm == bandwidth-relay ]]; then
            profile_args+=(--relay-enabled)
        fi
        ;;
    four-direct|four-split|four-adaptive|four-offline|four-queue) export NCCL_IB_HCA=mlx5_4,mlx5_5,mlx5_6,mlx5_7; default_percent=0; default_range_reads=1 ;;
    single|dual|relay) default_percent=25; default_range_reads=1 ;;
    *) default_percent=0; default_range_reads=0 ;;
esac
export RELAY_PERCENT=${RELAY_PERCENT:-$default_percent}
for rank in 0 1; do
    if [[ $arm == bandwidth-* ]]; then
        python3 "$config" "$INFERENCE_IP" "$rank" "${profile_args[@]}" > "$RELAY_RUN/B-$rank.json"
    else
        python3 "$RELAY_ROOT/engine_config.py" "$INFERENCE_IP" "$RELAY_INSTANCE" "$rank" "$arm" "$RELAY_PERCENT" "${profile_args[@]}" > "$RELAY_RUN/$RELAY_INSTANCE-$rank.json"
    fi
done
export MC_TENT_CONF="$RELAY_RUN/$RELAY_INSTANCE-0.json"
if [[ ( $arm == manual || $arm == four-split || $arm == four-adaptive || ${#profile_args[@]} -gt 0 ) && $RELAY_INSTANCE == B ]]; then
    default_range_reads=1
    if [[ ${MC_STORE_TENT_NATIVE_RANGE_READS:-1} != 1 ]] && { [[ $arm == four-adaptive || ${#profile_args[@]} -gt 0 ]] || ((10#$RELAY_PERCENT > 0)); }; then
        echo 'GPU relay needs MC_STORE_TENT_NATIVE_RANGE_READS=1 on B' >&2
        exit 1
    fi
fi
export MC_STORE_TENT_NATIVE_RANGE_READS=${MC_STORE_TENT_NATIVE_RANGE_READS:-$default_range_reads}
MOONCAKE_DEVICE=$(python3 -c 'import json, sys; print(",".join(json.load(open(sys.argv[1]))["topology"]["rdma_whitelist"]))' "$MC_TENT_CONF")
export MOONCAKE_DEVICE
export PYTHONPATH="${RELAY_OVERLAY:-$RELAY_ROOT/overlay}:$SGLANG_SOURCE:$SGLANG_SITE"
export CUDA_HOME="$SGLANG_SITE/nvidia/cu13"
export PATH="$SGLANG_ENV/bin:$CUDA_HOME/bin:$PATH"
export CPLUS_INCLUDE_PATH="$SGLANG_ENV/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LIBRARY_PATH="$SGLANG_ENV/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export TORCH_EXTENSIONS_DIR="$RELAY_ROOT/torch-extensions"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$SGLANG_SITE/nvidia/cudnn/lib:$SGLANG_SITE/nvidia/nccl/lib:$SGLANG_SITE/nvidia/nvshmem/lib:$SGLANG_SITE/nvidia/cusparselt/lib:$TENT_LIBS:$SGLANG_ENV/lib"
export TRITON_CACHE_DIR="$JIT_CACHE/$RELAY_INSTANCE/triton"
export TORCHINDUCTOR_CACHE_DIR="$JIT_CACHE/$RELAY_INSTANCE/inductor"
export FLASHINFER_WORKSPACE_BASE="$JIT_CACHE/$RELAY_INSTANCE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec "$SGLANG_ENV/bin/python" -u "$RELAY_ROOT/serve.py" \
    --model-path "$MODEL_PATH" --tp 2 --page-size 512 --mem-fraction-static 0.72 \
    --max-total-tokens 65536 --max-running-requests 16 --chunked-prefill-size 8192 \
    --enable-unified-cache-external-linker --unified-cache-external-linker-backend mooncake \
    --attention-backend flashinfer --disable-custom-all-reduce \
    --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 16 \
    --cuda-graph-backend-prefill disabled --enable-cache-report --enable-metrics \
    --random-seed 27183 --trust-remote-code --host 127.0.0.1 --port "$port"
