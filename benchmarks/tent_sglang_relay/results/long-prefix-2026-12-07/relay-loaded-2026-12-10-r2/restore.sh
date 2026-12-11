#!/usr/bin/env bash
set -euo pipefail

cd "$RELAY_ROOT"
mapfile -t segments < <(python3 -c 'import json; print(*(row["segment_name"] for row in json.load(open("seed/segments.json"))["segments"]), sep="\n")')
export LD_LIBRARY_PATH="$TENT_LIBS" PYTHONPATH="$RELAY_ROOT/overlay" MC_USE_TENT=1 MC_TENT_CONF="$RELAY_ROOT/holder/engine.json"
exec "$SGLANG_ENV/bin/python" reset.py "${MASTER_ADMIN#http://}" "$INFERENCE_IP:$MASTER_PORT" "$INFERENCE_IP" mlx5_4,mlx5_6 "$MODEL_PATH" "${segments[@]}" "$@"
