#!/usr/bin/env bash
set -euo pipefail

cd "$RELAY_ROOT"
export FOUR_NIC_RUN=1 TRACE_OFFSET=0 RELAY_KV_PLACEMENT="$RELAY_ROOT/holder/warmed-placement.json"
rate=$2
if [[ $1 == warm ]]; then
    python3 monitor.py seed warm --ports "$PORT_A" "$PORT_B" --nics mlx5_4 mlx5_5 mlx5_6 mlx5_7 > seed/warm-monitor.log 2>&1 &
    monitor_pid=$!
    trap 'touch seed/warm.stop; wait "$monitor_pid"' EXIT
    until [[ -s seed/warm-monitor.jsonl ]]; do kill -0 "$monitor_pid"; sleep 0.2; done
    "$SGLANG_ENV/bin/python" replay.py conversation_trace.jsonl seed --ports "$PORT_A" "$PORT_B" \
        --phase seed --matched-arrivals --async-client --seconds 600 --rate "$rate" --label warm
    python3 - <<'PY'
import json
import os
import time
from pathlib import Path
from urllib.request import urlopen

from evidence import inspect

previous = None
stable = 0
for attempt in range(60):
    with urlopen(os.environ['MASTER_ADMIN'] + '/get_all_keys', timeout=10) as response:
        keys = set(response.read().decode().splitlines())
    stable = stable + 1 if keys == previous else 0
    if keys and stable >= 5:
        break
    previous = keys
    time.sleep(1)
else:
    raise RuntimeError('The warm snapshot did not settle')
Path('seed/keys.txt').write_text(''.join(key + '\n' for key in sorted(keys)))
placements = inspect(Path('holder'), keys)
pending = Path('holder/warmed-placement.tmp')
pending.write_text(json.dumps(placements))
pending.replace(Path(os.environ['RELAY_KV_PLACEMENT']))
PY
    exit 0
fi

[[ $1 == replay ]]
arm=$3
export RELAY_PERCENT=$4
directory=$5
bash restore.sh --keep-model-keys seed/keys.txt > "$directory-restore.log" 2>&1
bash receiver.sh start "$directory" "$arm"
trap 'bash receiver.sh stop "$directory"' EXIT
for rank in 0 1; do
    env CUDA_VISIBLE_DEVICES=2,3,0,1 MC_USE_TENT=1 MC_STORE_TENT_NATIVE_RANGE_READS=1 GLOG_logtostderr=1 \
        MOONCAKE_MASTER="$INFERENCE_IP:$MASTER_PORT" MOONCAKE_DEVICE=mlx5_4,mlx5_5,mlx5_6,mlx5_7 \
        PYTHONPATH="${RELAY_OVERLAY:-$RELAY_ROOT/overlay}:$SGLANG_SOURCE:$SGLANG_SITE" MC_TENT_CONF="$RELAY_ROOT/$directory/B-$rank.json" \
        LD_LIBRARY_PATH="$SGLANG_SITE/nvidia/cu13/lib:$SGLANG_SITE/nvidia/cudnn/lib:$SGLANG_SITE/nvidia/nccl/lib:$SGLANG_SITE/nvidia/nvshmem/lib:$SGLANG_SITE/nvidia/cusparselt/lib:$TENT_LIBS:$SGLANG_ENV/lib" \
        "$SGLANG_ENV/bin/python" check_pages.py seed "$RELAY_KV_PLACEMENT" "$STORAGE_IP" "$rank" \
        --from-warmed-manifest --pages "${CHECK_PAGES:-8}" > "$directory/byte-$rank.json" 2> "$directory/byte-$rank.log"
done
curl -fsS -X POST "http://127.0.0.1:$PORT_B/flush_cache?timeout=30" > "$directory/replay-flush.txt"
bash timed_arm.sh "$RELAY_ROOT/$directory" replay "$rate" 600
python3 evidence.py "$directory" holder "$STORAGE_IP" replay > "$directory/replay-evidence.json"
python3 capacity.py "$directory" replay > "$directory/replay-capacity.json"
curl -fsS -X POST "http://127.0.0.1:$PORT_B/flush_cache?timeout=30" > "$directory/serial-flush.txt"
"$SGLANG_ENV/bin/python" replay.py conversation_trace.jsonl "$directory" --ports "$PORT_A" "$PORT_B" \
    --phase repeat --label serial --serial-check 32
