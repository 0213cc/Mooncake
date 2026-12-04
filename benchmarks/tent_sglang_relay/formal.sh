#!/usr/bin/env bash
set -euo pipefail

cd "$RELAY_ROOT"
export REPLAY_WORKERS=1024
ulimit -n 8192
for arm in "$@"; do
    bash restore.sh --keep-model-keys seed/keys.txt > "$arm-restore.json"
    bash receiver.sh start "$arm" "$arm"
    curl -fsS "$MASTER_ADMIN/get_all_keys" | sort > "$arm/keys-before.txt"
    for spec in 'mid 12' 'high 24'; do
        read -r label rate <<< "$spec"
        curl -fsS -X POST "http://127.0.0.1:$PORT_B/flush_cache?timeout=30" > "$arm/$label-flush.txt"
        bash timed_arm.sh "$RELAY_ROOT/$arm" "$label" "$rate" 300
    done
    curl -fsS "$MASTER_ADMIN/get_all_keys" | sort > "$arm/keys-after.txt"
    bash receiver.sh stop "$arm"
    for label in mid high; do
        python3 evidence.py "$arm" holder "$STORAGE_IP" "$label" > "$arm/$label-evidence.json"
    done
done
