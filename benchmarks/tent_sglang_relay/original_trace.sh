#!/usr/bin/env bash
set -euo pipefail

cd "$RELAY_ROOT"
export TRACE_OFFSET=0
rate=$(python3 -c 'import json; window = json.load(open("seed/seed-window.json")); print(window["requests"] / window["offered_s"])')
for arm in relay single dual; do
    directory="trace-$arm"
    bash restore.sh --keep-model-keys seed/keys.txt > "$directory-restore.json"
    bash receiver.sh start "$directory" "$arm"
    curl -fsS "$MASTER_ADMIN/get_all_keys" | sort > "$directory/keys-before.txt"
    curl -fsS -X POST "http://127.0.0.1:$PORT_B/flush_cache?timeout=30" > "$directory/trace-flush.txt"
    bash timed_arm.sh "$RELAY_ROOT/$directory" trace "$rate" 600
    bash receiver.sh stop "$directory"
    python3 evidence.py "$directory" holder "$STORAGE_IP" trace > "$directory/trace-evidence.json"
    python3 archive.py . "$directory" trace "bundle/$arm/trace"
done
