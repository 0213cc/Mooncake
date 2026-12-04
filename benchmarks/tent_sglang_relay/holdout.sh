#!/usr/bin/env bash
set -euo pipefail

cd "$RELAY_ROOT"
export REPLAY_WORKERS=1024 TRACE_OFFSET=300
ulimit -n 8192
for arm in dual relay single; do
    directory="holdout-$arm"
    bash restore.sh --keep-model-keys seed/keys.txt > "$directory-restore.json"
    bash receiver.sh start "$directory" "$arm"
    curl -fsS "$MASTER_ADMIN/get_all_keys" | sort > "$directory/keys-before.txt"
    curl -fsS -X POST "http://127.0.0.1:$PORT_B/flush_cache?timeout=30" > "$directory/pressure-flush.txt"
    bash timed_arm.sh "$RELAY_ROOT/$directory" pressure 32 60
    bash receiver.sh stop "$directory"
    python3 evidence.py "$directory" holder "$STORAGE_IP" pressure > "$directory/pressure-evidence.json"
done
export TRACE_OFFSET=0
directory=repeat-single
bash restore.sh --keep-model-keys seed/keys.txt > "$directory-restore.json"
bash receiver.sh start "$directory" single
curl -fsS "$MASTER_ADMIN/get_all_keys" | sort > "$directory/keys-before.txt"
curl -fsS -X POST "http://127.0.0.1:$PORT_B/flush_cache?timeout=30" > "$directory/mid-flush.txt"
bash timed_arm.sh "$RELAY_ROOT/$directory" mid 12 300
bash receiver.sh stop "$directory"
python3 evidence.py "$directory" holder "$STORAGE_IP" mid > "$directory/mid-evidence.json"
