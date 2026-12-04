#!/usr/bin/env bash
set -euo pipefail

arm=$1
holder=$2
storage_ip=$3
trace=$4
cd "$RELAY_ROOT/$arm"
[[ $arm == direct || $arm == relay ]]
[[ ! -e A.pid && ! -e B.pid && ! -e formal.jsonl ]]
for instance in A B; do
    setsid bash "$RELAY_ROOT/worker.sh" "$arm" "$instance" >"$instance.log" 2>&1 </dev/null &
    echo $! >"$instance.pid"
done
for port in "$PORT_A" "$PORT_B"; do
    ready=0
    for ((attempt=0; attempt<180; attempt++)); do
        if curl -fsS --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=1; break; fi
        kill -0 "$(cat A.pid)" "$(cat B.pid)"
        sleep 3
    done
    [[ $ready == 1 ]]
done
python3 "$RELAY_ROOT/replay.py" "$trace" . --ports "$PORT_A" "$PORT_B" --smoke >smoke.log 2>&1
python3 "$RELAY_ROOT/evidence.py" . "$holder" "$storage_ip" smoke >smoke-evidence.json
python3 - "$arm" <<'PY'
import json
import sys

with open("smoke-evidence.json") as stream:
    totals = json.load(stream)["phases"]["repeat"]["totals"]
if not totals.get("remote_bytes") or bool(totals.get("relay_bytes")) != (sys.argv[1] == "relay"):
    raise SystemExit(f"Unexpected smoke-test routing: {totals}")
PY
python3 "$RELAY_ROOT/audit_gpus.py" . "$(cat "$holder/segment.pid")" >audit.log 2>&1 &
audit_pid=$!
trap 'touch audit.stop; wait "$audit_pid"' EXIT
python3 "$RELAY_ROOT/replay.py" "$trace" . --ports "$PORT_A" "$PORT_B" >formal.log 2>&1
python3 "$RELAY_ROOT/evidence.py" . "$holder" "$storage_ip" formal >formal-evidence.json
