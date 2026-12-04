#!/usr/bin/env bash
set -euo pipefail

directory=$1
label=$2
rate=$3
seconds=$4
cd "$directory"
[[ ! -e $label.jsonl && ! -e $label.stop ]]
python3 "$RELAY_ROOT/monitor.py" . "$label" --ports "$PORT_A" "$PORT_B" >"$label-monitor.log" 2>&1 &
monitor_pid=$!
finish_monitor() {
    touch "$label.stop"
    wait "$monitor_pid"
}
trap finish_monitor EXIT
until [[ -s $label-monitor.jsonl ]]; do
    kill -0 "$monitor_pid"
    sleep 0.2
done
client=python3
options=()
if [[ $label == mid || $label == high || $label == pressure || $label == trace ]]; then
    client="$SGLANG_ENV/bin/python"
    options=(--async-client)
fi
"$client" "$RELAY_ROOT/replay.py" "$RELAY_ROOT/conversation_trace.jsonl" . "${options[@]}" \
    --ports "$PORT_A" "$PORT_B" --phase repeat --label "$label" --rate "$rate" --seconds "$seconds" \
    --workers "${REPLAY_WORKERS:-192}" --trace-offset "${TRACE_OFFSET:-0}"
