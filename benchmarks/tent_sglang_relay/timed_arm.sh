#!/usr/bin/env bash
set -euo pipefail

directory=$1
label=$2
rate=$3
seconds=$4
cd "$directory"
[[ ! -e $label.jsonl && ! -e $label.stop ]]
nic_options=()
if [[ ${FOUR_NIC_RUN:-0} == 1 ]]; then
    nic_options=(--nics mlx5_4 mlx5_5 mlx5_6 mlx5_7)
fi
python3 "$RELAY_ROOT/monitor.py" . "$label" --ports "$PORT_A" "$PORT_B" "${nic_options[@]}" >"$label-monitor.log" 2>&1 &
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
if [[ ${FOUR_NIC_RUN:-0} == 1 || $label == mid || $label == high || $label == pressure || $label == trace ]]; then
    client="$SGLANG_ENV/bin/python"
    options=(--async-client)
fi
"$client" "$RELAY_ROOT/replay.py" "$RELAY_ROOT/conversation_trace.jsonl" . "${options[@]}" \
    --ports "$PORT_A" "$PORT_B" --phase repeat --label "$label" --rate "$rate" --seconds "$seconds" \
    --workers "${REPLAY_WORKERS:-192}" --trace-offset "${TRACE_OFFSET:-0}"
