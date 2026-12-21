#!/usr/bin/env bash
# Reuse the completed open-loop experiment's donor, Store, plan and byte reference.
set -euo pipefail
cd "$RELAY_ROOT"
export RELAY_PERCENT=0 CHECK_PAGES=48 RELAY_ROUTE_LOG=0 MC_STORE_TENT_NATIVE_RANGE_READS=1
output="${SHARE_OUTPUT:?Set SHARE_OUTPUT to the new result directory}"
python="$SGLANG_ENV/bin/python"
[[ -s "$output/order.json" && -s "$output/snapshot/setup.json" && -s plan.json ]]
[[ -s reference.json && -s seed/keys.txt && -s holder/segment.ready ]]
exec 9> "$RELAY_ROOT/replay.lock"
flock -n 9
current=
monitor=
cleanup() {
    if [[ -n $monitor ]]; then
        touch "$current/open.stop"
        wait "$monitor" || true
    fi
    if [[ -n $current && -s $current/B.pid ]]; then
        bash receiver.sh stop "$current" || true
    fi
}
trap cleanup EXIT
phase() {
    "$python" -u bandwidth_share.py "$1" "$output" --name "$name" --arm "$arm"
}
"$python" bandwidth_share.py schedule "$output" >"$output/schedule"
while read -r arm name digest; do
    if [[ -f $output/$name/verified ]]; then
        continue
    fi
    [[ ! -e $name && ! -e $output/$name ]]
    export RELAY_BANDWIDTH_PROFILE="$output/$arm.json"
    export RELAY_PROFILE_SHA256="$digest"
    date -u
    echo "Preparing $name"
    phase before
    current=$name
    bash prefix_arm.sh probe "$name" bandwidth-relay 0 start 9>&-
    phase probe
    python3 monitor.py "$name" open --ports "$PORT_A" "$PORT_B" \
        --nics mlx5_4 mlx5_5 mlx5_6 mlx5_7 >"$name/monitor.log" 2>&1 &
    monitor=$!
    sleep 6
    kill -0 "$monitor"
    [[ -s $name/open-monitor.jsonl ]]
    echo "Measuring $name"
    date -u
    phase time >"$name/load.log" 2>&1
    sleep 5
    touch "$name/open.stop"
    wait "$monitor"
    monitor=
    phase after
    phase serial
    bash receiver.sh stop "$name"
    current=
    phase pack
    touch "$output/$name/verified"
    echo "Verified $name"
done <"$output/schedule"
"$python" bandwidth_share.py analyze "$output" --tables >"$output/summary.json"
echo "Relay share comparison verified"
date -u
