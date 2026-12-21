#!/usr/bin/env bash
# Two submission modes per process, using the original Store throughout.
set -euo pipefail
driver=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$RELAY_ROOT"
output="${BATCH_OUTPUT:?Set BATCH_OUTPUT}"
python="$SGLANG_ENV/bin/python"
export PYTHONPATH="$driver:$RELAY_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export RELAY_PERCENT=0 CHECK_PAGES=48 RELAY_ROUTE_LOG=0 MC_STORE_TENT_NATIVE_RANGE_READS=1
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
    "$python" -u "$driver/bandwidth_batch.py" "$1" "$output" --name "$name" --arm "$arm"
}
"$python" "$driver/bandwidth_batch.py" schedule "$output" >"$output/schedule"
while read -r arm name policy profile digest; do
    if [[ -f $output/$name/verified ]]; then
        continue
    fi
    [[ ! -e $name && ! -e $output/$name ]]
    export RELAY_BANDWIDTH_PROFILE="$output/$profile.json"
    export RELAY_PROFILE_SHA256="$digest"
    date -u
    echo "Preparing $name"
    phase before
    current=$name
    bash restore.sh --keep-model-keys seed/keys.txt > "$name-restore.log" 2>&1
    bash receiver.sh start "$name" "bandwidth-$policy" 9>&-
    bash prefix_arm.sh probe "$name" "bandwidth-$policy" 0 resident 9>&-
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
"$python" "$driver/bandwidth_batch.py" analyze "$output" --tables >"$output/summary.json"
echo "HTTP comparison verified"
date -u
