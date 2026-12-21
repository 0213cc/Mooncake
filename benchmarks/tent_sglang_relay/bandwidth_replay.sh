#!/usr/bin/env bash
# Run one or more frozen, counterbalanced blocks on an already warmed Store.
set -euo pipefail
cd "$RELAY_ROOT"
export RELAY_PERCENT=0 CHECK_PAGES=48 RELAY_ROUTE_LOG=0 MC_STORE_TENT_NATIVE_RANGE_READS=1
output="${REPLAY_OUTPUT:?Set REPLAY_OUTPUT to a private result directory}"
[[ -f "$output/order.json" && -s seed/keys.txt && -s holder/warmed-placement.json ]]
[[ $(sha256sum "$output/profile.json" | cut -d' ' -f1) == "$RELAY_PROFILE_SHA256" ]]
exec 9> "$RELAY_ROOT/replay.lock"
flock -n 9
current=
monitor=
cleanup() {
    if [[ -n $monitor ]]; then
        touch "$current/pairs.stop"
        wait "$monitor" || true
    fi
    if [[ -n $current && -s $current/B.pid ]]; then
        bash receiver.sh stop "$current" || true
    fi
}
trap cleanup EXIT
python3 bandwidth_replay.py schedule "$output" > "$output/schedule"
while read -r arm name; do
    if [[ -f $output/$name/verified ]]; then
        continue
    fi
    [[ ! -e $name && ! -e $output/$name ]]
    date -u
    echo "Preparing $name"
    python3 bandwidth_replay.py before "$output" --run "$name" --arm "$arm"
    current=$name
    bash prefix_arm.sh singles "$name" "bandwidth-$arm" 0 start
    python3 bandwidth_replay.py timed "$output" --run "$name" --arm "$arm"
    # No overlap or arrival backlog during this separate byte-matched diagnostic.
    bash prefix_arm.sh pairs "$name" "bandwidth-$arm" 0 resident
    for ext in .jsonl -before.json -after.json -prime.json; do
        mv "$name/pairs$ext" "$name/isolated$ext"
    done
    python3 monitor.py "$name" pairs --ports "$PORT_A" "$PORT_B" \
        --nics mlx5_4 mlx5_5 mlx5_6 mlx5_7 >"$name/monitor.log" 2>&1 &
    monitor=$!
    sleep 6
    kill -0 "$monitor"
    [[ -s $name/pairs-monitor.jsonl ]]
    echo "Measuring $name"
    date -u
    "$SGLANG_ENV/bin/python" relay_load.py pairs . "$name" --instance B --port "$PORT_B" \
        --rate 12 --seconds 600 --rounds 3 --workers 64 --flush-each-batch >"$name/load.log" 2>&1
    sleep 5
    touch "$name/pairs.stop"
    wait "$monitor"
    monitor=
    python3 bandwidth_replay.py after "$output" --run "$name" --arm "$arm"
    bash receiver.sh stop "$name"
    current=
    python3 evidence.py "$name" holder "$STORAGE_IP" pairs >"$name/pairs-evidence.json"
    python3 bandwidth_replay.py pack "$output" --run "$name"
    touch "$output/$name/verified"
    echo "Verified $name"
done < "$output/schedule"
python3 bandwidth_replay.py snapshot "$output"
python3 bandwidth_replay.py analyze "$output" > "$output/summary.json"
echo "Replay verified"
date -u
