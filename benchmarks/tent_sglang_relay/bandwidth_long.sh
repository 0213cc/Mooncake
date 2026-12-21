#!/usr/bin/env bash
# Warm a fresh remote-only prefix set, then compare three single-input schedules.
set -euo pipefail
driver=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$RELAY_ROOT"
output="${LONG_OUTPUT:?Set LONG_OUTPUT}"
python="$SGLANG_ENV/bin/python"
export PYTHONPATH="$driver:$RELAY_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export RELAY_PERCENT=0 CHECK_PAGES=48 RELAY_ROUTE_LOG=0 MC_STORE_TENT_NATIVE_RANGE_READS=1
[[ -s "$output/order.json" && -s plan.json && -s seed/A.pid ]]
exec 9> "$RELAY_ROOT/replay.lock"
flock -n 9
if [[ ${1:-} == warm ]]; then
    [[ ! -e holder/segment.pid && ! -e seed/requests.jsonl && ! -e $output/snapshot ]]
    "$python" -u "$driver/bandwidth_long.py" warm "$output"
    env LD_LIBRARY_PATH="$TENT_LIBS" PYTHONPATH="$RELAY_OVERLAY:$PYTHONPATH" \
        MC_USE_TENT=1 MC_TENT_CONF="$RELAY_ROOT/holder/engine.json" \
        "$python" "$driver/bandwidth_long.py" remote "$output"
    nohup setsid env LD_LIBRARY_PATH="$TENT_LIBS" PYTHONPATH="$RELAY_OVERLAY:$PYTHONPATH" \
        MC_USE_TENT=1 MC_TENT_CONF="$RELAY_ROOT/holder/engine.json" GLOG_logtostderr=1 \
        "$python" -u segments.py holder "$INFERENCE_IP" "$INFERENCE_IP:$MASTER_PORT" \
        mlx5_4,mlx5_5,mlx5_6,mlx5_7 32768 >holder/log 2>&1 </dev/null 9>&- &
    echo $! >holder/segment.pid
    for ((attempt=0; attempt<120; attempt++)); do
        kill -0 "$(cat holder/segment.pid)"
        [[ ! -s holder/segment.ready ]] || break
        sleep 1
    done
    [[ -s holder/segment.ready ]]
    "$python" "$driver/bandwidth_long.py" freeze "$output"
    echo "Verified remote snapshot"
    date -u
    exit 0
fi

[[ ${1:-} == replay && -s holder/segment.ready && -s $output/snapshot/setup.json && -s seed/keys.txt ]]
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
    "$python" -u "$driver/bandwidth_long.py" "$1" "$output" --name "$name" --arm "$arm"
}
"$python" "$driver/bandwidth_long.py" schedule "$output" >"$output/schedule"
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
"$python" "$driver/bandwidth_long.py" analyze "$output" --tables >"$output/summary.json"
echo "Long-prefix comparison verified"
date -u
