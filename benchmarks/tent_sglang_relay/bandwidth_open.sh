#!/usr/bin/env bash
# The donor is already running. Its 112 GiB remote segment must be the only one
# mounted until the prefill pass finishes and its key set has settled.
set -euo pipefail
cd "$RELAY_ROOT"
export RELAY_PERCENT=0 CHECK_PAGES=48 RELAY_ROUTE_LOG=0 MC_STORE_TENT_NATIVE_RANGE_READS=1
output="${REPLAY_OUTPUT:?Set REPLAY_OUTPUT to a private result directory}"
python="$SGLANG_ENV/bin/python"
[[ -s "$output/order.json" && -s plan.json && -s seed/A.pid ]]
[[ $(sha256sum "$output/profile.json" | cut -d' ' -f1) == "$RELAY_PROFILE_SHA256" ]]
exec 9> "$RELAY_ROOT/replay.lock"
flock -n 9

if [[ ${1:-} == warm ]]; then
    [[ ! -e holder/segment.pid && ! -e seed/requests.jsonl && ! -e $output/snapshot ]]
    "$python" -u bandwidth_open.py warm "$output"
    env LD_LIBRARY_PATH="$TENT_LIBS" PYTHONPATH="$RELAY_OVERLAY" \
        MC_USE_TENT=1 MC_TENT_CONF="$RELAY_ROOT/holder/engine.json" \
        "$python" bandwidth_open.py remote "$output"
    nohup setsid env LD_LIBRARY_PATH="$TENT_LIBS" PYTHONPATH="$RELAY_OVERLAY" \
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
    "$python" bandwidth_open.py freeze "$output"
    echo "Verified remote snapshot"
    date -u
    exit 0
fi

[[ ${1:-} == replay && -s $output/snapshot/setup.json && -s seed/keys.txt ]]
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
    "$python" -u bandwidth_open.py "$1" "$output" --name "$name" --arm "$arm"
}
"$python" bandwidth_replay.py schedule "$output" >"$output/schedule"
while read -r arm name; do
    if [[ -f $output/$name/verified ]]; then
        continue
    fi
    [[ ! -e $name && ! -e $output/$name ]]
    date -u
    echo "Preparing $name"
    phase before
    current=$name
    bash prefix_arm.sh probe "$name" "bandwidth-$arm" 0 start 9>&-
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
"$python" bandwidth_open.py analyze "$output" >"$output/summary.json"
echo "Open-loop replay verified"
date -u
