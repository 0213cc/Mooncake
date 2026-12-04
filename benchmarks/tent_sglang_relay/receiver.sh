#!/usr/bin/env bash
set -euo pipefail

action=$1
export RUN_NAME=$2
directory="$RELAY_ROOT/$RUN_NAME"
if [[ $action == start ]]; then
    arm=$3
    mkdir "$directory"
    setsid bash "$RELAY_ROOT/worker.sh" "$arm" B >"$directory/B.log" 2>&1 </dev/null &
    receiver=$!
    echo "$receiver" > "$directory/B.pid"
    for ((attempt=0; attempt<180; attempt++)); do
        if curl -fsS --max-time 8 "http://127.0.0.1:$PORT_B/health" >/dev/null 2>&1; then
            exit 0
        fi
        kill -0 "$receiver"
        sleep 2
    done
    exit 1
fi
[[ $action == stop ]]
receiver=$(cat "$directory/B.pid")
[[ $(ps -o pgid= -p "$receiver" | tr -d ' ') == "$receiver" ]]
grep -Fzxq "RELAY_RUN=$directory" "/proc/$receiver/environ"
grep -Fzxq 'RELAY_INSTANCE=B' "/proc/$receiver/environ"
kill -TERM -- "-$receiver"
for ((attempt=0; attempt<60; attempt++)); do
    if ! ps -eo pgid=,stat= | awk -v group="$receiver" '$1==group && $2 !~ /^Z/ { active=1 } END { exit !active }'; then
        exit 0
    fi
    sleep 1
done
exit 1
