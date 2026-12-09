#!/usr/bin/env bash
# Stop a dense server started by scripts/start_server.sh and confirm the GPU is released.
#
#   scripts/stop_server.sh <run-dir>          (the directory that holds server.pid)
#   scripts/stop_server.sh <run-dir> --force  (SIGKILL that one pid if SIGTERM is not enough)
#
# Only the pid in <run-dir>/server.pid is signalled, and only if its command line is
# our jev.server.dense_server and it belongs to the current user.
set -euo pipefail

RUN_DIR="${1:-}"; FORCE=0
[[ "${2:-}" == "--force" ]] && FORCE=1
[[ -n "$RUN_DIR" && -d "$RUN_DIR" ]] || { echo "usage: stop_server.sh <run-dir> [--force]" >&2; exit 2; }
PID_FILE="$RUN_DIR/server.pid"
[[ -f "$PID_FILE" ]] || { echo "[stop_server] no pid file in $RUN_DIR" >&2; exit 1; }
PID="$(cat "$PID_FILE")"
GPU="$(sed -n 's/.*"gpu": \([0-9]*\).*/\1/p' "$RUN_DIR/server_launch.json" 2>/dev/null || true)"

if kill -0 "$PID" 2>/dev/null; then
    CMDLINE="$(tr '\0' ' ' < "/proc/$PID/cmdline")"
    OWNER="$(stat -c %U "/proc/$PID")"
    if [[ "$CMDLINE" != *"jev.server.dense_server"* || "$OWNER" != "$(id -un)" ]]; then
        echo "[stop_server] pid $PID is not our dense server (owner=$OWNER cmd=$CMDLINE); not touching it" >&2
        exit 1
    fi
    echo "[stop_server] SIGTERM -> $PID"
    kill -TERM "$PID"
    for _ in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$PID" 2>/dev/null; then
        if [[ $FORCE -eq 1 ]]; then
            echo "[stop_server] still alive after 60s, SIGKILL -> $PID"
            kill -KILL "$PID"; sleep 2
        else
            echo "[stop_server] pid $PID still alive after 60s (a generation may be in flight). Re-run with --force." >&2
            exit 1
        fi
    fi
    echo "[stop_server] pid $PID has exited"
else
    echo "[stop_server] pid $PID is not running"
fi
rm -f "$PID_FILE"

if [[ -n "$GPU" ]]; then
    for _ in $(seq 1 20); do
        USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')"
        (( USED < 100 )) && break
        sleep 1
    done
    echo "[stop_server] GPU $GPU memory.used = ${USED} MiB"
    (( USED < 100 )) || { echo "[stop_server] WARNING: GPU $GPU still shows ${USED} MiB (another process?)" >&2; exit 1; }
fi
