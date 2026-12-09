#!/usr/bin/env bash
# Stop an engine started by scripts/ab_start_engine.sh and confirm its GPU is released.
#
#   scripts/ab_stop_engine.sh <run-dir>          (the dir given to ab_start_engine.sh; pid in <run-dir>/engine/engine.pid)
#   scripts/ab_stop_engine.sh <run-dir> --force  (SIGKILL that one pid if SIGTERM is not enough)
#
# Only the pid in <run-dir>/engine/engine.pid is signalled, and only if its command line
# contains jev.ab.engine.server and it belongs to the current user.
set -euo pipefail

RUN_DIR="${1:-}"; FORCE=0
[[ "${2:-}" == "--force" ]] && FORCE=1
[[ -n "$RUN_DIR" && -d "$RUN_DIR" ]] || { echo "usage: ab_stop_engine.sh <run-dir> [--force]" >&2; exit 2; }
LOG_DIR="$RUN_DIR/engine"
[[ -d "$LOG_DIR" ]] || LOG_DIR="$RUN_DIR"          # also accept the engine dir itself
PID_FILE="$LOG_DIR/engine.pid"
[[ -f "$PID_FILE" ]] || { echo "[ab_stop_engine] no pid file $PID_FILE" >&2; exit 1; }
PID="$(cat "$PID_FILE")"
GPU="$(sed -n 's/.*"gpu": "\([0-9]*\)".*/\1/p' "$LOG_DIR/engine_start.json" 2>/dev/null || true)"

if kill -0 "$PID" 2>/dev/null; then
    CMDLINE="$(tr '\0' ' ' < "/proc/$PID/cmdline")"
    OWNER="$(stat -c %U "/proc/$PID")"
    if [[ "$CMDLINE" != *"jev.ab.engine.server"* || "$OWNER" != "$(id -un)" ]]; then
        echo "[ab_stop_engine] pid $PID is not our engine (owner=$OWNER cmd=$CMDLINE); not touching it" >&2
        exit 1
    fi
    echo "[ab_stop_engine] SIGTERM -> $PID"
    kill -TERM "$PID"
    for _ in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$PID" 2>/dev/null; then
        if [[ $FORCE -eq 1 ]]; then
            echo "[ab_stop_engine] still alive after 60s, SIGKILL -> $PID"
            kill -KILL "$PID"; sleep 2
        else
            echo "[ab_stop_engine] pid $PID still alive after 60s (a call may be in flight). Re-run with --force." >&2
            exit 1
        fi
    fi
    echo "[ab_stop_engine] pid $PID has exited"
else
    echo "[ab_stop_engine] pid $PID is not running"
fi
rm -f "$PID_FILE"

if [[ -n "$GPU" ]]; then
    USED=""
    for _ in $(seq 1 20); do
        USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')"
        (( USED < 100 )) && break
        sleep 1
    done
    echo "[ab_stop_engine] nvidia-smi: $(nvidia-smi --query-gpu=index,memory.used,name --format=csv,noheader -i "$GPU")"
    (( USED < 100 )) || { echo "[ab_stop_engine] WARNING: GPU $GPU still shows ${USED} MiB (another process?)" >&2; exit 1; }
else
    echo "[ab_stop_engine] no GPU recorded for this engine (fake backend)"
fi
