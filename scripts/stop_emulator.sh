#!/usr/bin/env bash
# Stop an emulator that scripts/start_emulator.sh started from this run dir.
#
#   scripts/stop_emulator.sh <run-dir> <console-port>
#
# Only the process whose pid is in <run-dir>/runtime/emulator-<port>.pid is touched, and only if
# its command line still shows that console port.  Asks the emulator to quit through its console
# (`adb emu kill`), then falls back to SIGTERM on that pid.  Never runs `adb kill-server`.
set -euo pipefail

SDK="${JEV_ANDROID_SDK:-/home/hyunwoo/Android/Sdk}"
ADB="$SDK/platform-tools/adb"
[[ $# -eq 2 ]] || { sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 2; }
RUN_DIR="$(cd "$1" && pwd)"
CONSOLE="$2"
PIDF="$RUN_DIR/runtime/emulator-$CONSOLE.pid"
[[ -f "$PIDF" ]] || { echo "[stop_emulator] no pid file: $PIDF" >&2; exit 1; }
PID="$(cat "$PIDF")"
if ! kill -0 "$PID" 2>/dev/null; then
    echo "[stop_emulator] pid $PID is not running; removing the pid file"
    rm -f "$PIDF"; exit 0
fi
if ! tr '\0' ' ' < "/proc/$PID/cmdline" | grep -q -- "-port $CONSOLE "; then
    echo "[stop_emulator] pid $PID is not an emulator on console port $CONSOLE; not touching it" >&2
    exit 1
fi
"$ADB" -s "emulator-$CONSOLE" emu kill >/dev/null 2>&1 || true
for _ in $(seq 1 30); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 1
done
if kill -0 "$PID" 2>/dev/null; then
    echo "[stop_emulator] still running after 30 s; sending SIGTERM to pid $PID"
    kill "$PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
        kill -0 "$PID" 2>/dev/null || break
        sleep 1
    done
fi
if kill -0 "$PID" 2>/dev/null; then
    echo "[stop_emulator] pid $PID did not exit; left running (no SIGKILL is sent)" >&2
    exit 1
fi
rm -f "$PIDF"
echo "[stop_emulator] emulator-$CONSOLE (pid $PID) stopped"
