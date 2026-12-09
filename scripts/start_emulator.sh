#!/usr/bin/env bash
# Start one headless Android emulator for a baseline run (or one shard of it).
#
#   scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port 5554 --grpc-port 8554 \
#                             --run-dir results/baseline/<run>[/shard-<i>of<n>]
#   scripts/start_emulator.sh AndroidWorldAvd4 5554 8554 results/baseline/<run>     (positional form)
#
#   --avd NAME          AVD name (must exist in ~/.android/avd)
#   --console-port P    even port 5554..5682; adb sees the device as emulator-P and uses P+1
#   --grpc-port G       gRPC port android_env connects to
#   --run-dir DIR       run dir inside this project; files go to DIR/runtime/
#   --writable          start WITHOUT -read-only (only for --perform-emulator-setup on a single
#                       instance; the AVD image on disk is then modified)
#   --tmpdir DIR        export TMPDIR / ANDROID_TMP=DIR for the emulator process (default: unchanged)
#   --wait SECONDS      how long to wait for sys.boot_completed (default 300; 0 = do not wait)
#
# Files written: DIR/runtime/emulator-<P>.log, emulator-<P>.pid, emulator-<P>.json
# Stop with scripts/stop_emulator.sh <run-dir> <console-port>.
#
# Why -read-only is the default
#   * The emulator refuses a second instance of one AVD without it ("-read-only: allow running
#     multiple instances of emulators on the same AVD, but cannot save snapshot"), so several
#     shards of one AVD need it.
#   * With it nothing is written back to the AVD image: every shard, every resume and every later
#     run boots from the same on-disk device state.  Without it each run changes the image (the four
#     AVDs on this server have already drifted apart that way).
#   * AndroidWorld does not need persistence across emulator restarts: task.initialize_task()
#     restores app state from snapshots stored inside the device image at setup time, and what a
#     task writes lives in the session overlay.
#   * Cost: a cold boot each start (-no-snapshot; about 37 s in checks/a11y_probe/emulator.log), and
#     first-time app setup must NOT be done this way (use --writable once, single instance).
#   Flags are the ones checks/a11y_probe used on this server with the pristine upstream env:
#     -no-snapshot -read-only -no-window -no-audio -gpu swiftshader_indirect
#
# Shared-server rules kept here: never `adb kill-server`; only the adb binary below is used; this
# script never touches a process it did not start; ports already in use are refused.
set -euo pipefail

J="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK="${JEV_ANDROID_SDK:-/home/hyunwoo/Android/Sdk}"
EMU="$SDK/emulator/emulator"
ADB="$SDK/platform-tools/adb"

AVD="" CONSOLE="" GRPC="" RUN_DIR="" READ_ONLY=1 WAIT=300 EMU_TMP=""
POS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --avd) AVD="$2"; shift 2 ;;
        --console-port|--console_port) CONSOLE="$2"; shift 2 ;;
        --grpc-port|--grpc_port) GRPC="$2"; shift 2 ;;
        --run-dir|--run_dir) RUN_DIR="$2"; shift 2 ;;
        --writable) READ_ONLY=0; shift ;;
        --tmpdir) EMU_TMP="$2"; shift 2 ;;
        --wait) WAIT="$2"; shift 2 ;;
        -h|--help) sed -n '2,38p' "${BASH_SOURCE[0]}"; exit 0 ;;
        --*) echo "[start_emulator] unknown option: $1" >&2; exit 2 ;;
        *) POS+=("$1"); shift ;;
    esac
done
[[ -z "$AVD" && ${#POS[@]} -ge 1 ]] && AVD="${POS[0]}"
[[ -z "$CONSOLE" && ${#POS[@]} -ge 2 ]] && CONSOLE="${POS[1]}"
[[ -z "$GRPC" && ${#POS[@]} -ge 3 ]] && GRPC="${POS[2]}"
[[ -z "$RUN_DIR" && ${#POS[@]} -ge 4 ]] && RUN_DIR="${POS[3]}"

die() { echo "[start_emulator] ERROR: $*" >&2; exit 1; }
port_in_use() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

[[ -n "$AVD" ]] || die "--avd <name> is required"
[[ "$CONSOLE" =~ ^[0-9]+$ ]] || die "--console-port <port> is required"
[[ "$GRPC" =~ ^[0-9]+$ ]] || die "--grpc-port <port> is required"
[[ -n "$RUN_DIR" ]] || die "--run-dir <dir> is required"
[[ "$WAIT" =~ ^[0-9]+$ ]] || die "--wait must be a number of seconds"
(( CONSOLE % 2 == 0 && CONSOLE >= 5554 && CONSOLE <= 5682 )) \
    || die "console port must be even and in 5554..5682 (got $CONSOLE)"
ADB_PORT=$((CONSOLE + 1))
(( GRPC != CONSOLE && GRPC != ADB_PORT )) || die "grpc port must differ from the console/adb ports"
[[ -x "$EMU" ]] || die "emulator binary not found: $EMU"
[[ -x "$ADB" ]] || die "adb binary not found: $ADB"
[[ -f "$HOME/.android/avd/$AVD.ini" ]] || die "AVD '$AVD' not found in $HOME/.android/avd"

RUN_DIR="$(realpath -m "$RUN_DIR")"
case "$RUN_DIR/" in "$J"/*) ;; *) die "run dir must be inside $J (got $RUN_DIR)" ;; esac
mkdir -p "$RUN_DIR/runtime"
RT="$RUN_DIR/runtime"
LOG="$RT/emulator-$CONSOLE.log"
PIDF="$RT/emulator-$CONSOLE.pid"
META="$RT/emulator-$CONSOLE.json"
SERIAL="emulator-$CONSOLE"

if [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    die "an emulator started from this run dir is still running (pid $(cat "$PIDF")); stop it first"
fi
for p in "$CONSOLE" "$ADB_PORT" "$GRPC"; do
    if port_in_use "$p"; then
        die "port $p is already in use (console=$CONSOLE adb=$ADB_PORT grpc=$GRPC); pick other ports"
    fi
done
# Another emulator may be registered under this serial even if its ports looked closed.
DEVICES="$("$ADB" devices 2>/dev/null || true)"
if grep -q "^$SERIAL[[:space:]]" <<< "$DEVICES"; then
    die "adb already lists $SERIAL; pick another console port"
fi

FLAGS=(-avd "$AVD" -port "$CONSOLE" -grpc "$GRPC" -no-snapshot)
(( READ_ONLY )) && FLAGS+=(-read-only)
FLAGS+=(-no-window -no-audio -gpu swiftshader_indirect)

if [[ -n "$EMU_TMP" ]]; then
    mkdir -p "$EMU_TMP"; EMU_TMP="$(cd "$EMU_TMP" && pwd)"
    export TMPDIR="$EMU_TMP" ANDROID_TMP="$EMU_TMP"
fi

echo "[start_emulator] $EMU ${FLAGS[*]}"
echo "[start_emulator] log: $LOG"
{
    echo "===== $(date '+%Y-%m-%d %H:%M:%S') start: $EMU ${FLAGS[*]}"
} >> "$LOG"
setsid nohup "$EMU" "${FLAGS[@]}" >> "$LOG" 2>&1 < /dev/null &
PID=$!
sleep 2
# setsid may fork; make sure the pid we record is the emulator process of THIS launch.
if ! kill -0 "$PID" 2>/dev/null || ! tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | grep -q -- "-port $CONSOLE "; then
    CAND="$(pgrep -u "$(id -u)" -f -- "-avd $AVD -port $CONSOLE -grpc $GRPC " | head -n 1 || true)"
    [[ -n "$CAND" ]] || { tail -n 20 "$LOG" >&2; die "emulator process did not start (see $LOG)"; }
    PID="$CAND"
fi
echo "$PID" > "$PIDF"
cat > "$META" <<EOF
{"avd": "$AVD", "console_port": $CONSOLE, "adb_port": $ADB_PORT, "grpc_port": $GRPC,
 "serial": "$SERIAL", "pid": $PID, "read_only": $READ_ONLY, "flags": "${FLAGS[*]}",
 "emulator": "$EMU", "adb": "$ADB", "tmpdir": "${EMU_TMP}", "log": "$LOG",
 "started": "$(date '+%Y-%m-%d %H:%M:%S')", "host": "$(hostname)"}
EOF
echo "[start_emulator] pid $PID -> $PIDF"

if (( WAIT == 0 )); then
    echo "[start_emulator] not waiting for boot (--wait 0)"
    exit 0
fi
START=$(date +%s)
while true; do
    kill -0 "$PID" 2>/dev/null || { tail -n 30 "$LOG" >&2; die "emulator exited during boot (see $LOG)"; }
    BOOTED="$("$ADB" -s "$SERIAL" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r\n' || true)"
    if [[ "$BOOTED" == "1" ]]; then
        break
    fi
    if (( $(date +%s) - START > WAIT )); then
        die "no sys.boot_completed after ${WAIT}s; the emulator (pid $PID) is still running, see $LOG"
    fi
    sleep 3
done
SIZE="$("$ADB" -s "$SERIAL" shell wm size 2>/dev/null | tr -d '\r' | tail -n 1 || true)"
echo "[start_emulator] $SERIAL booted in $(( $(date +%s) - START )) s; ${SIZE:-wm size unknown} (the agent assumes 1080x2400)"
echo "[start_emulator] ready: console_port=$CONSOLE grpc_port=$GRPC"
