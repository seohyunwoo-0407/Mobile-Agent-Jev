#!/usr/bin/env bash
# Run the A->B loop (S2) (or one shard of it) against a running A->B engine and a running emulator.
#
#   scripts/ab_run.sh --run-name NAME --engine-url http://127.0.0.1:8021 \
#                     --console-port 5554 --grpc-port 8554 \
#                     [--shard I --num-shards N] [--tasks A,B,...] [--detach] \
#                     [-- <extra args for python -m jev.ab.orchestrator.run_ab>]
#
#   --run-name NAME      results go to results/ab/NAME[/shard-<I>of<N>]/
#   --engine-url URL     jev.ab.engine.server base URL (no /v1), started with scripts/ab_start_engine.sh
#   --console-port P     emulator console port (device emulator-P)
#   --grpc-port G        emulator gRPC port
#   --shard I --num-shards N   0-based shard I of N over the fixed (alphabetical) task list
#   --tasks A,B          only these tasks (combined with a shard if both are given)
#   --detach             run in the background (nohup); pid in <run_dir>/runner/launcher.pid
#   --skip-checks        do not check /health, `adb devices` and emulator ownership here
#                        (run_ab.py still checks ownership and the engine prompt version)
#   --i-own-this-emulator  accept an emulator that scripts/start_emulator.sh did not start for
#                        this run dir (also passed to run_ab.py)
#   extra args after --  e.g. --type-mode always_tap, --fallback-operator true, --mask-q1 false,
#                        --b-reverse-check true, --alphabet AZaz09_62, --extra-settle-s 1.0
#
# Start / stop an emulator for this run dir with the S0 scripts:
#   scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port P --grpc-port G \
#                             --run-dir results/ab/NAME[/shard-<I>of<N>]
#   scripts/stop_emulator.sh results/ab/NAME[/shard-<I>of<N>] P
#
# Refusals before anything starts: a runner or launcher of this run dir is still alive
# (<run_dir>/runner/runner.pid, launcher.pid); emulator-<P> was not started for this run dir;
# the engine is not healthy.  Resume: run the same command again (completed tasks are skipped,
# errored tasks are run again, upstream behaviour).
#
# What this launcher sets (same as scripts/run_baseline.sh):
#   TMPDIR=<run_dir>/runtime/emulator-<P>, PYTHONDONTWRITEBYTECODE=1, the android_world python
# Log: <run_dir>/runner/run_<YYYYmmdd_HHMMSS>.log
set -euo pipefail

J="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${JEV_EVAL_PYTHON:-/home/hyunwoo/miniconda3/envs/android_world/bin/python}"
ADB="${JEV_ADB:-/home/hyunwoo/Android/Sdk/platform-tools/adb}"
RESULTS_ROOT="${JEV_AB_RESULTS_ROOT:-$J/results/ab}"

RUN_NAME="" ENGINE_URL="" CONSOLE="" GRPC="" SHARD="" NUM_SHARDS="" TASKS="" DETACH=0 SKIP=0 OWN=0
EXTRA=()
ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-name) RUN_NAME="$2"; shift 2 ;;
        --engine-url) ENGINE_URL="$2"; shift 2 ;;
        --console-port) CONSOLE="$2"; shift 2 ;;
        --grpc-port) GRPC="$2"; shift 2 ;;
        --shard) SHARD="$2"; shift 2 ;;
        --num-shards) NUM_SHARDS="$2"; shift 2 ;;
        --tasks) TASKS="$2"; shift 2 ;;
        --detach) DETACH=1; shift ;;
        --skip-checks) SKIP=1; shift ;;
        --i-own-this-emulator) OWN=1; shift ;;
        -h|--help) sed -n '2,36p' "${BASH_SOURCE[0]}"; exit 0 ;;
        --) shift; EXTRA=("$@"); break ;;
        *) echo "[ab_run] unknown argument: $1" >&2; exit 2 ;;
    esac
done

die() { echo "[ab_run] ERROR: $*" >&2; exit 1; }
[[ -n "$RUN_NAME" ]] || die "--run-name is required"
[[ "$RUN_NAME" != */* ]] || die "--run-name must not contain '/'"
[[ -n "$ENGINE_URL" ]] || die "--engine-url is required (e.g. http://127.0.0.1:8021)"
[[ "$CONSOLE" =~ ^[0-9]+$ ]] || die "--console-port is required"
[[ "$GRPC" =~ ^[0-9]+$ ]] || die "--grpc-port is required"
if [[ -n "$SHARD" || -n "$NUM_SHARDS" ]]; then
    [[ "$SHARD" =~ ^[0-9]+$ && "$NUM_SHARDS" =~ ^[0-9]+$ ]] || die "--shard and --num-shards go together"
    (( SHARD < NUM_SHARDS )) || die "need 0 <= shard < num-shards"
fi
[[ -x "$PY" ]] || die "eval python not found: $PY"
[[ -x "$ADB" ]] || die "adb binary not found: $ADB"

RUN_DIR="$RESULTS_ROOT/$RUN_NAME"
[[ -n "$NUM_SHARDS" ]] && RUN_DIR="$RUN_DIR/shard-${SHARD}of${NUM_SHARDS}"
EVAL_TMP="$RUN_DIR/runtime/emulator-$CONSOLE"
mkdir -p "$RUN_DIR/runner" "$EVAL_TMP"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
EVAL_TMP="$RUN_DIR/runtime/emulator-$CONSOLE"

for f in "$RUN_DIR/runner/runner.pid" "$RUN_DIR/runner/launcher.pid"; do
    [[ -f "$f" ]] || continue
    OP="$(tr -dc '0-9' < "$f")"
    [[ -n "$OP" && "$OP" != "$$" ]] || continue
    if kill -0 "$OP" 2>/dev/null || [[ -d "/proc/$OP" ]]; then
        die "a runner of this run dir is still alive (pid $OP in $f); not starting a second one"
    fi
done

check_emulator_owner() {
    local pidf="$RUN_DIR/runtime/emulator-$CONSOLE.pid" epid cmd
    local hint="start it with scripts/start_emulator.sh --run-dir $RUN_DIR, or pass --i-own-this-emulator"
    [[ -f "$pidf" ]] || die "no $pidf: emulator-$CONSOLE was not started for this run dir ($hint)"
    epid="$(tr -dc '0-9' < "$pidf")"
    [[ -n "$epid" && -d "/proc/$epid" ]] || die "emulator pid '$epid' from $pidf is not running ($hint)"
    [[ "$(stat -c %u "/proc/$epid")" == "$(id -u)" ]] \
        || die "emulator pid $epid from $pidf belongs to another user"
    cmd="$(tr '\0' ' ' < "/proc/$epid/cmdline") "
    [[ "$cmd" == *"-port $CONSOLE "* && "$cmd" == *"-grpc $GRPC "* ]] \
        || die "pid $epid from $pidf is not an emulator with -port $CONSOLE -grpc $GRPC: ${cmd:0:200}"
    echo "[ab_run] emulator-$CONSOLE is ours: pid $epid"
}
if (( ! SKIP )); then
    curl -sf --max-time 10 "${ENGINE_URL%/}/health" > /dev/null \
        || die "engine not healthy: ${ENGINE_URL%/}/health (start it with scripts/ab_start_engine.sh)"
    # `adb devices` only reads the device list of the shared server.
    DEVICES="$("$ADB" devices 2>/dev/null || true)"
    grep -q "^emulator-$CONSOLE[[:space:]]*device" <<< "$DEVICES" \
        || die "emulator-$CONSOLE is not listed as 'device' by adb (start it with scripts/start_emulator.sh)"
    (( OWN )) || check_emulator_owner
fi

if (( DETACH )); then
    ARGS=()
    for a in "${ORIG_ARGS[@]}"; do [[ "$a" == "--detach" ]] || ARGS+=("$a"); done
    setsid nohup "${BASH_SOURCE[0]}" "${ARGS[@]}" > "$RUN_DIR/runner/launcher.out" 2>&1 < /dev/null &
    echo $! > "$RUN_DIR/runner/launcher.pid"
    echo "[ab_run] detached, pid $(cat "$RUN_DIR/runner/launcher.pid"); output: $RUN_DIR/runner/launcher.out"
    exit 0
fi

export TMPDIR="$EVAL_TMP"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$RUN_DIR/runner/run_${STAMP}.log"

CMD=("$PY" -m jev.ab.orchestrator.run_ab
     --results-root "$RESULTS_ROOT" --run-name "$RUN_NAME"
     --engine-url "$ENGINE_URL" --console-port "$CONSOLE" --grpc-port "$GRPC" --adb-path "$ADB")
[[ -n "$NUM_SHARDS" ]] && CMD+=(--shard "$SHARD" --num-shards "$NUM_SHARDS")
[[ -n "$TASKS" ]] && CMD+=(--tasks "$TASKS")
(( OWN )) && CMD+=(--i-own-this-emulator)
(( ${#EXTRA[@]} )) && CMD+=("${EXTRA[@]}")

{
    echo "[ab_run] start: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "[ab_run] run dir: $RUN_DIR"
    echo "[ab_run] engine URL: $ENGINE_URL   emulator console=$CONSOLE grpc=$GRPC"
    echo "[ab_run] TMPDIR: $TMPDIR"
    echo "[ab_run] command: ${CMD[*]}"
} | tee -a "$LOG"

START=$(date +%s)
cd "$J"
set +e
"${CMD[@]}" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e
ELAPSED=$(( $(date +%s) - START ))
printf '[ab_run] end: %s   exit code %d   elapsed %02d:%02d:%02d (%d seconds)\n' \
    "$(date '+%Y-%m-%d %H:%M:%S')" "$RC" $((ELAPSED / 3600)) $(((ELAPSED % 3600) / 60)) $((ELAPSED % 60)) "$ELAPSED" \
    | tee -a "$LOG"
echo "[ab_run] summary: $PY -m jev.ab.tools.summarize_ab --run-dir $RESULTS_ROOT/$RUN_NAME" | tee -a "$LOG"
exit "$RC"
