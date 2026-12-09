#!/usr/bin/env bash
# Run the baseline (or one shard of it) against a running model server and a running emulator.
#
#   scripts/run_baseline.sh --run-name NAME --base-url http://127.0.0.1:8011/v1 \
#                           --console-port 5554 --grpc-port 8554 \
#                           [--shard I --num-shards N] [--tasks A,B,...] [--no-record] \
#                           [--detach] [-- <extra args for jev/baseline/run_baseline.py>]
#
#   --run-name NAME      results go to results/baseline/NAME[/shard-<I>of<N>]/
#   --base-url URL       OpenAI-compatible endpoint of jev/server/dense_server.py (.../v1)
#   --console-port P     emulator console port (device emulator-P)
#   --grpc-port G        emulator gRPC port
#   --shard I --num-shards N   0-based shard I of N over the fixed (alphabetical) task list
#   --tasks A,B          only these tasks (combined with a shard if both are given)
#   --no-record          plain upstream agent: no state/step records, no jev_meta
#   --detach             run in the background (nohup); pid in <run_dir>/runner/launcher.pid
#   --skip-checks        do not check /health, `adb devices` and emulator ownership here
#                        (run_baseline.py still checks ownership unless --dry-run)
#   --i-own-this-emulator  accept an emulator that scripts/start_emulator.sh did not start for
#                        this run dir (also passed to run_baseline.py)
#
# Refusals before anything starts: a runner or launcher of this run dir is still alive
# (<run_dir>/runner/runner.pid, launcher.pid); emulator-<P> was not started for this run dir,
# i.e. <run_dir>/runtime/emulator-<P>.pid must name a live process of this user whose command
# line has "-port P " and "-grpc G " (the shared adb server lists other users' emulators too).
#
# Resume: run the same command again.  Completed tasks are skipped; tasks that errored are run
# again (upstream behaviour).
#
# What this launcher sets (ported from the previous baseline's run_ma35.sh):
#   TMPDIR=<run_dir>/runtime/emulator-<P>  (private AndroidWorld temp/cache dir, created first)
#   PYTHONDONTWRITEBYTECODE=1              (keeps the upstream clone free of .pyc files)
#   the android_world python env; output dirs via mkdir -p; a tee'd log with a timing footer
# Log: <run_dir>/runner/run_<YYYYmmdd_HHMMSS>.log
set -euo pipefail

J="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${JEV_EVAL_PYTHON:-/home/hyunwoo/miniconda3/envs/android_world/bin/python}"
ADB="${JEV_ADB:-/home/hyunwoo/Android/Sdk/platform-tools/adb}"
RESULTS_ROOT="${JEV_RESULTS_ROOT:-$J/results/baseline}"

RUN_NAME="" BASE_URL="" CONSOLE="" GRPC="" SHARD="" NUM_SHARDS="" TASKS="" NO_RECORD=0 DETACH=0 SKIP=0 OWN=0
EXTRA=()
ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-name|--run_name) RUN_NAME="$2"; shift 2 ;;
        --base-url|--base_url) BASE_URL="$2"; shift 2 ;;
        --console-port|--console_port) CONSOLE="$2"; shift 2 ;;
        --grpc-port|--grpc_port) GRPC="$2"; shift 2 ;;
        --shard) SHARD="$2"; shift 2 ;;
        --num-shards|--num_shards) NUM_SHARDS="$2"; shift 2 ;;
        --tasks) TASKS="$2"; shift 2 ;;
        --no-record|--no_record) NO_RECORD=1; shift ;;
        --detach) DETACH=1; shift ;;
        --skip-checks) SKIP=1; shift ;;
        --i-own-this-emulator) OWN=1; shift ;;
        -h|--help) sed -n '2,35p' "${BASH_SOURCE[0]}"; exit 0 ;;
        --) shift; EXTRA=("$@"); break ;;
        *) echo "[run_baseline] unknown argument: $1" >&2; exit 2 ;;
    esac
done

die() { echo "[run_baseline] ERROR: $*" >&2; exit 1; }
[[ -n "$RUN_NAME" ]] || die "--run-name is required"
[[ "$RUN_NAME" != */* ]] || die "--run-name must not contain '/'"
[[ -n "$BASE_URL" ]] || die "--base-url is required (e.g. http://127.0.0.1:8011/v1)"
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

# A runner or launcher of this run dir that is still alive (resume = "run the same command
# again" must not start a second process on the same emulator).  $$ is excluded: a detached
# child finds its own pid in launcher.pid.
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
    echo "[run_baseline] emulator-$CONSOLE is ours: pid $epid"
}
if (( ! SKIP )); then
    HEALTH="${BASE_URL%/}"; HEALTH="${HEALTH%/v1}/health"
    curl -sf --max-time 10 "$HEALTH" > /dev/null || die "model server not healthy: $HEALTH"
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
    echo "[run_baseline] detached, pid $(cat "$RUN_DIR/runner/launcher.pid"); output: $RUN_DIR/runner/launcher.out"
    exit 0
fi

export TMPDIR="$EVAL_TMP"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$RUN_DIR/runner/run_${STAMP}.log"

CMD=("$PY" "$J/jev/baseline/run_baseline.py"
     --results-root "$RESULTS_ROOT" --run-name "$RUN_NAME"
     --base-url "$BASE_URL" --console-port "$CONSOLE" --grpc-port "$GRPC" --adb-path "$ADB")
[[ -n "$NUM_SHARDS" ]] && CMD+=(--shard "$SHARD" --num-shards "$NUM_SHARDS")
[[ -n "$TASKS" ]] && CMD+=(--tasks "$TASKS")
(( NO_RECORD )) && CMD+=(--no-record)
(( OWN )) && CMD+=(--i-own-this-emulator)
(( ${#EXTRA[@]} )) && CMD+=("${EXTRA[@]}")

{
    echo "[run_baseline] start: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "[run_baseline] run dir: $RUN_DIR"
    echo "[run_baseline] model URL: $BASE_URL   emulator console=$CONSOLE grpc=$GRPC"
    echo "[run_baseline] TMPDIR: $TMPDIR"
    echo "[run_baseline] command: ${CMD[*]}"
} | tee -a "$LOG"

START=$(date +%s)
cd "$J"
set +e
"${CMD[@]}" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e
ELAPSED=$(( $(date +%s) - START ))
printf '[run_baseline] end: %s   exit code %d   elapsed %02d:%02d:%02d (%d seconds)\n' \
    "$(date '+%Y-%m-%d %H:%M:%S')" "$RC" $((ELAPSED / 3600)) $(((ELAPSED % 3600) / 60)) $((ELAPSED % 60)) "$ELAPSED" \
    | tee -a "$LOG"
echo "[run_baseline] summary: $PY $J/jev/tools/summarize_baseline.py $RESULTS_ROOT/$RUN_NAME" | tee -a "$LOG"
exit "$RC"
