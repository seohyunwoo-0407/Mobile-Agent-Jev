#!/usr/bin/env bash
# Start the dense baseline model server (jev/server/dense_server.py) on one GPU.
#
#   scripts/start_server.sh --gpu 5 --port 8011 --log-dir results/baseline/<run>/server
#   scripts/start_server.sh --gpu 5 --port 8011 --log-dir "" --run-dir results/baseline/<run>/server_nolog
#   scripts/start_server.sh 5 8011 results/baseline/<run>/server        (positional form)
#
#   --gpu N            physical GPU index as shown by nvidia-smi. 0, 1 and 6 are refused;
#                      a GPU with >= 100 MiB in use is refused.
#   --port P           TCP port on 127.0.0.1 (refused if something already listens there)
#   --log-dir DIR      per-call logging directory (calls.jsonl, images/, requests/).
#                      Empty string = logging fully off.
#   --run-dir DIR      where the pid file and the server stdout log go.
#                      Default: the log dir. Required when --log-dir is empty.
#   --timing-hook on|off   default on (off = stock generate() with no timestamp hook)
#   --host H           default 127.0.0.1
#   --wait SECONDS     how long to wait for /health (default 900)
#   --foreground       run in the foreground (no pid file, output to the terminal)
#
# Files written by this launcher in the run dir:
#   server.pid, server_launch.json, server_stdout_<YYYYmmdd_HHMMSS>.log
# Stop with scripts/stop_server.sh <run-dir>.
set -euo pipefail

J="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${JEV_MODEL_PYTHON:-/home/hyeonrae/yes/envs/qwen3-vl/bin/python}"
ALLOWED_GPUS="${JEV_ALLOWED_GPUS:-2 3 4 5 7}"   # override on another machine, e.g. JEV_ALLOWED_GPUS="0 1"
GPU_BUSY_MIB=100

GPU="" PORT="" LOG_DIR="" LOG_DIR_SET=0 RUN_DIR="" HOOK="on" HOST="127.0.0.1" WAIT=900 FOREGROUND=0
POS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --log-dir) LOG_DIR="$2"; LOG_DIR_SET=1; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --timing-hook) HOOK="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --wait) WAIT="$2"; shift 2 ;;
        --foreground) FOREGROUND=1; shift ;;
        -h|--help) sed -n '2,24p' "${BASH_SOURCE[0]}"; exit 0 ;;
        --*) echo "[start_server] unknown option: $1" >&2; exit 2 ;;
        *) POS+=("$1"); shift ;;
    esac
done
[[ -z "$GPU" && ${#POS[@]} -ge 1 ]] && GPU="${POS[0]}"
[[ -z "$PORT" && ${#POS[@]} -ge 2 ]] && PORT="${POS[1]}"
if [[ $LOG_DIR_SET -eq 0 && ${#POS[@]} -ge 3 ]]; then LOG_DIR="${POS[2]}"; fi

die() { echo "[start_server] ERROR: $*" >&2; exit 1; }

[[ "$GPU" =~ ^[0-9]+$ ]] || die "--gpu <index> is required"
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port <port> is required"
[[ "$HOOK" == "on" || "$HOOK" == "off" ]] || die "--timing-hook must be on or off"
case " $ALLOWED_GPUS " in
    *" $GPU "*) ;;
    *) die "GPU $GPU is not allowed (0 and 1 belong to other users, 6 is not in ready state). Allowed: $ALLOWED_GPUS" ;;
esac
[[ -x "$PY" ]] || die "model python not found: $PY"

USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')"
[[ "$USED" =~ ^[0-9]+$ ]] || die "could not read memory.used of GPU $GPU from nvidia-smi (got '$USED')"
if (( USED >= GPU_BUSY_MIB )); then
    die "GPU $GPU is in use (${USED} MiB used, limit ${GPU_BUSY_MIB} MiB). Pick another GPU from: $ALLOWED_GPUS"
fi

if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
    die "something already listens on port $PORT"
fi

if [[ -n "$LOG_DIR" ]]; then
    mkdir -p "$LOG_DIR"; LOG_DIR="$(cd "$LOG_DIR" && pwd)"
fi
[[ -z "$RUN_DIR" ]] && RUN_DIR="$LOG_DIR"
if [[ $FOREGROUND -eq 0 ]]; then
    [[ -n "$RUN_DIR" ]] || die "--run-dir is required when --log-dir is empty (pid file and stdout log need a place)"
    mkdir -p "$RUN_DIR"; RUN_DIR="$(cd "$RUN_DIR" && pwd)"
    case "$RUN_DIR/" in "$J"/*) ;; *) die "run dir must be inside $J (got $RUN_DIR)" ;; esac
    if [[ -f "$RUN_DIR/server.pid" ]] && kill -0 "$(cat "$RUN_DIR/server.pid")" 2>/dev/null; then
        die "a server from this run dir is still running (pid $(cat "$RUN_DIR/server.pid"))"
    fi
fi
if [[ -n "$LOG_DIR" ]]; then
    case "$LOG_DIR/" in "$J"/*) ;; *) die "log dir must be inside $J (got $LOG_DIR)" ;; esac
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID          # make the index mean the same as in nvidia-smi
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1                      # as OLD/run_model.sh (weights are in the HF cache)
export HF_DATASETS_OFFLINE=1

CMD=("$PY" -m jev.server.dense_server --host "$HOST" --port "$PORT"
     --log-dir "$LOG_DIR" --timing-hook "$HOOK")

echo "[start_server] gpu=$GPU (was ${USED} MiB used)  port=$PORT  timing_hook=$HOOK"
echo "[start_server] logging: $([[ -n "$LOG_DIR" ]] && echo "ON -> $LOG_DIR" || echo OFF)"
echo "[start_server] python: $PY"
cd "$J"

if [[ $FOREGROUND -eq 1 ]]; then
    exec "${CMD[@]}"
fi

STDOUT_LOG="$RUN_DIR/server_stdout_$(date +%Y%m%d_%H%M%S).log"
nohup setsid "${CMD[@]}" >"$STDOUT_LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$RUN_DIR/server.pid"
cat > "$RUN_DIR/server_launch.json" <<EOF
{"pid": $PID, "gpu": $GPU, "port": $PORT, "host": "$HOST", "log_dir": "$LOG_DIR", "timing_hook": "$HOOK", "stdout_log": "$STDOUT_LOG", "started": "$(date -Is)", "python": "$PY"}
EOF
echo "[start_server] pid=$PID  pid file: $RUN_DIR/server.pid"
echo "[start_server] stdout log: $STDOUT_LOG"
echo "[start_server] waiting for http://127.0.0.1:${PORT}/health (up to ${WAIT}s) ..."

T0=$SECONDS
HEALTH=""
while (( SECONDS - T0 < WAIT )); do
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "[start_server] server process exited during start-up; last lines of the log:" >&2
        tail -n 30 "$STDOUT_LOG" >&2 || true
        rm -f "$RUN_DIR/server.pid"
        exit 1
    fi
    if HEALTH="$("$PY" - "$PORT" <<'PYEOF' 2>/dev/null
import json, sys, urllib.request
with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3) as r:
    d = json.load(r)
assert d.get("status") == "ok" and d.get("server") == "jev.dense_server"
print(json.dumps(d))
PYEOF
    )"; then
        break
    fi
    HEALTH=""
    sleep 3
done
if [[ -z "$HEALTH" ]]; then
    # The process is ours ($! of this launch): stop it so it does not keep the GPU.
    echo "[start_server] server did not become healthy within ${WAIT}s; stopping pid $PID" >&2
    kill -TERM "$PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$PID" 2>/dev/null; then
        die "pid $PID did not exit after SIGTERM; pid file kept, stop it with: scripts/stop_server.sh $RUN_DIR (see $STDOUT_LOG)"
    fi
    rm -f "$RUN_DIR/server.pid"
    tail -n 30 "$STDOUT_LOG" >&2 || true
    die "server did not become healthy within ${WAIT}s; stopped pid $PID (see $STDOUT_LOG)"
fi

HPID="$(sed -n 's/.*"pid": \([0-9]*\).*/\1/p' <<<"$HEALTH")"
if [[ -n "$HPID" && "$HPID" != "$PID" ]]; then
    die "the server answering on port $PORT has pid $HPID, not the pid we started ($PID)"
fi
echo "[start_server] ready after $((SECONDS - T0))s"
echo "[start_server] health: $HEALTH"
MODEL_CODE="$(grep -m1 '^\[INFO\] model code path:' "$STDOUT_LOG" | sed 's/^\[INFO\] model code path: //')"
echo "[start_server] resolved model code path: ${MODEL_CODE:-<not found in log>}"
case "$MODEL_CODE" in
    "$J/qwen3_vl") ;;
    *) echo "[start_server] WARNING: model code path is not $J/qwen3_vl" >&2 ;;
esac
# Which GPU did the process really land on?
GPU_UUID="$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v p="$PID" '$1==p {print $2}' | head -n1)"
if [[ -n "$GPU_UUID" ]]; then
    REAL_IDX="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="$GPU_UUID" '$2==u {print $1}')"
    echo "[start_server] nvidia-smi shows pid $PID on GPU ${REAL_IDX}"
    [[ "$REAL_IDX" == "$GPU" ]] || echo "[start_server] WARNING: requested GPU $GPU but the process is on GPU $REAL_IDX" >&2
fi
