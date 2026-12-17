#!/usr/bin/env bash
# Start the A->B engine server (jev/ab/engine/server.py) for one run dir.
#
#   scripts/ab_start_engine.sh --gpu 5 --port 8021 --run-dir results/ab/<run>
#   scripts/ab_start_engine.sh --port 8031 --run-dir checks/ab/engine/http_fake --backend fake   (CPU, no GPU)
#
#   --gpu N            physical GPU index as shown by nvidia-smi (required for --backend recompute).
#                      0, 1 and 6 are refused; a GPU with >= 100 MiB in use is refused.
#   --port P           TCP port on 127.0.0.1 (refused if something already listens there)
#   --run-dir DIR      run dir inside J; logs go to DIR/engine/ (engine_calls.jsonl, sessions/,
#                      engine_launch.json, engine.pid, engine_stdout_<stamp>.log)
#   --backend B        recompute (default) | a_kv (v8: B reuses A's KV) | fake (CPU only, no weights; --gpu not needed)
#   --alphabet A       AZ26 (default) | AZaz09_62
#   --q1-candidates M  unlabeled (default) | labeled | none
#   --warmup on|off    default on
#   --wait SECONDS     how long to wait for /health (default 900)
#   --foreground       run in the foreground (no pid file, output to the terminal)
#   -- ...             anything after -- is passed to the server unchanged
#                      (e.g. --a-max-new-tokens 120 --op-max-new-tokens 64). v4 defaults: A cap 120 at
#                      every step, --a-status-completion off, --a-trim-leaks on, --q2-none on; /health
#                      (stored in the orchestrator's launch json) shows them.
#
# Stop with scripts/ab_stop_engine.sh <run-dir>.
set -euo pipefail

J="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${JEV_MODEL_PYTHON:-/home/hyeonrae/yes/envs/qwen3-vl/bin/python}"
ALLOWED_GPUS="${JEV_ALLOWED_GPUS:-2 3 4 5 7}"   # override on another machine, e.g. JEV_ALLOWED_GPUS="0 1"
GPU_BUSY_MIB="${JEV_GPU_BUSY_MIB:-100}"   # raise to share a GPU with another engine of ours (user, 2026-12-15: V3 next to B2 on GPU 2)

GPU="" PORT="" RUN_DIR="" BACKEND="recompute" ALPHABET="AZ26" Q1C="unlabeled" WARMUP="on" WAIT=900 FOREGROUND=0
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --backend) BACKEND="$2"; shift 2 ;;
        --alphabet) ALPHABET="$2"; shift 2 ;;
        --q1-candidates) Q1C="$2"; shift 2 ;;
        --warmup) WARMUP="$2"; shift 2 ;;
        --wait) WAIT="$2"; shift 2 ;;
        --foreground) FOREGROUND=1; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,22p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "[ab_start_engine] unknown option: $1" >&2; exit 2 ;;
    esac
done

die() { echo "[ab_start_engine] ERROR: $*" >&2; exit 1; }

[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port <port> is required"
[[ -n "$RUN_DIR" ]] || die "--run-dir <dir> is required"
case "$BACKEND" in recompute|fake|a_kv) ;; *) die "--backend must be recompute, a_kv or fake" ;; esac
[[ "$WARMUP" == "on" || "$WARMUP" == "off" ]] || die "--warmup must be on or off"
[[ -x "$PY" ]] || die "model python not found: $PY"

USED="n/a"
if [[ "$BACKEND" == "recompute" || "$BACKEND" == "a_kv" ]]; then
    [[ "$GPU" =~ ^[0-9]+$ ]] || die "--gpu <index> is required for --backend recompute"
    case " $ALLOWED_GPUS " in
        *" $GPU "*) ;;
        *) die "GPU $GPU is not allowed (0 and 1 belong to other users, 6 is not in ready state). Allowed: $ALLOWED_GPUS" ;;
    esac
    USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')"
    [[ "$USED" =~ ^[0-9]+$ ]] || die "could not read memory.used of GPU $GPU from nvidia-smi (got '$USED')"
    if (( USED >= GPU_BUSY_MIB )); then
        die "GPU $GPU is in use (${USED} MiB used, limit ${GPU_BUSY_MIB} MiB). Pick another GPU from: $ALLOWED_GPUS"
    fi
else
    if [[ -n "$GPU" ]]; then
        echo "[ab_start_engine] --backend fake runs on CPU; ignoring --gpu $GPU"
    fi
    GPU=""
fi

if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
    die "something already listens on port $PORT"
fi

RUN_DIR="$(realpath -m "$RUN_DIR")"           # checked before anything is created
case "$RUN_DIR/" in "$J"/*) ;; *) die "run dir must be inside $J (got $RUN_DIR)" ;; esac
mkdir -p "$RUN_DIR"
LOG_DIR="$RUN_DIR/engine"
mkdir -p "$LOG_DIR"
if [[ -f "$LOG_DIR/engine.pid" ]] && kill -0 "$(cat "$LOG_DIR/engine.pid")" 2>/dev/null; then
    die "an engine from this run dir is still running (pid $(cat "$LOG_DIR/engine.pid"))"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID          # the index means the nvidia-smi index
export CUDA_VISIBLE_DEVICES="$GPU"           # empty for the fake backend: no GPU at all
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

CMD=("$PY" -m jev.ab.engine.server --port "$PORT" --log-dir "$LOG_DIR" --backend "$BACKEND"
     --alphabet "$ALPHABET" --q1-candidates "$Q1C" --warmup "$WARMUP" "${EXTRA[@]}")

echo "[ab_start_engine] backend=$BACKEND gpu=${GPU:-none} (was ${USED} MiB used) port=$PORT"
echo "[ab_start_engine] log dir: $LOG_DIR"
cd "$J"

if [[ $FOREGROUND -eq 1 ]]; then
    exec "${CMD[@]}"
fi

STDOUT_LOG="$LOG_DIR/engine_stdout_$(date +%Y%m%d_%H%M%S).log"
nohup setsid "${CMD[@]}" >"$STDOUT_LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$LOG_DIR/engine.pid"
cat > "$LOG_DIR/engine_start.json" <<EOF
{"pid": $PID, "gpu": "${GPU}", "port": $PORT, "backend": "$BACKEND", "log_dir": "$LOG_DIR", "stdout_log": "$STDOUT_LOG", "started": "$(date -Is)", "python": "$PY"}
EOF
echo "[ab_start_engine] pid=$PID  pid file: $LOG_DIR/engine.pid"
echo "[ab_start_engine] stdout log: $STDOUT_LOG"
echo "[ab_start_engine] waiting for http://127.0.0.1:${PORT}/health (up to ${WAIT}s) ..."

T0=$SECONDS
HEALTH=""
while (( SECONDS - T0 < WAIT )); do
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "[ab_start_engine] engine exited during start-up; last lines of the log:" >&2
        tail -n 30 "$STDOUT_LOG" >&2 || true
        rm -f "$LOG_DIR/engine.pid"
        exit 1
    fi
    if HEALTH="$("$PY" - "$PORT" <<'PYEOF' 2>/dev/null
import json, sys, urllib.request
with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3) as r:
    d = json.load(r)
assert d.get("status") == "ok" and d.get("server") == "jev.ab.engine"
print(json.dumps(d))
PYEOF
    )"; then
        break
    fi
    HEALTH=""
    sleep 2
done
if [[ -z "$HEALTH" ]]; then
    echo "[ab_start_engine] engine did not become healthy within ${WAIT}s; stopping pid $PID" >&2
    kill -TERM "$PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$PID" 2>/dev/null; then
        die "pid $PID did not exit after SIGTERM; stop it with: scripts/ab_stop_engine.sh $RUN_DIR (see $STDOUT_LOG)"
    fi
    rm -f "$LOG_DIR/engine.pid"
    tail -n 30 "$STDOUT_LOG" >&2 || true
    die "engine did not become healthy within ${WAIT}s; stopped pid $PID (see $STDOUT_LOG)"
fi
HPID="$(sed -n 's/.*"pid": \([0-9]*\).*/\1/p' <<<"$HEALTH")"
if [[ -n "$HPID" && "$HPID" != "$PID" ]]; then
    die "the engine answering on port $PORT has pid $HPID, not the pid we started ($PID)"
fi
echo "[ab_start_engine] ready after $((SECONDS - T0))s"
echo "[ab_start_engine] health: $HEALTH"
if [[ -n "$GPU" ]]; then
    GPU_UUID="$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v p="$PID" '$1==p {print $2}' | head -n1)"
    if [[ -n "$GPU_UUID" ]]; then
        REAL_IDX="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="$GPU_UUID" '$2==u {print $1}')"
        echo "[ab_start_engine] nvidia-smi shows pid $PID on GPU ${REAL_IDX}"
        [[ "$REAL_IDX" == "$GPU" ]] || echo "[ab_start_engine] WARNING: requested GPU $GPU but the process is on GPU $REAL_IDX" >&2
    fi
fi
