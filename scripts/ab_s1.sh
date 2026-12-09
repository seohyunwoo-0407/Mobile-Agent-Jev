#!/usr/bin/env bash
# S1: offline evaluation of agent B on S0 records (or the synthetic probe set), in-process engine.
#
#   scripts/ab_s1.sh --run-name NAME (--s0-run DIR | --synthetic) [--gpu N] [--dry-run] [-- extra]
#
#   --run-name NAME   outputs in results/s1/NAME/ (log: results/s1/NAME/run_<stamp>.log)
#   --s0-run DIR      S0 run dir (repeatable), e.g. results/baseline/<run>
#   --synthetic       items from checks/a11y_probe (mechanics test, not accuracy)
#   --gpu N           physical GPU index (nvidia-smi). Required unless --dry-run. 0, 1 and 6 are
#                     refused; a GPU with >= 100 MiB in use is refused.
#   --dry-run         tokenizer only on CPU (no GPU, no weights): branches, tokens, ground truth
#   -- extra          passed to `python -m jev.ab.s1.run_s1` (e.g. --limit 20 --alphabet AZaz09_62)
set -euo pipefail

J="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${JEV_MODEL_PYTHON:-/home/hyeonrae/yes/envs/qwen3-vl/bin/python}"
ALLOWED_GPUS="${JEV_ALLOWED_GPUS:-2 3 4 5 7}"   # override on another machine, e.g. JEV_ALLOWED_GPUS="0 1"
GPU_BUSY_MIB=100

RUN_NAME="" GPU="" DRY=0 SYN=0
S0=()
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-name) RUN_NAME="$2"; shift 2 ;;
        --s0-run) S0+=("$2"); shift 2 ;;
        --synthetic) SYN=1; shift ;;
        --gpu) GPU="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,13p' "${BASH_SOURCE[0]}"; exit 0 ;;
        --) shift; EXTRA=("$@"); break ;;
        *) echo "[ab_s1] unknown argument: $1" >&2; exit 2 ;;
    esac
done

die() { echo "[ab_s1] ERROR: $*" >&2; exit 1; }
[[ -n "$RUN_NAME" ]] || die "--run-name is required"
[[ "$RUN_NAME" != */* ]] || die "--run-name must not contain '/'"
(( ${#S0[@]} > 0 || SYN == 1 )) || die "--s0-run DIR or --synthetic is required"
[[ -x "$PY" ]] || die "model python not found: $PY"

ARGS=(--run-name "$RUN_NAME")
for d in "${S0[@]}"; do ARGS+=(--s0-run "$d"); done
(( SYN == 1 )) && ARGS+=(--synthetic)

export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if (( DRY == 1 )); then
    ARGS+=(--dry-run)
    export CUDA_VISIBLE_DEVICES=""
    GPU_NOTE="none (dry run)"
else
    [[ "$GPU" =~ ^[0-9]+$ ]] || die "--gpu <index> is required (or --dry-run)"
    case " $ALLOWED_GPUS " in
        *" $GPU "*) ;;
        *) die "GPU $GPU is not allowed. Allowed: $ALLOWED_GPUS" ;;
    esac
    USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')"
    [[ "$USED" =~ ^[0-9]+$ ]] || die "could not read memory.used of GPU $GPU (got '$USED')"
    (( USED < GPU_BUSY_MIB )) || die "GPU $GPU is in use (${USED} MiB). Pick another from: $ALLOWED_GPUS"
    export CUDA_VISIBLE_DEVICES="$GPU"
    GPU_NOTE="$GPU (was ${USED} MiB used)"
fi

OUT="$J/results/s1/$RUN_NAME"
mkdir -p "$OUT"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$OUT/run_${STAMP}.log"
echo "[ab_s1] run=$RUN_NAME gpu=$GPU_NOTE log=$LOG"
cd "$J"
set +e
"$PY" -m jev.ab.s1.run_s1 "${ARGS[@]}" "${EXTRA[@]}" 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
set -e
echo "[ab_s1] exit=$RC  $(date -Is)" | tee -a "$LOG"
if (( DRY == 0 )); then
    echo "[ab_s1] GPU $GPU after the run: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i "$GPU")" | tee -a "$LOG"
fi
exit $RC
