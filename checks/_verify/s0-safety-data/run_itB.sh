#!/usr/bin/env bash
# usage: run_itB.sh <name> <signal|none> <kill-after-n-steplines>
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$1"; SIG="$2"; N="${3:-0}"
D="$HERE/out/$NAME"; mkdir -p "$D/runtime/emulator-5554"
export TMPDIR="$D/runtime/emulator-5554" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DRV_WAIT_AFTER_ACTION=2
/home/hyunwoo/miniconda3/envs/android_world/bin/python "$HERE/main_driver.py" --run-dir "$D" --run-name "$NAME" \
  --base-url http://127.0.0.1:18431/v1 --console-port 5554 --grpc-port 8554 \
  --tasks ContactsAddContact,NotesMeetingAttendeeCount,SystemWifiTurnOn >> "$D/runner_stdout.log" 2>&1 &
PID=$!
if [[ "$SIG" != none ]]; then
  for _ in $(seq 1 600); do
    L=$(wc -l < "$D/runner/steps.jsonl" 2>/dev/null || echo 0)
    (( L >= N )) && break; kill -0 $PID 2>/dev/null || break; sleep 0.5
  done
  sleep 1.5   # land inside the next step
  echo "sending SIG$SIG to $PID at steps.jsonl lines=$(wc -l < "$D/runner/steps.jsonl")"; T0=$(date +%s.%N)
  kill -"$SIG" $PID
fi
wait $PID; RC=$?
[[ "$SIG" != none ]] && echo "exit after $(echo "$(date +%s.%N) - $T0" | bc) s"
echo "exit code $RC"; ls "$D/runner"
