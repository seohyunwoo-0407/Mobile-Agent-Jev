#!/usr/bin/env bash
# usage: run_fault.sh <name> <FAULTS>   (stub server must listen on 18431)
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$1"; D="$HERE/out/$NAME"; rm -rf "$D"; mkdir -p "$D/runtime/emulator-5554"
export TMPDIR="$D/runtime/emulator-5554" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DRV_WAIT_AFTER_ACTION=0 FAULTS="$2"
/home/hyunwoo/miniconda3/envs/android_world/bin/python "$HERE/driver_faults.py" --run-dir "$D" --run-name "$NAME" \
  --base-url http://127.0.0.1:18431/v1 --console-port 5554 --grpc-port 8554 \
  --tasks ContactsAddContact,NotesMeetingAttendeeCount,SystemWifiTurnOn > "$D/runner_stdout.log" 2>&1
echo "$NAME exit code $?"
