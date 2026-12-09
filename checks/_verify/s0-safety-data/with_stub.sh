#!/usr/bin/env bash
# usage: with_stub.sh <name> <FAULTS>  : fresh stub server (logging into out/<name>/server), one faulted run, stub stopped
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$1"; D="$HERE/out/$NAME"; rm -rf "$D"; mkdir -p "$D/server"
env -u STUB_FAIL_OPERATOR_N -u STUB_SLOW_MANAGER_N PYTHONDONTWRITEBYTECODE=1 nohup /home/hyeonrae/yes/envs/qwen3-vl/bin/python "$HERE/stub_dense_server.py" 18431 "$D/server" > "$D/server_stdout.log" 2>&1 < /dev/null &
SP=$!
for i in $(seq 1 90); do curl -sf http://127.0.0.1:18431/health >/dev/null && break; sleep 1; done
mkdir -p "$D/runtime/emulator-5554"
export TMPDIR="$D/runtime/emulator-5554" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DRV_WAIT_AFTER_ACTION=0 FAULTS="$2"
/home/hyunwoo/miniconda3/envs/android_world/bin/python "$HERE/driver_faults.py" --run-dir "$D" --run-name "$NAME" \
  --base-url http://127.0.0.1:18431/v1 --console-port 5554 --grpc-port 8554 \
  --tasks ContactsAddContact,NotesMeetingAttendeeCount,SystemWifiTurnOn ${EXTRA_ARGS:-} > "$D/runner_stdout.log" 2>&1
RC=$?
kill $SP; wait $SP 2>/dev/null
echo "$NAME exit code $RC (stub $SP stopped: $(kill -0 $SP 2>/dev/null && echo NO || echo yes))"
