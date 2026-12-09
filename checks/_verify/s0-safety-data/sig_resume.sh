#!/usr/bin/env bash
# usage: sig_resume.sh <name> <SIG> <n_steplines>: fresh stub, run, signal after n steps.jsonl lines, resume, stop stub
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$1"; SIG="$2"; N="$3"; D="$HERE/out/$NAME"; rm -rf "$D"; mkdir -p "$D/server" "$D/runtime/emulator-5554"
env -u STUB_FAIL_OPERATOR_N -u STUB_SLOW_MANAGER_N PYTHONDONTWRITEBYTECODE=1 nohup /home/hyeonrae/yes/envs/qwen3-vl/bin/python "$HERE/stub_dense_server.py" 18431 "$D/server" > "$D/server_stdout.log" 2>&1 < /dev/null &
SP=$!
for i in $(seq 1 90); do curl -sf http://127.0.0.1:18431/health >/dev/null && break; sleep 1; done
export TMPDIR="$D/runtime/emulator-5554" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DRV_WAIT_AFTER_ACTION=2 FAULTS=""
run() { /home/hyunwoo/miniconda3/envs/android_world/bin/python "$HERE/driver_faults.py" --run-dir "$D" --run-name "$NAME" \
  --base-url http://127.0.0.1:18431/v1 --console-port 5554 --grpc-port 8554 \
  --tasks ContactsAddContact,NotesMeetingAttendeeCount,SystemWifiTurnOn >> "$D/runner_stdout.log" 2>&1; }
run & PID=$!
for _ in $(seq 1 3000); do L=$(wc -l < "$D/runner/steps.jsonl" 2>/dev/null || echo 0); (( L >= N )) && break; kill -0 $PID 2>/dev/null || break; sleep 0.3; done
sleep 1.0
PYPID=$(pgrep -P $PID -f driver_faults.py | head -1); [[ -z "$PYPID" ]] && PYPID=$PID
echo "SIG$SIG -> $PYPID with steps.jsonl lines=$(wc -l < "$D/runner/steps.jsonl")"; kill -$SIG $PYPID; wait $PID; echo "first launch exit $?"
echo "after kill: steps=$(wc -l < $D/runner/steps.jsonl) episodes=$(wc -l < $D/runner/episodes.jsonl) pidfile=$(ls $D/runner/runner.pid 2>/dev/null)"
run; echo "resume exit $?"
kill $SP; wait $SP 2>/dev/null; echo "stub stopped: $(kill -0 $SP 2>/dev/null && echo NO || echo yes)"
