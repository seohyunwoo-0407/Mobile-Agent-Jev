#!/usr/bin/env bash
# Offline test 5: scripts/start_emulator.sh, stop_emulator.sh and run_baseline.sh with a FAKE
# Android SDK (a shell script standing in for the emulator, another one for adb).  No real
# emulator is started and the real adb is never executed.
#
#   bash jev/baseline/tests/test_launchers.sh
#
# Scratch output: J/checks/s0/out/launchers/.
set -uo pipefail

J="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="$J/checks/s0/out/launchers"
PY=/home/hyunwoo/miniconda3/envs/android_world/bin/python
rm -rf "$OUT"; mkdir -p "$OUT/fake_sdk/emulator" "$OUT/fake_sdk/platform-tools"
FAKE="$OUT/fake_sdk"
NPASS=0
pass() { NPASS=$((NPASS + 1)); echo "[PASS] $*"; }
fail() { echo "[FAIL] $*"; exit 1; }

cat > "$FAKE/emulator/emulator" <<EOF
#!/bin/bash
# fake emulator: logs its arguments, "boots" after 4 s, runs until asked to quit
echo "fake emulator args: \$@"
echo "\$@" > "$OUT/emulator_args.txt"
rm -f "$OUT/quit" "$OUT/booted"
trap 'exit 0' TERM
( sleep 4; touch "$OUT/booted" ) &
while [ ! -f "$OUT/quit" ]; do sleep 1; done
EOF
cat > "$FAKE/platform-tools/adb" <<EOF
#!/bin/bash
# fake adb: never contacts an adb server
echo "\$@" >> "$OUT/adb_calls.log"
case "\$*" in
  devices) echo "List of devices attached"; [ -f "$OUT/list_5554" ] && printf 'emulator-5554\tdevice\n' ;;
  *"getprop sys.boot_completed"*) [ -f "$OUT/booted" ] && echo 1 ;;
  *"wm size"*) echo "Physical size: 1080x2400" ;;
  *"emu kill"*) touch "$OUT/quit" ;;
  *kill-server*) echo "KILL-SERVER REQUESTED" >> "$OUT/adb_calls.log" ;;
esac
exit 0
EOF
chmod +x "$FAKE/emulator/emulator" "$FAKE/platform-tools/adb"
export JEV_ANDROID_SDK="$FAKE"

CONSOLE=5600; GRPC=8600
RUN="$OUT/results/launch_test"
port_in_use() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
for p in $CONSOLE $((CONSOLE + 1)) $GRPC; do
  port_in_use $p && fail "test port $p is busy on this machine; edit the test ports"
done

# 1. argument and environment refusals
out="$("$J/scripts/start_emulator.sh" AndroidWorldAvd4 5601 $GRPC "$RUN" 2>&1)" && fail "odd port accepted"
grep -q "must be even" <<< "$out" && pass "odd console port refused"
out="$("$J/scripts/start_emulator.sh" NoSuchAvd $CONSOLE $GRPC "$RUN" 2>&1)" && fail "unknown AVD accepted"
grep -q "not found" <<< "$out" && pass "unknown AVD refused"
out="$("$J/scripts/start_emulator.sh" AndroidWorldAvd4 $CONSOLE $GRPC "/nonexistent_jev_outside/run" 2>&1)" && fail "run dir outside J accepted"
grep -q "must be inside" <<< "$out" && pass "run dir outside the project refused"

# 2. a port that is already in use is refused (listener on the grpc port)
$PY -c "
import socket, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(('127.0.0.1', $GRPC)); s.listen(1); time.sleep(6)" &
LISTENER=$!
sleep 1.5
out="$("$J/scripts/start_emulator.sh" AndroidWorldAvd4 $CONSOLE $GRPC "$RUN" 2>&1)" && fail "busy port accepted"
grep -q "port $GRPC is already in use" <<< "$out" && pass "port already in use refused: $(tail -n 1 <<< "$out")"
wait $LISTENER
[ ! -f "$OUT/emulator_args.txt" ] && pass "nothing was launched by the refused calls"

# 3. normal start (fake emulator), boot wait, files in the run dir
out="$("$J/scripts/start_emulator.sh" --avd AndroidWorldAvd4 --console-port $CONSOLE --grpc-port $GRPC --run-dir "$RUN" --wait 60 2>&1)" \
  || { echo "$out"; fail "start failed"; }
echo "$out" | sed 's/^/    /'
PIDF="$RUN/runtime/emulator-$CONSOLE.pid"
[ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" && pass "pid file written and process alive (pid $(cat "$PIDF"))"
tr '\0' ' ' < "/proc/$(cat "$PIDF")/cmdline" | grep -q -- "-avd AndroidWorldAvd4 -port $CONSOLE " \
  && pass "recorded pid is the emulator process of this launch"
ARGS="$(cat "$OUT/emulator_args.txt")"
[ "$ARGS" = "-avd AndroidWorldAvd4 -port $CONSOLE -grpc $GRPC -no-snapshot -read-only -no-window -no-audio -gpu swiftshader_indirect" ] \
  && pass "emulator flags: $ARGS"
[ -f "$RUN/runtime/emulator-$CONSOLE.log" ] && $PY -c "import json; d=json.load(open('$RUN/runtime/emulator-$CONSOLE.json')); assert d['read_only']==1 and d['grpc_port']==$GRPC" \
  && pass "log and json metadata inside the run dir"
grep -q "ready: console_port=$CONSOLE" <<< "$out" && pass "waited for sys.boot_completed"

# 4. a second start from the same run dir is refused
out="$("$J/scripts/start_emulator.sh" AndroidWorldAvd4 $CONSOLE $GRPC "$RUN" 2>&1)" && fail "second start accepted"
grep -q "still running" <<< "$out" && pass "second start from the same run dir refused"

# 5. --writable drops -read-only (checked on the argument list only; stop the first one before)
"$J/scripts/stop_emulator.sh" "$RUN" $CONSOLE > "$OUT/stop1.txt" 2>&1 || { cat "$OUT/stop1.txt"; fail "stop failed"; }
[ ! -f "$PIDF" ] && pass "stop_emulator.sh: $(tail -n 1 "$OUT/stop1.txt")"
"$J/scripts/start_emulator.sh" AndroidWorldAvd4 $CONSOLE $GRPC "$RUN" --writable --wait 60 > "$OUT/start2.txt" 2>&1 || { cat "$OUT/start2.txt"; fail "writable start failed"; }
[ "$(cat "$OUT/emulator_args.txt")" = "-avd AndroidWorldAvd4 -port $CONSOLE -grpc $GRPC -no-snapshot -no-window -no-audio -gpu swiftshader_indirect" ] \
  && pass "--writable: no -read-only flag"
"$J/scripts/stop_emulator.sh" "$RUN" $CONSOLE > /dev/null 2>&1 || fail "second stop failed"
grep -q "kill-server" "$OUT/adb_calls.log" && fail "a launcher asked adb for kill-server"
pass "no launcher ever asked adb for kill-server ($(wc -l < "$OUT/adb_calls.log") fake adb calls)"

# 6. run_baseline.sh: refuses without a healthy server; then a dry run of shard 1 of 4
export JEV_ADB="$FAKE/platform-tools/adb" JEV_RESULTS_ROOT="$OUT/results"
out="$("$J/scripts/run_baseline.sh" --run-name rb --base-url http://127.0.0.1:$GRPC/v1 --console-port 5554 --grpc-port 8554 2>&1)" && fail "ran without a server"
grep -q "model server not healthy" <<< "$out" && pass "run_baseline.sh refuses when /health does not answer"
$PY -c "
import http.server, threading, time
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{}')
    def log_message(self, *a): pass
s = http.server.HTTPServer(('127.0.0.1', $GRPC), H)
threading.Thread(target=s.serve_forever, daemon=True).start(); time.sleep(120)" &
HEALTH=$!
sleep 1.5
out="$("$J/scripts/run_baseline.sh" --run-name rb --base-url http://127.0.0.1:$GRPC/v1 --console-port 5554 --grpc-port 8554 2>&1)" && fail "ran without a device"
grep -q "not listed as 'device'" <<< "$out" && pass "run_baseline.sh refuses when adb does not list the emulator"
touch "$OUT/list_5554"
SH="$OUT/results/rb/shard-1of4"
RBARGS=(--run-name rb --base-url http://127.0.0.1:$GRPC/v1 --console-port 5554 --grpc-port 8554 --shard 1 --num-shards 4)
# 6b. adb lists emulator-5554 (as it would list another user's emulator), but nothing shows that
#     this run dir started it -> refused (review finding: emulator ownership)
out="$("$J/scripts/run_baseline.sh" "${RBARGS[@]}" -- --dry-run 2>&1)" && fail "ran on an emulator not started for this run dir"
grep -q "was not started for this run dir" <<< "$out" && pass "run_baseline.sh refuses an emulator without runtime/emulator-5554.pid"
mkdir -p "$SH/runtime"
echo 1 > "$SH/runtime/emulator-5554.pid"
out="$("$J/scripts/run_baseline.sh" "${RBARGS[@]}" -- --dry-run 2>&1)" && fail "accepted a pid of another user"
grep -q "belongs to another user" <<< "$out" && pass "run_baseline.sh refuses an emulator pid owned by another user"
sleep 120 & WRONG=$!
echo $WRONG > "$SH/runtime/emulator-5554.pid"
out="$("$J/scripts/run_baseline.sh" "${RBARGS[@]}" -- --dry-run 2>&1)" && fail "accepted a process without -port/-grpc"
kill $WRONG 2>/dev/null
grep -q "is not an emulator with -port 5554 -grpc 8554" <<< "$out" && pass "run_baseline.sh refuses our process without -port 5554 -grpc 8554"
$PY -c 'import time; time.sleep(300)' -avd X -port 5554 -grpc 8554 -no-snapshot &
FAKEEMU=$!
echo $FAKEEMU > "$SH/runtime/emulator-5554.pid"
# 6c. a runner of this run dir still alive -> refused (review finding: second launch)
sleep 120 & LIVE=$!
mkdir -p "$SH/runner"; echo $LIVE > "$SH/runner/runner.pid"
out="$("$J/scripts/run_baseline.sh" "${RBARGS[@]}" -- --dry-run 2>&1)" && fail "started next to a live runner"
grep -q "still alive (pid $LIVE" <<< "$out" && pass "run_baseline.sh refuses while runner.pid names a live process"
kill $LIVE 2>/dev/null; wait $LIVE 2>/dev/null
"$J/scripts/run_baseline.sh" "${RBARGS[@]}" -- --dry-run > "$OUT/rb.txt" 2>&1
RC=$?
grep -q "emulator-5554 is ours: pid $FAKEEMU" "$OUT/rb.txt" && pass "stale runner.pid ignored; emulator with pid file, owner, -port and -grpc accepted"
kill $HEALTH $FAKEEMU 2>/dev/null
[ $RC -eq 0 ] || { tail -n 30 "$OUT/rb.txt"; fail "run_baseline.sh dry run exit code $RC"; }
grep -q "dry run: 29 of 116 tasks" "$OUT/rb.txt" && pass "run_baseline.sh -> run_baseline.py: $(grep -o 'dry run: [^;]*' "$OUT/rb.txt")"
grep -q "private TMPDIR $SH/runtime/emulator-5554" "$OUT/rb.txt" && pass "TMPDIR exported by the launcher is the one python asserts"
ls "$SH"/runner/run_*.log > /dev/null 2>&1 && grep -q "exit code 0" "$SH"/runner/run_*.log && pass "run log with timing footer in $SH/runner"
find "$J/upstream" -name '*.pyc' -newer "$OUT/fake_sdk" | grep -q . && fail ".pyc written into upstream"
pass "no .pyc written into the upstream clone"

echo
echo "ALL $NPASS CHECKS PASSED"
