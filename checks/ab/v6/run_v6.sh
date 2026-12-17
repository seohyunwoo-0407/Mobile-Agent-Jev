#!/usr/bin/env bash
# v6 stage 1 (user, 2026-12-17: no C0-C5 matrix; implement, then the usual 44 tasks once).
#   checks/ab/v6/run_v6.sh <gpu> [run_name]        default run name v6_44
# Setting = v5 V3 (checks/ab/v5/run_v5.sh, 23/44) + --transition-policy v6. Nothing else differs.
# A run that stops before all tasks have finished (emulator did not boot, ...) is resumed, up to 3 tries in all;
# between tries this run's own leftover emulator / engine is stopped (pid files of the run dir only).
# The emulator runs with transparent huge pages off (nothp.py): its boot took 775 s instead of 33 s on 2026-12-17.
# Env: POLICY (v6 | shadow | v5), TASKS_OVERRIDE (comma list), PORT, AVD, CONSOLE, GRPC, PRINT_FLAGS=1, TRIES, BOOT_WAIT.
set -u
GPU=${1:?usage: run_v6.sh <gpu> [run_name]}
NAME=${2:-v6_44}
POLICY=${POLICY:-v6}
PORT=${PORT:-8051}; AVD=${AVD:-AndroidWorldAvd4}; CONSOLE=${CONSOLE:-5562}; GRPC=${GRPC:-8562}; TRIES=${TRIES:-3}
BOOT_WAIT=${BOOT_WAIT:-1800}     # s; the boot took 775 s under memory pressure (v6_smoke, 2026-12-17)
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
APY=/home/hyunwoo/miniconda3/envs/android_world/bin/python
cd "$J"
RD=results/ab/$NAME
V3=$(PRINT_FLAGS=1 checks/ab/v5/run_v5.sh V3 "$GPU" _flags_only_)   # a run name that does not exist
case "$V3" in --b-context*) ;; *) echo "could not read the V3 flags: $V3"; exit 1 ;; esac
FLAGS="$V3 --transition-policy $POLICY"
TASKS=${TASKS_OVERRIDE:-$(sed -n 's/^TASKS=\([A-Z][A-Za-z0-9,]*\)$/\1/p' checks/ab/v5/run_v5.sh)}
WANT=$(echo "$TASKS" | tr ',' '\n' | grep -c .)
if [ -n "${PRINT_FLAGS:-}" ]; then echo "$FLAGS"; echo "$WANT tasks"; exit 0; fi
ends() { $APY - "$RD" <<'PY'
import json, sys
t = set()
try:
  for l in open(sys.argv[1] + '/runner/episodes.jsonl'):
    e = json.loads(l)
    if e.get('event') == 'end':
      t.add(e['task'])
except FileNotFoundError:
  pass
print(len(t))
PY
}
if [ -e "$RD/runner/episodes.jsonl" ] && [ -z "${RESUME:-}" ]; then echo "$RD exists; pick another run name (or RESUME=1)"; exit 1; fi
stop_all() {
  [ -e "$RD/runtime/emulator-$CONSOLE.pid" ] && timeout 120 scripts/stop_emulator.sh "$RD" "$CONSOLE"
  timeout 120 scripts/ab_stop_engine.sh "$RD"
  return 0
}
for TRY in $(seq 1 "$TRIES"); do
  echo "=== try $TRY start $(date '+%F %T') gpu $GPU run $NAME policy $POLICY tasks $WANT"
  echo "flags: $FLAGS"
  if scripts/ab_start_engine.sh --gpu "$GPU" --port "$PORT" --run-dir "$RD" --backend a_kv \
       -- --a-max-new-tokens 1024 --a-max-new-tokens-first 1024; then
    if python3 checks/ab/v6/nothp.py scripts/start_emulator.sh --avd "$AVD" --console-port "$CONSOLE" --grpc-port "$GRPC" --run-dir "$RD" --wait "$BOOT_WAIT"; then
      # shellcheck disable=SC2086
      scripts/ab_run.sh --run-name "$NAME" --engine-url "http://127.0.0.1:$PORT" \
        --console-port "$CONSOLE" --grpc-port "$GRPC" --tasks "$TASKS" -- $FLAGS
      echo "run rc=$?"
    else
      echo "emulator start failed"
    fi
  else
    echo "engine start failed"
  fi
  stop_all
  DONE=$(ends)
  echo "=== try $TRY end $(date '+%F %T') $DONE/$WANT episodes"
  [ "$DONE" -ge "$WANT" ] && break
  sleep 60
done
$APY -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
$APY checks/ab/v5/v5_stats.py --run-dir "$RD" --base results/ab/v5_V3_44 > "$RD/v5_stats.txt" 2>&1
$APY checks/ab/v6/v6_stats.py --run-dir "$RD" --base results/ab/v5_V3_44 > "$RD/v6_stats.txt" 2>&1
echo "=== done $(date '+%F %T')"
