#!/usr/bin/env bash
# v5 44-task runs one after another on one GPU (user, 2026-12-15: 44 tasks directly, no devcheck).
#   checks/ab/v5/run_v5_queue.sh <gpu> <config> [config ...]      e.g. checks/ab/v5/run_v5_queue.sh 2 B2 V2 V3
# Each config: run name v5_<config>_44. A config whose run dir already has 44 finished episodes is skipped. A run
# that stops before 44 finished episodes (emulator crash, ...) is resumed (RESUME=1, finished tasks skipped) up to
# 2 more times. One line per run in checks/ab/v5/queue_status.txt; run logs are appended to
# checks/ab/v5/run_<name>.try<N>.log.
# Env: PORT / CONSOLE / GRPC / AVD are passed through to run_v5.sh (a second queue on another GPU needs its own
#      ports). WAIT_PID: wait until that process has exited before the first config (used 2026-12-15 to hand the
#      running B2 over from the first queue).
set -u
GPU=${1:?usage: run_v5_queue.sh <gpu> <config> [config ...]}
shift
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
STATUS=checks/ab/v5/queue_status.txt
ends() { python3 -c "
import json,sys
n=0
try:
    for l in open('$1/runner/episodes.jsonl'):
        n += json.loads(l).get('event') == 'end'
except FileNotFoundError:
    pass
print(n)"; }
if [ -n "${WAIT_PID:-}" ]; then
  echo "$(date '+%F %T') gpu$GPU queue waits for pid $WAIT_PID" >> "$STATUS"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
for CFG in "$@"; do
  NAME=v5_${CFG}_44
  RD=results/ab/$NAME
  if [ "$(ends "$RD")" -ge 44 ]; then
    echo "$(date '+%F %T') $CFG gpu$GPU skip: already 44/44" >> "$STATUS"
    continue
  fi
  for TRY in 1 2 3; do
    echo "$(date '+%F %T') $CFG gpu$GPU try $TRY start" >> "$STATUS"
    if [ ! -e "$RD/runner/episodes.jsonl" ]; then
      checks/ab/v5/run_v5.sh "$CFG" "$GPU" "$NAME" >> "checks/ab/v5/run_${NAME}.try$TRY.log" 2>&1
    else
      RESUME=1 checks/ab/v5/run_v5.sh "$CFG" "$GPU" "$NAME" >> "checks/ab/v5/run_${NAME}.try$TRY.log" 2>&1
    fi
    N=$(ends "$RD")
    echo "$(date '+%F %T') $CFG gpu$GPU try $TRY done: $N/44 episodes" >> "$STATUS"
    [ "$N" -ge 44 ] && break
    sleep 60
  done
done
echo "$(date '+%F %T') gpu$GPU queue done" >> "$STATUS"
