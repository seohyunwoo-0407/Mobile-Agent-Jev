#!/usr/bin/env bash
# v8 device check with KV reuse (user, 2026-12-09): engine backend a_kv, B continues on A's KV (sees the
# screen), app question for open_app without an Argument, none option in every Q2 group. The 6 tasks are
# the first 6 of S2 s2_full1 (B mostly chose home / none there; S0 had 3 of 6).
# GPU 3 (the S2 GPU), engine port 8051, emulator-5562 (AndroidWorldAvd4, read-only). S0 untouched.
set -u
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
RD=results/ab/devcheck9
TASKS=AudioRecorderRecordAudio,AudioRecorderRecordAudioWithFileName,BrowserDraw,BrowserMaze,BrowserMultiply,CameraTakePhoto
echo "=== start $(date '+%F %T')"
scripts/ab_start_engine.sh --gpu 3 --port 8051 --run-dir "$RD" --backend a_kv || { echo "engine start failed"; exit 1; }
scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port 5562 --grpc-port 8562 --run-dir "$RD" \
  || { echo "emulator start failed"; scripts/ab_stop_engine.sh "$RD"; exit 1; }
scripts/ab_run.sh --run-name devcheck9 --engine-url http://127.0.0.1:8051 \
  --console-port 5562 --grpc-port 8562 --tasks "$TASKS" \
  -- --b-context after_a --q2-group-none true --app-q2 true
echo "run rc=$?"
scripts/stop_emulator.sh "$RD" 5562
scripts/ab_stop_engine.sh "$RD"
/home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
echo "=== done $(date '+%F %T')"
