#!/usr/bin/env bash
# v7 device check: A prompt = v5 without Then, replan policy every_step (default). Same 2 tasks as
# devcheck4-6. GPU 2, engine port 8041, emulator-5560 (AndroidWorldAvd4, read-only). S0 untouched.
set -u
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
RD=results/ab/devcheck7
echo "=== start $(date '+%F %T')"
scripts/ab_start_engine.sh --gpu 2 --port 8041 --run-dir "$RD" || { echo "engine start failed"; exit 1; }
scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port 5560 --grpc-port 8560 --run-dir "$RD" \
  || { echo "emulator start failed"; scripts/ab_stop_engine.sh "$RD"; exit 1; }
scripts/ab_run.sh --run-name devcheck7 --engine-url http://127.0.0.1:8041 \
  --console-port 5560 --grpc-port 8560 --tasks NotesRecipeIngredientCount,TasksDueNextWeek
echo "run rc=$?"
scripts/stop_emulator.sh "$RD" 5560
scripts/ab_stop_engine.sh "$RD"
/home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
echo "=== done $(date '+%F %T')"
