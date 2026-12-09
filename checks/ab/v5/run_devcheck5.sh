#!/usr/bin/env bash
# v5 device check: the same 2 tasks as devcheck4, replan policy 'rules' then 'shadow'.
# GPU 2, engine port 8041, emulator-5560 (AndroidWorldAvd4, read-only). The S0 full run
# (GPU 5, emulator-5554, port 8011) is not touched.
set -u
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
TASKS=NotesRecipeIngredientCount,TasksDueNextWeek
for MODE in rules shadow; do
  RD=results/ab/devcheck5_${MODE}
  echo "=== $MODE $(date '+%F %T')"
  scripts/ab_start_engine.sh --gpu 2 --port 8041 --run-dir "$RD" || { echo "engine start failed"; exit 1; }
  scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port 5560 --grpc-port 8560 --run-dir "$RD" \
    || { echo "emulator start failed"; scripts/ab_stop_engine.sh "$RD"; exit 1; }
  scripts/ab_run.sh --run-name devcheck5_${MODE} --engine-url http://127.0.0.1:8041 \
    --console-port 5560 --grpc-port 8560 --tasks "$TASKS" -- --replan-policy "$MODE"
  echo "run rc=$?"
  scripts/stop_emulator.sh "$RD" 5560
  scripts/ab_stop_engine.sh "$RD"
  /home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
done
/home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.replan_offline results/ab/devcheck5_shadow \
  --json checks/ab/v5/replan_offline_devcheck5.json > checks/ab/v5/replan_offline_devcheck5.md
echo "=== done $(date '+%F %T')"
