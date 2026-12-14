#!/usr/bin/env bash
# v8 device check 13 (user, 2026-12-10): devcheck12 + cascade: B's Q2 none counts only with prob >= 0.9 (else B's best
# element); kept none / element confidence < 0.5 / no candidates on click or long_press -> operator coordinates,
# asked after A's turn on A's KV. devcheck12: devcheck11 + infeasible guard (A's Status text: a missing app / element is
# no reason for infeasible; the orchestrator carries out A's Next on an infeasible at step 0 or with an action in Next).
# devcheck11: devcheck10 (v2) + A also sees the screen-element list before writing
# (session a_cands): the list stands between the image and the A instruction, A names a listed element in Next,
# B's Q1 does not repeat the list (Q2 keeps the labeled list). Earlier header of devcheck10 follows.
# devcheck10: A without length limits (session a_format long: no word /
# sentence limits, Observation before Status) and A token cap 1024 (engine flag), so the Plan is not cut.
# Otherwise as devcheck9: backend a_kv, B after A (sees the screen), none in every Q2 group, app question.
# 10 tasks: 9 where S0 succeeded (8 of them failed in S2), BrowserMultiply (S0 failed; A wrote infeasible at
# step 0 in devcheck9), ContactsAddContact (S0 and S2 succeeded, control).
# GPU 5, engine port 8051, emulator-5562 (AndroidWorldAvd4, read-only). S0 untouched.
set -u
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
RD=results/ab/devcheck13
TASKS=AudioRecorderRecordAudioWithFileName,BrowserMaze,BrowserMultiply,CameraTakeVideo,ClockStopWatchPausedVerify,ClockTimerEntry,ContactsAddContact,ExpenseDeleteSingle,MarkorCreateNote,NotesMeetingAttendeeCount
echo "=== start $(date '+%F %T')"
scripts/ab_start_engine.sh --gpu 5 --port 8051 --run-dir "$RD" --backend a_kv \
  -- --a-max-new-tokens 1024 --a-max-new-tokens-first 1024 || { echo "engine start failed"; exit 1; }
scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port 5562 --grpc-port 8562 --run-dir "$RD" \
  || { echo "emulator start failed"; scripts/ab_stop_engine.sh "$RD"; exit 1; }
scripts/ab_run.sh --run-name devcheck13 --engine-url http://127.0.0.1:8051 \
  --console-port 5562 --grpc-port 8562 --tasks "$TASKS" \
  -- --b-context after_a --q2-group-none true --app-q2 true --a-format long --a-cands true --infeasible-guard true --cascade true
echo "run rc=$?"
scripts/stop_emulator.sh "$RD" 5562
scripts/ab_stop_engine.sh "$RD"
/home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
echo "=== done $(date '+%F %T')"
