#!/usr/bin/env bash
# v5 runs (user, 2026-12-14; brief "Mobile-Agent-Jev v5 — Verification & Recovery 개선", section 7). One config per call.
#   Stage 1 (harness):  B0 = the v9_44 setting (checks/ab/v8/run_v9_44.sh flags; reproduces v9)
#                       B1 = B0 + shared prefix P (A continues the KV of trunk + screen + screen elements)
#                       B2 = B1 + section 3 (swipe v5 / finger_v5 names, action check, scroll memory, NONE cause
#                            question, input fixes)
#   Stage 2 (F1 / F2, on B2, F3 sub-goal tracking off):
#                       V0 = B2 (verification off, recovery off)
#                       V1 = B2 + v4 F1 (P(A) >= 0.9 policy, v4 events) + retry re-plan
#                       V2 = B2 + v5 F1 (CPU evidence, exec verify, A/B/C routing) + retry
#                       V3 = V2 with the recovery call 'reasoning' (Recovery Analysis + planner fields)
#                       V4 = V2 with the recovery call 'manager' (S0 Manager style)
#   F2 budget for V1-V4: 1 per step, 2 per episode, no repeat of the same (screen, reason).
# checks/ab/v8/run_v9_44.sh and checks/ab/v4/run_v4_44.sh are unchanged.
#   checks/ab/v5/run_v5.sh <B0|B1|B2|V0|V1|V2|V3|V4> <gpu> [run_name]
# Env: TASKS_OVERRIDE (comma list; default the 44 tasks), PORT (8051), AVD (AndroidWorldAvd4), CONSOLE (5562),
#      GRPC (8562), PRINT_FLAGS=1 (print the orchestrator flags and exit), RESUME=1 (continue an existing run dir:
#      finished tasks are skipped by the checkpoint).
set -u
CFG=${1:?usage: run_v5.sh <B0|B1|B2|V0|V1|V2|V3|V4> <gpu> [run_name]}
GPU=${2:?usage: run_v5.sh <config> <gpu> [run_name]}
NAME=${3:-v5_${CFG}_44}
PORT=${PORT:-8051}
AVD=${AVD:-AndroidWorldAvd4}
CONSOLE=${CONSOLE:-5562}
GRPC=${GRPC:-8562}
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
RD=results/ab/$NAME
if [ -e "$RD/runner/episodes.jsonl" ] && [ -z "${RESUME:-}" ]; then echo "$RD exists; pick another run name (or RESUME=1)"; exit 1; fi
TASKS=AudioRecorderRecordAudio,AudioRecorderRecordAudioWithFileName,BrowserDraw,BrowserMaze,BrowserMultiply,CameraTakePhoto,CameraTakeVideo,ClockStopWatchPausedVerify,ClockStopWatchRunning,ClockTimerEntry,ContactsAddContact,ContactsNewContactDraft,ExpenseAddMultiple,ExpenseAddMultipleFromGallery,ExpenseAddMultipleFromMarkor,ExpenseAddSingle,ExpenseDeleteDuplicates,ExpenseDeleteDuplicates2,ExpenseDeleteMultiple,ExpenseDeleteMultiple2,ExpenseDeleteSingle,FilesDeleteFile,FilesMoveFile,MarkorAddNoteHeader,MarkorChangeNoteContent,MarkorCreateFolder,MarkorCreateNote,MarkorCreateNoteAndSms,MarkorCreateNoteFromClipboard,MarkorDeleteAllNotes,MarkorDeleteNewestNote,MarkorDeleteNote,MarkorEditNote,MarkorMergeNotes,MarkorMoveNote,MarkorTranscribeReceipt,MarkorTranscribeVideo,NotesIsTodo,NotesMeetingAttendeeCount,NotesRecipeIngredientCount,NotesTodoItemCount,OpenAppTaskEval,OsmAndFavorite,OsmAndMarker
TASKS=${TASKS_OVERRIDE:-$TASKS}

# v9_44 flags (B0)
BASE="--b-context after_a --q2-group-none true --app-q2 true --a-format long --a-cands true --infeasible-guard true
  --cascade true --a-note true --q2-scroll true --progress true --stuck-limit 3 --arg-reask true
  --no-infeasible-steps 3 --type-fix true"
V9_SWIPE="--swipe-rule v9 --swipe-names content"
SHARED="--prefix-mode shared"
H3="--swipe-rule v5 --swipe-names finger_v5 --action-check true --scroll-memory true --none-policy classify
  --input-fix true"
F2="--reasoning-policy risk --max-replans-per-step 1 --recovery-per-episode 2 --subgoal-tracking false"
V5F1="--verify-mode enforce --verify-events completion,infeasible,pre_action --verify-policy v5 --exec-verify true
  --stuck-recovery off --slow-triggers wrong_app,no_progress,none_plan"
case "$CFG" in
  B0) FLAGS="$BASE $V9_SWIPE" ;;
  B1) FLAGS="$BASE $V9_SWIPE $SHARED" ;;
  B2|V0) FLAGS="$BASE $SHARED $H3 --subgoal-tracking false" ;;
  V1) FLAGS="$BASE $SHARED $H3 $F2 --verify-mode enforce --verify-events completion,infeasible,transition,pre_action
        --verify-accept 0.9 --verify-policy v4 --recovery-mode retry" ;;
  V2) FLAGS="$BASE $SHARED $H3 $F2 $V5F1 --recovery-mode retry" ;;
  V3) FLAGS="$BASE $SHARED $H3 $F2 $V5F1 --recovery-mode reasoning" ;;
  V4) FLAGS="$BASE $SHARED $H3 $F2 $V5F1 --recovery-mode manager" ;;
  *) echo "unknown config $CFG"; exit 1 ;;
esac
FLAGS=$(echo $FLAGS)
if [ -n "${PRINT_FLAGS:-}" ]; then echo "$FLAGS"; exit 0; fi   # dry: print the orchestrator flags only
echo "=== start $(date '+%F %T') config $CFG gpu $GPU run $NAME port $PORT avd $AVD"
echo "flags: $FLAGS"
scripts/ab_start_engine.sh --gpu "$GPU" --port "$PORT" --run-dir "$RD" --backend a_kv \
  -- --a-max-new-tokens 1024 --a-max-new-tokens-first 1024 || { echo "engine start failed"; exit 1; }
scripts/start_emulator.sh --avd "$AVD" --console-port "$CONSOLE" --grpc-port "$GRPC" --run-dir "$RD" --wait 900 \
  || { echo "emulator start failed"; scripts/ab_stop_engine.sh "$RD"; exit 1; }
# shellcheck disable=SC2086
scripts/ab_run.sh --run-name "$NAME" --engine-url "http://127.0.0.1:$PORT" \
  --console-port "$CONSOLE" --grpc-port "$GRPC" --tasks "$TASKS" -- $FLAGS
echo "run rc=$?"
scripts/stop_emulator.sh "$RD" "$CONSOLE"
scripts/ab_stop_engine.sh "$RD"
/home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
/home/hyunwoo/miniconda3/envs/android_world/bin/python checks/ab/v5/v5_stats.py --run-dir "$RD" \
  > "$RD/v5_stats.txt" 2>&1
echo "=== done $(date '+%F %T')"
