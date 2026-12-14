#!/usr/bin/env bash
# v4 44-task run (user, 2026-12-14; Notion "v4" page): the v9_44 setting plus the three v4 features, nothing else
# (the section 3 execution fixes of the v4 page are NOT in this run):
#   F1 verification on the step prefix P (A's conclusion hidden): completion, infeasible, transition facts, pre_action
#   F2 selective re-planning (risk): one re-planning A call per step on a rejected done / infeasible, a held
#      hard-to-undo tap, or a stuck run (V first checks whether the request is already complete)
#   F3 sub-goal tracking: A's Plan items pending / attempted / verified, shown to A after its note
# Same 44 tasks as v9_44 (S0 30/44, v8 18.5/44, v9 17/44). checks/ab/v8/run_v9_44.sh is unchanged.
#   checks/ab/v4/run_v4_44.sh <gpu> [run_name]
# Engine port 8051, emulator-5562 (AndroidWorldAvd4, read-only). S0 untouched.
set -u
GPU=${1:?usage: run_v4_44.sh <gpu> [run_name]}
NAME=${2:-v4_44}
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
RD=results/ab/$NAME
TASKS=AudioRecorderRecordAudio,AudioRecorderRecordAudioWithFileName,BrowserDraw,BrowserMaze,BrowserMultiply,CameraTakePhoto,CameraTakeVideo,ClockStopWatchPausedVerify,ClockStopWatchRunning,ClockTimerEntry,ContactsAddContact,ContactsNewContactDraft,ExpenseAddMultiple,ExpenseAddMultipleFromGallery,ExpenseAddMultipleFromMarkor,ExpenseAddSingle,ExpenseDeleteDuplicates,ExpenseDeleteDuplicates2,ExpenseDeleteMultiple,ExpenseDeleteMultiple2,ExpenseDeleteSingle,FilesDeleteFile,FilesMoveFile,MarkorAddNoteHeader,MarkorChangeNoteContent,MarkorCreateFolder,MarkorCreateNote,MarkorCreateNoteAndSms,MarkorCreateNoteFromClipboard,MarkorDeleteAllNotes,MarkorDeleteNewestNote,MarkorDeleteNote,MarkorEditNote,MarkorMergeNotes,MarkorMoveNote,MarkorTranscribeReceipt,MarkorTranscribeVideo,NotesIsTodo,NotesMeetingAttendeeCount,NotesRecipeIngredientCount,NotesTodoItemCount,OpenAppTaskEval,OsmAndFavorite,OsmAndMarker
TASKS=${TASKS_OVERRIDE:-$TASKS}
echo "=== start $(date '+%F %T') gpu $GPU run $NAME"
scripts/ab_start_engine.sh --gpu "$GPU" --port 8051 --run-dir "$RD" --backend a_kv \
  -- --a-max-new-tokens 1024 --a-max-new-tokens-first 1024 || { echo "engine start failed"; exit 1; }
scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port 5562 --grpc-port 8562 --run-dir "$RD" --wait 900 \
  || { echo "emulator start failed"; scripts/ab_stop_engine.sh "$RD"; exit 1; }
scripts/ab_run.sh --run-name "$NAME" --engine-url http://127.0.0.1:8051 \
  --console-port 5562 --grpc-port 8562 --tasks "$TASKS" \
  -- --b-context after_a --q2-group-none true --app-q2 true --a-format long --a-cands true --infeasible-guard true --cascade true \
  --swipe-rule v9 --swipe-names content --a-note true --q2-scroll true --progress true --stuck-limit 3 \
  --arg-reask true --no-infeasible-steps 3 --type-fix true \
  --verify-mode enforce --verify-events completion,infeasible,transition,pre_action --verify-accept 0.9 \
  --reasoning-policy risk --max-replans-per-step 1 --subgoal-tracking true
echo "run rc=$?"
scripts/stop_emulator.sh "$RD" 5562
scripts/ab_stop_engine.sh "$RD"
/home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
echo "=== done $(date '+%F %T')"
