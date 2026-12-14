#!/usr/bin/env bash
# v9 44-task run (user, 2026-12-14): the v8_44 setting plus the v9 harness from the 44-task failure feedback:
# result feedback / revisit detection (note to A, blocked options, stuck end), swipe inside the scroll region + shade
# closing, content swipe names, scroll for a target not on the screen, type Argument re-ask, early infeasible retry, type fix.
# Same 44 tasks as v8_44 (S0 30/44, S2 12/44, v8 18.5/44).
#   checks/ab/v8/run_v9_44.sh <gpu>
# Engine port 8051, emulator-5562 (AndroidWorldAvd4, read-only). S0 untouched.
set -u
GPU=${1:?usage: run_v9_44.sh <gpu>}
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
RD=results/ab/v9_44
TASKS=AudioRecorderRecordAudio,AudioRecorderRecordAudioWithFileName,BrowserDraw,BrowserMaze,BrowserMultiply,CameraTakePhoto,CameraTakeVideo,ClockStopWatchPausedVerify,ClockStopWatchRunning,ClockTimerEntry,ContactsAddContact,ContactsNewContactDraft,ExpenseAddMultiple,ExpenseAddMultipleFromGallery,ExpenseAddMultipleFromMarkor,ExpenseAddSingle,ExpenseDeleteDuplicates,ExpenseDeleteDuplicates2,ExpenseDeleteMultiple,ExpenseDeleteMultiple2,ExpenseDeleteSingle,FilesDeleteFile,FilesMoveFile,MarkorAddNoteHeader,MarkorChangeNoteContent,MarkorCreateFolder,MarkorCreateNote,MarkorCreateNoteAndSms,MarkorCreateNoteFromClipboard,MarkorDeleteAllNotes,MarkorDeleteNewestNote,MarkorDeleteNote,MarkorEditNote,MarkorMergeNotes,MarkorMoveNote,MarkorTranscribeReceipt,MarkorTranscribeVideo,NotesIsTodo,NotesMeetingAttendeeCount,NotesRecipeIngredientCount,NotesTodoItemCount,OpenAppTaskEval,OsmAndFavorite,OsmAndMarker
echo "=== start $(date '+%F %T') gpu $GPU"
scripts/ab_start_engine.sh --gpu "$GPU" --port 8051 --run-dir "$RD" --backend a_kv \
  -- --a-max-new-tokens 1024 --a-max-new-tokens-first 1024 || { echo "engine start failed"; exit 1; }
scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port 5562 --grpc-port 8562 --run-dir "$RD" --wait 900 \
  || { echo "emulator start failed"; scripts/ab_stop_engine.sh "$RD"; exit 1; }
scripts/ab_run.sh --run-name v9_44 --engine-url http://127.0.0.1:8051 \
  --console-port 5562 --grpc-port 8562 --tasks "$TASKS" \
  -- --b-context after_a --q2-group-none true --app-q2 true --a-format long --a-cands true --infeasible-guard true --cascade true \
  --swipe-rule v9 --swipe-names content --a-note true --q2-scroll true --progress true --stuck-limit 3 \
  --arg-reask true --no-infeasible-steps 3 --type-fix true
echo "run rc=$?"
scripts/stop_emulator.sh "$RD" 5562
scripts/ab_stop_engine.sh "$RD"
/home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
echo "=== done $(date '+%F %T')"
