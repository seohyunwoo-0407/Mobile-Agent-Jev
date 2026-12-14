#!/usr/bin/env bash
# v8 44-task run (user, 2026-12-13): the devcheck13 setting (backend a_kv, B after A, A without length limits +
# screen-element list, infeasible guard, cascade) on the 44 tasks of S2 s2_full1 that S0 full1 also ran
# (S0 30/44, S2 12/44), to classify the failures (start/stop judgement, list-dependent screens, action-result checks).
#   checks/ab/v8/run_v8_44.sh <gpu>
# Engine port 8051, emulator-5562 (AndroidWorldAvd4, read-only). S0 untouched.
set -u
GPU=${1:?usage: run_v8_44.sh <gpu>}
J=/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev
cd "$J"
RD=results/ab/v8_44
TASKS=AudioRecorderRecordAudio,AudioRecorderRecordAudioWithFileName,BrowserDraw,BrowserMaze,BrowserMultiply,CameraTakePhoto,CameraTakeVideo,ClockStopWatchPausedVerify,ClockStopWatchRunning,ClockTimerEntry,ContactsAddContact,ContactsNewContactDraft,ExpenseAddMultiple,ExpenseAddMultipleFromGallery,ExpenseAddMultipleFromMarkor,ExpenseAddSingle,ExpenseDeleteDuplicates,ExpenseDeleteDuplicates2,ExpenseDeleteMultiple,ExpenseDeleteMultiple2,ExpenseDeleteSingle,FilesDeleteFile,FilesMoveFile,MarkorAddNoteHeader,MarkorChangeNoteContent,MarkorCreateFolder,MarkorCreateNote,MarkorCreateNoteAndSms,MarkorCreateNoteFromClipboard,MarkorDeleteAllNotes,MarkorDeleteNewestNote,MarkorDeleteNote,MarkorEditNote,MarkorMergeNotes,MarkorMoveNote,MarkorTranscribeReceipt,MarkorTranscribeVideo,NotesIsTodo,NotesMeetingAttendeeCount,NotesRecipeIngredientCount,NotesTodoItemCount,OpenAppTaskEval,OsmAndFavorite,OsmAndMarker
echo "=== start $(date '+%F %T') gpu $GPU"
scripts/ab_start_engine.sh --gpu "$GPU" --port 8051 --run-dir "$RD" --backend a_kv \
  -- --a-max-new-tokens 1024 --a-max-new-tokens-first 1024 || { echo "engine start failed"; exit 1; }
scripts/start_emulator.sh --avd AndroidWorldAvd4 --console-port 5562 --grpc-port 8562 --run-dir "$RD" \
  || { echo "emulator start failed"; scripts/ab_stop_engine.sh "$RD"; exit 1; }
scripts/ab_run.sh --run-name v8_44 --engine-url http://127.0.0.1:8051 \
  --console-port 5562 --grpc-port 8562 --tasks "$TASKS" \
  -- --b-context after_a --q2-group-none true --app-q2 true --a-format long --a-cands true --infeasible-guard true --cascade true
echo "run rc=$?"
scripts/stop_emulator.sh "$RD" 5562
scripts/ab_stop_engine.sh "$RD"
/home/hyunwoo/miniconda3/envs/android_world/bin/python -m jev.ab.tools.summarize_ab --run-dir "$RD" > /dev/null
echo "=== done $(date '+%F %T')"
