#!/usr/bin/env bash
# v5 devcheck (brief section 7: a small set before the 44-task runs). 17 of the 44 tasks:
#   11 S0-success / v4-failure tasks of the section 2 analysis (checks/ab/v5/analysis/README.md 2.1, first_error/)
#    6 controls that v9_44 and v4_44 both solved (typing, delete, answer, dialog, simple app use)
#   checks/ab/v5/run_v5_devcheck.sh <B0|B1|B2|V0|V1|V2|V3|V4> <gpu> [run_name]   (default run name v5_dev_<config>)
# Same env as run_v5.sh (PORT, AVD, CONSOLE, GRPC).
set -u
CFG=${1:?usage: run_v5_devcheck.sh <config> <gpu> [run_name]}
GPU=${2:?usage: run_v5_devcheck.sh <config> <gpu> [run_name]}
NAME=${3:-v5_dev_${CFG}}
FAIL11=ClockTimerEntry,OpenAppTaskEval,OsmAndFavorite,ExpenseDeleteDuplicates,ExpenseDeleteDuplicates2,ExpenseDeleteMultiple2,MarkorCreateNote,MarkorCreateNoteFromClipboard,MarkorDeleteNote,MarkorEditNote,NotesMeetingAttendeeCount
CTRL6=ContactsAddContact,ExpenseDeleteSingle,MarkorCreateFolder,NotesTodoItemCount,ClockStopWatchRunning,FilesDeleteFile
TASKS_OVERRIDE=${TASKS_OVERRIDE:-$FAIL11,$CTRL6} exec "$(dirname "${BASH_SOURCE[0]}")/run_v5.sh" "$CFG" "$GPU" "$NAME"
