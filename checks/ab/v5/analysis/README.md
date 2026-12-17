# v5 §2 — analysis of stored runs (S0 / v8 / v9 / v4, 44 tasks, seed 30)

Per-task write-ups: `first_error/<Task>.md` (written from `checks/ab/v5/dump_traj.py` output and the screenshots).
Nothing here was re-run; all numbers come from `results/baseline/full1`, `results/ab/{v8_44,v9_44,v4_44}` and
`checks/ab/v4/offline_v9_44*.jsonl`.

## 2.1 First error, S0-success / v4-failure tasks (11)

| Task | v4 first error | Category | Same as v9 | F1 could detect | F2 could recover | Cause (short) |
|---|---|---|---|---|---|---|
| ClockTimerEntry | s2 | Execution | yes | partly | no | `type "00 16 35"` with no text field on the timer keypad: input_text sends key events (space, Enter) that started a wrong timer |
| OpenAppTaskEval | s0 | Planning | yes | no (CPU app check: yes) | no | dock "Phone" taken for Contacts; Dialer's Contacts tab; done accepted (V 0.994) |
| OsmAndFavorite | s4 | Verification | yes | no | no | map did not move after SHOW ON MAP; long-press at screen centre saved the favorite far away (V 0.998) |
| ExpenseDeleteDuplicates | s5 | Planning | yes (v9 s2) | partly | no | deleted a unique item without viewing the log; V held it (0.809) but the re-plan returned the same delete, which was executed |
| ExpenseDeleteDuplicates2 | s15 | Planning | no (v9 s3, other item) | no | no | goal already met at s12; then deleted a name-only "duplicate" (V 0.995) |
| ExpenseDeleteMultiple2 | s5 | Planning | no (v9 success) | no | partly | ignored the visible 2nd target; scrolled up/down between the same two views; stuck at s11 of 34 |
| MarkorCreateNote | s2 | Planning | yes | no | no | typed "name.md" into the name field of a dialog with a separate extension field -> `name.md.md` |
| MarkorCreateNoteFromClipboard | s4 | Execution | no (v9 success) | partly | partly | extension field text equals its hint -> flagged empty, tapped at the centre; Delete key removed nothing; loop -> stuck |
| MarkorDeleteNote | s2 | Planning | yes | partly | no | opened the note instead of selecting it; editor's "Delete lines" taken for delete-note; held once, re-plan returned the same action |
| NotesMeetingAttendeeCount | s1 | Planning | no (v9 success) | no | no | sideways swipes on a list with no sideways scroller "to see more notes"; refused / blocked swipes -> stuck |

Categories of the first error: Planning 6, Execution 3, Verification 1, Termination 0 (several episodes still *ended*
with a wrong done, but the first error came earlier).

Harness issues seen in these trajectories (step numbers in the per-task files) and the v5 change for each:

| Issue | v5 change |
|---|---|
| a type with no text field becomes key events + Enter (ClockTimerEntry) | 3.5: `type` with no editable target and no keyboard is not executed (`no_text_field`) |
| typed text appended instead of put at the top (MarkorEditNote) | 3.5: `type_intent` prepend / append / replace (cursor placed first) |
| file extension doubled when the dialog has its own extension field (MarkorCreateNote, v8 CreateNoteFromClipboard) | 3.5: the extension is dropped from a typed name when the screen shows an extension field |
| arg re-ask output "### Observation ###" typed (v4 MarkorCreateNoteAndSms s3) | 3.5: `sanitize_argument` on every typed / answered text |
| held delete re-planned into the identical action, executed without a re-check (ExpenseDeleteDuplicates, MarkorDeleteNote) | 4.4: the final action is re-checked; an unchanged held action is never executed |
| keypad Delete / Reset held as hard to undo (ClockTimerEntry) | 4.4: `hard_to_undo_v5` (number-pad edit keys are edits) |
| operator re-pressed an element / coordinate the progress module had blocked (MarkorDeleteNote, CreateNoteFromClipboard, ExpenseDeleteDuplicates v9) | 3.2: common validation of the final target |
| sideways swipes on screens without a sideways scroller; the Q1 mask swapped a blocked swipe for one the screen cannot make (NotesMeetingAttendeeCount) | 3.1: swipe rule `v5`; impossible swipes masked in Q1 |
| up / down scrolling between the same two views (ExpenseDeleteMultiple2) | 3.3: scroll memory (ping-pong detection) |
| goal named the Contacts app, the Dialer was in front at done (OpenAppTaskEval) | 4.2: goal app condition (never in front -> definite FAIL) |
| F3 sub-goal V marked wrong sub-goals verified (OpenAppTaskEval, MarkorCreateNote, OsmAndFavorite, MarkorDeleteNote) | F3 off in v5 |

Not changed (noted only): empty label of the Pro Expense menu button; extension field flagged empty when text equals hint
(candidate extractor change would alter every candidate list); cross-task app state (Markor remembers the last file type).

## 2.2 Verifier: offline (v9 records) vs online (v4), the 5 wrong dones v4 accepted

| Task | v9 / v4 trajectory | Offline P(A) (final text) | Online P(A) | Online label_mass | Online facts | Why it failed |
|---|---|---|---|---|---|---|
| CameraTakePhoto | identical | 0.919 | 0.951 | 0.9996 | none | camera was in video mode; the shutter started a recording (S0 failed the same way) |
| MarkorCreateNote | identical | 0.997 | 0.996 | 0.9999 | none | `.md.md` (title shows one `.md`) |
| MarkorEditNote | identical | 0.991 | 0.991 | 0.9996 | none | text appended, not at the top |
| OpenAppTaskEval | + one `wait` | 0.992 | 0.994 | 0.9997 | none | Dialer, not Contacts |
| OsmAndFavorite | identical | 0.997 | 0.998 | 0.9999 | none | favorite saved at the wrong place |

All five are failures the verifier also missed offline: the trajectories did not change between v9 and v4, the
question text was the same (`ab-v4-prompts-1`), the prompt lengths differ by < 40 tokens (no CPU facts online), and
P(A) moved by at most 0.03. The six wrong dones the offline check did catch (BrowserMaze, MarkorDeleteAllNotes,
MarkorMoveNote, MarkorTranscribeReceipt, MarkorTranscribeVideo, ExpenseDeleteDuplicates2) took different paths in v4
(three of them succeeded), so online and offline did not meet on them.

In 3 of the 5 (MarkorCreateNote, MarkorEditNote, OsmAndFavorite) the element list does not contradict the claim
(the title hides the doubled extension, the flattened editor text hides the line order, the map position is not in
the tree); only OpenAppTaskEval is contradicted by a CPU-checkable fact (the package in front). That is why v5 puts
the CPU checks (execution / goal conditions) and executor fixes first and does not raise the V threshold.
