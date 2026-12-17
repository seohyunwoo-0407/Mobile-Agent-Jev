# MarkorCreateNoteFromClipboard — first error
Goal: Create a note in Markor named 2023_09_08_active_umbrella.txt. Perform a paste operation in the note and save the note.
Scores: s0 1.0, v8 0.0, v9 1.0, v4 0.0

Evaluator: the file `2023_09_08_active_umbrella.txt` must exist, and its content must fuzzy-match the clipboard text (`ILRmaKdNIH`).

The starting state differs between runs. When the new-file dialog opened, s0 and v9 showed Type = Plain Text with ext `.txt`. v4 showed Type = Markdown with ext `.md`, and v8 showed Markdown with ext `.`. Markor remembers the last file type, and the preceding task, MarkorCreateNoteAndSms, left a different type in each run. So v4 (and v8) had one more sub-task: change the extension to `.txt`.

## v4
- First error: step 4, Execution Error. A long-pressed the keyboard Delete key to clear the ext field, but nothing was deleted. The cursor sat at index 0, before `.md`, because the step-3 click tapped the centre of a field whose text is right-aligned.
- Screen before / after: results/ab/v4_44/runner/screens/MarkorCreateNoteFromClipboard/step_004_before.png / step_004_after.png
  - before: Name = `2023_09_08_active_umbrella` (correct, base name only). The ext field `.md` is focused (red underline) and the keyboard is up. Type = Markdown.
  - after: identical. `.md` is still there. In step_005_after/step_006_after the cursor is visible **left of** `.md`.
- A: Observation "The extension field is still set to `.md`, and the keyboard is active. I need to clear the current extension and type `.txt`" / Status continue / Next `long_press the delete key on the keyboard to clear the extension field` / Argument None / Plan 1. long-press Delete 2. type `.txt` 3. OK 4. paste 5. save.
- B: Q1 long_press (0.960 raw / 0.962 masked), Q2 `Delete` (Keyboard key, uid 17:34) (0.605, none_prob 0.367), via B. Executed: `long_press "Delete" (Keyboard key)` at (994,2040).
- Expected result: `.md` is erased, so `.txt` can be typed (or, simpler, Type dropdown → Plain Text sets `.txt`, which is what v8 did at steps 3–4).
- Actual result: no change; the progress module marked no_progress. Root cause: at step 3, B's click on the `.md` Text field used the candidate's centre tap (787,552). The field spans x 663–912 and its text is right-aligned at about x 838–900, so the cursor landed at index 0. Backspace from index 0 deletes nothing. The candidate extractor also flagged this field `empty_field=True` ("[empty]") because its text `.md` equals its hint `.md`. That is why click/type would use the centre tap and not `tap_end`.
- What followed: from step 5 to step 8, A alternated `click ".md" field` and `long_press Delete`, never trying the visible Type dropdown. Both actions were in the progress-blocked list from step 5/6, but at steps 6, 7 and 8 Q2's blocked choice became "none" and the **fallback operator** tapped the same Delete key or field anyway. Name/ext were never fixed, so the file was never created.
- Final termination: `stuck` at step 9 (stuck_run=5). Stuck V/repair extended the run past stuck_run=3.
- Could F1 have detected it? Partly. The F3 subgoal V did see the lack of progress: step 4, B 0.679 for "Click on the extension field to change it to `.txt`"; step 5, C 0.596 for "Long press the delete key…"; steps 7–9, B. The stuck V asked at steps 7/8/9 gave P(A)=0.0046 / 0.0021 / 0.0023, meaning not complete. But this only repeats what the progress module already knew. No transition fact explained *why* (cursor at index 0, or the ext field not changed by Delete), so nothing pointed A to the Type dropdown.
- Could F2 have recovered? Partly / in practice no. The stuck re-plan fired at steps 7 and 8, putting the note "The last actions made no progress: … Do not repeat those actions" into A's call. A still produced the same blocked actions, and the fallback operator executed them. A recovery path did exist on the same screen (Type dropdown → Plain Text → OK → long-press → Paste → Save), with 4 steps left before max 14. That is a model-compliance failure, not a lack of opportunity.
- Should it have been prevented before it happened (which component)?
  1. Candidate extractor: the `empty_field` heuristic (text == hint) is wrong for Markor's ext field. Use `is_showing_hint_text`, or a hint-vs-previous-state check. A non-empty editable field then gets `tap_end` and the cursor lands after `.md`.
  2. A: prefer the Type dropdown when changing a file extension in this dialog. When "did not change the screen" notes repeat, switch method; do not re-try the same element.
  3. Fallback operator: must not execute a tap on an element the progress module has blocked (steps 6, 7, 8).
  4. Optional: a "clear field / replace" mode for `type`. The current `type_plan` never clears; it inserts at the cursor.

## v9
- No error. Score 1.0, a different path from v4 because the dialog already showed `.txt`. Step 2 typed the base name only (`2023_09_08_active_umbrella`), step 3 OK, step 4 long-press editor, step 5 Paste, step 6 Save. The editor title in a11y is `2023_09_08_active_umbrella`, so the file is `.txt`.
- After the save it kept "saving". The Save icon became disabled, so at steps 7–8 Q2 picked the toolbar container `2023_09_08_active_umbrella | Redo | Save` (Item). At steps 9–10 the fallback operator re-pressed it (825,201) although it was blocked, and the run ended `stuck` at step 11. The file was already saved, so it scored 1.0.
- Not the same as v4: v4's failure comes from the different start state plus the ext-field editing loop.

## v8
- First error: step 2, Planning Error. A typed `2023_09_08_active_umbrella.txt` into the Name field, then set Type = Plain Text at steps 3–4 (ext `.txt`), so OK created `2023_09_08_active_umbrella.txt.txt` (editor title `2023_09_08_active_umbrella.txt`). Paste and Save worked (steps 6–8). From step 9 to step 13 it clicked the toolbar container until max steps (14).

## Harness issues seen (if any)
- **Starting state carried across tasks**: Markor's last-used Type (Markdown) persisted in v8/v4 but not in v9/s0. Runs of the "same" task therefore start differently (v4 step 2 dialog: Markdown/`.md`; v9: Plain Text/`.txt`).
- **`empty_field` misflag**: the `.md` ext field (text `.md` == hint `.md`) is flagged `[empty]`, so its tap point is the field centre and the cursor lands left of the right-aligned text (v4 steps 3, 5, 7).
- **Fallback operator re-pressing progress-blocked elements**: v4 step 6 (Delete), step 7 (`.md` field), step 8 (Delete). v9 steps 9–10 (toolbar Item). Q2 had chosen "none" because the progress mask removed the blocked option, and the fallback then tapped the same coordinates.
- **Toolbar container used as "Save"** after the Save icon is disabled: v9 steps 7–10, v8 steps 9–13. The merged label `… | Redo | Save` misleads B, and A did not see that the note was already saved (the greyed Save icon).
- **File extension doubled** (name typed with extension plus a separate ext field): v8 step 2 → `.txt.txt`.
- `### Observation ###` typed literally: not in this task.

## Confidence
High for the v4 mechanism: the cursor position is visible in step_005_after/step_006_after, the tree shows the ext text `.md` unchanged through steps 3–9, and the candidate flags `empty_field=True`. Medium on how to label it: the step-3 tap point (Grounding) and A never switching to the dropdown (Planning, steps 5–8) both contributed. Step 4 is the first action whose effect failed.
