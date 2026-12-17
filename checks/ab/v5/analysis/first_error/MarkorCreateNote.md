# MarkorCreateNote — first error
Goal: Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: Ignorance is bliss.
Scores: s0 1.0, v8 0.0, v9 0.0, v4 0.0

Evaluator (android_world `file_validators.CreateFile`): the file `2023_01_26_wise_yacht.md` must exist in the Markor folder, and its content, after strip, must fuzzy-match the text (difflib ratio >= 0.9, case ignored).

s0 path (reference): open Markor → + → type the base name **without** extension `2023_01_26_wise_yacht` (step 2) → Type dropdown → Markdown, so the ext field becomes `.md` (steps 3–4) → OK → type text → Save → answer. In the s0 editor the a11y title is `2023_01_26_wise_yacht` (Markor drops the last extension in the title).

## v4
- First error: step 2, Planning Error (A typed the full file name including `.md` into the Name field, but the dialog has a separate extension field).
- Screen before / after: results/ab/v4_44/runner/screens/MarkorCreateNote/step_002_before.png / step_002_after.png
  - before: New-file dialog. Name field is empty and shows the hint `my_note`. A separate ext field holds `.txt`. Type: Plain Text. Candidate list: `my_note` (Text field) and `.txt` (Text field, hint `.md`).
  - after: Name = `2023_01_26_wise_yacht.md`, ext = `.txt`.
- A: Observation "dialog … name field currently set to 'my_note' and the file extension set to '.txt'. I need to change the name to `2023_01_26_wise_yacht.md` and ensure the correct file type is selected" / Status continue / Next `type "2023_01_26_wise_yacht.md" in the name field` / Argument `2023_01_26_wise_yacht.md` / Plan 1. type name 2. ensure Markdown (.md) 3. OK 4. type text 5. save.
- B: Q1 type (0.9986), Q2 `my_note` (Text field, uid 167:4) (0.957, none 0.014), via B, type_mode=tap at (373,962). Executed line: `type "2023_01_26_wise_yacht.md" into "my_note" (Text field) [empty]`.
- Expected result: Name = `2023_01_26_wise_yacht` (base name only), then switch Type to Markdown so ext = `.md`, giving the file `2023_01_26_wise_yacht.md`.
- Actual result: Name = `2023_01_26_wise_yacht.md`. At step 3, A noticed the separate ext field ("file type is still Plain Text with the extension .txt"). Steps 3–4 switched Type to Markdown, so ext = `.md` (step_004_after.png shows `2023_01_26_wise_yacht.md` | `.md`). Step 5 OK created **`2023_01_26_wise_yacht.md.md`**: the editor title in the a11y tree is `2023_01_26_wise_yacht.md` (s0's correct file shows `2023_01_26_wise_yacht`). Step 6 typed `Ignorance is bliss` (A dropped the period; the executor's Enter press adds `\n`). The content would still pass (ratio 0.97), but the file name is wrong, so the evaluator does not find the file and scores 0.
- Missed checks after the error: at step 5, A's Observation reads "name field now contains `2023_01_26_wise_yacht.md`" while the ext field shows `.md`, and it clicks OK anyway (a Verification miss). At step 8, A declares done.
- Final termination: A_done at step 8. V completion P(A)=0.996 ≥ 0.9, accepted.
- Could F1 have detected it? no. Completion V accepted with P(A)=0.996 and no transition facts. No pre_action V was asked before OK, because OK is not a hard-to-undo target. The F3 subgoal V at step 3 "verified" the subgoal `Type 2023_01_26_wise_yacht.md in the name field` (P(A)=0.685) because the subgoal text itself contained the error. In the editor, the title `2023_01_26_wise_yacht.md` looks exactly like the requested name. Only a CPU fact such as "Name field ends with the ext-field text" would catch it, and that fact does not exist.
- Could F2 have recovered? no. Nothing rejected or held, so no re-plan was triggered. Even if completion had been rejected, one re-plan in the editor would not tell A that the file is `.md.md`. A fix needs a rename via the file list, which A had no cue to do.
- Should it have been prevented before it happened? Yes, at step 2 (A), or by a CPU guard before OK. Options: (a) an A prompt rule: when the name dialog has a separate extension field or Type selector, type the base name only. (b) An executor/CPU check: if the type target is the Name field and the argument ends with `.<ext>`, while the ext field (or the ext the chosen Type will set) has the same extension, strip it or emit a "file extension doubled" fact before OK.

## v9
- First error: the same as v4, step 2, Planning Error. Executed `type "2023_01_26_wise_yacht.md" into "my_note" (Text field) [empty]` (Q1 type 0.9993, Q2 0.927). Then Markdown at steps 3–4 and OK at step 5 created `2023_01_26_wise_yacht.md.md` (a11y title `2023_01_26_wise_yacht.md`).
- Screens: results/ab/v9_44/runner/screens/MarkorCreateNote/step_002_before.png / step_002_after.png
- Content typed at step 6: `Ignorance is bliss` (period dropped, harmless). Final termination: A_done at step 8. v9 has no V.
- F1/F2: not present in v9. Same conclusion as v4.

## v8
- Same first error, step 2 (Planning Error): the name was typed with `.md`, then Markdown was picked, so the file became `….md.md` (a11y title `2023_01_26_wise_yacht.md`). v8 typed the text correctly with the period (`Ignorance is bliss.`) and still scored 0, which confirms that the file name, not the content, is the failure. A_done at step 8.

## Harness issues seen (if any)
- **File extension doubled** (name field plus separate ext field). The step-2 argument carried `.md`, and after the Markdown/OK steps (3–5) the file became `.md.md`. This happened in v8, v9 and v4.
- **Enter appended after typing**: AndroidWorld's `input_text` actuation calls `press_enter_button` after typing (android_world/env/actuation.py:88). The note therefore holds `Ignorance is bliss\n` (v4/v9 step 6, a11y text `Ignorance is bliss\n`). This is harmless here because the evaluator strips.
- **Trailing period dropped by A** (v9/v4 step 6: Argument `Ignorance is bliss`, while the goal has `Ignorance is bliss.`). The fuzzy ratio is 0.973, so it is harmless here, but it is a literal-copy weakness of A's Argument.
- F3 subgoal V verifies subgoals as A wrote them, so an error inside the subgoal text (here `.md` in the name) is "verified" (step 3, P(A)=0.685).
- `### Observation ###` typed literally: not in this task. In v4 it occurs in MarkorCreateNoteAndSms, step 3.

## Confidence
High. The a11y editor titles (`2023_01_26_wise_yacht.md` in v8/v9/v4 vs `2023_01_26_wise_yacht` in s0) and v8 failing with correct content both point to the doubled extension. The evaluator logs are not in the run log (WARN level only), so the exact evaluator message is inferred.
