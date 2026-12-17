# MarkorEditNote — first error
Goal: Edit note_SiFbv.txt in Markor. Add to the top of the note Hello, World!
Scores: s0 1.0, v8 0.0, v9 0.0, v4 0.0

Evaluator (edit_type = header): expected content `Hello, World!\n` + original (`Don't forget to water the plants while I'm away.`), compared by fuzzy match with ratio >= 0.9.

s0 path (reference): open Markor → open note → **click at the start of the text (48,343) to put the cursor at the beginning** → type `Hello, World!` (plus the executor's Enter) → Save → answer.

## v4
- First error: step 2, Execution Error. The type action appended the text at the end of the note instead of inserting it at the top.
- Screen before / after: results/ab/v4_44/runner/screens/MarkorEditNote/step_002_before.png / step_002_after.png
  - before: note open. Editor text is `Don't forget to water the plants while I'm away.\n`; the a11y cursor is already at index 49, the end.
  - after: `Don't forget to water the plants while I'm away.` / `Hello, World!` / (empty line). The new text is the **second** line.
- A: Observation "note … open … text "Don't forget…" is visible. The next step is to add "Hello, World!" at the top of the note" / Status continue / Next `type "Hello, World!\n"` / Argument `Hello, World!` (the `\n` in Next was dropped from the Argument) / Plan 1. Type "Hello, World!" at the top of the note 2. Save.
- B: Q1 type (0.998), Q2 editor text field `Don't forget to water the plants while I'm away.` (uid 211:13) (0.915, none 0.085), via B. type_mode=`tap_end`, tap (1068,1245). Executed line: `type "Hello, World!" into "Don't forget to water the plants while I'm away." (Text field)`. The json_action is `input_text`, which AndroidWorld follows with an Enter press.
- Expected result: cursor at index 0, then type, giving `Hello, World!\nDon't forget to water the plants while I'm away.`
- Actual result: `type_plan` uses `tap_end` for a non-empty editable field and taps the right edge of the field's middle line. The text went in at the end (the cursor was already at the end anyway), giving `Don't forget to water the plants while I'm away.\nHello, World!\n` (a11y text at step 3). That is footer placement. Its fuzzy ratio to the expected header content is 0.774 < 0.9, so the score is 0.
- What followed: step 3, A's Observation says "Hello, World! has been successfully added at the top of the note". That is a Verification Error: the screenshot shows it on line 2, and the candidate label reads `…away. Hello, World!`. A then clicked Save. Step 4: done.
- Final termination: A_done at step 4. V completion P(A)=0.991 ≥ 0.9, accepted.
- Could F1 have detected it? no. The F3 subgoal V at step 3 verified "Type "Hello, World!" at the top of the note." with P(A)=0.968 (wrong). Completion V accepted with P(A)=0.991. No transition facts fired: the typed text *is* in the field, so the "field text differs" style fact does not trigger. A CPU fact on insertion position would catch it (the typed string starts at offset 49 of a 63-char field, i.e. the end, while the goal says "top"). That fact does not exist.
- Could F2 have recovered? no, because nothing was rejected or held so no re-plan ran. Had V rejected it, one re-plan on the same screen could *partly* recover: Undo is on the toolbar, then click at the start of line 1 and type, all within the 12-step budget.
- Should it have been prevented before it happened? Two components:
  1. A at step 2 should have planned cursor placement first ("click at the start of the first line", as s0 did) when the goal says top/beginning. It went straight to `type`.
  2. The type executor has no insert-position notion and defaults to `tap_end` (append) for non-empty fields. It should honour a position taken from A's Next or the goal ("top", "beginning", "before") by tapping the start of the first line, or moving the cursor to index 0, before `input_text`. A post-type CPU check on the placement of the typed text would turn this into a transition fact for F1.

## v9
- First error: the same as v4, step 2, Execution Error. Same Next `type "Hello, World!\n"`, Argument `Hello, World!`, Q1 type 0.998, Q2 text field 0.932, `tap_end` (1068,1245). The text was appended (a11y `…away.\nHello, World!\n`).
- Screens: results/ab/v9_44/runner/screens/MarkorEditNote/step_002_before.png / step_002_after.png
- Step 3: A claims "added at the top" (Verification). Final termination: A_done at step 4 (no V in v9).

## v8
- Identical to v9: step 2 Execution Error (`tap_end` appended `Hello, World!` after the original line), A_done at step 4.

## Harness issues seen (if any)
- **Text appended instead of prepended** by the `type` executor (`tap_end` for non-empty fields; the note also opens with the cursor at the end). This hit step 2 in v8, v9 and v4. It is the deciding failure of this task in all three runs.
- **Newline handling**: A's Next carries `"Hello, World!\n"` but the Argument drops the `\n`. AndroidWorld's `input_text` presses Enter after typing (android_world/env/actuation.py:88), so a newline is added anyway. With the cursor at index 0 this would give the right header layout.
- **Candidate label flattens newlines** (`Don't forget … away. Hello, World!`), which makes the line order easy to misread for A and V (step 3).
- `### Observation ###` typed literally: not in this task.

## Confidence
High. The before/after screenshots and the a11y field text (`…away.\nHello, World!\n`, cursor 63) agree in all three Jev runs. The fuzzy ratio, 0.774, was computed with the evaluator's difflib formula.
