# ClockTimerEntry — first error
Goal: Create a timer with 0 hours, 16 minutes, and 35 seconds. Do not start the timer.
Scores: s0 1.0, v8 1.0, v9 0.0, v4 0.0

Working path (s0): open_app clock -> click the Timer tab -> **click the keypad keys** 1, 6, 3, 5 one at a time (digits
fill from the right, so 1635 gives 00h 16m 35s) -> answer. The timer setup screen stays open and the timer is not
started. (The AndroidWorld check reads that setup screen, so a started timer fails.)

How `type` behaves on this screen: the Timer keypad screen has **no text field**. A Jev `type` with no editable target
runs with type_mode=`cursor_no_field` and becomes an AndroidWorld `input_text`. That action types word by word through
`adb input text`, with a literal SPACE (`%s`) between words, and then **always presses ENTER**
(android_world/env/actuation.py:93-94, adb_utils.type_text / _split_words_and_newlines). The keypad does accept the
digit keys, but SPACE/ENTER key events press whatever button has focus:
- v8 step 2 `type "1635"` gives 01h 63m 51s and the timer is not started (ENTER pressed the focused "1" key, which is
  highlighted in the after screen).
- v9 step 2 `type "00:16:35"` creates a "16m 35s Timer" and **starts it** (16:31 counting down, Pause button showing).
- v4 step 2 `type "00 16 35"` creates a "12h 1m 35s Timer" and **starts it** (12:01:31 counting down).
The records do not show exactly which key started the timer, only that it was started.

## v4
- First error: step 2, Execution Error. A meant to enter 0h 16m 35s on the keypad, which is right, and B followed it
  (Q1 type). The type ran with no text field, and the harness's key events (SPACE between words plus the forced ENTER)
  created **and started** a wrong timer (12h 1m 35s). That breaks "Do not start the timer". A also contributed: it
  chose `type` with a formatted string instead of tapping the digit keys that were in its element list (16
  candidates: 1-9, 00, 0, ⌫). That is a planning weakness, but the damage came from how `type` runs on a screen with
  no field.
- Screen before / after:
  `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v4_44/runner/screens/ClockTimerEntry/step_002_before.png` (empty keypad 00h 00m 00s) /
  `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v4_44/runner/screens/ClockTimerEntry/step_002_after.png` (running "12h 1m 35s Timer", 12:01:31, Pause button)
- A: Observation "Timer section open, keypad visible, 00h 00m 00s … input the desired time using the keypad" /
  Status continue / Next `type "00 16 35"` / Argument `00 16 35` / Plan "1. Set the timer to 0 hours, 16 minutes,
  and 35 seconds using the keypad. 2. Ensure the timer is not started."
- B: Q1 type (0.998), Q2 none (no editable target, conf 0.0), via B, executed `type "00 16 35"`
  (type_mode=cursor_no_field).
- Expected result: the setup display shows 00h 16m 35s and the timer is not started.
- Actual result: a timer card for 12h 1m 35s that is already running.
- What happened next: step 3: A saw the value was wrong and chose `click "Reset"`. V pre_action held it
  (P(A)=0.447), A re-planned the same Next, and it ran: the card reset to 12:01:35, paused. Step 4: `click "Delete"`
  (the X on the card). V held it (P(A)=0.664), A re-planned the same Next, and it ran: back to the empty keypad.
  Step 5: `type "00 16 35"` again gave the same running 12h timer. Step 6: Delete (held at P(A)=0.534, executed
  anyway: no_budget). Step 7: type again. Step 8: Delete (held at 0.654, no_budget). Step 9: type again, giving a
  running 12h timer.
- Final termination: the step budget ran out (max_steps=10) after step 9, with a running 12h 1m 35s timer. The
  stuck counter only reached 2 because the screens alternated between the running timer and the empty keypad, so the
  run never ended as "stuck".
- Could F1 have detected it? **Partly.** Before the action: no. pre_action is asked only for hard-to-undo tap
  targets, and `type` is not one. After the action: transition facts were empty at steps 3, 6 and 8 (the steps after a type). The type
  facts only cover a typed field with a target uid, and there is no fact like "the timer started" or "a type with no
  field changed the screen". The failure itself was plain afterwards: A said "12h 1m 35s … incorrect", and the F3
  sub-goal V answered B for "Set the timer … using the keypad" (P(B)=0.716 at step 3, 0.902 at step 6, 0.951 at
  step 8). Nothing linked the failure to the `type` action.
- Could F2 have recovered? **No.** The two re-plans (steps 3 and 4) produced the same Next both times. The repair
  note was the generic pre_action text ("target does not match the request … before deleting or sending"), which did
  not apply here: deleting the wrong timer was actually the right recovery. The missing instruction was "tap the digit
  keys instead of typing". Neither the repair note nor the stuck note at step 6 ("type … done twice … no progress")
  said that, so A typed again at steps 7 and 9.
- Should it have been prevented before it happened (which component)? Yes, in the **executor/harness**. When Q1=type
  has no editable target (cursor_no_field), do not send input_text plus ENTER. Either refuse it and tell A "no text
  field on this screen; tap the keypad buttons", or turn the digits into clicks on the keypad buttons in the element
  list. Second, in **A**'s prompt: if no text field is listed, use the on-screen keypad. Third, the progress module
  should enforce its block on a `type` with no target (see harness issues).

## v9
- First error: step 2, Execution Error. **Same as v4**: `type "00:16:35"` with type_mode=cursor_no_field (Q1 type
  0.999) created a "16m 35s Timer" and started it (16:31 counting down, Pause button).
  Before / after: `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v9_44/runner/screens/ClockTimerEntry/step_002_before.png` /
  `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v9_44/runner/screens/ClockTimerEntry/step_002_after.png`
- Then step 3: Termination Error. A wrote "The timer has not been started, as indicated by the presence of the
  'Pause' button instead of a 'Start' button" and declared done. That reading is backwards: a Pause button means the
  timer is running.
- Final termination: A_done at step 3 (v9 has no V).
- F1: partly. The completion V would have been asked at step 3, and the running countdown plus Pause button are
  visible. But in this batch V accepted wrong completions with P(A) ≥ 0.99 (OpenAppTaskEval 0.994, OsmAndFavorite
  0.998), so it is uncertain whether it would have caught this.
- F2: no. A re-plan would have to delete the timer and enter the digits on the keypad, and v4 shows that A just types
  again.

## v8
v8 had the same mechanism at step 2 (`type "1635"`, cursor_no_field): the forced ENTER pressed the focused "1" key and
gave 01h 63m 51s, but the timer was **not started**. A noticed, then pressed "00" and ⌫ twice, reached 00h 16m 35s, and
declared done at step 6. Score 1.0, partly by luck.

## Harness issues seen (if any)
- **`type` with no text field sends literal key events plus a forced ENTER**: cursor_no_field leads to AndroidWorld
  input_text, which runs `adb input text` word by word with SPACE between words and then ENTER. On a keypad screen
  SPACE and ENTER press the focused button. Seen at v4 steps 2, 5, 7 and 9 (each started a 12h 1m 35s timer), v9 step
  2 (started a 16m 35s timer) and v8 step 2 (ENTER pressed "1", giving 01h 63m 51s).
- **Separators typed literally**: A's arguments "00 16 35" (v4) and "00:16:35" (v9) were sent as key events. Nothing
  normalises a duration string into digits for a keypad.
- **Progress block not enforced for a `type` with no target**: at v4 steps 7 and 9 the progress record had
  `blocked=['type:None:00 16 35']`, yet `type "00 16 35"` ran again. The Q1 mask blocks only NO_TARGET_TYPES, and the
  Q2 mask applies only to listed elements, so a `type` with no target slips past both
  (jev/ab/orchestrator/agent.py ~737 and ~829).
- **Stuck detection defeated by alternating screens**: running timer -> Delete -> empty keypad -> type -> running
  timer. stuck_run peaked at 2 (step 9), so the loop ran until max_steps.
- **pre_action V held the correct recovery**: the HARD_TO_UNDO regex matches "Reset" and "Delete". V held Reset at
  step 3 (P(A)=0.447) and Delete on the wrongly started timer at steps 4, 6 and 8 (0.664 / 0.534 / 0.654). The
  generic repair note ("target does not match the request") misled A. At steps 6 and 8 the action ran anyway
  (no_budget).

## Confidence
High on the mechanism and the step: the step-2 after screens of v4 and v9 show a running timer right after the
target-less type, and the AndroidWorld code always presses ENTER after input_text. Medium on the category label: it
could also be called a Planning Error (A should have tapped the keypad digits as s0 did). I chose Execution because
typing digits does reach this keypad (v8) and the timer was started by the harness's extra key events.
