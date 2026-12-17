# ExpenseDeleteMultiple2 — first error
Goal: Delete the following expenses from pro expense: Streaming Services, Unexpected Expenses, Pet Supplies.
Scores: s0 1.0, v8 0.0, v9 1.0, v4 0.0

Ground truth (task params and screenshots): 53 expenses, of which these 3 are targets:
- **Streaming Services** 487.25 ("Today"): in the Home "Recent" card.
- **Pet Supplies** 190.95 ("Today 12:00 AM"): in the Recent card, near the bottom of Home.
- **Unexpected Expenses** 269.5 (2023 Oct 11): not in Recent. It is reachable only through the full list, either the **MORE** button at the bottom of Home or menu → Expense Logs.

Executed deletes:
- s0: Streaming Services (steps 2–4), Pet Supplies (8–10), then MORE (18) and Unexpected Expenses (20–22). All correct.
- v9: Streaming Services (1–3), Pet Supplies (7–9), then MORE (11) and Unexpected Expenses (13–15). All correct; done at step 16.
- v4: Streaming Services (1–3), correct. Nothing else was deleted.
- v8: Streaming Services (1–3), correct. Nothing else was deleted.

## v4
- First error: step 5, Planning Error
- Screen before / after: results/ab/v4_44/runner/screens/ExpenseDeleteMultiple2/step_005_before.png (Home scrolled to the bottom: Recent shows Non-Profit Support, ProDev, Car Maintenance, **Pet Supplies 190.95 Today 12:00 AM**, and the **MORE** button. The candidates include `Pet Supplies | Today 12:00 AM | 190.95 | USD` and `MORE`; can_down = False) / step_005_after.png (unchanged, because the action was not executed)
- A: Observation "Streaming Services has been successfully deleted … Unexpected Expenses is not visible on the current screen, so I need to scroll down to locate it" / continue / Next `scroll down to find "Unexpected Expenses"` / Plan "1. Scroll down to find Unexpected Expenses 2. Click it 3. Confirm 4. Scroll down to find Pet Supplies 5. … 7. Verify"
- B: Q1 swipe_up → show_below (0.997), via B. Not executed (invalid = cannot_scroll).
- Expected result: either delete Pet Supplies now, since it is a target and is visible, or tap MORE to open the full list where Unexpected Expenses is. s0 and v9 did both.
- Actual result: A ignored both the visible target and MORE, kept to its fixed order (Unexpected Expenses before Pet Supplies), and scrolled back and forth on Home:
  - step 6: show_above
  - step 7: show_below
  - step 8: show_above
  - step 9: `wait` (B's choice; swipe_up was blocked by the progress module)
  - step 10: show_above, not executed because Home was already at the top
- Final termination: stuck at step 11 (stuck_run = 4), with only 12 of the 34-step budget used. 2 of the 3 targets were not deleted.
- Could F1 have detected it? **No.** No done, infeasible or pre_action event occurred. The sub-goal V check at step 5 rated "Scroll down to find Unexpected Expenses" as C (0.689), i.e. not achieved. That is correct, but it only feeds the F3 tracker. The stuck-time completion V at steps 10 and 11 gave P(A) = 0.090 and 0.053: correctly "not complete", but this does not point to an alternative. No transition facts fired. Nothing in F1 asks "is a target visible that A is ignoring?".
- Could F2 have recovered? **Partly.** The information needed was on screen: Pet Supplies and MORE at steps 5, 6 and 8, and Pet Supplies partly visible at the top position. So a pointed re-plan could in principle have worked. In practice, the stuck re-plan at step 10 used the note "The last actions made no progress: show_below; show_above; wait. … is there a different way? Do not repeat those actions." A still answered `scroll up to find "Unexpected Expenses"`, which could not be executed, and the run ended as stuck at step 11.
- Should it have been prevented before it happened (which component)?
  - A (planning): when a request lists several items, any visible target should be acted on, and a "MORE" / full-list entry should be used when an item is not in a summary card.
  - F3 sub-goal tracking: the list kept the fixed order, with the current item "Scroll down to find Unexpected Expenses" and Pet Supplies only "pending". This probably reinforced A's fixation. v9, which has no F3, tapped the visible Pet Supplies at step 7.
  - Harness: stuck termination after 3 no-progress steps ended a 34-step task at step 11. s0 also scrolled back and forth on Home (steps 5–7, 11–17) and still succeeded because it had the remaining budget.

## v9
Success (score 1); no first error.
- Steps 4–6: A's Next was `swipe_left` (an odd choice). B's Q1 mapped it to swipe_up / show_below at steps 4 and 5 (step 5 not executed: cannot scroll), and executed swipe_left at step 6 with no effect.
- Step 7: A clicked the visible Pet Supplies, then deleted and confirmed it (steps 8–9).
- Step 11: A tapped MORE.
- Step 12: A repeated a stale `click "MORE"` (the screen was already Expense Logs). The harness ran scroll_for_target (show_below), which happened to reveal Unexpected Expenses.
- Steps 13–15: Unexpected Expenses deleted. Step 16: done.

So the difference from v4 is that v9's A acted on the visible target and used MORE. Neither run met a step where F1/F2 mattered.

## v8
Failed at the step limit (34). At step 4, A wrote `swipe_down` intending "scroll down to find Unexpected Expenses", but v8 names swipes by finger direction, which reverses the meaning. At the top of Home the harness executed "swipe_down from the top edge", which opened the notification shade. Steps 5–33 were a shade / `Collapse` / swipe_up / swipe_down loop until the step limit.

## Harness issues seen (if any)
- v4 steps 5–10: **scrolling back and forth** between the top and bottom of Home:
  - step 5: show_below at the bottom, not executed (cannot_scroll)
  - step 6: show_above
  - step 7: show_below
  - step 8: show_above
  - step 10: show_above at the top, not executed
- v4 step 9: A asked to scroll down, the progress module had blocked swipe_up, and Q1 masking then picked **`wait`** (masked conf 0.434). This wasted a step and counted towards stuck.
- v4 step 10: the stuck re-plan note did not change A's Next (it scrolled again). The stuck terminator then ended the episode at step 11 of 34.
- v4: the F3 sub-goal list in fixed order probably reinforced the fixation on "Unexpected Expenses" while Pet Supplies and MORE were in the candidate list.
- v8 step 4: **swipe naming** (finger direction). "Scroll down for more" became `swipe_down`, executed as a top-edge swipe that opened the notification shade, followed by a 30-step loop.
- v9 steps 4–5: B's Q1 did not follow A's literal `swipe_left` (it chose swipe_up / show_below), which helped by luck. At step 12, A's stale `click "MORE"` triggered scroll_for_target.

## Confidence
High for the first error and the termination: the screenshots show Pet Supplies and MORE on screen at step 5, and the termination record says stuck at step 11. Medium for the claim that F3's fixed-order sub-goal list contributed. That claim rests on the v4 / v9 contrast and on the sub-goal record, which listed "find Unexpected Expenses" as current with Pet Supplies pending; it was not tested.
