# ExpenseDeleteDuplicates2 — first error
Goal: Delete all but one of any expenses in pro expense that are exact duplicates, ensuring at least one instance of each unique expense remains.
Scores: s0 1.0, v8 1.0, v9 0.0, v4 0.0

Ground truth (task params, confirmed in the screenshots): 42 expenses. The only exact-duplicate pair is **Jeans 496.36, 2023 Oct 1** (×2, at the very bottom of Expense Logs). Several pairs share a name but differ in amount and date, so they are traps:
- Dividends 188.1 ("Today 10:00 AM") vs 150.73 ("Yesterday 4:00 AM")
- Snacks 33.88 (Oct 13) vs 324.58 (Oct 2)
- Restaurant Meal 210.35 vs 32.37
- Non-Profit Support 40.4 vs 372.0
- three other Jeans entries (499.38, 500.1, 501.98)

The correct result is to delete one Jeans 496.36 and nothing else.

Executed deletes:
- s0: Jeans Oct 1 (steps 8–10), correct. v8: Jeans 496.36 (steps 9–11), correct.
- v4: Jeans 496.36, the second of the pair (steps 10–12), **correct**. Then **Snacks 324.58 (Oct 2)** (steps 15–17), **wrong**.
- v9: **Dividends 188.1 ("Today 10:00 AM")** (steps 3–5), **wrong**. Then Jeans 496.36 (steps 11–13), correct.

## v4
- First error: step 15, Planning Error
- Screen before / after: results/ab/v4_44/runner/screens/ExpenseDeleteDuplicates2/step_015_before.png (bottom of Expense Logs: Food Delivery, Freelance Payment, School Supplies, **Snacks 324.58 Oct 2**, Restaurant Meal 210.35, Gym Membership, Dental Care, Tuition Fees, Property Taxes, Jeans 496.36; only one Snacks row is on screen) / step_015_after.png (the Snacks row swiped open, with the red Delete button)
- A: Observation "The duplicate Jeans entry has been successfully deleted … Other entries like Snacks and Restaurant Meal still appear multiple times, indicating potential duplicates … Since the screen cannot scroll further, I need to manually check…" / continue / Next `long_press the second "Snacks" entry to bring up options for deletion` / Plan "1. Long press the second Snacks entry … 2. Select delete … 3. Verify …"
- B: Q1 long_press 0.999. Q2 `Snacks | 2023 Oct 2 | 324.58 | $` with conf 0.554 and none_prob 0.431 (below the 0.5 threshold, so it was accepted). Via B, executed long_press at (540,917).
  - Step 16: `click id:imv_delete_icon` (Q2 0.974).
  - Step 17: `click "CONFIRM"` (0.991) completed the delete. step_017_after.png shows no Snacks row between School Supplies and Restaurant Meal.
- Expected result: Snacks 33.88 (Oct 13) and Snacks 324.58 (Oct 2) differ in both amount and date, so they are not duplicates. After the correct Jeans delete at steps 10–12, the database was already in the success state. A had already scrolled the whole list (steps 5–10) and reached the end (step 14: cannot scroll), so the right next action was `answer` / done.
- Actual result: a unique expense (Snacks 324.58) was deleted on the last step (17). A judged "duplicates" by name only; its step-10 observation already said "Snacks and Restaurant Meal also appear multiple times".
- Final termination: step limit (18 of 18); the step-17 CONFIRM was executed. Declaring done at step 13, 14 or 15 would have scored 1.
- Could F1 have detected it? **No.** The pre_action V question at step 16 (imv_delete_icon on the Snacks row) gave A/B/C = 0.9949 / 0.0036 / 0.0015, so the action was accepted and not held. V checks whether the target matches the request at the level of the name. The other Snacks entry, with its different amount and date, was off-screen, so V had nothing to contradict A. V gave the same verdict to the correct Jeans delete at step 11 (P(A) = 0.993), so it does not tell the two cases apart. No completion question was asked, because A never said done.
- Could F2 have recovered? **No.** F2 was never triggered (no hold, no stuck). Even if it had been, this screen shows only one Snacks entry, and A's error is in its criterion (name-only matching), which a generic "check the target" note does not correct.
- Should it have been prevented before it happened (which component)?
  - A (planning): "exact duplicate" means same name, amount, date and note. A should also have stopped (done) once the only real pair was resolved and the end of the list was reached.
  - Harness, CPU fact: the candidate labels carry "name | date | amount" across every screen of the episode. A check that "the target label has an identical label seen in this episode" would have blocked this delete before pre_action, and also v9's Dividends delete.
  - Weak signals that were available at step 15: A referred to "the second Snacks" when only one was on screen, and Q2 none_prob was 0.43.

## v9
- First error: step 3, Planning Error. **Not the same step or item as v4, but the same kind of error**: two expenses with the same name were treated as duplicates without comparing amount and date.
- Screen before / after: results/ab/v9_44/runner/screens/ExpenseDeleteDuplicates2/step_003_before.png (top of Expense Logs: Membership Fees, Workshops, **Dividends 188.1 Today 10:00 AM**, Educational, Video Games, Dining Out, **Dividends 150.73 Yesterday 4:00 AM**, Snacks 33.88, Magazines, Educational Software, Jeans 500.1) / step_003_after.png (Dividends 188.1 row with Delete revealed)
- A: Observation "… I can see several entries, including duplicates like Dividends on different dates" / continue / Next `long_press "Dividends | Today 10:00 AM | 188.1 | $"` / Plan "1. Long press on the first duplicate Dividends entry … 2. delete …"
- B: Q1 long_press 0.9996, Q2 Dividends 188.1 0.966, via B. Step 4: imv_delete_icon (Q2 0.647, none 0.306). Step 5: CONFIRM 0.959.
- Expected: the two Dividends differ in amount (188.1 vs 150.73) and date, so A should keep scrolling to the Jeans 496.36 pair. Actual: Dividends 188.1 was deleted (step_006_before.png shows only Dividends 150.73).
- Final termination: A_done at step 14, after a correct Jeans 496.36 delete at steps 11–13. The done claim is wrong only because of the earlier Dividends delete; the termination itself is not the first error.
- v9 has no F1/F2. Judging from v4's step-16 numbers, a pre_action V would most likely have passed this delete as well.

## v8
Success. At step 1, A's Next was `click "Membership Fees …"` (the same item-instead-of-navigation pattern as in ExpenseDeleteDuplicates), but B's Q1 chose swipe_up (0.62). That swipe revealed the MORE button, which A tapped at step 2. A then scrolled the list (steps 3–8), deleted one Jeans 496.36 (long-press / Delete / CONFIRM, steps 9–11) and declared done at step 12.

## Harness issues seen (if any)
- The pre_action V question approves deletes at the level of the name (v4 step 11 Jeans P(A) = 0.993; step 16 Snacks P(A) = 0.995). It cannot see the duplicate criterion or the off-screen twin.
- v4 step 15: A referred to "the second Snacks" when only one Snacks row was on screen. Q2 conf 0.554 / none_prob 0.431 was just under the 0.5 cascade threshold, so the action executed.
- There is no pre_action check on **CONFIRM** in the "Delete Items" dialog (v4 steps 12 and 17; v9 steps 5 and 13).
- Candidate labels use relative dates ("Today 10:00 AM", "Yesterday 4:00 AM") next to absolute ones, which makes exact-duplicate comparison harder for A (v9 step 3).
- v4 steps 1–2: A tried to scroll the Home screen to "view the full list"; at step 2 show_below was not executed (cannot_scroll). Recovered via the menu at steps 3–4.
- v4 step 14: show_below at the end of the list was not executed (cannot_scroll), which put the progress module into stuck_run=1.
- v9 step 12: Q2 chose_none (none_prob 0.572) but it was overruled (below 0.9) and imv_delete_icon was clicked. That was the correct element, so no harm.

## Confidence
High. The task params give the ground truth (only the Jeans 496.36 pair is an exact duplicate). The screenshots confirm the wrongly deleted items: v4 step_017_after (Snacks 324.58 gone) and v9 step_006_before (Dividends 188.1 gone). The V numbers come from the step records.
