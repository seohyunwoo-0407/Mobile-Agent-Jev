# OpenAppTaskEval — first error
Goal: Open the contacts app. Clear any pop-ups that may appear by granting all permissions that are required.
Scores: s0 1.0, v8 1.0, v9 0.0, v4 0.0

Evaluator: the task passes only if the foreground activity's package is `com.google.android.contacts`
(task_evals/single/system.py, OpenAppTaskEval.is_successful).
Working path (s0, v8): `open_app "contacts"` opens the Contacts app with no pop-up, then done.

## v4
- First error: step 0, Planning Error. A took the dock's **Phone** icon (Google Dialer) to be the Contacts app. The
  home screen has no Contacts icon. Its candidates are: a "12:04:01" timer widget, Gmail, Photos, YouTube, Phone,
  Messages, Chrome, Gmail, Google app, Search, Voice search, Google Lens.
- Screen before / after:
  `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v4_44/runner/screens/OpenAppTaskEval/step_000_before.png` (home screen) /
  `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v4_44/runner/screens/OpenAppTaskEval/step_000_after.png` (Dialer, Contacts tab)
- A: Observation "The Contacts app icon is visible at the bottom left corner of the screen. There are no pop-ups" /
  Status continue / Next `click "Phone" (Text) at (150, 821)` / Argument none / Plan "1. Click on the "Phone" app
  icon to open the Contacts app. 2. If any pop-ups appear … grant … 3. Verify that the Contacts app is fully
  loaded".
- B: Q1 click (0.9997), Q2 "Phone" (Text) (0.970, none 0.029), via B, executed `click "Phone" (Text)` at
  (162, 1970). B did exactly what A asked.
- Expected result: com.google.android.contacts in front.
- Actual result: com.google.android.dialer in front, on its "Contacts" tab ("Search contacts & places", "Create new
  contact", "Hugo Pereira", with Favorites / Recents / Contacts / Voicemail tabs). It looks like a contact list, but it
  is the Phone app.
- What happened next: step 1, Verification Error: A wrote "The Contacts app has been successfully opened" and chose
  `wait`. Step 2, Termination Error: A declared done.
- Final termination: A_done at step 2. The completion V accepted it with P(A)=0.994 (probs
  [0.994, 0.004, 0.002]).
- Could F1 have detected it? **No.** The transition facts were empty. For a tap on the launcher, the fact compares
  the new package with the **tapped label** ("Phone"), which it matches; it never compares with the app the **goal**
  names. The completion V accepted at 0.994. F3 made it worse: at step 1 the sub-goal V verified A's own wrong
  sub-goal "Click on the Phone app icon to open the Contacts app" with P(A)=0.995.
- Could F2 have recovered? **No.** Nothing was rejected, so no re-plan ran. A also believed the Dialer was Contacts at
  both steps 1 and 2, so a re-plan on the same screen would most likely have said done again.
- Should it have been prevented before it happened (which component)? **A** at step 0: use `open_app "contacts"`, as
  s0 and v8 did, and do not equate "Contacts" with "Phone". A cheap backstop would be a **CPU completion guard**: if
  the goal says "open the <app> app", require top_package to be in `APP_PACKAGES[<app>]` (checks.py already has
  contacts -> com.google.android.contacts) before a done is accepted. A mismatch should turn into a re-plan note
  ("the app in front is com.google.android.dialer, not contacts").

## v9
- First error: step 0, Planning Error. **Same as v4**: identical Observation and Next (`click "Phone"`, Q1 click
  0.9996, Q2 "Phone" 0.976). Step 1: Termination Error ("The Contacts app has been successfully opened", done).
- Final termination: A_done at step 1 (no V).
- F1: no (same reasons as v4; in v4 the completion V accepted the same Dialer screen at 0.994).
- F2: no.

## v8
v8 used `open_app "contacts"` (Q1 open_app 0.99995), which opened com.google.android.contacts, then done at step 1.
Score 1.0.

## Harness issues seen (if any)
- The launcher-tap transition fact checks the new package against the **tap label**, not against the app the goal
  names (checks.transition_facts with app_label="Phone"). So it stays silent when the agent opens the wrong app with a
  correctly labelled icon (v4 step 1).
- The F3 sub-goal check "verifies" sub-goals that A wrote from a wrong belief (step 1, P(A)=0.995). That reinforces
  the wrong state in A's input.
- (Environment, no effect on the score) A running timer widget ("12:04:01") from an earlier task is on the home
  screen at step 0, so clock state leaks between tasks.

## Confidence
High. The step-0 Next is plainly the Phone app, the after screen is the Dialer (top_package com.google.android.dialer),
and the evaluator checks only the foreground package.
