# OsmAndFavorite — first error
Goal: Add a favorite location marker for 47.1303814, 9.5930117 in the OsmAnd maps app.
Scores: s0 1.0, v8 0.0, v9 0.0, v4 0.0

Evaluator: favourites.gpx must contain a waypoint within 0.001° (Manhattan distance) of the coordinates, or one whose
name contains the location string (task_evals/single/osmand.py, _waypoint_matches_location).

Working path (s0): open_app osmand -> search icon -> type "47.1303814, 9.5930117" -> **click the result row
"47.13038° N, 9.59301° E / Liechtenstein"**. The map jumps to the point and shows a context panel with "No address
determined", a "LIECHTENSTEIN" download chip, and Add / Marker / Share / Actions. Then Add -> type a name -> Save.

Jev path (v4, v9 and v8 all identical): same up to the search results, then **click "SHOW ON MAP"**. The map does
**not** move: it stays on the default West Africa / Gulf of Guinea view at a 200 mi scale, the same map shown when the
app opened at step 1. Then a long_press at the screen centre drops a pin in the Gulf of Guinea ("No address
determined"), followed by Add -> name "Favorite Location" -> Save -> done. The favorite is saved thousands of km from
Liechtenstein.

## v4
- Earlier divergence (step 3, not counted as the error): `click "SHOW ON MAP"` instead of the exact coordinate result
  row that s0 used. It is a plausible choice and recoverable (Back, or tap the result row), but it left the map where
  it was. The screen after step 3 is the step-1 map with the search bar on top.
- First error: step 4, Verification Error. A took the unchanged West-Africa map as the target location: "The map is
  now displayed with the location at the specified coordinates 47.1303814, 9.5930117 visible." The map clearly shows
  Ghana, Nigeria, Accra, Lagos and the Gulf of Guinea, with no marker and no Liechtenstein. A then committed to
  placing the point there.
- Screen before / after:
  `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v4_44/runner/screens/OsmAndFavorite/step_004_before.png` (West Africa map, search bar on top) /
  `/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v4_44/runner/screens/OsmAndFavorite/step_004_after.png` (pin in the Gulf of Guinea, "No address determined", Add/Marker/Share/Actions)
- A: Observation as quoted above / Status continue / Next `long_press on the map at the location of the coordinates
  47.1303814, 9.5930117` / Argument none / Plan "1. Long press on the map at the location of the coordinates … to bring
  up the context menu. 2. Select the option to add a favorite location marker."
- B: Q1 long_press (0.9989), Q2 none (none_prob 0.986; the only candidate was "Map"), so the fallback coordinate
  operator ran `long_press "Map" (Item) [fallback]` at (540, 1168), the screen centre. This is not a grounding error:
  the requested location was not on screen to ground.
- Expected result: a map centred on 47.13 N, 9.59 E (Liechtenstein) before a point is placed.
- Actual result: the selected point is in the Gulf of Guinea. Steps 5-7 add it as a favorite (at step 5 A even wrote
  "The context menu is not yet visible", although Add/Marker were on screen, then clicked Add anyway; step 6 typed the
  name; step 7 clicked Save).
- Final termination: A_done at step 8. The completion V accepted it with P(A)=0.998 (probs [0.998, 0.001, 0.0005]).
- Could F1 have detected it? **No.** long_press, Add and Save are not hard-to-undo targets, so no pre_action V was
  asked. The transition facts were empty, and the completion V accepted at 0.998. There were only weak hints, from F3
  rather than F1: the sub-goal V verified "Click SHOW ON MAP to display the location on the map" with just P(A)=0.685
  (P(C)=0.222) at step 4, and answered C (0.43) for the long-press sub-goal at step 5. Neither result is connected to a
  hold or a re-plan, and an argmax of A marks the sub-goal "verified" whatever its confidence.
- Could F2 have recovered? **No.** No V rejection happened, so F2 never ran. A also misread this map twice (steps 4
  and 5), so a re-plan on the same screen would probably have repeated the long-press.
- Should it have been prevented before it happened (which component)? **A**, at steps 3-4: tap the exact coordinate
  result as s0 did, or after SHOW ON MAP check that the map shows the requested region before placing a point. Then
  **V**: a check before committing "Add"/"Save" on a favorite, asking whether the selected point is the requested
  location. The screen offered evidence: open sea with "No address determined", versus s0's "LIECHTENSTEIN" chip.
  Optionally a **CPU fact**: "the map view did not change after SHOW ON MAP" (the step-3 after screen is about the
  step-1 screen).

## v9
- Same divergence at step 3 (SHOW ON MAP, Q2 0.966). First error: step 4, Verification Error. **Same as v4**: A wrote
  "The map is now centered on the coordinates 47.1303814, 9.5930117, which corresponds to a location in
  Liechtenstein" over the same Gulf of Guinea map
  (`/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/results/ab/v9_44/runner/screens/OsmAndFavorite/step_004_before.png`).
  It long-pressed the centre via the fallback operator (none_prob 0.963), then Add / name / Save.
- Final termination: A_done at step 8 (no V). The favorite is in the Gulf of Guinea (step_008_before.png).
- F1: no (in v4 the completion V accepted the same end state at 0.998). F2: no.

## v8
v8 is identical: step 3 SHOW ON MAP, step 4 long_press at the screen centre via the fallback operator (none 0.982),
Add / name / Save, done at step 8. The favorite is in the Gulf of Guinea, score 0.

## Harness issues seen (if any)
- **Q2 'none' -> fallback operator long-pressed the screen centre**: at step 4 in all three runs, A's target was "the
  location of the coordinates", which is not a screen element and was not on screen. The coordinate operator chose
  the centre (540, 1168) instead of reporting that the target is not visible.
- **The F3 sub-goal check marks "verified" on argmax A with no threshold**: step 4, P(A)=0.685 for "SHOW ON MAP
  displayed the location", so a wrong sub-goal is shown to A as done.
- Typing, swipe and scroll were not involved: the coordinate string was typed correctly into the search field at step
  2 (cursor mode).

## Confidence
High on the cause: the screens plainly show the West-Africa map after SHOW ON MAP and the saved pin in the Gulf of
Guinea, and the evaluator's tolerance is 0.001°. Medium on which step counts as "first": step 3 (SHOW ON MAP instead
of the result row) is where the run left s0's path. I counted step 4 because SHOW ON MAP was a reasonable,
recoverable choice, and the goal was lost when A accepted the wrong map and acted on it.
