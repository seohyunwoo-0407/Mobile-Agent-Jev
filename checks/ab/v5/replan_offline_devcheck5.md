# Replan rules, offline (shadow runs)

steps 15, evaluable 11 (Then action present), forced A 4, replan needed 6

default rules ['arg_missing', 'max_skip', 'no_target', 'prev_failed', 'q1_low_conf', 'q2_low_conf', 'q2_none', 'screen_unchanged'], thresholds Q1 0.9 Q2 0.9: recall 0.8333, false alarm 1.0, A-call share 0.9333

| rule alone | fired on needed | missed | fired on not needed | recall | false alarm |
|---|---|---|---|---|---|
| max_skip | 0 | 6 | 0 | 0.0 | 0.0 |
| screen_unchanged | 0 | 6 | 0 | 0.0 | 0.0 |
| prev_failed | 0 | 6 | 0 | 0.0 | 0.0 |
| app_changed | 1 | 5 | 1 | 0.1667 | 0.2 |
| q2_none | 0 | 6 | 0 | 0.0 | 0.0 |
| q1_low_conf | 5 | 1 | 5 | 0.8333 | 1.0 |
| q2_low_conf | 1 | 5 | 0 | 0.1667 | 0.0 |
| arg_missing | 1 | 5 | 1 | 0.1667 | 0.2 |
| no_target | 0 | 6 | 0 | 0.0 | 0.0 |

| threshold (Q1 = Q2) | recall | false alarm | A-call share |
|---|---|---|---|
| 0.5 | 0.3333 | 0.2 | 0.4667 |
| 0.6 | 0.6667 | 0.6 | 0.7333 |
| 0.7 | 0.8333 | 0.8 | 0.8667 |
| 0.8 | 0.8333 | 1.0 | 0.9333 |
| 0.9 | 0.8333 | 1.0 | 0.9333 |
| 0.95 | 0.8333 | 1.0 | 0.9333 |
| 0.99 | 1.0 | 1.0 | 1.0 |

## Missed (needed, no rule fired)

- NotesRecipeIngredientCount step 4: Then {'text': 'Locate the spirulina quantity mentioned in the recipe.', 'argument': None} -> plan ['swipe_up', None]; A Next 'Extract the spirulina quantity from the recipe.' -> [None, None, 'done']

Note: label = continuing the Then list gives a different action than A's fresh Update (or A ends the episode); A is the reference, not ground truth
Note: shadow runs call A at every step: the Then list is one step old, max_skip never fires

