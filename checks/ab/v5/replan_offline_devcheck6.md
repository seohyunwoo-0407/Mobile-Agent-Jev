# Replan rules, offline (shadow runs)

steps 15, evaluable 10 (Then action present), forced A 5, replan needed 10

default rules ['arg_missing', 'max_skip', 'no_target', 'prev_failed', 'q1_low_conf', 'q2_low_conf', 'q2_none', 'screen_unchanged', 'type_mismatch'], thresholds Q1 0.9 Q2 0.9: recall 1.0, false alarm None, A-call share 1.0

| rule alone | fired on needed | missed | fired on not needed | recall | false alarm |
|---|---|---|---|---|---|
| max_skip | 0 | 10 | 0 | 0.0 | None |
| screen_unchanged | 7 | 3 | 0 | 0.7 | None |
| prev_failed | 0 | 10 | 0 | 0.0 | None |
| app_changed | 3 | 7 | 0 | 0.3 | None |
| q2_none | 0 | 10 | 0 | 0.0 | None |
| q1_low_conf | 10 | 0 | 0 | 1.0 | None |
| q2_low_conf | 0 | 10 | 0 | 0.0 | None |
| arg_missing | 0 | 10 | 0 | 0.0 | None |
| no_target | 0 | 10 | 0 | 0.0 | None |
| type_mismatch | 3 | 7 | 0 | 0.3 | None |

without the confidence rules ['arg_missing', 'max_skip', 'no_target', 'prev_failed', 'q2_none', 'screen_unchanged', 'type_mismatch']: recall 0.9, false alarm None, A-call share 0.9333

| threshold (Q1 = Q2) | recall | false alarm | A-call share |
|---|---|---|---|
| 0.5 | 0.9 | None | 0.9333 |
| 0.6 | 0.9 | None | 0.9333 |
| 0.7 | 0.9 | None | 0.9333 |
| 0.8 | 1.0 | None | 1.0 |
| 0.9 | 1.0 | None | 1.0 |
| 0.95 | 1.0 | None | 1.0 |
| 0.99 | 1.0 | None | 1.0 |

Note: label = continuing the Then list gives a different action than A's fresh Update (or A ends the episode); A is the reference, not ground truth
Note: shadow runs call A at every step: the Then list is one step old, max_skip never fires

