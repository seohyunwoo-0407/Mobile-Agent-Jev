# S1 B evaluation: cpu_fake_none

Config: s0_run=['/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/ab/s1/fake_s0'], synthetic=False, alphabet=AZ26, q1_candidates=unlabeled, history=none, delta_mode=full, next_coord=False, argument_mode=gt, q2_none=True, reverse_check=True, limit=None, dry_run=False; prompt ab-prompts-v8, extractor r4f-v2.

Caveat: the stand-in Next line is the S0 Operator Description, which the Operator wrote AFTER choosing its coordinate (post hoc, often naming the target exactly). S1 accuracy is therefore closer to an upper bound than to live accuracy with A's Next. Q2 is teacher-forced with the ground-truth action type. Q2 strict / lenient accuracy counts only model-decided items (>= 2 options); single-option skips are listed apart. v4: Q2 also offers "none of the elements above matches" (as the live loop); the ground truth is never none, so a none choice counts as a Q2 error; its rate and the accuracy of the best candidate ignoring none are reported.

Argument mode "gt" (default, v4): the stand-in Argument is "none" on the items whose ground truth is not type / open_app / answer, which is what the v4 A instruction asks live A to write ("For any other action write exactly: none"). The hint is real only as far as live A complies: compare with the live argument_check compliance (summarize_ab b.argument_compliance) and with a run with --argument-mode description. Headline Q1 = raw.

## Items

episodes 3, steps 23, items 21, decision rows 18; skipped steps {'operator_not_well_formed': 1, 'finished_by_planner': 1}

GT Q1 status: {'ok:open_app': 1, 'ok:click': 5, 'ok:type': 4, 'unmapped:enter': 1, 'ok:swipe_up': 1, 'ok:swipe_left': 1, 'ok:swipe_down': 1, 'unmapped:swipe_zero': 1, 'ok:back': 1, 'ok:home': 1, 'ok:wait': 1, 'ok:long_press': 1, 'ok:answer': 1, 'excluded:terminal': 1}

GT Q2 status: {'not_applicable': 11, 'ok': 7, 'no_candidate_contains': 2, 'type_unresolved': 1}; rules {'hit_test': 4, 'type_prev_click': 1, 'type_single_editable': 1, 'type_nearest': 1}

Click/long-press point inside a candidate: 4/6 (66.7%)

## Accuracy (95 % cluster-bootstrap CI over episodes)

| subset | rows | Q1 raw (headline) | Q1 masked | Q2 strict (model-decided) | Q2 lenient (model-decided) | Q2 skipped (single option / none) | Q2 strict incl. skipped | joint (raw) |
|---|---|---|---|---|---|---|---|---|
| headline | 16 | 25.0% (4/16) [15.0%, 100.0%] | 25.0% (4/16) [15.0%, 100.0%] | 25.0% (1/4) [0.0%, 33.3%] | 20.0% (1/5) [0.0%, 25.0%] | 0 {} | 25.0% (1/4) [0.0%, 33.3%] | 0.0% (0/12) [0.0%, 0.0%] |
| all | 18 | 27.8% (5/18) [19.3%, 100.0%] | 27.8% (5/18) [19.3%, 100.0%] | 16.7% (1/6) [0.0%, 20.0%] | 14.3% (1/7) [0.0%, 16.7%] | 0 {} | 16.7% (1/6) [0.0%, 20.0%] | 0.0% (0/14) [0.0%, 0.0%] |
| episode_success | 16 | 18.8% (3/16) [18.8%, 18.8%] | 18.8% (3/16) [18.8%, 18.8%] | 20.0% (1/5) [20.0%, 20.0%] | 16.7% (1/6) [16.7%, 16.7%] | 0 {} | 20.0% (1/5) [20.0%, 20.0%] | 0.0% (0/13) [0.0%, 0.0%] |
| episode_failure | 1 | 100.0% (1/1) [100.0%, 100.0%] | 100.0% (1/1) [100.0%, 100.0%] | 0.0% (0/1) [0.0%, 0.0%] | 0.0% (0/1) [0.0%, 0.0%] | 0 {} | 0.0% (0/1) [0.0%, 0.0%] | 0.0% (0/1) [0.0%, 0.0%] |

## Breakdown (headline)

Q1 raw by GT type: answer 0.0% (0/1) [0.0%, 0.0%], back 0.0% (0/1) [0.0%, 0.0%], click 100.0% (4/4) [100.0%, 100.0%], home 0.0% (0/1) [0.0%, 0.0%], long_press 0.0% (0/1) [0.0%, 0.0%], open_app 0.0% (0/1) [0.0%, 0.0%], swipe_down 0.0% (0/1) [0.0%, 0.0%], swipe_left 0.0% (0/1) [0.0%, 0.0%], swipe_up 0.0% (0/1) [0.0%, 0.0%], type 0.0% (0/3) [0.0%, 0.0%], wait 0.0% (0/1) [0.0%, 0.0%]

Q2 strict by gt_type: click 0.0% (0/2) [0.0%, 0.0%], long_press 0.0% (0/1) [0.0%, 0.0%], type 100.0% (1/1) [100.0%, 100.0%]

Q2 strict by top_package: com.flauschcode.broccoli 0.0% (0/2) [0.0%, 0.0%], com.simplemobiletools.smsmessenger 0.0% (0/1) [0.0%, 0.0%], net.cozic.joplin 100.0% (1/1) [100.0%, 100.0%]

Q2 strict by n_candidates: 1-5 100.0% (1/1) [100.0%, 100.0%], 11-26 0.0% (0/3) [0.0%, 0.0%]

Q2 strict by n_candidates_screen: 1-5 100.0% (1/1) [100.0%, 100.0%], 11-26 0.0% (0/3) [0.0%, 0.0%]

Q2 strict by keyboard: False 33.3% (1/3) [33.3%, 33.3%], True 0.0% (0/1) [0.0%, 0.0%]

Q2 strict by popup: False 25.0% (1/4) [0.0%, 33.3%]

Q2 strict by gt_label_source: text 25.0% (1/4) [0.0%, 33.3%]

Q2 strict by gt_label_duplicate: False 25.0% (1/4) [0.0%, 33.3%]

Q2 strict by grouped: False 25.0% (1/4) [0.0%, 33.3%]

Q2 strict by gt_q2_rule: hit_test 0.0% (0/3) [0.0%, 0.0%], type_single_editable 100.0% (1/1) [100.0%, 100.0%]

| question | n | conf mean | ECE | Brier | T (2-fold) | ECE after T | label mass mean / p5 / min | share mass<0.9 | reversal agree | acc given / reversed / avg |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 16 | 0.997 | 0.747 | 0.746 | [4.0, 4.0] | 0.182 | 1.000 / 1.000 / 1.000 | 0.0% | 100.0% (n=16) | 25.0% / 25.0% / 25.0% |
| Q2 | 4 | 0.405 | 0.172 | 0.037 | [4.0, 1.7] | 0.178 | 1.000 / 1.000 / 1.000 | 0.0% | 20.0% (n=5) | 25.0% / 50.0% / 25.0% |

Q2 position bias (list top-to-bottom): n 3, P(choose first) 33.3% vs P(GT first) 0.0%, mean chosen - GT relative position 0.095; chosen deciles [1, 0, 0, 0, 0, 0, 0, 1, 1, 0], GT deciles [0, 0, 0, 1, 0, 2, 0, 0, 0, 0]

Reliability Q1 (bin: n / conf / acc): 0.9: 16/0.997/0.250

Reliability Q2 (bin: n / conf / acc): 0.1: 1/0.172/0.000; 0.2: 2/0.242/0.000; 0.9: 1/0.966/1.000

Coverage / accuracy at confidence thresholds (Q2): >=0.3: cov 25.0% acc 100.0%; >=0.5: cov 25.0% acc 100.0%; >=0.7: cov 25.0% acc 100.0%; >=0.8: cov 25.0% acc 100.0%; >=0.9: cov 25.0% acc 100.0%; >=0.95: cov 25.0% acc 100.0%; >=0.99: cov 0.0% acc -

Q2 none option (v4): offered on 5 model-decided items, chosen 0 (0.0%), mean none prob 0.011; strict accuracy of the best candidate ignoring none 25.0% (1/4) [0.0%, 33.3%]

Q2 strict errors: 3; first-match category {'model': 2, 'keyboard': 1}; tags {'model': 2, 'keyboard': 1}

Top non-label tokens: Q1 [("'!'", 16)], Q2 [("'!'", 5)]

## Breakdown (all)

Q1 raw by GT type: answer 0.0% (0/1) [0.0%, 0.0%], back 0.0% (0/1) [0.0%, 0.0%], click 100.0% (5/5) [100.0%, 100.0%], home 0.0% (0/1) [0.0%, 0.0%], long_press 0.0% (0/1) [0.0%, 0.0%], open_app 0.0% (0/1) [0.0%, 0.0%], swipe_down 0.0% (0/1) [0.0%, 0.0%], swipe_left 0.0% (0/1) [0.0%, 0.0%], swipe_up 0.0% (0/1) [0.0%, 0.0%], type 0.0% (0/4) [0.0%, 0.0%], wait 0.0% (0/1) [0.0%, 0.0%]

Q2 strict by gt_type: click 0.0% (0/3) [0.0%, 0.0%], long_press 0.0% (0/1) [0.0%, 0.0%], type 50.0% (1/2) [50.0%, 50.0%]

Q2 strict by top_package: com.flauschcode.broccoli 0.0% (0/4) [0.0%, 0.0%], com.simplemobiletools.smsmessenger 0.0% (0/1) [0.0%, 0.0%], net.cozic.joplin 100.0% (1/1) [100.0%, 100.0%]

Q2 strict by n_candidates: 1-5 100.0% (1/1) [100.0%, 100.0%], 11-26 0.0% (0/4) [0.0%, 0.0%], 6-10 0.0% (0/1) [0.0%, 0.0%]

Q2 strict by n_candidates_screen: 1-5 100.0% (1/1) [100.0%, 100.0%], 11-26 0.0% (0/5) [0.0%, 0.0%]

Q2 strict by keyboard: False 20.0% (1/5) [20.0%, 20.0%], True 0.0% (0/1) [0.0%, 0.0%]

Q2 strict by popup: False 16.7% (1/6) [0.0%, 20.0%]

Q2 strict by gt_label_source: text 16.7% (1/6) [0.0%, 20.0%]

Q2 strict by gt_label_duplicate: False 16.7% (1/6) [0.0%, 20.0%]

Q2 strict by grouped: False 16.7% (1/6) [0.0%, 20.0%]

Q2 strict by gt_q2_rule: hit_test 0.0% (0/4) [0.0%, 0.0%], type_prev_click 0.0% (0/1) [0.0%, 0.0%], type_single_editable 100.0% (1/1) [100.0%, 100.0%]

| question | n | conf mean | ECE | Brier | T (2-fold) | ECE after T | label mass mean / p5 / min | share mass<0.9 | reversal agree | acc given / reversed / avg |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 18 | 0.997 | 0.719 | 0.718 | [4.0, 4.0] | 0.155 | 1.000 / 1.000 / 1.000 | 0.0% | 100.0% (n=18) | 27.8% / 27.8% / 27.8% |
| Q2 | 6 | 0.366 | 0.210 | 0.054 | [4.0, 3.4] | 0.154 | 1.000 / 1.000 / 1.000 | 0.0% | 14.3% (n=7) | 16.7% / 33.3% / 16.7% |

Q2 position bias (list top-to-bottom): n 5, P(choose first) 20.0% vs P(GT first) 0.0%, mean chosen - GT relative position 0.160; chosen deciles [1, 0, 1, 0, 0, 0, 0, 1, 2, 0], GT deciles [0, 1, 0, 1, 1, 2, 0, 0, 0, 0]

Reliability Q1 (bin: n / conf / acc): 0.9: 18/0.997/0.278

Reliability Q2 (bin: n / conf / acc): 0.1: 1/0.172/0.000; 0.2: 3/0.230/0.000; 0.3: 1/0.367/0.000; 0.9: 1/0.966/1.000

Coverage / accuracy at confidence thresholds (Q2): >=0.3: cov 33.3% acc 50.0%; >=0.5: cov 16.7% acc 100.0%; >=0.7: cov 16.7% acc 100.0%; >=0.8: cov 16.7% acc 100.0%; >=0.9: cov 16.7% acc 100.0%; >=0.95: cov 16.7% acc 100.0%; >=0.99: cov 0.0% acc -

Q2 none option (v4): offered on 7 model-decided items, chosen 0 (0.0%), mean none prob 0.010; strict accuracy of the best candidate ignoring none 16.7% (1/6) [0.0%, 20.0%]

Q2 strict errors: 5; first-match category {'model': 4, 'keyboard': 1}; tags {'model': 4, 'keyboard': 1}

Top non-label tokens: Q1 [("'!'", 18)], Q2 [("'!'", 7)]

## Upper bounds and ground-truth losses (all items)

click/long_press without a containing candidate: 2/6 (33.3%); type unresolved 1/4 (25.0%), rules {'type_prev_click': 1, 'type_single_editable': 1, 'type_nearest': 1}; GT point in a candidate dropped by r4f-v2: 0/6 (0.0%) {'None': 2}

Swipes: 3 items, region-tested 2, S0 start outside the rule's region 0 (0.0%); {'swipe_down|top_edge|top_edge': {'True': 1}, 'swipe_left|h_region|h_region': {'True': 1}, 'swipe_up|central|None': {'None': 1}}

