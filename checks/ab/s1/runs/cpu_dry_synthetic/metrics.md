# S1 B evaluation: cpu_dry_synthetic

Config: s0_run=[], synthetic=True, alphabet=AZ26, q1_candidates=unlabeled, history=full, delta_mode=full, next_coord=False, argument_mode=gt, q2_none=True, reverse_check=True, limit=None, dry_run=True; prompt ab-prompts-v8, extractor r4f-v2.

Caveat: the stand-in Next line is the S0 Operator Description, which the Operator wrote AFTER choosing its coordinate (post hoc, often naming the target exactly). S1 accuracy is therefore closer to an upper bound than to live accuracy with A's Next. Q2 is teacher-forced with the ground-truth action type. Q2 strict / lenient accuracy counts only model-decided items (>= 2 options); single-option skips are listed apart. v4: Q2 also offers "none of the elements above matches" (as the live loop); the ground truth is never none, so a none choice counts as a Q2 error; its rate and the accuracy of the best candidate ignoring none are reported.

Argument mode "gt" (default, v4): the stand-in Argument is "none" on the items whose ground truth is not type / open_app / answer, which is what the v4 A instruction asks live A to write ("For any other action write exactly: none"). The hint is real only as far as live A complies: compare with the live argument_check compliance (summarize_ab b.argument_compliance) and with a run with --argument-mode description. Headline Q1 = raw.

**Dry run: no model calls; accuracy fields are empty.**

**Synthetic probe items: the Next text names the target; this tests mechanics, not accuracy.**

## Items

episodes 30, steps 228, items 228, decision rows 228; skipped steps {}

GT Q1 status: {'ok:open_app': 34, 'ok:click': 174, 'ok:back': 20}

GT Q2 status: {'not_applicable': 54, 'ok': 166, 'no_candidate_contains': 8}; rules {'hit_test': 166}

Click/long-press point inside a candidate: 166/174 (95.4%)

## Accuracy (95 % cluster-bootstrap CI over episodes)

| subset | rows | Q1 raw (headline) | Q1 masked | Q2 strict (model-decided) | Q2 lenient (model-decided) | Q2 skipped (single option / none) | Q2 strict incl. skipped | joint (raw) |
|---|---|---|---|---|---|---|---|---|
| headline | 0 | - (n=0) | - (n=0) | - (n=0) | - (n=0) | 0 {} | - (n=0) | - (n=0) |
| all | 228 | - (n=0) | - (n=0) | - (n=0) | - (n=0) | 0 {} | - (n=0) | - (n=0) |
| episode_success | 0 | - (n=0) | - (n=0) | - (n=0) | - (n=0) | 0 {} | - (n=0) | - (n=0) |
| episode_failure | 0 | - (n=0) | - (n=0) | - (n=0) | - (n=0) | 0 {} | - (n=0) | - (n=0) |

## Breakdown (all)

Q1 raw by GT type: 

| question | n | conf mean | ECE | Brier | T (2-fold) | ECE after T | label mass mean / p5 / min | share mass<0.9 | reversal agree | acc given / reversed / avg |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 0 | - | - | - | - | - | - / - / - | - | - (n=0) | - / - / - |
| Q2 | 0 | - | - | - | - | - | - / - / - | - | - (n=0) | - / - / - |

Q2 position bias (list top-to-bottom): n 0, P(choose first) - vs P(GT first) -, mean chosen - GT relative position -; chosen deciles [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], GT deciles [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

Reliability Q1 (bin: n / conf / acc): 

Reliability Q2 (bin: n / conf / acc): 

Coverage / accuracy at confidence thresholds (Q2): 

Q2 none option (v4): offered on 0 model-decided items, chosen 0 (-), mean none prob -; strict accuracy of the best candidate ignoring none - (n=0)

Q2 strict errors: 0; first-match category {}; tags {}

Top non-label tokens: Q1 None, Q2 None

## Upper bounds and ground-truth losses (all items)

click/long_press without a containing candidate: 8/174 (4.6%); type unresolved 0/0 (-), rules {}; GT point in a candidate dropped by r4f-v2: 8/174 (4.6%) {'ime': 8}

Swipes: 0 items, region-tested 0, S0 start outside the rule's region 0 (-); {}

