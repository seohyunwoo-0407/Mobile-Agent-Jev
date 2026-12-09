# A->B run summary

Units: /home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/ab/orchestrator/out/fake_world/run1

Episodes: 14 final, 14 completed, 0 errored (excluded); successes 12 (rate 0.8571)

Steps (completed episodes): 42 (incl. errored 42); steps/episode {'n': 14, 'min': 1, 'p25': 2.0, 'median': 2.0, 'mean': 3.0, 'p75': 2.75, 'p90': 5.4, 'max': 12}; A screen reads per step {'1': 42}

## Per agent (per step, completed episodes)

| agent | calls/step | prompt tok | vision tok | text tok | output tok | prefill s | decode s |
|---|---|---|---|---|---|---|---|
| A | 1.0 | 3837.02 | 2550.0 | 1287.02 | 28.86 | 1.9185 | 0.5771 |
| B | 0.9762 | 1248.76 | 0.0 | 1248.76 | 0.0 | 0.6244 | 0.0 |

## A output

- delta tokens, step > 0: {'n': 28, 'min': 26, 'p25': 27.0, 'median': 28.0, 'mean': 27.7857, 'p75': 28.0, 'p90': 28.3, 'max': 30}
- share of step > 0 deltas over 80 tokens (spec 3.3 headline): 0.0
- content tokens, step > 0: {'n': 28, 'min': 3, 'p25': 4.0, 'median': 5.0, 'mean': 4.7857, 'p75': 5.0, 'p90': 5.3, 'max': 7}
- truncated: 0; by step: {'0': 0.0, '1': 0.0, '2': 0.0, '3': 0.0, '4': 0.0, '5': 0.0, '6': 0.0, '7': 0.0, '8': 0.0, '9': 0.0, '10': 0.0, '11': 0.0}
- well formed: 1.0; parse error codes: {}
- delta tokens, all steps: {'n': 42, 'min': 26, 'p25': 27.0, 'median': 28.0, 'mean': 27.8571, 'p75': 28.0, 'p90': 28.9, 'max': 31}; over 80: 0.0
- cap hits: 0 (0.0), max_new_tokens {120: 42}; cut fields {}
- Status missing (treated as continue, no extra A call): 0 (0.0)
- Plan state after step 0: {'unchanged': 28}; unchanged share 1.0
- blank lines: 0 in 0 outputs; field order errors 0

## Candidates and B

- candidates: {'n': 42, 'min': 0, 'p25': 12.0, 'median': 12.0, 'mean': 12.1667, 'p75': 12.0, 'p90': 12.0, 'max': 51}; > 26: 0.0238, > 52: 0.0, zero: 0.0238
- Q1 confidence histogram: [0, 0, 0, 0, 0, 0, 1, 0, 1, 27]
- Q2 confidence histogram: [0, 0, 0, 0, 0, 0, 0, 0, 0, 10]
- mask rate 0.069, fallback rate 0.0, Q2 skipped {None: 10, 'no_editable': 1}
- A Argument given on 0.3448 of B steps; on a non-argument action (click/swipe/...): 0.0 (n=29)
- Argument compliance (v4): {'n_non_arg_steps': 19, 'none_written': 19, 'share_none_written': 1.0, 'n_arg_steps': 10, 'argument_given': 10, 'n_raw_arg_steps': 11, 'raw_arg_without_argument': 1}
- Q2 none (no device action): 0 steps (0.0 of Q2 steps, offered on 10); step outcomes {'executed': 28, 'terminated': 13, 'not_executed': 1}

## Replan policy (v5)

- modes {'every_step': 42}; A calls 42 of 42 steps (1.0); paths {'A': 42}
- A called because: {'every_step': 42}
- pre-step rules fired: {'queue_empty': 42, 'screen_unchanged': 15, 'prev_failed': 2}; rules on B's read of the Then action: {}
- Then actions written by A: {'n': 42, 'min': 0, 'p25': 0.0, 'median': 0.0, 'mean': 0.0, 'p75': 0.0, 'p90': 0.0, 'max': 0}

## Actions

- by type: {'open_app': 4, 'swipe_left': 1, 'swipe_right': 1, 'swipe_up': 1, 'swipe_down': 2, 'click': 6, 'long_press': 1, 'back': 2, 'home': 1, 'wait': 4, 'type': 4, 'answer': 4}
- via: {'B': 29, 'answer_on_done': 2}
- invalid: {'unknown_app': 1}; execution errors 2
- type_mode: {'tap': 1, 'cursor': 1, 'tap_end': 1, 'cursor_no_field': 1}; swipe_rule: {'h_region': 2, 'central_kb': 1, 'central': 1, 'top_edge': 1}

## Timing

- step duration s: {'n': 42, 'min': 0.147412, 'p25': 0.283, 'median': 0.3475, 'mean': 0.3709, 'p75': 0.4512, 'p90': 0.5003, 'max': 0.656479}
- gap s (previous wait end -> state request): {'n': 28, 'min': 0.011827, 'p25': 0.0135, 'median': 0.0258, 'mean': 0.0251, 'p75': 0.032, 'p90': 0.0363, 'max': 0.059988}
- means s: {'state_before_s': 0.0649, 'extract_s': 0.0019, 'stage_s': None, 'plan_q1_s': None, 'plan_q2_s': None, 'a_s': 0.0357, 'q1_s': 0.0043, 'q2_s': 0.0038, 'op_s': None, 'execute_s': 0.0078, 'wait_s': 0.0, 'state_after_s': 0.0066, 'commit_s': 0.0, 'record_s': 0.247}

## Failures

- types: {'infeasible_declared': 1, 'budget_exhausted': 1}
- episode flags: {'execution_error': 2, 'unknown_app': 1, 'loop': 1, 'a_truncated_missing': 0, 'b_answer_wrong': 1}

| task | episode | steps | terminated_by | failure type | flags |
|---|---|---|---|---|---|
| CameraTakePhoto | CameraTakePhoto | 2/10 | A_infeasible | infeasible_declared |  |
| ClockStopWatchRunning | ClockStopWatchRunning | 3/3 | None | budget_exhausted | loop |
