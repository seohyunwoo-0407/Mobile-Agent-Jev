#!/usr/bin/env python
"""Per-run summary of an A->B loop (S2) run (contract ab-contract-v4, section 6.7).

  python -m jev.ab.tools.summarize_ab --run-dir DIR [--run-dir DIR2 ...] [--out DIR]

DIR is a run dir holding runner/ or a parent holding shard-*/runner/.  Writes
<out>/summary.json and <out>/summary.md (out = the first --run-dir unless given).
Pure stdlib (runs under both pythons).

Counting rules
  * Episodes: the end events of runner/episodes.jsonl; per (unit, task, instance) only the
    latest attempt counts (a resume re-runs errored episodes).  Errored episodes are in
    neither numerator nor denominator (as S0 / upstream).
  * Steps and calls: only those of the final attempts (matched by episode_dir); engine
    warm-up calls are excluded.  "Per step" = sum over calls / number of step records, over the
    COMPLETED final episodes (the success denominator); `per_agent_incl_errored` also counts the
    steps of errored final episodes.
  * Agent rows: 'A' = A's main call per step; 'A:status_completion' = the engine's Status repair
    call (a second read of the screen in S2, reported apart); 'B', 'OP'.
  * v4: A length / format (cap hits, cut fields, Status missing = continue, Plan state, blank
    lines), Argument compliance, the Q2 none outcome, and a per-step table (A prefill / decode).
  * Failure type of an unsuccessful episode, first match: errored, budget_exhausted (no
    termination and steps >= max_steps), answer_given_wrong (A done with an answer given in
    the episode), done_but_failed (A done without an answer), infeasible_declared,
    execution_error, unknown_app, loop (same action line >= 3 times in a row), other.
    The contract lists done_but_failed before answer_given_wrong; they are made mutually
    exclusive here (with / without an answer) so that both can occur.
    Independent per-episode flags: execution_error, unknown_app, loop, a_truncated_missing
    (an A output truncated with Argument or Status lost), b_answer_wrong (B executed an
    answer that differs from the final one).
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import collections  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402


def _read_jsonl(path):
  out = []
  if not os.path.exists(path):
    return out
  with open(path, encoding='utf-8') as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      try:
        out.append(json.loads(line))
      except ValueError:
        continue
  return out


def find_units(path):
  path = os.path.abspath(path)
  if os.path.isdir(os.path.join(path, 'runner')):
    return [path]
  return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(path, 'shard-*', 'runner')))


def dist(values):
  v = sorted(x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x)))
  if not v:
    return {'n': 0}

  def q(p):
    k = (len(v) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)

  return {'n': len(v), 'min': v[0], 'p25': round(q(0.25), 4), 'median': round(q(0.5), 4),
          'mean': round(sum(v) / len(v), 4), 'p75': round(q(0.75), 4), 'p90': round(q(0.9), 4),
          'max': v[-1]}


def hist10(values):
  bins = [0] * 10
  n = 0
  for x in values:
    if x is None:
      continue
    bins[min(9, max(0, int(float(x) * 10)))] += 1
    n += 1
  return {'n': n, 'edges': [i / 10 for i in range(11)], 'counts': bins}


def share(cond_count, n):
  return round(cond_count / n, 4) if n else None


def load_units(units):
  episodes, steps, calls = [], [], []
  for u in units:
    label = os.path.relpath(u, os.path.dirname(units[0])) if len(units) > 1 else '.'
    r = os.path.join(u, 'runner')
    for e in _read_jsonl(os.path.join(r, 'episodes.jsonl')):
      if e.get('event') == 'end':
        e['_unit'] = label
        episodes.append(e)
    for s in _read_jsonl(os.path.join(r, 'steps.jsonl')):
      s['_unit'] = label
      steps.append(s)
    for c in _read_jsonl(os.path.join(r, 'calls.jsonl')):
      c['_unit'] = label
      calls.append(c)
  return episodes, steps, calls


def final_episodes(episodes):
  latest = {}
  for e in episodes:
    k = (e['_unit'], e.get('task'), e.get('instance'))
    if k not in latest or (e.get('attempt') or 0) >= (latest[k].get('attempt') or 0):
      latest[k] = e
  return list(latest.values())


def _answers_final(ep_steps):
  last = ep_steps[-1] if ep_steps else None
  ans = (last or {}).get('answers_so_far') or []
  return ans[-1] if ans else None


def episode_flags(ep_steps):
  lines = [s.get('action_line') for s in ep_steps if s.get('action_line')]
  run, loop = 1, False
  for i in range(1, len(lines)):
    run = run + 1 if lines[i] == lines[i - 1] else 1
    if run >= 3:
      loop = True
  final = _answers_final(ep_steps)
  b_answer_wrong = False
  trunc_missing = False
  for s in ep_steps:
    act = s.get('action') or {}
    if act.get('q1') == 'answer' and act.get('via') == 'B' and act.get('argument') != final:
      b_answer_wrong = True
    a = s.get('a') or {}
    if a.get('truncated'):
      errs = (a.get('fields') or {}).get('parse_errors') or []
      if any(e in ('missing:argument', 'missing:status') for e in errs):
        trunc_missing = True
  return {
      'execution_error': any((s.get('action') or {}).get('error') for s in ep_steps),
      'unknown_app': any((s.get('action') or {}).get('invalid_reason') == 'unknown_app'
                         for s in ep_steps),
      'loop': loop,
      'a_truncated_missing': trunc_missing,
      'b_answer_wrong': b_answer_wrong,
  }


def failure_type(ep, ep_steps, flags):
  if ep.get('errored'):
    return 'errored'
  last = ep_steps[-1] if ep_steps else {}
  term = last.get('termination')
  if term is None and len(ep_steps) >= (ep.get('max_steps') or 0):
    return 'budget_exhausted'
  if term and term.get('terminated_by') == 'A_done':
    return 'answer_given_wrong' if (last.get('answers_so_far') or []) else 'done_but_failed'
  if term and term.get('terminated_by') == 'A_infeasible':
    return 'infeasible_declared'
  for k in ('execution_error', 'unknown_app', 'loop'):
    if flags[k]:
      return k
  return 'other'


AGENT_KEY_STAGE = {'status_completion': 'A:status_completion'}


def per_agent_table(calls, n_steps):
  """Per-agent sums (per step and per call). A's Status-repair calls are their own row."""
  agents = collections.defaultdict(lambda: collections.Counter())
  for c in calls:
    name = c.get('agent') or '?'
    if name == 'A' and c.get('stage') in AGENT_KEY_STAGE:
      name = AGENT_KEY_STAGE[c['stage']]
    a = agents[name]
    a['calls'] += 1
    for k in ('prompt_tokens', 'vision_tokens', 'text_tokens', 'computed_text_tokens',
              'computed_vision_tokens', 'output_tokens'):
      a[k] += c.get(k) or 0
    for k in ('prefill_s', 'decode_s', 'total_s'):
      a[k] += c.get(k) or 0.0
  out = {}
  for name, a in sorted(agents.items()):
    out[name] = {
        'calls': a['calls'], 'calls_per_step': share(a['calls'], n_steps),
        **{f'{k}_per_step': (round(a[k] / n_steps, 2) if n_steps else None) for k in (
            'prompt_tokens', 'vision_tokens', 'text_tokens', 'output_tokens')},
        **{f'{k}_per_step': (round(a[k] / n_steps, 4) if n_steps else None) for k in (
            'prefill_s', 'decode_s', 'total_s')},
        **{f'{k}_per_call': (round(a[k] / a['calls'], 2) if a['calls'] else None) for k in (
            'prompt_tokens', 'vision_tokens', 'output_tokens')},
        **{f'{k}_per_call': (round(a[k] / a['calls'], 4) if a['calls'] else None) for k in (
            'prefill_s', 'decode_s')},
    }
  return out


def summarize(units):
  episodes, steps, calls = load_units(units)
  final = final_episodes(episodes)
  final_dirs = {(e['_unit'], e.get('episode_dir')) for e in final}
  fsteps = [s for s in steps if (s['_unit'], s.get('episode_dir')) in final_dirs]
  fsteps.sort(key=lambda s: (s['_unit'], s.get('episode_dir'), s.get('step')))
  by_ep = collections.defaultdict(list)
  for s in fsteps:
    by_ep[(s['_unit'], s.get('episode_dir'))].append(s)
  step_keys = {(s['_unit'], s.get('episode_dir'), s.get('step')) for s in fsteps}
  fcalls = [c for c in calls if (c['_unit'], c.get('episode_dir'), c.get('step')) in step_keys
            and not c.get('warmup')]

  completed = [e for e in final if not e.get('errored')]
  errored = [e for e in final if e.get('errored')]
  succ = sum(float(e.get('is_successful') or 0) for e in completed)
  per_task = []
  fail_types = collections.Counter()
  flag_counts = collections.Counter()
  failures = []
  for e in sorted(final, key=lambda x: (x['_unit'], x.get('task') or '', x.get('instance') or 0)):
    ep_steps = by_ep.get((e['_unit'], e.get('episode_dir')), [])
    flags = episode_flags(ep_steps)
    for k, v in flags.items():
      flag_counts[k] += bool(v)
    last = ep_steps[-1] if ep_steps else {}
    row = {'unit': e['_unit'], 'task': e.get('task'), 'instance': e.get('instance'),
           'attempt': e.get('attempt'), 'episode_dir': e.get('episode_dir'),
           'errored': bool(e.get('errored')), 'is_successful': e.get('is_successful'),
           'n_steps': len(ep_steps), 'max_steps': e.get('max_steps'),
           'terminated_by': (last.get('termination') or {}).get('terminated_by'),
           'flags': flags}
    if e.get('errored') or not float(e.get('is_successful') or 0) > 0.5:
      ft = failure_type(e, ep_steps, flags)
      row['failure_type'] = ft
      fail_types[ft] += 1
      failures.append(row)
    per_task.append(row)

  completed_dirs = {(e['_unit'], e.get('episode_dir')) for e in completed}
  csteps = [s for s in fsteps if (s['_unit'], s.get('episode_dir')) in completed_dirs]
  ckeys = {(s['_unit'], s.get('episode_dir'), s.get('step')) for s in csteps}
  ccalls = [c for c in fcalls if (c['_unit'], c.get('episode_dir'), c.get('step')) in ckeys]
  n_steps = len(csteps)
  per_agent = per_agent_table(ccalls, n_steps)
  per_agent_all = per_agent_table(fcalls, len(fsteps))
  reads = collections.Counter()
  for c in ccalls:
    if c.get('agent') == 'A' and (c.get('vision_tokens') or 0) > 0:
      reads[(c['_unit'], c.get('episode_dir'), c.get('step'))] += 1
  screen_reads = dict(collections.Counter(reads.get(k, 0) for k in ckeys))
  argc = [s.get('argument_check') for s in csteps if s.get('argument_check')]
  a_steps = [s for s in csteps if s.get('a')]
  later = [s for s in a_steps if s['step'] > 0]
  trunc_by_step = collections.defaultdict(lambda: [0, 0])
  for s in a_steps:
    trunc_by_step[s['step']][0] += 1
    trunc_by_step[s['step']][1] += bool(s['a'].get('truncated'))
  parse_codes = collections.Counter()
  for s in a_steps:
    for e in (s['a'].get('fields') or {}).get('parse_errors') or []:
      parse_codes[e.split(':', 1)[0] if e.startswith('status_unknown') else e] += 1
  ncand = [s['screen']['n_candidates'] for s in csteps if s.get('screen')]
  q1s = [s for s in csteps if s.get('q1')]
  q2s = [s for s in csteps if s.get('q2')]
  q2_conf = [s['q2']['decision'].get('confidence') for s in q2s
             if not s['q2']['decision'].get('skipped_reason')]
  acts = [s['action'] for s in csteps if s.get('action')]
  # ---- v4 additions: A length / format, the Q2 none option, Argument compliance, per-step table
  a_main = {}
  for c in ccalls:
    if c.get('agent') == 'A' and not c.get('stage'):
      a_main[(c['_unit'], c.get('episode_dir'), c.get('step'))] = c

  def af(st):
    return st['a'].get('fields') or {}

  def cap_hit(st):     # generation stopped by the cap (finish_reason 'length'), not by eos
    return bool(st['a'].get('truncated'))
  cut_counts = collections.Counter(','.join(af(s).get('cut_fields') or []) for s in a_steps
                                   if s['a'].get('truncated'))
  plan_later = collections.Counter(af(s).get('plan_state') for s in later)
  status_missing = [s for s in a_steps if s['a'].get('status_missing')
                    or 'missing:status' in (af(s).get('parse_errors') or [])]
  blank = [af(s).get('blank_lines') or 0 for s in a_steps]
  nonarg = [s for s in csteps if s.get('argument_check') and s.get('q1')
            and s['q1'].get('choice') not in ('type', 'open_app', 'answer')]
  argst = [s for s in csteps if s.get('argument_check') and s.get('q1')
           and s['q1'].get('choice') in ('type', 'open_app', 'answer')]
  q1_names = ['click', 'long_press', 'type', 'swipe_up', 'swipe_down', 'swipe_left', 'swipe_right',
              'back', 'home', 'open_app', 'answer', 'wait']

  def raw_q1(s):
    ac = s.get('argument_check') or {}
    if ac.get('raw_choice'):
      return ac['raw_choice']
    ci = ((s.get('q1') or {}).get('raw') or {}).get('choice_index')
    return q1_names[ci] if isinstance(ci, int) and 0 <= ci < 12 else None
  rawarg = [s for s in csteps if s.get('argument_check') and raw_q1(s) in ('type', 'open_app', 'answer')]
  q2_none_steps = [s for s in csteps if s.get('q2_none')]
  per_step = []
  for s in fsteps:
    a = s.get('a') or {}
    c = a_main.get((s['_unit'], s.get('episode_dir'), s.get('step'))) or {}
    per_step.append({'task': s.get('task'), 'episode_dir': s.get('episode_dir'), 'step': s.get('step'),
                     'delta_tokens': a.get('delta_tokens'), 'output_tokens': a.get('output_tokens'),
                     'finish_reason': a.get('finish_reason'),
                     'cut_fields': (a.get('fields') or {}).get('cut_fields'),
                     'plan_state': (a.get('fields') or {}).get('plan_state'),
                     'blank_lines': (a.get('fields') or {}).get('blank_lines'),
                     'status_missing': bool(a.get('status_missing')),
                     'a_prefill_s': c.get('prefill_s'), 'a_decode_s': c.get('decode_s'),
                     'step_s': s.get('duration_s'), 'outcome': s.get('outcome'),
                     'action_line': s.get('action_line')})

  summary = {
      'units': units,
      'episodes': {
          'n_final': len(final), 'n_completed': len(completed),
          'n_errored_final': len(errored),
          'n_errored_all_attempts': sum(1 for e in episodes if e.get('errored')),
          'successes': succ,
          'success_rate': share(succ, len(completed)),
          'steps_per_episode': dist([len(by_ep.get((e['_unit'], e.get('episode_dir')), []))
                                     for e in completed]),
          'terminated_by': dict(collections.Counter(r['terminated_by'] for r in per_task)),
      },
      'failure_types': dict(fail_types),
      'episode_flags': dict(flag_counts),
      'steps': {
          'n_steps': n_steps,
          'n_steps_incl_errored': len(fsteps),
          'a_screen_reads_per_step': {str(k): v for k, v in sorted(screen_reads.items())},
          'duration_s': dist([s.get('duration_s') for s in csteps]),
          'gap_s': dist([(s.get('timing') or {}).get('gap_s') for s in csteps]),
          'timing_means_s': {k: (dist([(s.get('timing') or {}).get(k) for s in csteps]).get('mean'))
                             for k in ('state_before_s', 'extract_s', 'stage_s', 'plan_q1_s', 'plan_q2_s', 'a_s', 'q1_s', 'q2_s', 'op_s',
                                       'execute_s', 'wait_s', 'state_after_s', 'commit_s',
                                       'record_s')},
          'screen_used': dict(collections.Counter(s.get('screen_used') for s in csteps)),
      },
      'per_agent': per_agent,
      'per_agent_incl_errored': per_agent_all,
      'a_output': {
          'delta_tokens_step0': dist([s['a'].get('delta_tokens') for s in a_steps if s['step'] == 0]),
          'delta_tokens_later': dist([s['a'].get('delta_tokens') for s in later]),
          'share_delta_over_80_later': share(sum(1 for s in later
                                                 if (s['a'].get('delta_tokens') or 0) > 80),
                                             len(later)),
          'content_tokens_later': dist([s['a'].get('content_tokens') for s in later]),
          'output_tokens': dist([s['a'].get('output_tokens') for s in a_steps]),
          'truncation_rate_by_step': {str(k): share(v[1], v[0]) for k, v in sorted(trunc_by_step.items())},
          'truncated_total': sum(v[1] for v in trunc_by_step.values()),
          'well_formed_share': share(sum(1 for s in a_steps
                                         if (s['a'].get('fields') or {}).get('well_formed')),
                                     len(a_steps)),
          'parse_error_codes': dict(parse_codes),
          'status': dict(collections.Counter((s['a'].get('fields') or {}).get('status')
                                             for s in a_steps)),
          # v4
          'delta_tokens_all': dist([s['a'].get('delta_tokens') for s in a_steps]),
          'share_delta_over_80_all': share(sum(1 for s in a_steps if (s['a'].get('delta_tokens') or 0) > 80),
                                           len(a_steps)),
          'cap_hits': sum(1 for s in a_steps if cap_hit(s)),
          'share_cap_hits': share(sum(1 for s in a_steps if cap_hit(s)), len(a_steps)),
          'max_new_tokens': dict(collections.Counter(s['a'].get('max_new_tokens') for s in a_steps)),
          'cut_fields': dict(cut_counts),
          'status_missing': len(status_missing),
          'status_missing_share': share(len(status_missing), len(a_steps)),
          'plan_state_later': dict(plan_later),
          'plan_unchanged_share_later': share(plan_later.get('unchanged', 0), len(later)),
          'steps_with_blank_lines': sum(1 for b in blank if b),
          'blank_lines_total': sum(blank),
          'field_order_errors': sum(1 for s in a_steps if 'field_order' in (af(s).get('parse_errors') or [])),
      },
      'candidates': {
          'n_candidates': dist(ncand),
          'share_over_26': share(sum(1 for n in ncand if n > 26), len(ncand)),
          'share_over_52': share(sum(1 for n in ncand if n > 52), len(ncand)),
          'share_zero': share(sum(1 for n in ncand if n == 0), len(ncand)),
          'keyboard_share': share(sum(1 for s in csteps if (s.get('screen') or {}).get('keyboard_visible')),
                                  len(ncand)),
      },
      'b': {
          'q1_confidence_raw': hist10([s['q1'].get('confidence_raw') for s in q1s]),
          'q2_confidence': hist10(q2_conf),
          'q1_choice': dict(collections.Counter(s['q1'].get('choice') for s in q1s)),
          'mask_rate': share(sum(1 for s in q1s if s['q1'].get('mask_changed')), len(q1s)),
          'q2_grouped_share': share(sum(1 for s in q2s if s['q2']['decision'].get('grouped')),
                                    len(q2s)),
          'q2_skipped': dict(collections.Counter(s['q2']['decision'].get('skipped_reason')
                                                 for s in q2s)),
          'fallback_rate': share(sum(1 for s in q2s if s['q2'].get('fallback')), len(q2s)),
          'argument_on_non_arg_action': share(sum(1 for a in argc if a.get('argument_on_non_arg_action')),
                                              len(argc)),
          'argument_given_share': share(sum(1 for a in argc if a.get('argument_given')), len(argc)),
          'n_argument_checked': len(argc),
          # v4: does A follow "Argument: none unless type / open_app / answer"? (action type = B's
          # final Q1 choice); compare with S1's argument_mode
          'argument_compliance': {
              'n_non_arg_steps': len(nonarg),
              'none_written': sum(1 for s in nonarg if not s['argument_check'].get('argument_given')),
              'share_none_written': share(sum(1 for s in nonarg if not s['argument_check'].get('argument_given')),
                                          len(nonarg)),
              'n_arg_steps': len(argst),
              'argument_given': sum(1 for s in argst if s['argument_check'].get('argument_given')),
              # B's raw Q1 chose type / open_app / answer but A wrote none (masked to another type)
              'n_raw_arg_steps': len(rawarg),
              'raw_arg_without_argument': sum(1 for s in rawarg if not s['argument_check'].get('argument_given')),
          },
          # v4: B's Q2 'none of the elements above matches' (no device action, A re-plans)
          'q2_none': len(q2_none_steps),
          'q2_none_share_of_q2': share(len(q2_none_steps), len(q2s)),
          'q2_none_share_of_steps': share(len(q2_none_steps), n_steps),
          'q2_none_offered': sum(1 for s in q2s if s['q2']['decision'].get('none_offered')),
      },
      'outcomes': dict(collections.Counter(s.get('outcome') for s in csteps)),
      'actions': {
          'n': len(acts),
          'q1': dict(collections.Counter(a.get('q1') for a in acts)),
          'via': dict(collections.Counter(a.get('via') for a in acts)),
          'executed_share': share(sum(1 for a in acts if a.get('executed')), len(acts)),
          'invalid_reason': dict(collections.Counter(a.get('invalid_reason') for a in acts
                                                     if a.get('invalid_reason'))),
          'errors': sum(1 for a in acts if a.get('error')),
          'type_mode': dict(collections.Counter(a.get('type_mode') for a in acts if a.get('type_mode'))),
          'swipe_rule': dict(collections.Counter(a.get('swipe_rule') for a in acts if a.get('swipe_rule'))),
      },
      'replan': replan_section(csteps, a_steps, n_steps),
      'failures': failures,
      'per_episode': per_task,
      'per_step': per_step,
  }
  return summary


def replan_section(csteps, a_steps, n_steps) -> dict:
  """v5 replan policy: how often A ran, why, and (shadow runs) the offline rule evaluation."""
  pols = [s['policy'] for s in csteps if s.get('policy')]
  flat = lambda key: collections.Counter(r for p in pols for r in (p.get(key) or []))  # noqa: E731
  out = {
      'modes': dict(collections.Counter(p.get('mode') for p in pols)),
      'n_steps': n_steps,
      'a_calls': len(a_steps),
      'a_call_share': share(len(a_steps), n_steps),
      'path': dict(collections.Counter(p.get('path') for p in pols)),
      'a_reasons': dict(flat('a_reasons')),
      'pre_fired': dict(flat('pre_fired')),
      'in_fired': dict(flat('in_fired')),
      'then_len': dist([len(s['a'].get('then_steps') or []) for s in a_steps]),
      'plan_b_tried': sum(1 for p in pols if p.get('plan_b')),
  }
  if any(p.get('mode') == 'shadow' for p in pols):
    from jev.ab.tools import replan_offline  # pylint: disable=import-outside-toplevel
    out['offline'] = replan_offline.evaluate(csteps)
  return out


def render_md(s):
  ep = s['episodes']
  lines = ['# A->B run summary', '', 'Units: ' + ', '.join(s['units']), '',
           f"Episodes: {ep['n_final']} final, {ep['n_completed']} completed, "
           f"{ep['n_errored_final']} errored (excluded); successes {ep['successes']:g} "
           f"(rate {ep['success_rate']})", '',
           f"Steps (completed episodes): {s['steps']['n_steps']} (incl. errored "
           f"{s['steps']['n_steps_incl_errored']}); steps/episode {ep['steps_per_episode']}; "
           f"A screen reads per step {s['steps']['a_screen_reads_per_step']}", '',
           '## Per agent (per step, completed episodes)', '',
           '| agent | calls/step | prompt tok | vision tok | text tok | output tok | prefill s | decode s |',
           '|---|---|---|---|---|---|---|---|']
  for name, a in s['per_agent'].items():
    lines.append(f"| {name} | {a['calls_per_step']} | {a['prompt_tokens_per_step']} | "
                 f"{a['vision_tokens_per_step']} | {a['text_tokens_per_step']} | "
                 f"{a['output_tokens_per_step']} | {a['prefill_s_per_step']} | {a['decode_s_per_step']} |")
  ao = s['a_output']
  lines += ['', '## A output', '',
            f"- delta tokens, step > 0: {ao['delta_tokens_later']}",
            f"- share of step > 0 deltas over 80 tokens (spec 3.3 headline): {ao['share_delta_over_80_later']}",
            f"- content tokens, step > 0: {ao['content_tokens_later']}",
            f"- truncated: {ao['truncated_total']}; by step: {ao['truncation_rate_by_step']}",
            f"- well formed: {ao['well_formed_share']}; parse error codes: {ao['parse_error_codes']}",
            f"- delta tokens, all steps: {ao['delta_tokens_all']}; over 80: {ao['share_delta_over_80_all']}",
            f"- cap hits: {ao['cap_hits']} ({ao['share_cap_hits']}), max_new_tokens {ao['max_new_tokens']}; "
            f"cut fields {ao['cut_fields']}",
            f"- Status missing (treated as continue, no extra A call): {ao['status_missing']} "
            f"({ao['status_missing_share']})",
            f"- Plan state after step 0: {ao['plan_state_later']}; unchanged share {ao['plan_unchanged_share_later']}",
            f"- blank lines: {ao['blank_lines_total']} in {ao['steps_with_blank_lines']} outputs; field order "
            f"errors {ao['field_order_errors']}",
            '', '## Candidates and B', '',
            f"- candidates: {s['candidates']['n_candidates']}; > 26: {s['candidates']['share_over_26']}, "
            f"> 52: {s['candidates']['share_over_52']}, zero: {s['candidates']['share_zero']}",
            f"- Q1 confidence histogram: {s['b']['q1_confidence_raw']['counts']}",
            f"- Q2 confidence histogram: {s['b']['q2_confidence']['counts']}",
            f"- mask rate {s['b']['mask_rate']}, fallback rate {s['b']['fallback_rate']}, "
            f"Q2 skipped {s['b']['q2_skipped']}",
            f"- A Argument given on {s['b']['argument_given_share']} of B steps; on a non-argument "
            f"action (click/swipe/...): {s['b']['argument_on_non_arg_action']} "
            f"(n={s['b']['n_argument_checked']})",
            f"- Argument compliance (v4): {s['b']['argument_compliance']}",
            f"- Q2 none (no device action): {s['b']['q2_none']} steps ({s['b']['q2_none_share_of_q2']} of Q2 "
            f"steps, offered on {s['b']['q2_none_offered']}); step outcomes {s['outcomes']}",
            '', '## Replan policy (v5)', '',
            f"- modes {s['replan']['modes']}; A calls {s['replan']['a_calls']} of {s['replan']['n_steps']} "
            f"steps ({s['replan']['a_call_share']}); paths {s['replan']['path']}",
            f"- A called because: {s['replan']['a_reasons']}",
            f"- pre-step rules fired: {s['replan']['pre_fired']}; rules on B's read of the Then action: "
            f"{s['replan']['in_fired']}",
            f"- Then actions written by A: {s['replan']['then_len']}",
            *([f"- offline (shadow): recall {s['replan']['offline']['recall']}, false alarm "
               f"{s['replan']['offline']['false_alarm']}, A-call share {s['replan']['offline']['a_call_share']}, "
               f"needed {s['replan']['offline']['n_needed']} of {s['replan']['offline']['n_evaluable']} "
               f"evaluable"] if s['replan'].get('offline') else []),
            '', '## Actions', '',
            f"- by type: {s['actions']['q1']}", f"- via: {s['actions']['via']}",
            f"- invalid: {s['actions']['invalid_reason']}; execution errors {s['actions']['errors']}",
            f"- type_mode: {s['actions']['type_mode']}; swipe_rule: {s['actions']['swipe_rule']}",
            '', '## Timing', '',
            f"- step duration s: {s['steps']['duration_s']}",
            f"- gap s (previous wait end -> state request): {s['steps']['gap_s']}",
            f"- means s: {s['steps']['timing_means_s']}",
            '', '## Failures', '',
            f"- types: {s['failure_types']}", f"- episode flags: {s['episode_flags']}", '',
            '| task | episode | steps | terminated_by | failure type | flags |',
            '|---|---|---|---|---|---|']
  for f in s['failures']:
    fl = ', '.join(k for k, v in f['flags'].items() if v)
    lines.append(f"| {f['task']} | {f['episode_dir']} | {f['n_steps']}/{f['max_steps']} | "
                 f"{f['terminated_by']} | {f['failure_type']} | {fl} |")
  return '\n'.join(lines) + '\n'


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--run-dir', action='append', required=True)
  p.add_argument('--out', default=None)
  args = p.parse_args(argv)
  units = []
  for d in args.run_dir:
    found = find_units(d)
    if not found:
      print(f'[summarize_ab] no runner/ under {d}', file=sys.stderr)
      return 2
    units += found
  s = summarize(units)
  out = os.path.abspath(args.out or args.run_dir[0])
  os.makedirs(out, exist_ok=True)
  with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(s, f, ensure_ascii=False, indent=1)
  with open(os.path.join(out, 'summary.md'), 'w', encoding='utf-8') as f:
    f.write(render_md(s))
  ep = s['episodes']
  print(f"[summarize_ab] {ep['n_completed']} completed, {ep['successes']:g} successful, "
        f"{ep['n_errored_final']} errored; {s['steps']['n_steps']} steps -> "
        f"{os.path.join(out, 'summary.json')}")
  return 0


if __name__ == '__main__':
  sys.exit(main())
