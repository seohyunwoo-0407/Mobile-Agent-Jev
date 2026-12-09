#!/usr/bin/env python
"""Offline evaluation of the v5 replan rules on shadow runs (run_ab --replan-policy shadow).

In a shadow run A is called at every step. Before A, at every step where A's previous Then list
still has an action, B also reads the code-written Update for that action (plan_b) and every rule is
evaluated and logged (steps.jsonl: policy.pre, policy.in). After A, B reads A's fresh Update. The
label of a step is policy.shadow.replan_needed: continuing the Then list would have led to a
different action (type, target, argument) than A's fresh Update, or A ended the episode.

For a rule set and thresholds this tool counts, over the evaluable steps (plan_b present):
  recall      = needed steps on which a rule fired / needed steps   (missed = not fired)
  false_alarm = not-needed steps on which a rule fired / not-needed steps
  a_call_share = (steps without a Then action + steps on which a rule fired) / all steps
The confidence rules are recomputed from the logged confidences, so thresholds can be swept.

Limits (also printed): the label takes A's fresh decision as the reference (A can be wrong too);
a shadow run calls A at every step, so the Then list is always one step old and the max_skip rule
never fires here (it is reported as not evaluable).

  python -m jev.ab.tools.replan_offline RUN_DIR [RUN_DIR ...] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

if __package__ in (None, ''):
  sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
      os.path.abspath(__file__))))))

PRE_RULES = ('max_skip', 'screen_unchanged', 'prev_failed', 'app_changed')
IN_RULES = ('q2_none', 'q1_low_conf', 'q2_low_conf', 'arg_missing', 'no_target', 'type_mismatch')
DEFAULT_RULES = ('max_skip', 'screen_unchanged', 'prev_failed', 'q2_none', 'q1_low_conf',
                 'q2_low_conf', 'arg_missing', 'no_target', 'type_mismatch')
# Q1 threshold sweep with type_mismatch kept on, and the rule set without the confidence rules.
NO_CONF_RULES = ('max_skip', 'screen_unchanged', 'prev_failed', 'q2_none', 'arg_missing', 'no_target',
                 'type_mismatch')
SWEEP = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def load_steps(paths):
  out = []
  for p in paths:
    files = [p] if p.endswith('.jsonl') else sorted(glob.glob(os.path.join(p, '**', 'steps.jsonl'),
                                                              recursive=True))
    for f in files:
      with open(f, encoding='utf-8') as fh:
        for line in fh:
          if line.strip():
            out.append(json.loads(line))
  return out


def fires(pol: dict, rules, t1: float, t2: float) -> list:
  """Rules of `rules` that fire on this step with thresholds t1 (Q1) and t2 (Q2)."""
  pre = pol.get('pre') or {}
  inn = pol.get('in') or {}
  out = [r for r in PRE_RULES if r in rules and pre.get(r)]
  for r in ('q2_none', 'arg_missing', 'no_target', 'type_mismatch'):
    if r in rules and inn.get(r):
      out.append(r)
  c1 = inn.get('q1_conf')
  if 'q1_low_conf' in rules and c1 is not None and c1 < t1:
    out.append('q1_low_conf')
  c2 = inn.get('q2_conf')
  if ('q2_low_conf' in rules and c2 is not None and not inn.get('q2_none') and not inn.get('no_target')
      and c2 < t2):
    out.append('q2_low_conf')
  return out


def evaluate(steps, rules=DEFAULT_RULES, t1=0.9, t2=0.9) -> dict:
  pol_steps = [s for s in steps if (s.get('policy') or {}).get('mode') == 'shadow']
  ev = [s for s in pol_steps if s['policy'].get('plan_b') and s['policy'].get('shadow')]
  forced = len(pol_steps) - len(ev)      # no Then action left (or step 0): A is called anyway
  tp = fp = fn = tn = 0
  missed = []
  for s in ev:
    need = bool(s['policy']['shadow'].get('replan_needed'))
    f = bool(fires(s['policy'], rules, t1, t2))
    if need and f:
      tp += 1
    elif need:
      fn += 1
      sh = s['policy']['shadow']
      missed.append({'task': s.get('task'), 'step': s.get('step'),
                     'substep': s['policy']['plan_b'].get('substep'),
                     'a_next': ((s.get('a') or {}).get('fields') or {}).get('next'),
                     'plan': [sh.get('plan_choice'), sh.get('plan_target_uid')],
                     'a': [sh.get('a_choice'), sh.get('a_target_uid'), sh.get('a_status')]})
    elif f:
      fp += 1
    else:
      tn += 1

  def sh(a, b):
    return round(a / b, 4) if b else None
  return {'rules': sorted(rules), 't_q1': t1, 't_q2': t2, 'n_steps': len(pol_steps),
          'n_evaluable': len(ev), 'n_forced': forced, 'n_needed': tp + fn,
          'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn, 'recall': sh(tp, tp + fn),
          'false_alarm': sh(fp, fp + tn),
          'a_call_share': sh(forced + tp + fp, len(pol_steps)), 'missed': missed}


def report(steps) -> dict:
  base = evaluate(steps)
  single = {r: {k: v for k, v in evaluate(steps, (r,)).items() if k != 'missed'}
            for r in PRE_RULES + IN_RULES}
  sweep = [{k: v for k, v in evaluate(steps, DEFAULT_RULES, t, t).items() if k != 'missed'}
           for t in SWEEP]
  per_rule_fire = collections.Counter()
  for s in steps:
    pol = s.get('policy') or {}
    if pol.get('mode') == 'shadow' and pol.get('plan_b') and pol.get('shadow'):
      for r in fires(pol, DEFAULT_RULES + ('app_changed',), 0.9, 0.9):
        per_rule_fire[r] += 1
  no_conf = {k: v for k, v in evaluate(steps, NO_CONF_RULES).items() if k != 'missed'}
  return {'default': base, 'single_rule': single, 'threshold_sweep': sweep, 'no_confidence_rules': no_conf,
          'fire_counts_t0.9': dict(per_rule_fire),
          'notes': ['label = continuing the Then list gives a different action than A\'s fresh Update '
                    '(or A ends the episode); A is the reference, not ground truth',
                    'shadow runs call A at every step: the Then list is one step old, max_skip never fires']}


def render(r: dict) -> str:
  d = r['default']
  lines = ['# Replan rules, offline (shadow runs)', '',
           f"steps {d['n_steps']}, evaluable {d['n_evaluable']} (Then action present), forced A "
           f"{d['n_forced']}, replan needed {d['n_needed']}", '',
           f"default rules {d['rules']}, thresholds Q1 {d['t_q1']} Q2 {d['t_q2']}: recall {d['recall']}, "
           f"false alarm {d['false_alarm']}, A-call share {d['a_call_share']}", '',
           '| rule alone | fired on needed | missed | fired on not needed | recall | false alarm |',
           '|---|---|---|---|---|---|']
  for k, v in r['single_rule'].items():
    lines.append(f"| {k} | {v['tp']} | {v['fn']} | {v['fp']} | {v['recall']} | {v['false_alarm']} |")
  nc = r['no_confidence_rules']
  lines += ['', f"without the confidence rules {nc['rules']}: recall {nc['recall']}, false alarm "
                f"{nc['false_alarm']}, A-call share {nc['a_call_share']}"]
  lines += ['', '| threshold (Q1 = Q2) | recall | false alarm | A-call share |', '|---|---|---|---|']
  for v in r['threshold_sweep']:
    lines.append(f"| {v['t_q1']} | {v['recall']} | {v['false_alarm']} | {v['a_call_share']} |")
  if d['missed']:
    lines += ['', '## Missed (needed, no rule fired)', '']
    for m in d['missed']:
      lines.append(f"- {m['task']} step {m['step']}: Then {m['substep']} -> plan {m['plan']}; "
                   f"A Next {m['a_next']!r} -> {m['a']}")
  lines += [''] + [f'Note: {n}' for n in r['notes']]
  return '\n'.join(lines) + '\n'


def main(argv=None):
  p = argparse.ArgumentParser()
  p.add_argument('paths', nargs='+')
  p.add_argument('--json', default='')
  a = p.parse_args(argv)
  r = report(load_steps(a.paths))
  if a.json:
    with open(a.json, 'w', encoding='utf-8') as f:
      json.dump(r, f, ensure_ascii=False, indent=1)
  print(render(r))
  return 0


if __name__ == '__main__':
  sys.exit(main())
