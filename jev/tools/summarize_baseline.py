#!/usr/bin/env python
"""Summarise a baseline run: successes counted the way the old results were, the
per-task table, errored tasks with cause, mean steps, and per-role model-call counts
and token / time sums.

  python jev/tools/summarize_baseline.py PATH [PATH ...] [--server-calls FILE ...]
                                         [--expected 116] [--json OUT] [--no-table]

PATH may be
  * a run dir          results/baseline/<run>            (has runner/checkpoint)
  * a sharded run dir  results/baseline/<run>            (has shard-<i>of<n>/runner/checkpoint)
  * a bare AndroidWorld checkpoint dir (*.pkl.gz), e.g. an old run's
    result/checkpoint/<tag>/run_<timestamp>

Counting rule (same as upstream's result table and the old baseline, 81.0/115):
  completed = episodes without exception_info;  success sum = sum of is_successful
  over the completed episodes (partial credit such as 0.5 counts as 0.5);  an
  errored episode is in neither the numerator nor the denominator.

Standard library only (the checkpoints are gzip pickles of plain dicts; unpickling
them needs numpy to be importable if a NaN was stored as a numpy scalar, so run it
with the android_world python).
"""
import argparse
import collections
import glob
import gzip
import json
import math
import os
import pickle
import sys

_J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _J not in sys.path:
  sys.path.insert(0, _J)
from jev.baseline import errors as errors_lib  # noqa: E402  (pure python)

ROLES = ('manager', 'operator', 'reflector', 'notetaker', 'unknown')
SUMS = ('vision_tokens', 'text_tokens', 'prompt_tokens', 'completion_tokens', 'prefill_s',
        'decode_s', 'client_latency_s')


def _isnan(v):
  try:
    return v is None or math.isnan(float(v))
  except (TypeError, ValueError):
    return True


def _read_jsonl(path):
  out = []
  if path and os.path.exists(path):
    with open(path, encoding='utf-8') as f:
      for line in f:
        line = line.strip()
        if line:
          try:
            out.append(json.loads(line))
          except ValueError:
            pass  # a torn last line of a run that is still going
  return out


def find_units(path):
  """[(label, checkpoint_dir, runner_dir or None, server_dir or None)]"""
  path = os.path.abspath(path)
  units = []
  if os.path.isdir(os.path.join(path, 'runner', 'checkpoint')):
    units.append((os.path.basename(path), os.path.join(path, 'runner', 'checkpoint'),
                  os.path.join(path, 'runner'), os.path.join(path, 'server')))
  shards = sorted(glob.glob(os.path.join(path, 'shard-*of*')))
  for s in shards:
    if os.path.isdir(os.path.join(s, 'runner', 'checkpoint')):
      units.append((os.path.basename(s), os.path.join(s, 'runner', 'checkpoint'),
                    os.path.join(s, 'runner'), os.path.join(s, 'server')))
  if not units and glob.glob(os.path.join(path, '*.pkl.gz')):
    units.append((os.path.basename(path), path, None, None))
  if not units:
    raise SystemExit(f'no checkpoint found under {path}')
  return units


def load_checkpoint(ckpt_dir, label):
  episodes = []
  for fn in sorted(glob.glob(os.path.join(ckpt_dir, '*.pkl.gz'))):
    with gzip.open(fn, 'rb') as f:
      group = pickle.load(f)
    for ep in group:
      exc = ep.get('exception_info')
      errored = exc is not None
      episodes.append({
          'task': ep.get('task_template'),
          'instance': ep.get('instance_id', 0),
          'unit': label,
          'errored': errored,
          'success': None if errored or _isnan(ep.get('is_successful')) else float(ep['is_successful']),
          'steps': None if errored or _isnan(ep.get('episode_length')) else int(ep['episode_length']),
          'run_time': None if _isnan(ep.get('run_time')) else float(ep['run_time']),
          'seed': ep.get('seed'),
          'goal': ep.get('goal'),
          'cause': errors_lib.classify_exception(exc) if errored else '',
          'error_last_line': errors_lib.last_line(exc) if errored else '',
          'file': os.path.basename(fn),
      })
  return episodes


def summarise_results(episodes, expected=None):
  done = [e for e in episodes if not e['errored']]
  err = [e for e in episodes if e['errored']]
  total = sum(e['success'] for e in done)
  full = [e for e in done if e['success'] >= 1.0 - 1e-9]
  partial = [e for e in done if 1e-9 < e['success'] < 1.0 - 1e-9]
  failed = [e for e in done if e['success'] <= 1e-9]
  steps = [e['steps'] for e in done if e['steps'] is not None]
  out = {
      'episodes_in_checkpoint': len(episodes),
      'completed': len(done),
      'errored_excluded': len(err),
      'success_sum': total,
      'mean_success_rate': (total / len(done)) if done else None,
      'full_successes': len(full),
      'partials': [{'task': e['task'], 'value': e['success']} for e in partial],
      'failures': len(failed),
      'mean_steps_completed': (sum(steps) / len(steps)) if steps else None,
      'total_steps_completed': sum(steps),
      'sum_run_time_s': sum(e['run_time'] or 0.0 for e in episodes),
      'errored': [{'task': e['task'], 'unit': e['unit'], 'cause': e['cause'],
                   'last_line': e['error_last_line']} for e in err],
  }
  if expected is not None:
    out['expected_tasks'] = expected
    out['missing_tasks'] = expected - len({(e['task'], e['instance']) for e in episodes})
  return out


def _latest_attempt_steps(steps):
  """Keeps, per (unit, task, instance), only the steps of the highest attempt."""
  latest = {}
  for s in steps:
    key = (s.get('_unit'), s.get('task'), s.get('instance'))
    latest[key] = max(latest.get(key, -1), s.get('attempt') or 0)
  return [s for s in steps
          if (s.get('attempt') or 0) == latest[(s.get('_unit'), s.get('task'), s.get('instance'))]]


def summarise_calls(steps, server_calls):
  """Per-role counts and sums over the steps of the final attempt of each task.

  Token split and prefill/decode seconds come from the server's calls.jsonl when a
  call_id matches, otherwise from the `jev` object the response carried.
  """
  by_id = {c.get('call_id'): c for c in server_calls if c.get('call_id')}
  roles = {r: collections.Counter() for r in ROLES}
  n_steps = len(steps)
  matched = 0
  used_ids = set()
  per_step = []
  for s in steps:
    seen_roles = set()
    step_roles = {}
    per_step.append({'unit': s.get('_unit'), 'task': s.get('task'), 'instance': s.get('instance'),
                     'attempt': s.get('attempt'), 'step': s.get('step'),
                     'duration_s': s.get('duration_s'), 'roles': step_roles})
    for c in s.get('calls') or []:
      role = c.get('role') if c.get('role') in roles else 'unknown'
      acc = _Both(roles[role], step_roles.setdefault(role, collections.Counter()))
      acc['calls'] += 1
      acc['client_latency_s'] += c.get('latency_s') or 0.0
      if not c.get('ok'):
        acc['failed_calls'] += 1
        continue
      seen_roles.add(role)
      srv = by_id.get(c.get('call_id'))
      jev = c.get('jev') or {}
      usage = c.get('usage') or {}
      if srv is not None:
        matched += 1
        used_ids.add(c.get('call_id'))
      src = srv if srv is not None else jev
      vision = src.get('vision_tokens')
      text = src.get('text_tokens')
      prompt = (srv or {}).get('prompt_tokens', usage.get('prompt_tokens'))
      completion = (srv or {}).get('completion_tokens', usage.get('completion_tokens'))
      for key, v in (('vision_tokens', vision), ('text_tokens', text), ('prompt_tokens', prompt),
                     ('completion_tokens', completion), ('prefill_s', src.get('prefill_s')),
                     ('decode_s', src.get('decode_s'))):
        if v is not None:
          acc[key] += v
        else:
          acc['missing_' + key] += 1
    for r in seen_roles:
      roles[r]['steps_with_call'] += 1
  for row in per_step:
    row['roles'] = {r: {k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}
                    for r, c in row['roles'].items()}
  out = {'n_steps': n_steps, 'per_step': per_step, 'roles': {}, 'calls_matched_to_server_log': matched,
         'server_log_calls': len(server_calls),
         'server_log_calls_not_in_steps': len([c for c in server_calls
                                               if c.get('call_id') not in used_ids])}
  total = collections.Counter()
  for r in ROLES:
    acc = roles[r]
    if not acc['calls']:
      continue
    row = {'calls': acc['calls'], 'failed_calls': acc['failed_calls'],
           'steps_with_call': acc['steps_with_call'],
           'calls_per_step': acc['calls'] / n_steps if n_steps else None}
    for k in SUMS:
      row[k] = round(acc[k], 3) if isinstance(acc[k], float) else acc[k]
      row[k + '_per_step'] = (acc[k] / n_steps) if n_steps else None
    row['missing_fields'] = {k[8:]: v for k, v in acc.items() if k.startswith('missing_')}
    out['roles'][r] = row
    for k in ('calls', 'failed_calls') + SUMS:
      total[k] += acc[k]
  out['all_roles'] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in total.items()}
  out['all_roles_per_step'] = {k: (v / n_steps if n_steps else None) for k, v in total.items()}
  return out


class _Both:
  """Adds to the run-level and the step-level counter at once."""

  def __init__(self, *counters):
    self._c = counters

  def __getitem__(self, key):
    return _Adder(self._c, key)

  def __setitem__(self, key, value):
    del key, value  # `acc[k] += v` is carried out by _Adder.__iadd__


class _Adder:

  def __init__(self, counters, key):
    self._c = counters
    self._k = key

  def __iadd__(self, v):
    for c in self._c:
      c[self._k] += v
    return self


def _fmt(v, nd=1):
  if v is None:
    return '-'
  if isinstance(v, float):
    return f'{v:.{nd}f}'
  return str(v)


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('paths', nargs='+')
  ap.add_argument('--server-calls', nargs='*', default=[],
                  help='extra server calls.jsonl files (e.g. one server shared by several shards)')
  ap.add_argument('--expected', type=int, default=None, help='expected number of tasks, e.g. 116')
  ap.add_argument('--json', default='', help='also write the summary as JSON to this file')
  ap.add_argument('--no-table', action='store_true', help='do not print the per-task table')
  ap.add_argument('--per-step', default='',
                  help='write one JSON line per recorded step with its per-role call counts and '
                       'token / time sums to this file')
  a = ap.parse_args(argv)

  episodes, steps, server_calls, run_errors, budgets = [], [], [], [], {}
  units = []
  for p in a.paths:
    units.extend(find_units(p))
  for label, ckpt, runner, server in units:
    eps = load_checkpoint(ckpt, label)
    episodes.extend(eps)
    if runner:
      for s in _read_jsonl(os.path.join(runner, 'steps.jsonl')):
        s['_unit'] = label
        steps.append(s)
      for e in _read_jsonl(os.path.join(runner, 'errors.jsonl')):
        e['_unit'] = label
        run_errors.append(e)
      for ev in _read_jsonl(os.path.join(runner, 'episodes.jsonl')):
        if ev.get('event') == 'begin':
          budgets[(label, ev.get('task'), ev.get('instance'))] = ev.get('max_steps')
    if server:
      server_calls.extend(_read_jsonl(os.path.join(server, 'calls.jsonl')))
  # one server shared by all shards of a run: <run>/server/calls.jsonl
  seen_server = {os.path.abspath(os.path.join(u[3], 'calls.jsonl')) for u in units if u[3]}
  for p in a.paths:
    f = os.path.abspath(os.path.join(p, 'server', 'calls.jsonl'))
    if f not in seen_server and os.path.exists(f):
      seen_server.add(f)
      server_calls.extend(_read_jsonl(f))
  for f in a.server_calls:
    if os.path.abspath(f) not in seen_server:
      server_calls.extend(_read_jsonl(f))

  dup = [k for k, v in collections.Counter((e['task'], e['instance']) for e in episodes).items() if v > 1]
  res = summarise_results(episodes, a.expected)
  res['units'] = [{'label': u[0], 'checkpoint': u[1]} for u in units]
  res['duplicate_tasks_across_units'] = dup
  hit = [e for e in episodes if not e['errored'] and e['steps'] is not None
         and budgets.get((e['unit'], e['task'], e['instance'])) == e['steps']]
  res['completed_at_step_budget'] = len(hit) if budgets else None

  print('=' * 78)
  print('units: ' + ', '.join(f'{u[0]} ({len([e for e in episodes if e["unit"] == u[0]])} episodes)'
                             for u in units))
  rate = res['mean_success_rate']
  print(f"SUCCESS  {res['success_sum']:.1f} / {res['completed']}"
        f"  = {'-' if rate is None else format(rate * 100, '.2f') + ' %'}"
        f"   ({res['full_successes']} full successes"
        + (f" + {len(res['partials'])} partial: "
           + ', '.join(f"{p['task']} {p['value']:g}" for p in res['partials']) if res['partials'] else '')
        + f"; {res['failures']} failed; {res['errored_excluded']} errored, excluded from the denominator)")
  if a.expected is not None:
    print(f"tasks in checkpoint: {res['episodes_in_checkpoint']} of {a.expected} expected"
          f" ({res['missing_tasks']} missing)")
  if dup:
    print(f'WARNING: tasks present in more than one unit: {dup}')
  print(f"mean steps (completed episodes): {_fmt(res['mean_steps_completed'], 2)}"
        f"   total steps: {res['total_steps_completed']}"
        + (f"   ended at the step budget: {res['completed_at_step_budget']}" if budgets else '')
        + f"   sum of episode run_time: {res['sum_run_time_s'] / 3600:.2f} h")

  print('\nerrored tasks (excluded):' + (' none' if not res['errored'] else ''))
  later = collections.defaultdict(list)
  for e in run_errors:
    later[(e['_unit'], e['task'])].append(e)
  for e in res['errored']:
    print(f"  {e['task']:42s} [{e['unit']}] cause={e['cause']}: {e['last_line'][:140]}")
    attempts = later.get((e['unit'], e['task']), [])
    if attempts:
      le = max(attempts, key=lambda x: x.get('attempt') or 0)
      e['attempts_errored'] = len(attempts)
      if le.get('device_error'):
        e['device_error'] = le['device_error']
        print(f"      device error at step {le['device_error'].get('step')}: "
              f"{le['device_error'].get('action')} -> {str(le['device_error'].get('error'))[:200]}")
      if len(attempts) > 1:
        print(f'      errored in {len(attempts)} attempts: '
              + ', '.join(str(x.get('cause')) for x in attempts))
  healed = [e for e in run_errors
            if not any(x['task'] == e['task'] and x['unit'] == e['_unit'] for x in res['errored'])]
  if healed:
    print('  errored in an earlier attempt but completed after a resume (upstream re-runs errored tasks):')
    for e in healed:
      print(f"    {e['task']} attempt {e.get('attempt')} cause={e.get('cause')}")
  res['errored_then_completed_on_resume'] = [
      {'task': e['task'], 'attempt': e.get('attempt'), 'cause': e.get('cause')} for e in healed]

  if not a.no_table:
    print('\nper-task results')
    print(f"  {'task':42s} {'succ':>5s} {'steps':>5s} {'time_s':>7s}  {'status':34s} unit")
    for e in sorted(episodes, key=lambda x: (x['task'], x['instance'])):
      status = ('ERRORED:' + e['cause']) if e['errored'] else 'ok'
      print(f"  {e['task']:42s} {_fmt(e['success']):>5s} {_fmt(e['steps']):>5s} "
            f"{_fmt(e['run_time']):>7s}  {status:34s} {e['unit']}")

  calls = None
  if steps:
    final_steps = _latest_attempt_steps(steps)
    calls = summarise_calls(final_steps, server_calls)
    calls['steps_recorded_all_attempts'] = len(steps)
    print(f"\nmodel calls over {calls['n_steps']} recorded steps (final attempt of each task; "
          f"{len(steps)} step records in total). Token/time source: server calls.jsonl for "
          f"{calls['calls_matched_to_server_log']} calls, response `jev` object otherwise.")
    hdr = (f"  {'role':10s} {'calls':>6s} {'fail':>5s} {'/step':>6s} {'vision_tok':>11s} {'text_tok':>10s} "
           f"{'out_tok':>9s} {'prefill_s':>10s} {'decode_s':>10s} {'client_s':>10s}")
    print(hdr)
    for r, row in calls['roles'].items():
      print(f"  {r:10s} {row['calls']:6d} {row['failed_calls']:5d} {row['calls_per_step']:6.2f} "
            f"{row['vision_tokens']:11d} {row['text_tokens']:10d} {row['completion_tokens']:9d} "
            f"{row['prefill_s']:10.1f} {row['decode_s']:10.1f} {row['client_latency_s']:10.1f}")
    t = calls['all_roles']
    ps = calls['all_roles_per_step']
    print(f"  {'ALL':10s} {t.get('calls', 0):6d} {t.get('failed_calls', 0):5d} {ps.get('calls', 0):6.2f} "
          f"{t.get('vision_tokens', 0):11d} {t.get('text_tokens', 0):10d} {t.get('completion_tokens', 0):9d} "
          f"{t.get('prefill_s', 0):10.1f} {t.get('decode_s', 0):10.1f} {t.get('client_latency_s', 0):10.1f}")
    print(f"  {'per step':10s} {'':6s} {'':5s} {'':6s} "
          f"{ps.get('vision_tokens', 0):11.1f} {ps.get('text_tokens', 0):10.1f} {ps.get('completion_tokens', 0):9.1f} "
          f"{ps.get('prefill_s', 0):10.3f} {ps.get('decode_s', 0):10.3f} {ps.get('client_latency_s', 0):10.3f}")
    print('  mean per step, by role (sum over the run / number of steps):')
    for r, row in calls['roles'].items():
      print(f"  {r:10s} {'':6s} {'':5s} {row['calls_per_step']:6.2f} "
            f"{row['vision_tokens_per_step']:11.1f} {row['text_tokens_per_step']:10.1f} "
            f"{row['completion_tokens_per_step']:9.1f} {row['prefill_s_per_step']:10.3f} "
            f"{row['decode_s_per_step']:10.3f} {row['client_latency_s_per_step']:10.3f}")
    missing = {r: row['missing_fields'] for r, row in calls['roles'].items() if row['missing_fields']}
    if missing:
      print(f'  NOTE: fields missing on some calls (not summed): {missing}')
    if calls['server_log_calls_not_in_steps']:
      print(f"  NOTE: {calls['server_log_calls_not_in_steps']} of {calls['server_log_calls']} server-log calls "
            'are not referenced by these steps (earlier attempts, SDK-internal retries, or other runs)')
    if a.per_step:
      with open(a.per_step, 'w', encoding='utf-8') as f:
        for row in calls['per_step']:
          f.write(json.dumps(row, ensure_ascii=False) + '\n')
      print(f"  per-step rows written to {a.per_step}")
  elif server_calls:
    print(f'\nno steps.jsonl (run with --no-record?); server log has {len(server_calls)} calls')
  else:
    print('\nno steps.jsonl and no server calls.jsonl: per-role statistics not available')
  print('=' * 78)

  if a.json:
    with open(a.json, 'w', encoding='utf-8') as f:
      json.dump({'results': res, 'episodes': episodes, 'calls': calls}, f, ensure_ascii=False, indent=1)
  return {'results': res, 'episodes': episodes, 'calls': calls}


if __name__ == '__main__':
  main()
