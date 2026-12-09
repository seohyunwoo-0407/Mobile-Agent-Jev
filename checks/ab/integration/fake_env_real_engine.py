#!/usr/bin/env python
"""Integration check: REAL engine (HTTP, GPU) + FAKE env (recorded probe states), real orchestrator.

  PYTHONDONTWRITEBYTECODE=1 APY checks/ab/integration/fake_env_real_engine.py --engine-url URL

The fake env (jev/ab/tests/orchestrator/fake_world_ab.FakeEnv) replays crawl screens of
checks/a11y_probe in a fixed order whatever the agent does, so this checks mechanics (calls,
logs, trunk, parse, action mapping), not task success.  Three short episodes.
Output: J/checks/ab/integration/fake_env_real/ (runner/ steps.jsonl, calls.jsonl, ...) and
checks.json.  The trunk-prefix / prompt replay check is verify_logs.py (MPY, tokenizer).
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 'ab', 'integration', 'fake_env_real')
RESULTS = []


def check(name, cond, detail=''):
  RESULTS.append({'name': name, 'ok': bool(cond), 'detail': str(detail)[:3000]})
  print(f'[{"PASS" if cond else "FAIL"}] {name} {str(detail)[:600]}', flush=True)


def read_jsonl(path):
  if not os.path.exists(path):
    return []
  with open(path, encoding='utf-8') as f:
    return [json.loads(l) for l in f if l.strip()]


# Spec section 8 fields -> keys of the merged call line that carry them.
SPEC8_KEYS = ['task', 'step', 'agent', 'branch', 'question', 'trunk_tokens', 'vision_tokens',
              'text_tokens', 'computed_text_tokens', 'computed_vision_tokens', 'output_tokens',
              'prefill_s', 'decode_s', 'a', 'b', 'executed_action', 'screenshot_before',
              'screenshot_after', 'tree_before', 'tree_after', 'kv']

EPISODES = {
    # task name (must exist in the registry) -> crawl prefix, number of screens, complexity
    'SystemWifiTurnOn': ('crawl_SystemWifiTurnOn', 5, 0.4),
    'MarkorCreateNote': ('crawl_MarkorCreateNote', 6, 0.5),
    'ContactsAddContact': ('crawl_ContactsAddContact', 4, 0.3),
}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--engine-url', required=True)
  ap.add_argument('--out', default=None, help='output dir (default checks/ab/integration/fake_env_real)')
  a = ap.parse_args()
  global OUT
  if a.out:
    OUT = os.path.abspath(a.out)
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  from jev.ab.orchestrator import run_ab
  from jev.baseline import run_baseline as s0

  args = run_ab.parse_args(['--run-dir', os.path.join(OUT, 'run'), '--engine-url', a.engine_url,
                            '--console-port', '5994', '--grpc-port', '8994',
                            '--tasks', ','.join(EPISODES), '--engine-timeout', '600'])
  paths = s0.resolve_paths(args)
  s0.prepare_process(paths)
  from absl import logging as absl_logging
  absl_logging.set_verbosity(absl_logging.ERROR)
  sys.path.insert(0, os.path.join(J, 'jev', 'ab', 'tests', 'orchestrator'))
  import fake_world_ab as fw
  from jev.ab.core import actions as A
  from jev.ab.core import candidates as C
  from jev.ab.core import forest as F
  from jev.ab.core import render as R

  goals = {}
  for line in open(os.path.join(fw.PROBE, 'tasks.jsonl'), encoding='utf-8'):
    d = json.loads(line)
    goals[d['task']] = d['goal']
  fw.SCREENS.clear()
  plans = {}
  for task, (prefix, n, _) in EPISODES.items():
    names = []
    for i in range(n):
      key = f'{task}_{i:02d}'
      fw.SCREENS[key] = f'{prefix}_{i:02d}'
      names.append(key)
    plans[task] = names
  screens = fw.load_screens()
  env = fw.FakeEnv(screens)
  fw.install_fake_actuation(env)
  tasks = {t: fw.FakeTask(t, goals[t], c, plans[t], success=lambda e: False)
           for t, (_, _, c) in EPISODES.items()}

  client = run_ab.make_client(args)
  health = run_ab.check_engine(client)
  check('engine health: recompute backend, prompt version matches',
        health.get('backend') == 'recompute', json.dumps(health))

  def hook(suite):
    for name in list(suite.keys()):
      suite[name] = [tasks[name]]

  summary = run_ab.run_with_env(args, paths, env, client, health, suite_hook=hook)
  r = paths['runner']
  steps = read_jsonl(os.path.join(r, 'steps.jsonl'))
  calls = read_jsonl(os.path.join(r, 'calls.jsonl'))
  eps = [e for e in read_jsonl(os.path.join(r, 'episodes.jsonl')) if e.get('event') == 'end']
  check('run finished: 3 episodes ended, none errored, no recorder error',
        len(eps) == 3 and not any(e.get('errored') for e in eps) and summary['recorder']['errors'] == 0,
        json.dumps(summary))

  # --- per-call fields of spec section 8, with real numbers
  missing = {}
  for c in calls:
    for k in SPEC8_KEYS:
      if k not in c:
        missing.setdefault(k, 0)
        missing[k] += 1
  check('every call line has the spec-8 keys', not missing and len(calls) > 0,
        f'{len(calls)} lines, missing {missing}')
  bad = []
  for c in calls:
    if c['agent'] == 'A':
      ok = (c['vision_tokens'] == 2550 and c['output_tokens'] > 0 and c['prefill_s'] > 0
            and c['decode_s'] > 0 and c['a'] and c['a']['fields'] is not None
            and c['output_text'] and c['trunk_tokens'] > 0 and c['text_tokens'] > 0
            and c['screenshot_before'] and c['tree_before'] and c['image']['grid_thw'] == [1, 150, 68])
    elif c['agent'] == 'B':
      b = c['b'] or {}
      ok = (c['vision_tokens'] == 0 and c['output_tokens'] == 0 and c['prefill_s'] > 0
            and c['decode_s'] == 0 and b.get('n_options', 0) >= 2
            and abs(sum(b['probs']) - 1.0) < 1e-3 and len(b['probs']) == b['n_options']
            and 0 < b['label_mass'] <= 1.0 and b['confidence'] == max(b['probs'])
            and c['question'] in ('Q1', 'Q2') and c['extractor_version'] == C.EXTRACTOR_VERSION)
    else:
      ok = c['prefill_s'] > 0
    ok = ok and all(c['kv'][k] is None for k in c['kv']) and c['task'] and c['step'] is not None
    if not ok:
      bad.append(c['call_id'])
  check('every call carries real numbers (A: 2550 vision tokens, prefill/decode > 0; '
        'B: probs sum 1, output 0, decode 0; kv fields null in S2)', not bad, bad[:10])
  check('screenshot/tree paths of every call exist',
        all(os.path.exists(os.path.join(r, c[k])) for c in calls
            for k in ('screenshot_before', 'tree_before', 'screenshot_after', 'tree_after')
            if c.get(k)), '')

  # --- A parse
  a_steps = [s for s in steps if s.get('a')]
  wf = sum(1 for s in a_steps if s['a']['fields']['well_formed'])
  errs = {}
  for s in a_steps:
    for e in s['a']['fields']['parse_errors']:
      errs[e] = errs.get(e, 0) + 1
  check('v4: one A call (one screen read) per step, cap 120',
        all(sum(1 for c in calls if c['step'] == s['step'] and c['episode_dir'] == s['episode_dir']
                and c['agent'] == 'A') == 1 and s['a'].get('max_new_tokens') == 120 for s in a_steps),
        [(s['task'], s['step'], s['a'].get('max_new_tokens')) for s in a_steps][:5])
  check('A output parses (all five fields found or explicitly flagged)',
        all(s['a']['fields']['status'] in ('continue', 'done', 'infeasible') for s in a_steps),
        f'well-formed {wf}/{len(a_steps)}, errors {errs}')

  # --- B choice -> JSONAction (independent recomputation from the tree file)
  mism = []
  n_checked = 0
  for s in steps:
    act = s.get('action')
    if not act or s.get('termination'):
      continue
    used = s['states'][s['screen_used']]
    with __import__('gzip').open(os.path.join(r, used['tree']), 'rt', encoding='utf-8') as f:
      tree = json.load(f)
    sc = C.extract(tree['forest'], (1080, 2400), keep_ime_labels=('Delete',))
    if [c.uid for c in sc.candidates] != [c['uid'] for c in s['candidates']]:
      mism.append((s['task'], s['step'], 'candidates differ on re-extraction'))
      continue
    choice = s['q1']['choice']
    arg = s['a']['fields']['argument']
    ja = act['json_action']
    by_uid = {c.uid: c for c in sc.candidates}
    exp = None
    if act['invalid_reason']:
      exp = None
    elif choice in ('click', 'long_press'):
      t = by_uid[s['q2']['choice_uid']]
      exp = {'action_type': choice, 'x': t.tap[0], 'y': t.tap[1]}
    elif choice == 'type':
      exp = {'action_type': 'input_text', 'text': arg}
      if act['tap'] is not None:
        exp['x'], exp['y'] = act['tap']
    elif choice.startswith('swipe_'):
      path, _ = A.swipe_path(choice, sc)
      exp = {'action_type': 'swipe', 'direction': list(path)}
    elif choice == 'open_app':
      exp = {'action_type': 'open_app', 'app_name': A.resolve_app(arg)}
    elif choice == 'answer':
      exp = {'action_type': 'answer', 'text': arg}
    else:
      exp = {'action_type': {'back': 'navigate_back', 'home': 'navigate_home', 'wait': 'wait'}[choice]}
    n_checked += 1
    if ja != exp:
      mism.append((s['task'], s['step'], choice, ja, exp))
    if choice == 'type' and act['target_uid'] is not None and not by_uid[act['target_uid']].editable:
      mism.append((s['task'], s['step'], 'type target not editable'))
  check('executed JSONAction == the one implied by Q1/Q2 choice + A argument (recomputed from tree)',
        not mism and n_checked > 0, f'{n_checked} checked; {mism[:5]}')
  # actuations seen by the env, in order
  executed = [s['action']['json_action'] for s in steps
              if s.get('action') and s['action']['executed'] and s['action']['json_action']['action_type'] != 'answer']
  seen = [d for _, d in env.actions]
  seen_norm = [{k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in d.items()} for d in seen]
  check('env received exactly the executed JSONActions, in order', seen_norm == executed,
        f'{len(seen_norm)} vs {len(executed)}')
  # trunk grows by exactly one action line per committed step (token counts from commit)
  grow = []
  for task in EPISODES:
    ss = [s for s in steps if s['task'] == task]
    prev = None
    for s in ss:
      if s.get('commit'):
        tt = s['commit']['trunk_tokens']
        a_call = [c for c in calls if c['call_id'] == s['call_ids']['a']][0]
        grow.append((task, s['step'], a_call['trunk_tokens'], tt))
        if prev is not None and a_call['trunk_tokens'] != prev:
          mism.append(('trunk', task, s['step']))
        prev = tt
  check('A call of step k sees exactly the trunk committed at step k-1',
        not [m for m in mism if m[0] == 'trunk'], grow)

  # --- report
  table = []
  for s in steps:
    a_call = [c for c in calls if c['call_id'] == (s['call_ids'] or {}).get('a')]
    a_call = a_call[0] if a_call else {}
    q2 = (s.get('q2') or {}).get('decision') or {}
    table.append({
        'task': s['task'], 'step': s['step'], 'screen': screens[plans[s['task']][min(s['step'], len(plans[s['task']]) - 1)]]['state_id'],
        'n_cand': s['screen']['n_candidates'] if s.get('screen') else None,
        'a_out_tokens': (s.get('a') or {}).get('output_tokens'),
        'a_delta_tokens': (s.get('a') or {}).get('delta_tokens'),
        'a_well_formed': ((s.get('a') or {}).get('fields') or {}).get('well_formed'),
        'next': ((s.get('a') or {}).get('fields') or {}).get('next'),
        'argument': ((s.get('a') or {}).get('fields') or {}).get('argument'),
        'status': ((s.get('a') or {}).get('fields') or {}).get('status'),
        'q1': (s.get('q1') or {}).get('choice'), 'q1_conf': ((s.get('q1') or {}).get('raw') or {}).get('confidence'),
        'q2_conf': q2.get('confidence'), 'q2_grouped': q2.get('grouped'),
        # v4
        'a_finish': (s.get('a') or {}).get('finish_reason'),
        'cut_fields': ((s.get('a') or {}).get('fields') or {}).get('cut_fields'),
        'plan_state': ((s.get('a') or {}).get('fields') or {}).get('plan_state'),
        'blank_lines': ((s.get('a') or {}).get('fields') or {}).get('blank_lines'),
        'status_missing': (s.get('a') or {}).get('status_missing'),
        'q2_none': s.get('q2_none'), 'q2_none_prob': q2.get('none_prob'), 'outcome': s.get('outcome'),
        'action_line': s.get('action_line'), 'termination': s.get('termination'),
        'a_prefill_s': a_call.get('prefill_s'), 'a_decode_s': a_call.get('decode_s'),
        'duration_s': s.get('duration_s')})
  for row in table:
    print(json.dumps(row, ensure_ascii=False))
  out = {'passed': sum(x['ok'] for x in RESULTS), 'total': len(RESULTS), 'checks': RESULTS,
         'steps': table, 'n_calls': len(calls), 'summary': summary,
         'session_ids': sorted({s['session_id'] for s in steps if s.get('session_id')})}
  with open(os.path.join(OUT, 'checks.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
  print(json.dumps({'passed': out['passed'], 'total': out['total']}))
  return 0 if out['passed'] == out['total'] else 1


if __name__ == '__main__':
  sys.exit(main())
