#!/usr/bin/env python
"""v6 stage 1: the real agent, recorder and run loop on a fake device (no emulator, no GPU).

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/ab/tests/orchestrator/test_agent_v6_fake_world.py

  1. --transition-policy shadow: same engine requests, same device actions, same action lines as v5 (no extra read)
  2. v6: three deletes in a row through the same confirm dialog (v5 refuses the third), each sent once
  3. v6: a popup between the decision and the tap / the dialog moved / the confirm tap failed / another item went away
"""
import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 'ab', 'orchestrator', 'out', 'fake_world_v6')
PKG = 'com.example.list'
N = [0]


def check(name, cond, detail=''):
  N[0] += 1
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail if not cond else ""}', flush=True)
  if not cond:
    raise AssertionError(f'{name} {str(detail)[:3000]}')


def read_jsonl(path):
  with open(path, encoding='utf-8') as f:
    return [json.loads(l) for l in f if l.strip()]


def node(uid, cls, box, text=None, rid=None, click=False, children=()):
  l, t, r, b = box
  d = {'unique_id': uid, 'bounds_in_screen': {'left': l, 'top': t, 'right': r, 'bottom': b}, 'class_name': cls,
       'package_name': PKG, 'window_id': 7, 'is_enabled': True, 'is_visible_to_user': True, 'depth': 1 if uid else 0,
       'drawing_order': uid}
  if text is not None:
    d['text'] = text
  if rid:
    d['view_id_resource_name'] = f'{PKG}:id/{rid}'
  if click:
    d.update(is_clickable=True, is_focusable=True, actions=[{'id': 16}])
  if children:
    d['child_ids'] = list(children)
  return d


def forest(specs, box=(0, 128, 1080, 2337)):
  nodes = [node(0, 'android.widget.FrameLayout', box, children=range(1, len(specs) + 1))]
  for i, (cls, b, text, rid, click) in enumerate(specs, 1):
    nodes.append(node(i, cls, b, text, rid, click))
  l, t, r, b = box
  return {'windows': [{'bounds_in_screen': {'left': l, 'top': t, 'right': r, 'bottom': b}, 'id': 7,
                       'window_type': 'TYPE_APPLICATION', 'is_active': True, 'is_focused': True,
                       'tree': {'nodes': nodes}}]}


def s_list(items):
  return forest([('android.widget.ImageButton', (953, 138, 1079, 264), 'Filter', 'filter', True)]
                + [('android.view.ViewGroup', (0, 276 + 186 * k, 1080, 460 + 186 * k), x, 'row', True)
                   for k, x in enumerate(items)])


def s_detail(x):
  return forest([('android.widget.TextView', (270, 1625, 904, 1696), x, 'tv_name', False),
                 ('android.widget.ImageButton', (946, 1423, 1038, 1515), None, 'btn_close', True),
                 ('android.widget.ImageButton', (846, 1523, 938, 1615), None, 'btn_delete', True)])


def s_dialog(top=2144):
  return forest([('android.widget.TextView', (270, top - 300, 904, top - 200), 'Are you sure?', 'msg', False),
                 ('android.widget.Button', (40, top, 530, top + 144), 'CONFIRM', 'ok', True),
                 ('android.widget.Button', (560, top, 1030, top + 144), 'CANCEL', 'cancel', True)])


def s_popup():
  return forest([('android.widget.TextView', (100, 900, 980, 1000), 'App is not responding', 'msg', False),
                 ('android.widget.Button', (100, 1100, 980, 1200), 'Close app', 'b1', True),
                 ('android.widget.Button', (100, 1250, 980, 1350), 'Wait', 'b2', True)])


def main():
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  from jev.ab.orchestrator import run_ab
  from jev.baseline import run_baseline as s0

  def make_args(run, tasks, extra=()):
    return run_ab.parse_args(['--run-dir', os.path.join(OUT, run), '--engine-url', 'fake://', '--console-port', '5990',
                              '--grpc-port', '8990', '--tasks', ','.join(tasks), *extra])

  s0.prepare_process(s0.resolve_paths(make_args('init', ['TasksDueNextWeek'])))
  from absl import logging as absl_logging
  absl_logging.set_verbosity(absl_logging.ERROR)
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  import fake_world_ab as fw
  import numpy as np
  from android_env.proto.a11y import android_accessibility_forest_pb2
  from google.protobuf import json_format
  from jev.ab.orchestrator import fake_engine as FE
  fake_adb_dir = os.path.join(OUT, 'fakeadb')
  fw.make_fake_adb(fake_adb_dir)
  os.environ['PATH'] = fake_adb_dir + os.pathsep + os.environ.get('PATH', '')

  screens = fw.load_screens()
  items = ['Taxi 237', 'Ride 290', 'Flight 97', 'Books 12', 'Rent 800']

  def add(name, fd):
    p = json_format.ParseDict(fd, android_accessibility_forest_pb2.AndroidAccessibilityForest())
    screens[name] = {'state_id': name, 'pixels': np.full((2400, 1080, 3), 200, dtype=np.uint8), 'forest': p,
                     'forest_dict': json_format.MessageToDict(p, preserving_proto_field_name=True)}

  for k in range(4):
    add(f'L{k}', s_list(items[k:]))
  for k in range(3):
    add(f'D{k}', s_detail(items[k]))
  add('DLG', s_dialog())
  add('DLG_UP', s_dialog(1544))
  add('POP', s_popup())
  add('L_OTHER', s_list([items[0], items[2], items[3], items[4]]))     # 'Ride' went although 'Taxi' was opened
  env = fw.FakeEnv(screens)
  fw.install_fake_actuation(env)
  tasks = {}
  T = FE.a_text
  V3 = ('--b-context', 'after_a', '--q2-group-none', 'true', '--app-q2', 'true', '--a-format', 'long', '--a-cands',
        'true', '--infeasible-guard', 'true', '--cascade', 'true', '--a-note', 'true', '--q2-scroll', 'true',
        '--progress', 'true', '--stuck-limit', '3', '--arg-reask', 'true', '--no-infeasible-steps', '3', '--type-fix',
        'true', '--prefix-mode', 'shared', '--swipe-rule', 'v5', '--swipe-names', 'finger_v5', '--action-check',
        'true', '--scroll-memory', 'true', '--none-policy', 'classify', '--input-fix', 'true', '--reasoning-policy',
        'risk', '--max-replans-per-step', '1', '--recovery-per-episode', '2', '--subgoal-tracking', 'false',
        '--verify-mode', 'enforce', '--verify-events', 'completion,infeasible,pre_action', '--verify-policy', 'v5',
        '--exec-verify', 'true', '--stuck-recovery', 'off', '--slow-triggers', 'wrong_app,no_progress,none_plan',
        '--recovery-mode', 'reasoning')

  def run(name, goal, plan, script, policy=None, fail=None):
    tasks['TasksDueNextWeek'] = fw.FakeTask('TasksDueNextWeek', goal, 2.0, plan, success=lambda e: True,
                                            fail_actuation=fail)
    args = make_args(name, ['TasksDueNextWeek'], V3 + (('--transition-policy', policy) if policy else ()))
    paths = s0.resolve_paths(args)
    fake = FE.FakeEngineClient({goal: script}, log_dir=os.path.join(paths['run_dir'], 'engine'), allowed_image_root=J)
    env.actions.clear()
    env.calls.clear()

    def hook(suite):
      for n in list(suite.keys()):
        suite[n] = [tasks[n]]

    run_ab.run_with_env(args, paths, env, fake, run_ab.check_engine(fake),
                        agent_extra={'sleep': lambda s: None, 'chrome_init': lambda a: None}, suite_hook=hook)
    errs = os.path.join(paths['runner'], 'errors.jsonl')
    check(f'{name}: no error', not os.path.exists(errs) or not read_jsonl(errs),
          open(errs).read() if os.path.exists(errs) else '')
    return {'steps': read_jsonl(os.path.join(paths['runner'], 'steps.jsonl')), 'req': list(fake.requests),
            'act': [a for _, a in env.actions], 'reads': [c for c in env.calls if c.startswith('_get_state')]}

  def deletes(n):
    a, q1, q2 = {}, {}, {}
    for k in range(n):
      for j, lab in enumerate((items[k], 'btn_delete', 'CONFIRM')):
        s = 3 * k + j
        a[s] = T(next_=f'Click "{lab}".')
        q1[s] = 'click'
        q2[s] = {'match': lab}
    a[3 * n] = T(status='done')
    # the operator (asked when B's element is blocked) points at CONFIRM, as in the recorded run
    return {'a': a, 'q1': q1, 'q2': q2, 'op': {s: {'x_1000': 264, 'y_1000': 923} for s in range(3 * n + 1)}}

  def norm(reqs):
    out = []
    for r in reqs:
      d = {k: v for k, v in r.items() if k not in ('image_path', 'sid', 'meta', 't')}
      out.append(json.dumps(d, sort_keys=True, default=str))
    return out

  def taps(r):
    return [(a.get('x'), a.get('y')) for a in r['act'] if a['action_type'] == 'click']

  # ---------------------------------------------------------------- 1 / 2: three deletes, v5 / shadow / v6
  G = 'Delete Taxi, Ride and Flight.'
  plan = ['L0', 'D0', 'DLG', 'L1', 'D1', 'DLG', 'L2', 'D2', 'DLG', 'L3', 'L3', 'L3']
  r5, rs, r6 = [run(f'del_{p}', G, plan, deletes(3), p) for p in ('v5', 'shadow', 'v6')]
  s5, ss, s6 = [{s['step']: s for s in r['steps']} for r in (r5, rs, r6)]
  check('v5: the third CONFIRM is refused (blocked_by_progress), as in V3 ExpenseDeleteMultiple s9',
        s5[8]['action']['executed'] is False and s5[8]['action']['invalid_reason'] == 'blocked_by_progress',
        s5[8]['action'])
  check('shadow: the engine gets the same requests as with v5', norm(r5['req']) == norm(rs['req']),
        next((a, b) for a, b in zip(norm(r5['req']) + [''], norm(rs['req']) + ['']) if a != b)
        if norm(r5['req']) != norm(rs['req']) else '')
  check('shadow: same device actions, same screen reads, same action lines, same progress records',
        r5['act'] == rs['act'] and r5['reads'] == rs['reads']
        and [s['action_line'] for s in r5['steps']] == [s['action_line'] for s in rs['steps']]
        and [s['progress'] for s in r5['steps']] == [s['progress'] for s in rs['steps']])
  check('shadow: logged only; v5 steps have no v6 record', all(s['v6'] is None for s in r5['steps'])
        and all(s['v6']['policy'] == 'shadow' for s in rs['steps'])
        and ss[8]['v6']['blocked_v5'] and not ss[8]['v6']['blocked_v6'], ss[8]['v6'])
  check('v6: the third CONFIRM is sent; 9 taps, each step has its own attempt, sent once',
        s6[8]['action']['executed'] is True and len(r6['act']) == 9
        and len({s['v6']['attempt']['attempt_id'] for s in r6['steps'] if s['action']}) == 9
        and all(s['v6']['attempt']['sent'] for s in r6['steps'] if s['action']), [s['action'] for s in r6['steps']])
  check('v6: each delete is confirmed by the list at the next step (no second look)',
        [s6[k]['v6']['closed']['evidence'] for k in (3, 6, 9)] == ['item_removed'] * 3
        and s6[9]['v6']['n_facts'] == 3 and not any(s['v6']['look']['done'] for s in r6['steps']),
        [s['v6']['closed'] for s in r6['steps']])
  check('v6: only the delete icon and CONFIRM are looked up again before the tap (6 extra reads)',
        [s['step'] for s in r6['steps'] if s['states'].get('pre_exec')] == [1, 2, 4, 5, 7, 8]
        and all((s['v6']['pre_exec']['recheck'] or {}).get('status') == 'same'
                for s in r6['steps'] if s['states'].get('pre_exec'))
        and all(s['timing']['recheck_s'] is not None for s in r6['steps'] if s['states'].get('pre_exec')),
        [(s['step'], (s['v6'] or {}).get('pre_exec')) for s in r6['steps']])
  check('v6: A is called at every step', [r['step'] for r in r6['req'] if r['kind'] == 'a'] == list(range(10)))

  # ---------------------------------------------------------------- 3a: a popup between the decision and the tap
  r = run('popup', 'Delete Taxi.', ['L0', 'D0', {'first': 'DLG', 'then': 'POP'}, 'L1', 'L1'],
          {'a': {0: T(next_='Click "Taxi 237".'), 1: T(next_='Click "btn_delete".'), 2: T(next_='Click "CONFIRM".'),
                 3: T(status='done')},
           'q1': {0: 'click', 1: 'click', 2: 'click'},
           'q2': {0: {'match': 'Taxi'}, 1: {'match': 'btn_delete'}, 2: {'match': 'CONFIRM'}}}, 'v6')
  st = r['steps'][2]
  check('late popup: CONFIRM is not sent (target_stale) and A is told', len(r['act']) == 2
        and st['action']['executed'] is False and st['action']['invalid_reason'] == 'target_stale'
        and st['v6']['attempt']['sent'] is False and 'the screen changed' in st['action_line']
        and st['timing']['wait_s'] < 0.5 and r['steps'][3]['v6']['closed']['outcome'] == 'TARGET_STALE',
        (st['action'], st['v6'], r['act']))

  # ---------------------------------------------------------------- 3b: the dialog moved up
  r = run('moved', 'Delete Taxi.', ['L0', 'D0', {'first': 'DLG', 'then': 'DLG_UP'}, 'L1', 'L1'],
          dict(deletes(1)), 'v6')
  x0 = r6['act'][2]
  x1 = r['act'][2]
  check('moved dialog: CONFIRM is tapped once at its new place (600 px higher)',
        len(r['act']) == 3 and x1['x'] == x0['x'] and x1['y'] == x0['y'] - 600
        and r['steps'][2]['v6']['pre_exec']['recheck']['status'] == 'moved', (x0, x1))

  # ---------------------------------------------------------------- 3c: the confirm tap failed (lost response)
  sc = deletes(1)
  sc['a'].update({3: T(next_='Click "CONFIRM".'), 4: T(status='done')})
  sc['q1'][3], sc['q2'][3] = 'click', {'match': 'CONFIRM'}
  r = run('lost', 'Delete Taxi.', ['L0', 'D0', 'DLG', 'L1'], sc, 'v6', fail={2: 'fake adb: device offline'})
  st = r['steps'][3]
  n_confirm = sum(1 for t in taps(r) if t == taps(r6)[2])
  check('lost response: one more screen read; the same CONFIRM is not sent again', st['v6']['look']['done'] is True
        and st['screen_used'] == 'before_recheck' and st['timing']['reobserve_s'] is not None
        and st['v6']['closed']['outcome'] == 'EXECUTED_AMBIGUOUS' and n_confirm == 1
        and 'risky_resend' in st['v6']['blocked_v6'].values() and st['action']['executed'] is False,
        (st['v6'], st['action'], taps(r)))

  # ---------------------------------------------------------------- 3d: another item went away
  sc = deletes(1)
  sc['a'].update({3: T(next_='Click "Taxi 237".'), 4: T(status='done')})
  sc['q1'][3], sc['q2'][3] = 'click', {'match': 'Taxi'}
  sc['r'] = {3: '### Recovery Analysis ###\nThe wrong item was deleted.\n### Observation ###\nThe list.\n### Status ###'
                '\ncontinue\n### Next ###\nClick "Taxi 237".\n### Argument ###\nnone\n### Plan ###\n1. Check.'}
  sc['r_q1'], sc['r_q2'] = {3: 'click'}, {3: {'match': 'Taxi'}}
  r = run('mismatch', 'Delete Taxi.', ['L0', 'D0', 'DLG', 'L_OTHER', 'D0', 'D0'], sc, 'v6')
  st = r['steps'][3]
  rec = [q for q in r['req'] if q['kind'] == 'recover']
  check('another item removed: effect_mismatch -> one recovery call (existing budget) with the evidence, no success',
        st['v6']['closed']['effect_mismatch'] == 'other_item' and [q['reason'] for q in rec] == ['effect_mismatch']
        and any('Ride 290' in e for e in rec[0]['evidence']) and st['v6']['n_facts'] == 0
        and st['a'].get('replaced_by') == 'effect_mismatch', (st['v6'], rec))
  print(f'{N[0]} checks passed')


if __name__ == '__main__':
  main()
