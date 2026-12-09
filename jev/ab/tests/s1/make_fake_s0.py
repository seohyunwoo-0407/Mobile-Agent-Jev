"""Builds a fake S0 run dir from a11y-probe states, in the exact jev.step.v1 / jev.tree.v1 formats
of jev/baseline/recorder.py (contract 9, S1 test 2). Pure stdlib; runs under both pythons.

  <PY> jev/ab/tests/s1/make_fake_s0.py [OUT_DIR]     (default J/checks/ab/s1/fake_s0)

Every step uses a probe forest as its 'before' tree (screens need not be consistent between
steps: this exercises the ground-truth and history code paths, not an agent). EXPECTED maps
(episode_dir, step) to the expected (skip_reason, gt_q1_status, gt_q2_status, gt_q2_rule, line).
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # noqa: E402

import gzip
import json
import os
import shutil
from pathlib import Path

J = Path(__file__).resolve().parents[4]
PROBE = J / 'checks' / 'a11y_probe'
OUT_DEFAULT = J / 'checks' / 'ab' / 's1' / 'fake_s0'
RUN = 'fake_s0'

# probe state ids used as screens
LAUNCHER = 'crawl_AudioRecorderRecordAudio_00'
MULTI_ED = 'crawl_RecipeDeleteMultipleRecipes_02'     # Title / Categories / Description / Source fields
SINGLE_ED = 'crawl_NotesIsTodo_03'                     # one editable
HSCROLL = 'crawl_FilesDeleteFile_01'                   # HorizontalScrollView [0,383,1080,509]
KEYBOARD = 'crawl_SimpleSmsReply_05'                   # keyboard shown


def _c1000(x, y):
  return [round(x * 1000 / 1080), round(y * 1000 / 2400)]


def _px(c):
  return int(c[0] / 1000 * 1080), int(c[1] / 1000 * 2400)


def op_record(action_json, description, well_formed=True):
  raw_action = json.dumps(action_json) if action_json is not None else 'not json'
  op = {'called': True, 'n_attempts': 1, 'call_index': 1,
        'raw': f'### Thought ###\nt\n### Action ###\n{raw_action}\n### Description ###\n{description}',
        'parsed': {'thought': 't' if well_formed else '', 'action': raw_action, 'description': description},
        'thought': 't' if well_formed else '', 'description': description, 'action_str': raw_action,
        'well_formed': well_formed, 'action_json': action_json if well_formed else None}
  if well_formed and isinstance(action_json, dict):
    op.update(action_type=action_json.get('action'), coordinate_1000=action_json.get('coordinate'),
              coordinate2_1000=action_json.get('coordinate2'), text=action_json.get('text'),
              button=action_json.get('button'))
  return op


def device_for(aj):
  """What upstream convert_fc_action_to_json_action would send (pixel coordinates)."""
  if aj is None:
    return None, None
  a = aj['action']
  if a in ('click', 'long_press'):
    x, y = _px(aj['coordinate'])
    act = {'action_type': a, 'x': x, 'y': y}
  elif a == 'type':
    act = {'action_type': 'input_text', 'text': aj['text']}
  elif a == 'swipe':
    x1, y1 = _px(aj['coordinate'])
    x2, y2 = _px(aj['coordinate2'])
    act = {'action_type': 'swipe', 'direction': [x1, y1, x2, y2]}
  elif a == 'system_button':
    act = {'action_type': {'back': 'navigate_back', 'home': 'navigate_home',
                           'enter': 'keyboard_enter'}[aj['button'].lower()]}
  elif a == 'open_app':
    act = {'action_type': 'open_app', 'app_name': aj['text'].lower()}
  elif a == 'answer':
    act = {'action_type': 'answer', 'text': aj['text']}
  elif a == 'wait':
    act = {'action_type': 'wait'}
  else:
    return None, None
  dev = {'action_type': act.get('action_type'), 'x': act.get('x'), 'y': act.get('y'),
         'swipe': act.get('direction'), 'text': act.get('text'), 'app_name': act.get('app_name')}
  return act, dev


# (state_id, action_json | None, description, extras)
# extras: refl ('A'|'B'|'C'|None, err), notes, plan, well_formed, exec_error, not_called, done
FLOW = [
    (LAUNCHER, {'action': 'open_app', 'text': 'Contacts'}, 'Open the Contacts app.',
     dict(refl=('A', 'None'), plan='1. Open the app 2. Fill the form 3. Answer')),
    (MULTI_ED, {'action': 'click', 'coordinate': _c1000(540, 1122)}, 'Click the Categories field.',
     dict(refl=('B', 'The keyboard did not open.'), notes='Recipe count: 3',
          plan='1. Open the app 2. Fill the form 3. Answer')),
    (MULTI_ED, {'action': 'type', 'text': 'Pasta'}, 'Type "Pasta" into Categories.',
     dict(refl=('C', 'Nothing was typed.'), plan='1. Fill the categories 2. Answer')),
    (SINGLE_ED, {'action': 'type', 'text': 'Buy milk'}, 'Type the title.', dict(refl=('A', 'None'))),
    (MULTI_ED, {'action': 'click', 'coordinate': _c1000(540, 300)}, 'Click the header.',
     dict(refl=('A', 'None'), notes='No important notes recorded.')),
    (MULTI_ED, {'action': 'type', 'text': 'Soup'}, 'Type "Soup".', dict(refl=('A', 'None'))),
    (MULTI_ED, {'action': 'type', 'text': 'x'}, 'Type x.', dict(refl=('A', 'None'))),
    (MULTI_ED, {'action': 'system_button', 'button': 'Enter'}, 'Press Enter.', dict(refl=('A', 'None'))),
    (HSCROLL, {'action': 'swipe', 'coordinate': [500, 700], 'coordinate2': [500, 300]},
     'Scroll down the list.', dict(refl=('A', 'None'))),
    (HSCROLL, {'action': 'swipe', 'coordinate': [800, 177], 'coordinate2': [200, 177]},
     'Swipe the chips left.', dict(refl=('A', 'None'))),
    (LAUNCHER, {'action': 'swipe', 'coordinate': [500, 3], 'coordinate2': [500, 600]},
     'Pull down the notification shade.', dict(refl=('A', 'None'))),
    (LAUNCHER, {'action': 'swipe', 'coordinate': [500, 500], 'coordinate2': [500, 500]},
     'Swipe nowhere.', dict(refl=('C', 'Nothing happened.'))),
    (LAUNCHER, {'action': 'system_button', 'button': 'Back'}, 'Go back.', dict(refl=('A', 'None'))),
    (LAUNCHER, {'action': 'system_button', 'button': 'Home'}, 'Go home.', dict(refl=('A', 'None'))),
    (LAUNCHER, {'action': 'wait'}, 'Wait for loading.', dict(refl=('A', 'None'))),
    (MULTI_ED, {'action': 'long_press', 'coordinate': _c1000(540, 919)}, 'Long press the Title field.',
     dict(refl=('A', 'None'))),
    (MULTI_ED, None, 'garbage', dict(well_formed=False)),
    (MULTI_ED, {'action': 'click', 'coordinate': _c1000(540, 1325)}, 'Click Description.',
     dict(refl=('A', 'None'), exec_error='RuntimeError: boom')),
    (LAUNCHER, {'action': 'answer', 'text': '42'}, 'Answer 42.', dict(refl=(None, None))),
    (LAUNCHER, None, None, dict(not_called=True, done=True)),
]

EXPECTED = {
    # step: (skip_reason, gt_q1_status, gt_q2_status, gt_q2_rule, action line prefix)
    0: (None, 'ok', 'not_applicable', None, 'open_app "contacts"'),
    1: (None, 'ok', 'ok', 'hit_test', 'click "Categories"'),
    2: (None, 'ok', 'ok', 'type_prev_click', 'type "Pasta" into "Categories"'),
    3: (None, 'ok', 'ok', 'type_single_editable', 'type "Buy milk" into "Party Planning Checklist"'),
    4: (None, 'ok', None, None, 'click'),
    5: (None, 'ok', 'ok', 'type_nearest', 'type "Soup"'),
    6: (None, 'ok', 'type_unresolved', None, 'type "x"'),
    7: (None, 'unmapped:enter', 'not_applicable', None, 'enter'),
    8: (None, 'ok', 'not_applicable', None, 'swipe_up'),
    9: (None, 'ok', 'not_applicable', None, 'swipe_left'),
    10: (None, 'ok', 'not_applicable', None, 'swipe_down'),
    11: (None, 'unmapped:swipe_zero', 'not_applicable', None, 'none [not executed: invalid output]'),
    12: (None, 'ok', 'not_applicable', None, 'back'),
    13: (None, 'ok', 'not_applicable', None, 'home'),
    14: (None, 'ok', 'not_applicable', None, 'wait'),
    15: (None, 'ok', 'ok', 'hit_test', 'long_press "Title"'),
    16: ('operator_not_well_formed', None, None, None, 'none [not executed: invalid output]'),
    17: (None, 'ok', 'ok', 'hit_test', 'click "Description"'),
    18: (None, 'ok', 'not_applicable', None, 'answer "42"'),
    19: ('finished_by_planner', None, None, None, 'none [not executed: invalid output]'),
}
EXPECTED_Q1 = {0: 'open_app', 1: 'click', 2: 'type', 3: 'type', 5: 'type', 6: 'type', 8: 'swipe_up',
               9: 'swipe_left', 10: 'swipe_down', 12: 'back', 13: 'home', 14: 'wait', 15: 'long_press',
               17: 'click', 18: 'answer'}


def _load_probe():
  states = {}
  with open(PROBE / 'states.jsonl', encoding='utf-8') as f:
    for line in f:
      d = json.loads(line)
      states[d['state_id']] = d
  forests = {}
  with open(PROBE / 'forests.jsonl', encoding='utf-8') as f:
    for line in f:
      d = json.loads(line)
      forests[d['state_id']] = d['forest']
  return states, forests


def _write_tree(runner, rel, ctx, state, forest, screen_rel):
  path = runner / rel
  path.parent.mkdir(parents=True, exist_ok=True)
  n_nodes = sum(len((w.get('tree') or {}).get('nodes') or []) for w in forest.get('windows', []))
  tree = {'format': 'jev.tree.v1', **ctx, 'kind': 'before', 't_request': 0.0, 't_return': 0.1,
          'wait_to_stabilize': True, 'screenshot': screen_rel, 'pixels_shape': state['pixels_shape'],
          'pixels_sha256': None, 'n_windows': len(forest.get('windows', [])), 'n_forest_nodes': n_nodes,
          'forest': forest, 'forest_pb_b64': None, 'ui_elements': None}
  with gzip.open(path, 'wt', encoding='utf-8') as f:
    json.dump(tree, f, ensure_ascii=False)


def build(out_dir=OUT_DEFAULT):
  out_dir = Path(out_dir)
  if out_dir.exists():
    shutil.rmtree(out_dir)
  runner = out_dir / 'runner'
  runner.mkdir(parents=True)
  states, forests = _load_probe()
  episodes = []
  steps = []

  def add_episode(task, ep_dir, flow, success, errored=False, max_steps=20):
    episodes.append({'event': 'begin', 'run': RUN, 'task': task, 'instance': 0, 'attempt': 0,
                     'episode_dir': ep_dir, 'max_steps': max_steps})
    for s, (sid, aj, desc, ex) in enumerate(flow):
      ctx = dict(task=task, instance=0, attempt=0, step=s, run=RUN)
      screen_rel = f'screens/_probe/{sid}.png'
      if not (runner / screen_rel).exists():
        (runner / screen_rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROBE / states[sid]['screenshot'], runner / screen_rel)
      tree_rel = f'trees/{ep_dir}/step_{s:03d}_before.json.gz'
      _write_tree(runner, tree_rel, ctx, states[sid], forests[sid], screen_rel)
      rec = {'format': 'jev.step.v1', 'run': RUN, 'task': task, 'instance': 0, 'attempt': 0,
             'episode_dir': ep_dir, 'step': s, 'max_steps': max_steps, 'goal': f'Fake goal of {task}.',
             'states': {'before': {'kind': 'before', 'tree': tree_rel, 'screen': screen_rel,
                                   'pixels_shape': states[sid]['pixels_shape']}},
             'screen_size_used': [1080, 2400], 'calls': []}
      plan = ex.get('plan')
      rec['manager'] = ({'called': True, 'parsed': {'plan': plan}} if plan else {'called': True, 'parsed': {'plan': ''}})
      if ex.get('not_called'):
        rec['operator'] = {'called': False, 'n_attempts': 0, 'raw': None}
        rec['executed'] = None
        rec['device_action'] = None
      else:
        wf = ex.get('well_formed', True)
        rec['operator'] = op_record(aj, desc, wf)
        act, dev = device_for(aj) if wf else (None, None)
        rec['executed'] = ({'action': act, 'error': ex.get('exec_error')} if act is not None else None)
        rec['device_action'] = dev
      refl = ex.get('refl')
      if refl and refl[0]:
        rec['reflector'] = {'called': True, 'parsed': {'outcome': refl[0], 'error_description': refl[1]},
                            'outcome': refl[0]}
      else:
        rec['reflector'] = {'called': False}
      notes = ex.get('notes')
      rec['notetaker'] = ({'called': True, 'parsed': {'important_notes': notes}} if notes
                          else {'called': False})
      rec['finished_by_planner'] = bool(ex.get('not_called') and ex.get('done'))
      rec['result'] = {'status': 'ok', 'done': bool(ex.get('done'))}
      steps.append(rec)
    episodes.append({'event': 'end', 'run': RUN, 'task': task, 'instance': 0, 'attempt': 0,
                     'episode_dir': ep_dir, 'is_successful': 1.0 if success else 0.0,
                     'errored': errored, 'episode_length': len(flow)})

  add_episode('FakeS1Flow', 'FakeS1Flow', FLOW, success=True)
  add_episode('FakeS1Fail', 'FakeS1Fail', [
      (KEYBOARD, {'action': 'click', 'coordinate': _c1000(540, 566)}, 'Click the contact field.',
       dict(refl=('A', 'None'))),
      (KEYBOARD, {'action': 'terminate', 'status': 'success'}, 'Done.', dict(refl=(None, None))),
  ], success=False)
  add_episode('FakeS1Errored', 'FakeS1Errored', [
      (HSCROLL, {'action': 'click', 'coordinate': _c1000(5, 5)}, 'Click the status bar.',
       dict(refl=('A', 'None'))),
  ], success=False, errored=True)
  with open(runner / 'steps.jsonl', 'w', encoding='utf-8') as f:
    for r in steps:
      f.write(json.dumps(r, ensure_ascii=False) + '\n')
  with open(runner / 'episodes.jsonl', 'w', encoding='utf-8') as f:
    for e in episodes:
      f.write(json.dumps(e, ensure_ascii=False) + '\n')
  return out_dir


if __name__ == '__main__':
  print(build(sys.argv[1] if len(sys.argv) > 1 else OUT_DEFAULT))
