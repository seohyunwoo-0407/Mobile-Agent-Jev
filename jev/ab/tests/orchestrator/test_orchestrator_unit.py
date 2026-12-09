#!/usr/bin/env python
"""Offline unit checks of the A->B orchestrator (no emulator, no GPU, no engine).

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/ab/tests/orchestrator/test_orchestrator_unit.py

  1. build_action + JSONAction for all 12 Q1 types, every swipe_rule and type_mode; the
     upstream new_json_action.JSONAction accepts every dict (incl. direction lists)
  2. invalid-combination table of contract 6.3 with and without the Q1 mask
  3. ALL_APPS names (upstream mobile_agent_v3_agent) == core.actions.APP_NAMES
  4. execute(): answer path with a failing overlay; action errors are recorded, not raised
  5. recorder: copies pixels at capture time; a failed tree write nulls the path in the
     step line instead of leaving a dangling one; steps line written after its files
  6. fake engine enforces the engine's ordering rules (409 codes)
Scratch output: J/checks/ab/orchestrator/out/unit/.
"""
import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 'ab', 'orchestrator', 'out', 'unit')
RESULTS = {}


def check(name, cond, detail=''):
  RESULTS[name] = bool(cond)
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
  if not cond:
    raise AssertionError(f'{name} {detail}')


def main():
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  from jev.baseline import bootstrap
  bootstrap.set_private_tmpdir(os.path.join(OUT, 'tmp'))
  bootstrap.pin_upstream()
  bootstrap.install_adb_guard()
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  import fake_world_ab as fw
  import numpy as np
  from android_world.agents import mobile_agent_v3_agent as roles
  from android_world.agents import new_json_action
  from jev.ab.core import actions as A
  from jev.ab.core import candidates as C
  from jev.ab.orchestrator import execute as X
  from jev.ab.orchestrator import fake_engine as FE
  from jev.ab.orchestrator import recorder as RL

  screens = fw.load_screens()
  SC = {k: C.extract(v['forest_dict'], (1080, 2400)) for k, v in screens.items()}

  # ---- 1. mapping
  home, kb, ed3 = SC['HOME'], SC['KB'], SC['ED3']
  c0 = home.candidates[0]
  cases = [
      ('click', dict(sc=home, argument=None, target=c0), {'action_type': 'click', 'x': c0.tap[0], 'y': c0.tap[1]}),
      ('long_press', dict(sc=home, argument=None, target=c0), {'action_type': 'long_press', 'x': c0.tap[0], 'y': c0.tap[1]}),
      ('swipe_up', dict(sc=home, argument=None), {'action_type': 'swipe', 'direction': [540, 1500, 540, 700]}),
      ('swipe_down', dict(sc=home, argument=None), {'action_type': 'swipe', 'direction': [540, 5, 540, 1500]}),
      ('swipe_down', dict(sc=kb, argument=None), {'action_type': 'swipe', 'direction': [540, 500, 540, 1300]}),
      ('swipe_left', dict(sc=home, argument=None), {'action_type': 'swipe', 'direction': [900, 1200, 180, 1200]}),
      ('swipe_right', dict(sc=home, argument=None), {'action_type': 'swipe', 'direction': [180, 1200, 900, 1200]}),
      ('back', dict(sc=home, argument=None), {'action_type': 'navigate_back'}),
      ('home', dict(sc=home, argument=None), {'action_type': 'navigate_home'}),
      ('wait', dict(sc=home, argument=None), {'action_type': 'wait'}),
      ('open_app', dict(sc=home, argument='Pro Expense'), {'action_type': 'open_app', 'app_name': 'pro expense'}),
      ('answer', dict(sc=home, argument='1, 2'), {'action_type': 'answer', 'text': '1, 2'}),
      # review fix: quoted items lose their quotes; a copied app-list line resolves
      ('answer', dict(sc=home, argument='"Alice", "Bob"'), {'action_type': 'answer', 'text': 'Alice, Bob'}),
      ('open_app', dict(sc=home, argument='Simple Calendar Pro: A calendar app.'),
       {'action_type': 'open_app', 'app_name': 'simple calendar pro'}),
      ('type', dict(sc=home, argument='x'), {'action_type': 'input_text', 'text': 'x'}),
  ]
  rules = []
  for q1, kw, want in cases:
    rec = X.build_action(q1, **kw)
    ja = X.to_json_action(rec.json_action)
    ok = rec.json_action == want and isinstance(ja, new_json_action.JSONAction) and \
        {k: v for k, v in vars(ja).items() if v is not None} == want and rec.invalid_reason is None
    rules.append(rec.swipe_rule)
    check(f'map {q1} -> {want["action_type"]}', ok, json.dumps(rec.json_action))
  check('every central / top_edge / central_kb swipe rule produced',
        {'central', 'top_edge', 'central_kb'} <= set(r for r in rules if r))
  for name, scr, kind in (('swipe_left', 'CONTACTS', 'scroller'), ('swipe_right', 'SLIDER', 'slider')):
    rec = X.build_action(name, sc=SC[scr], argument=None)
    check(f'{name} on a {kind}: h_region rule, path inside the region, line names it',
          rec.swipe_rule == 'h_region' and SC[scr].scroll['h_region']['bbox'][1] <= rec.swipe[1]
          < SC[scr].scroll['h_region']['bbox'][3] and X.action_line(rec, SC[scr]) ==
          f"{name} on {'the scrolling row' if kind == 'scroller' else 'the slider'}",
          str(rec.swipe))
  # type modes
  e_kb = [c for c in kb.candidates if c.editable][0]
  e3 = [c for c in ed3.candidates if c.editable]
  r1 = X.build_action('type', sc=kb, argument='a', target=e_kb,
                      prev={'q1': 'click', 'target_uid': e_kb.uid, 'target_bbox': list(e_kb.bbox),
                            'executed': True})
  r2 = X.build_action('type', sc=ed3, argument='a', target=e3[0], prev=None)
  r3 = X.build_action('type', sc=kb, argument='a', target=e_kb, prev=None)
  r4 = X.build_action('type', sc=home, argument='a', target=None)
  r5 = X.build_action('type', sc=ed3, argument='a', target=e3[0], type_mode='always_tap')
  check('type modes: cursor / tap_end / tap / cursor_no_field / always_tap',
        [r.type_mode for r in (r1, r2, r3, r4, r5)] == ['cursor', 'tap_end', 'tap', 'cursor_no_field', 'tap']
        and 'x' not in r1.json_action and 'x' not in r4.json_action and r3.json_action['x'] == e_kb.tap[0]
        and r5.json_action['x'] == e3[0].tap[0] and r2.json_action['x'] == max(e3[0].bbox[0] + 1, e3[0].bbox[2] - 12))
  check('type line: target ref for a field, none without',
        X.action_line(r3, kb) == 'type "a" into "Search" (Text field) [empty]'
        and X.action_line(r4, home) == 'type "a"')

  # ---- 2. invalid combinations
  probs = [0.05] * 12
  probs[A.Q1_NAMES.index('type')] = 0.45
  allowed = A.q1_allowed(None, 5, False)
  masked, choice, changed = A.apply_q1_mask(probs, allowed)
  check('mask: type without Argument -> next allowed option', changed and A.Q1_NAMES[choice] == 'click'
        and masked[A.Q1_NAMES.index('type')] == 0.0)
  allowed0 = A.q1_allowed('x', 0, False)
  check('mask: click/long_press masked with 0 candidates (fallback off), kept with fallback on',
        allowed0['click'] == 'no_candidates' and allowed0['long_press'] == 'no_candidates'
        and A.q1_allowed('x', 0, True)['click'] is None)
  check('mask: unknown open_app is NOT masked', A.q1_allowed('wallet', 3, False)['open_app'] is None)
  table = [
      (X.build_action('type', sc=home, argument=None), 'no_argument'),
      (X.build_action('answer', sc=home, argument=None), 'no_argument'),
      (X.build_action('open_app', sc=home, argument=None), 'no_argument'),
      (X.build_action('open_app', sc=home, argument='wallet'), 'unknown_app'),
      (X.build_action('click', sc=SC['ZERO'], argument=None, target=None), 'no_candidates'),
      (X.build_action('long_press', sc=SC['ZERO'], argument=None, target=None), 'no_candidates'),
      (X.build_action('click', sc=home, argument=None, via='fallback_operator',
                      invalid_reason='fallback_unparseable'), 'fallback_unparseable'),
      (X.build_action('click', sc=home, argument=None, invalid_reason='q2_none',
                      next_text='Click the "Tasks" icon.'), 'q2_none'),
      (X.build_action('type', sc=home, argument='hi', invalid_reason='q2_none',
                      next_text='Type hi into the search field.'), 'q2_none'),
  ]
  check('mask off: invalid reasons and no JSONAction',
        all(r.invalid_reason == want and r.json_action is None for r, want in table),
        str([(r.q1, r.invalid_reason) for r, _ in table]))
  check('invalid lines', [X.action_line(r, home) for r, _ in table] == [
      'type "" [not executed: Argument is none]', 'answer "" [not executed: Argument is none]',
      'open_app "" [not executed: Argument is none]',
      'open_app "wallet" [not executed: unknown app name; use a name from the app list]',
      'click [not executed: no element to act on]', 'long_press [not executed: no element to act on]',
      'click [fallback] [not executed: no position found]',
      'none - no listed element matches "Click the \'Tasks\' icon."',
      'none - no listed element matches "Type hi into the search field."'],
        str([X.action_line(r, home) for r, _ in table]))

  # ---- 3. app list
  names = [a.split(':', 1)[0].strip() for a in roles.ALL_APPS]
  check('ALL_APPS names == core.actions.APP_NAMES (20)', names == A.APP_NAMES and len(names) == 20)
  check('every canonical app name resolves to itself', all(A.resolve_app(n) == n for n in names))

  # ---- 4. execute
  env = fw.FakeEnv(screens)
  fw.install_fake_actuation(env)
  env.set_plan('unit', ['HOME', 'HOME'], fail_actuation={0: 'boom'}, fail_display=True)
  rec = X.execute(env, X.build_action('click', sc=home, argument=None, target=c0))
  check('execute: actuation error recorded, not raised', rec.executed is False
        and rec.error == 'RuntimeError: boom' and X.action_line(rec, home).endswith('[failed: RuntimeError]'))
  rec = X.execute(env, X.build_action('answer', sc=home, argument='9'))
  check('execute: answer with failing overlay -> cache set, error recorded',
        env.interaction_cache == '9' and rec.error.startswith('RuntimeError') and X.answer_is_set(env, '9'))
  rec = X.execute(env, X.build_action('open_app', sc=home, argument='wallet'))
  check('execute: refused action never reaches the env', rec.executed is False and
        len(env.actions) == 1)
  rec = X.execute(env, X.build_action('click', sc=home, argument=None, target=c0, invalid_reason='q2_none',
                                      next_text='Click x.'))
  check('execute: q2_none (v4) is a no-op on the device; next_text kept', rec.executed is False
        and len(env.actions) == 1 and rec.next_text == 'Click x.' and rec.json_action is None)

  # ---- 5. recorder
  rdir = os.path.join(OUT, 'rec', 'runner')
  rec_ = RL.AbRecorder(rdir, 'unit')
  rec_.begin_episode('UnitTask', 0, 0, 'UnitTask', 'goal', 10)
  st = rec_.begin_step(0, 'goal')
  state = env._get_state()  # pylint: disable=protected-access
  pix = state.pixels.copy()
  e = rec_.save_state(st, 'before', state, screens['HOME']['forest_dict'], 1.0, 1.5, True, sync_png=True)
  state.pixels[:] = 7
  bad_forest = {'windows': []}
  bad_forest['loop'] = bad_forest            # json.dumps raises "Circular reference detected"
  rec_.save_state(st, 'after', state, bad_forest, 2.0, 2.1, False)
  rec_.end_step(st, None, RuntimeError('unit'))
  rec_.close()
  from PIL import Image
  line = json.loads(open(os.path.join(rdir, 'steps.jsonl')).read().splitlines()[0])
  check('recorder: before PNG = pixels at capture time (sync), sha recorded',
        np.array_equal(np.array(Image.open(e['_abs_screen'])), pix)
        and line['states']['before']['pixels_sha256'] == e['pixels_sha256'])
  check('recorder: failed tree write -> step line names null tree, keeps the intended path',
        line['states']['after']['tree'] is None and line['states']['after']['tree_intended']
        and 'write_error' in line['states']['after'] and rec_.n_errors == 1
        and line['result']['status'] == 'exception' and '_calls' not in line
        and '_abs_screen' not in line['states']['before'])
  check('recorder: after PNG written although its tree failed',
        line['states']['after']['screen'] and os.path.isfile(os.path.join(rdir, line['states']['after']['screen'])))

  # ---- 6. fake engine ordering
  fake = FE.FakeEngineClient({}, allowed_image_root=J)
  sid = fake.open_session({'run': 'u', 'task': 't', 'instance': 0, 'attempt': 0,
                           'episode_dir': 't', 'goal': 'g'})['session_id']
  codes = []
  for fn in (lambda: fake.b(sid, 0, 'Q1', [], False), lambda: fake.commit(sid, 0, 'x'),
             lambda: fake.a(sid, 1, e['_abs_screen']), lambda: fake.a(sid, 0, 'rel.png')):
    try:
      fn()
      codes.append(None)
    except FE.FakeEngineClientError as ex:
      codes.append(ex.code)
  fake.a(sid, 0, e['_abs_screen'])
  fake.commit(sid, 0, 'wait')
  try:
    fake.a(sid, 0, e['_abs_screen'])
    codes.append(None)
  except FE.FakeEngineClientError as ex:
    codes.append(ex.code)
  check('fake engine: ordering / path errors like the engine',
        codes == ['no_pending_delta', 'no_pending_delta', 'bad_step_order', 'path_not_allowed',
                  'bad_step_order'], str(codes))
  print(json.dumps({'passed': sum(RESULTS.values()), 'total': len(RESULTS)}))
  json.dump(RESULTS, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)


if __name__ == '__main__':
  main()
