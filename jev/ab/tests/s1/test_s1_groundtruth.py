"""S1 unit tests (contract 9, S1 test 1). Both pythons:  <PY> jev/ab/tests/s1/test_s1_groundtruth.py"""
import sys
sys.dont_write_bytecode = True  # noqa: E402
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import unittest  # noqa: E402

from jev.ab.core import actions, render  # noqa: E402
from jev.ab.core.types import ActionRecord, Candidate, ScreenCandidates  # noqa: E402
from jev.ab.s1 import groundtruth as gt  # noqa: E402
from jev.ab.s1 import items  # noqa: E402
from jev.ab.s1 import metrics  # noqa: E402


def cand(idx, bbox, *, editable=False, label='x', z=(0, 0), window_layer=0, src='text', uid=None):
  l, t, r, b = bbox
  return Candidate(idx=idx, uid=uid or f'1:{idx}', window_id=1, window_kind='app', window_layer=window_layer,
                   unique_id=idx, package='p', class_name='android.widget.Button', etype='Button',
                   bbox=tuple(bbox), tap=((l + r) // 2, (t + b) // 2), tap_moved=False, z=tuple(z),
                   label=label, label_source=src, context='', clickable=True, long_clickable=False,
                   editable=editable, checkable=False, checked=False, selected=False,
                   empty_field=editable, hint='', fixes=[])


def screen(cands, kb=False):
  return ScreenCandidates(candidates=cands, screen_wh=(1080, 2400), keyboard_visible=kb, popup_active=False,
                          popup_modal=None, popup_area_frac=None, app_content=True, top_package='p',
                          scroll={'h_region': None, 'n_h_regions': 0, 'v_can_scroll_up': False,
                                  'webview': False},
                          n_raw=len(cands), dropped={}, windows=[], extractor_version='r4f-v2')


class TestQ1(unittest.TestCase):
  def op(self, **aj):
    return {'called': True, 'well_formed': True, 'action_json': aj,
            'coordinate_1000': aj.get('coordinate'), 'coordinate2_1000': aj.get('coordinate2'),
            'text': aj.get('text'), 'button': aj.get('button')}

  def test_table(self):
    cases = [
        (dict(action='click', coordinate=[1, 2]), ('click', 'ok')),
        (dict(action='long_press', coordinate=[1, 2]), ('long_press', 'ok')),
        (dict(action='type', text='a'), ('type', 'ok')),
        (dict(action='open_app', text='Tasks'), ('open_app', 'ok')),
        (dict(action='answer', text='3'), ('answer', 'ok')),
        (dict(action='wait'), ('wait', 'ok')),
        (dict(action='swipe', coordinate=[500, 800], coordinate2=[500, 200]), ('swipe_up', 'ok')),
        (dict(action='swipe', coordinate=[500, 200], coordinate2=[500, 800]), ('swipe_down', 'ok')),
        (dict(action='swipe', coordinate=[800, 500], coordinate2=[200, 500]), ('swipe_left', 'ok')),
        (dict(action='swipe', coordinate=[200, 500], coordinate2=[800, 510]), ('swipe_right', 'ok')),
        (dict(action='swipe', coordinate=[500, 500], coordinate2=[600, 400]), ('swipe_up', 'ok')),  # |dy|>=|dx|
        (dict(action='swipe', coordinate=[5, 5], coordinate2=[5, 5]), (None, 'unmapped:swipe_zero')),
        (dict(action='swipe', coordinate=[5, 5]), (None, 'excluded:invalid')),
        (dict(action='system_button', button='Back'), ('back', 'ok')),
        (dict(action='system_button', button='home'), ('home', 'ok')),
        (dict(action='system_button', button='Enter'), (None, 'unmapped:enter')),
        (dict(action='system_button', button='Menu'), (None, 'excluded:invalid')),
        (dict(action='terminate', status='success'), (None, 'excluded:terminal')),
        (dict(action='done'), (None, 'excluded:terminal')),
        (dict(action='scroll'), (None, 'excluded:invalid')),
    ]
    for aj, want in cases:
      self.assertEqual(gt.s0_q1(self.op(**aj)), want, aj)
    self.assertEqual(gt.s0_q1({'called': True, 'action_json': None}), (None, 'excluded:invalid'))

  def test_q1_names_match_core(self):
    self.assertEqual(metrics.Q1_NAMES, actions.Q1_NAMES)
    self.assertEqual(set(metrics.Q2_TYPES), set(actions.Q2_TYPES))


class TestQ2(unittest.TestCase):
  def test_hit_test_nested_and_layers(self):
    row = cand(0, (0, 100, 1080, 300), z=(0, 1))
    btn = cand(1, (900, 150, 1000, 250), z=(0, 5))
    popup = cand(2, (0, 0, 1080, 2400), z=(2, 0), window_layer=2)
    sc = screen([row, btn])
    self.assertEqual(gt.q2_ground_truth(sc, 'click', (950, 200), None), (1, [0, 1], 'ok'))
    self.assertEqual(gt.q2_ground_truth(sc, 'click', (100, 200), None), (0, [0], 'ok'))
    self.assertEqual(gt.q2_ground_truth(sc, 'long_press', (100, 900), None), (None, [], 'no_candidate_contains'))
    self.assertEqual(gt.q2_ground_truth(sc, 'click', None, None), (None, [], 'no_point'))
    sc2 = screen([row, btn, popup])
    self.assertEqual(gt.q2_ground_truth(sc2, 'click', (950, 200), None)[0], 2)  # higher window wins
    self.assertEqual(gt.q2_ground_truth(sc, 'swipe_up', None, None), (None, [], 'not_applicable'))
    self.assertEqual(gt.q2_ground_truth(None, 'click', (1, 1), None), (None, [], 'no_tree'))

  def test_type_rules_in_order(self):
    a = cand(0, (0, 100, 1080, 200), editable=True)
    b = cand(1, (0, 400, 1080, 500), editable=True)
    c = cand(2, (0, 600, 1080, 700))
    sc = screen([a, b, c])
    # (1) previous click inside an editable
    self.assertEqual(gt.q2_ground_truth_ex(sc, 'type', None, (50, 450)), (1, [1], 'ok', 'type_prev_click'))
    # (3) previous click outside every editable -> nearest (lenient only)
    self.assertEqual(gt.q2_ground_truth_ex(sc, 'type', None, (50, 650)), (1, [1], 'ok', 'type_nearest'))
    self.assertFalse(gt.scored_strict('type_nearest'))
    # no previous click, two editables -> unresolved
    self.assertEqual(gt.q2_ground_truth_ex(sc, 'type', None, None), (None, [], 'type_unresolved', None))
    # (2) single editable wins over nearest when the previous click is outside it
    sc1 = screen([a, c])
    self.assertEqual(gt.q2_ground_truth_ex(sc1, 'type', None, (50, 650)), (0, [0], 'ok', 'type_single_editable'))
    # no editable at all
    self.assertEqual(gt.q2_ground_truth_ex(screen([c]), 'type', None, (50, 650))[2], 'type_unresolved')

  def test_box_distance(self):
    self.assertEqual(gt.box_point_distance((0, 0, 10, 10), 5, 5), 0.0)
    self.assertEqual(gt.box_point_distance((0, 0, 10, 10), 5, 13), 4.0)


class TestStandinAndHistory(unittest.TestCase):
  def rec(self, aj, desc='Do it.', refl=None, notes=None, plan=None, dev=None, err=None):
    op = {'called': True, 'well_formed': True, 'action_json': aj, 'description': desc,
          'coordinate_1000': aj.get('coordinate'), 'coordinate2_1000': aj.get('coordinate2'),
          'text': aj.get('text'), 'button': aj.get('button')}
    r = {'operator': op, 'manager': {'called': bool(plan), 'parsed': {'plan': plan or ''}},
         'reflector': ({'called': True, 'outcome': refl[0], 'parsed': {'error_description': refl[1]}}
                       if refl else {'called': False}),
         'notetaker': ({'called': True, 'parsed': {'important_notes': notes}} if notes else {'called': False}),
         'device_action': dev, 'executed': ({'action': {}, 'error': err} if dev else None)}
    return r

  def test_standin(self):
    r0 = self.rec({'action': 'click', 'coordinate': [820, 81]}, 'Click on the search icon.', refl=('B', 'x' * 300))
    t0, arg = items.standin_s0(0, r0, None, 'P', None, 'full', False, 'click')
    # v7 field order: Status, Next, Argument, Observation, Plan (no Then: A writes none since v7)
    self.assertEqual(t0, '### Status ###\ncontinue\n### Next ###\nClick on the search icon.\n### Argument ###\n'
                         'none\n### Observation ###\nThe starting screen is shown.\n### Plan ###\nP')
    self.assertIsNone(arg)
    t1, _ = items.standin_s0(1, r0, r0, 'unchanged', 'n1', 'full', True, 'click')
    self.assertIn('Action 1 led to a wrong page: ' + 'x' * 199 + '… Notes: n1', t1)
    self.assertIn('Click on the search icon at (820, 81).', t1)
    rc = self.rec({'action': 'type', 'text': '"Hi"'}, refl=('C', 'nothing'))
    t2, arg2 = items.standin_s0(2, rc, rc, 'unchanged', None, 'full', False, 'type')
    self.assertIn('Action 2 had no effect: nothing', t2)
    self.assertEqual(arg2, 'Hi')
    self.assertIn('### Argument ###\nHi\n', t2)
    ra = self.rec({'action': 'answer', 'text': '3'}, refl=('A', 'None'))
    t3, _ = items.standin_s0(3, ra, ra, 'unchanged', None, 'next_only', False, 'answer')
    self.assertTrue(t3.startswith('### Status ###\ncontinue\n### Next ###\nDo it.'))
    self.assertTrue(t3.endswith('### Observation ###\nunchanged\n### Plan ###\nunchanged'))
    self.assertIn('### Argument ###\nnone', t3)

  def test_history_lines_use_describe_action(self):
    a = cand(0, (0, 100, 1080, 300), label='Save')
    sc = screen([a])
    cases = [
        ('click', 'ok', {'action': 'click', 'coordinate': [500, 83]}, {'action_type': 'click', 'x': 540, 'y': 200}),
        ('long_press', 'ok', {'action': 'long_press', 'coordinate': [500, 900]},
         {'action_type': 'long_press', 'x': 540, 'y': 2160}),
        ('type', 'ok', {'action': 'type', 'text': 'abc'}, {'action_type': 'input_text', 'text': 'abc'}),
        ('swipe_up', 'ok', {'action': 'swipe', 'coordinate': [500, 800], 'coordinate2': [500, 200]},
         {'action_type': 'swipe', 'swipe': [540, 1920, 540, 480]}),
        (None, 'unmapped:enter', {'action': 'system_button', 'button': 'Enter'}, {'action_type': 'keyboard_enter'}),
        ('back', 'ok', {'action': 'system_button', 'button': 'Back'}, {'action_type': 'navigate_back'}),
        ('home', 'ok', {'action': 'system_button', 'button': 'Home'}, {'action_type': 'navigate_home'}),
        ('wait', 'ok', {'action': 'wait'}, {'action_type': 'wait'}),
        ('open_app', 'ok', {'action': 'open_app', 'text': 'Simple Calendar'}, {'action_type': 'open_app'}),
        ('open_app', 'ok', {'action': 'open_app', 'text': 'Wallet'}, {'action_type': 'open_app'}),
        ('answer', 'ok', {'action': 'answer', 'text': 'a "b"'}, {'action_type': 'answer'}),
        (None, 'excluded:invalid', {'action': 'scroll'}, None),
        (None, 'excluded:terminal', {'action': 'done'}, None),
    ]
    want = ['click "Save" (Button)', 'long_press at (500, 900)', 'type "abc" into "Save" (Button)',
            'swipe_up', 'enter', 'back', 'home', 'wait', 'open_app "simple calendar pro"',
            'open_app "Wallet"', 'answer "a \'b\'"', 'none [not executed: invalid output]', 'none']
    for (g, st, aj, dev), w in zip(cases, want):
      r = self.rec(aj, dev=dev)
      ar = items._s0_action_record(r, g, st, sc, (1080, 2400), '1:0' if g == 'type' else None,
                                   render.candidate_ref(a, (1080, 2400)) if g == 'type' else None)
      self.assertEqual(ar.via, 's0')
      self.assertEqual(render.describe_action(ar), w, (g, st, aj))
    # invalid output and failed execution
    bad = {'operator': {'called': True, 'well_formed': False, 'action_json': None}, 'executed': None}
    ar = items._s0_action_record(bad, None, 'excluded:invalid', sc, (1080, 2400), None, None)
    self.assertEqual(render.describe_action(ar), 'none [not executed: invalid output]')
    r = self.rec({'action': 'click', 'coordinate': [500, 83]}, dev={'action_type': 'click', 'x': 540, 'y': 200},
                 err='RuntimeError: boom')
    ar = items._s0_action_record(r, 'click', 'ok', sc, (1080, 2400), None, None)
    self.assertEqual(render.describe_action(ar), 'click "Save" (Button) [failed: RuntimeError]')
    self.assertFalse(ar.executed)
    self.assertIsInstance(ar, ActionRecord)


class TestQuality(unittest.TestCase):
  def test_headline(self):
    self.assertTrue(metrics.headline({'gt_quality': {'reflector_outcome': 'A'}}))
    self.assertFalse(metrics.headline({'gt_quality': {'reflector_outcome': 'B'}}))
    self.assertTrue(metrics.headline({'gt_quality': {'answer_step': True, 'episode_success': True}}))
    self.assertFalse(metrics.headline({'gt_quality': {'answer_step': True, 'episode_success': False}}))


if __name__ == '__main__':
  unittest.main(verbosity=1)
