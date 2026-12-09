"""S1 items / ground truth on record sets (contract 9, S1 test 2). Both pythons:
  <PY> jev/ab/tests/s1/test_s1_items.py

1. Fake S0 run dir (built from probe states by make_fake_s0.py) -> every step's expected status.
2. Real S0 smoke run (J/results/baseline/smoke, S0 workflow, read only) if it exists -> counts.
3. Other S0 record sets written by the S0 workflow's own tests (read only), if present.
4. Synthetic probe set -> counts and click-point-in-candidate hit rate.
Writes J/checks/ab/s1/items_check_<python>.json.
"""
import sys
sys.dont_write_bytecode = True  # noqa: E402
from pathlib import Path
J = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(J))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json  # noqa: E402
import os  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

import make_fake_s0  # noqa: E402
from jev.ab.s1 import items  # noqa: E402

OUT = J / 'checks' / 'ab' / 's1'
REPORT = {}


class TestFakeS0(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.run_dir = make_fake_s0.build(make_fake_s0.OUT_DEFAULT)   # J/checks/ab/s1/fake_s0 (contract 9)
    cls.eps = items.episodes_from_s0(str(cls.run_dir))

  def test_expected_statuses(self):
    ep = self.eps[0]
    self.assertEqual(ep.episode_dir, 'FakeS1Flow')
    self.assertTrue(ep.episode_success)
    self.assertEqual([s.step for s in ep.steps], list(range(len(make_fake_s0.FLOW))))
    for st in ep.steps:
      skip, q1s, q2s, rule, line = make_fake_s0.EXPECTED[st.step]
      self.assertEqual(st.skip_reason, skip, st.step)
      self.assertTrue(st.action_desc.startswith(line), (st.step, st.action_desc, line))
      if skip is None:
        it = st.item
        self.assertEqual(it.gt_q1_status, q1s, st.step)
        if q2s is not None:
          self.assertEqual(it.gt_q2_status, q2s, st.step)
        self.assertEqual(it.gt_q2_rule, rule, st.step)
        if st.step in make_fake_s0.EXPECTED_Q1:
          self.assertEqual(it.gt_q1, make_fake_s0.EXPECTED_Q1[st.step])
        # history = all earlier steps, lines identical to the episode's action lines
        self.assertEqual([h.action_desc for h in it.history], [s.action_desc for s in ep.steps[:st.step]])
        self.assertEqual(it.item_id, f's0:fake_s0/FakeS1Flow/step{st.step:03d}')
      else:
        self.assertIsNone(st.item)
    it = ep.steps[9].item
    self.assertEqual(it.meta['swipe']['rule'], 'h_region')
    self.assertTrue(it.meta['swipe']['s0_start_in_region'])
    self.assertEqual(ep.steps[2].item.gt_quality['reflector_outcome'], 'C')
    self.assertTrue(ep.steps[18].item.gt_quality['answer_step'])
    # failed and errored episodes
    self.assertIs(self.eps[1].episode_success, False)
    self.assertIsNone(self.eps[2].episode_success)
    self.assertEqual(self.eps[1].steps[1].item.gt_q1_status, 'excluded:terminal')
    # round trip
    d = json.loads(json.dumps(ep.steps[2].item.to_dict()))
    it2 = items.EvalItem.from_dict(d)
    self.assertEqual(it2.to_dict(), ep.steps[2].item.to_dict())
    self.assertEqual(len(it2.screen_candidates().candidates), it2.meta['n_candidates'])
    s = items.summarize_items(self.eps)
    REPORT['fake_s0'] = s
    self.assertEqual(s['gt_q2_rule'], {'hit_test': 4, 'type_prev_click': 1, 'type_single_editable': 1,
                                       'type_nearest': 1})

  def test_history_modes(self):
    e_none = items.episodes_from_s0(str(self.run_dir), history='none')
    self.assertEqual(e_none[0].steps[5].item.history, [])
    e_ao = items.episodes_from_s0(str(self.run_dir), history='actions_only')
    self.assertTrue(all(h.delta_text == '' for h in e_ao[0].steps[5].item.history))
    e_nc = items.episodes_from_s0(str(self.run_dir), next_coord=True)
    self.assertIn('Click the Categories field at (500, 468).', e_nc[0].steps[1].delta_text)

  def test_argument_modes(self):
    """Review fix: 'gt' gives Argument none exactly on non-argument items; 'description' fills them
    with the Operator Description (as live A did), argument items are unchanged."""
    e_gt = items.episodes_from_s0(str(self.run_dir))
    e_d = items.episodes_from_s0(str(self.run_dir), argument_mode='description')
    n_non_arg = 0
    for eg, ed in zip(e_gt, e_d):
      for sg, sd in zip(eg.steps, ed.steps):
        if sg.item is None:
          continue
        if sg.item.gt_q1 in ('type', 'open_app', 'answer'):
          self.assertEqual(sg.item.argument, sd.item.argument)
          self.assertEqual(sg.delta_text, sd.delta_text)
        else:
          self.assertIsNone(sg.item.argument)
          desc = ' '.join((sd.item.meta.get('operator_description') or '').split())
          if desc:
            n_non_arg += 1
            self.assertIsNotNone(sd.item.argument)
            self.assertTrue(desc.startswith(sd.item.argument.rstrip('…')))
            self.assertIn('### Argument ###\n' + sd.item.argument + '\n### Observation ###', sd.delta_text)
    self.assertGreater(n_non_arg, 3)
    with self.assertRaises(ValueError):
      items.episodes_from_s0(str(self.run_dir), argument_mode='bogus')


class TestRecordSets(unittest.TestCase):
  def test_s0_sets(self):
    sets = {'smoke': J / 'results' / 'baseline' / 'smoke',
            's0_fake_rec': J / 'checks' / 's0' / 'out' / 'fake' / 'results' / 'rec',
            's0_F2_fixed': J / 'checks' / 's0' / 'out' / 'F2_fixed'}
    for name, d in sets.items():
      if not (d / 'runner' / 'steps.jsonl').is_file():
        REPORT[name] = 'skipped: not present'
        continue
      eps = items.episodes_from_s0(str(d))
      s = items.summarize_items(eps)
      REPORT[name] = s
      self.assertEqual(s['n_steps'], sum(len(e.steps) for e in eps))
    sm = REPORT.get('smoke')
    if isinstance(sm, dict):
      # the 8 smoke clicks all land in an r4f-v2 candidate (contract 3.2 / critic numbers)
      self.assertEqual(sm['click_point_in_candidate']['hit'], sm['click_point_in_candidate']['n'])

  def test_probe(self):
    eps = items.episodes_from_probe()
    s = items.summarize_items(eps)
    REPORT['probe'] = s
    self.assertEqual(s['n_items'], 228)            # 174 click + 34 open_app + 20 back
    self.assertEqual(s['gt_q2_rule'].get('hit_test'), 166)


def tearDownModule():
  OUT.mkdir(parents=True, exist_ok=True)
  tag = f'py{sys.version_info.major}{sys.version_info.minor}'
  (OUT / f'items_check_{tag}.json').write_text(json.dumps(REPORT, indent=1, ensure_ascii=False))
  for k, v in REPORT.items():
    if isinstance(v, dict):
      print(f"[{k}] items={v['n_items']} steps={v['n_steps']} q2={v['gt_q2_status']} rules={v['gt_q2_rule']} "
            f"click_in_candidate={v['click_point_in_candidate']} dropped={v['gt_dropped_by']} "
            f"skipped={v['skipped']}")
    else:
      print(f'[{k}] {v}')


if __name__ == '__main__':
  unittest.main(verbosity=1)
