"""S1 metrics on synthetic decisions (contract 9, S1 test 3).  <PY> jev/ab/tests/s1/test_s1_metrics.py

ECE / temperature equal to so1/calibration.py (imported by path, read only), reliability bins,
reversal agreement, position bias, bootstrap determinism with a fixed seed, report rendering.
"""
import sys
sys.dont_write_bytecode = True  # noqa: E402
from pathlib import Path
J = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(J))

import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import unittest  # noqa: E402

from jev.ab.s1 import metrics, report  # noqa: E402

sys.path.insert(0, str(J / 'third_party' / 'open-alternative-jev'))
from so1 import calibration as so1cal  # noqa: E402


def rand_probs(rng, n, sharp):
  s = [rng.gauss(0, sharp) for _ in range(n)]
  m = max(s)
  e = [math.exp(v - m) for v in s]
  z = sum(e)
  return [v / z for v in e]


def make_rows(seed=1, n_ep=12, per_ep=8):
  rng = random.Random(seed)
  rows = []
  for e in range(n_ep):
    for k in range(per_ep):
      gt_q1 = rng.choice(metrics.Q1_NAMES)
      p1 = rand_probs(rng, 12, 3.0)
      c1 = max(range(12), key=p1.__getitem__)
      pm = rand_probs(rng, 12, 3.0)
      q1 = {'question': 'Q1', 'n_options': 12, 'option_names': metrics.Q1_NAMES, 'probs': p1,
            'choice_index': c1, 'confidence': p1[c1], 'confidence_joint': p1[c1], 'margin': 0.1,
            'label_mass': 0.95 - 0.1 * rng.random(), 'label_mass_min': 0.9 - 0.1 * rng.random(),
            'top_nonlabel': {'id': 1, 'text': 'The', 'prob': 0.01}, 'grouped': False,
            'reversed': {'call_id': 'x', 'probs_mapped': pm, 'choice_index': max(range(12), key=pm.__getitem__),
                         'agree': max(range(12), key=pm.__getitem__) == c1},
            'skipped_reason': None}
    # make about half of Q1 correct
      if rng.random() < 0.5:
        gt_q1 = metrics.Q1_NAMES[c1]
      row = {'item_id': f'e{e}/s{k}', 'source': 's0', 'run': 'r', 'episode_dir': f'E{e}', 'task': f'T{e}',
             'step': k, 'top_package': f'pkg{e % 3}', 'n_candidates': 0,
             'gt_q1': gt_q1, 'gt_q1_status': 'ok', 'q1': q1, 'q1_pred': metrics.Q1_NAMES[c1],
             'q1_pred_masked': metrics.Q1_NAMES[c1], 'q1_correct': metrics.Q1_NAMES[c1] == gt_q1,
             'q1_correct_masked': metrics.Q1_NAMES[c1] == gt_q1,
             'gt_quality': {'reflector_outcome': 'A' if k % 4 else 'B', 'answer_step': False,
                            'episode_success': e % 2 == 0},
             'gt_q2_status': 'not_applicable', 'gt_q2_rule': None, 'q2': None,
             'patterns': {'gt_label_source': 'text', 'gt_label_duplicate': False, 'n_gt_26': False,
                          'keyboard': False, 'popup': False, 'grouped': None},
             'swipe': None, 'gt_dropped_by': None}
      if gt_q1 in ('click', 'long_press', 'type'):
        n = rng.randint(2, 30)
        p2 = rand_probs(rng, n, 2.5)
        c2 = max(range(n), key=p2.__getitem__)
        g = c2 if rng.random() < 0.6 else rng.randrange(n)
        uids = [f'1:{i}' for i in range(n)]
        pm2 = rand_probs(rng, n, 2.5)
        row.update(gt_q2_status='ok', gt_q2_rule='hit_test', gt_q2_index=g, gt_q2_uid=uids[g],
                   gt_q2_lenient=[g], n_candidates=n,
                   q2={'question': 'Q2', 'n_options': n, 'option_uids': uids, 'probs': p2, 'choice_index': c2,
                       'confidence': p2[c2], 'confidence_joint': p2[c2], 'margin': 0.1,
                       'label_mass': 0.97, 'label_mass_min': 0.97, 'top_nonlabel': None,
                       'grouped': n > 26, 'reversed': ({'skipped': 'grouped'} if n > 26 else
                                                       {'call_id': 'y', 'probs_mapped': pm2,
                                                        'choice_index': max(range(n), key=pm2.__getitem__),
                                                        'agree': max(range(n), key=pm2.__getitem__) == c2}),
                       'skipped_reason': None},
                   q2_pred=c2, q2_correct_strict=c2 == g, q2_correct_lenient=c2 == g,
                   q2_nesting=False)
        row['patterns'].update(grouped=n > 26, n_gt_26=n > 26)
      rows.append(row)
  return rows


class TestCalibration(unittest.TestCase):
  def test_ece_equals_so1(self):
    rng = random.Random(0)
    for trial in range(5):
      n = 200
      k = rng.randint(2, 15)
      probs = [rand_probs(rng, k, 2.0) for _ in range(n)]
      ys = [rng.randrange(k) for _ in range(n)]
      self.assertAlmostEqual(metrics.ece_from_probs(probs, ys), so1cal.expected_calibration_error(probs, ys),
                             places=12)
      self.assertAlmostEqual(metrics.nll(probs, ys), so1cal.negative_log_likelihood(probs, ys), places=12)
      t_ours = metrics.fit_temperature(probs, ys)
      t_so1 = so1cal.TemperatureScaler().fit(probs, ys).temperature
      self.assertEqual(t_ours, t_so1)
      s_ours, ts_ours = metrics.cross_fit_temperature(probs, ys, 2)
      s_so1, ts_so1 = so1cal.cross_fit_temperature(probs, ys, 2)
      self.assertEqual(ts_ours, ts_so1)
      for a, b in zip(s_ours, s_so1):
        for x, y in zip(a, b):
          self.assertAlmostEqual(x, y, places=12)

  def test_reliability_bins(self):
    conf = [0.05, 0.15, 0.95, 0.95, 1.0]
    hit = [False, True, True, False, True]
    bins = metrics.reliability(conf, hit)
    self.assertEqual([b['n'] for b in bins], [1, 1, 0, 0, 0, 0, 0, 0, 0, 3])
    self.assertAlmostEqual(bins[9]['accuracy'], 2 / 3, places=5)
    self.assertAlmostEqual(metrics.ece(conf, hit), (0.05 + 0.85 + 3 * abs((0.95 + 0.95 + 1.0) / 3 - 2 / 3)) / 5)


class TestCompute(unittest.TestCase):
  def test_compute_and_determinism(self):
    rows = make_rows()
    m1 = metrics.compute(rows, n_boot=300, seed=7)
    m2 = metrics.compute(rows, n_boot=300, seed=7)
    self.assertEqual(json.dumps(m1, sort_keys=True), json.dumps(m2, sort_keys=True))
    m3 = metrics.compute(rows, n_boot=300, seed=8)
    a = m1['subsets']['all']
    self.assertNotEqual(a['q1']['raw']['ci95'], m3['subsets']['all']['q1']['raw']['ci95'])
    # accuracy and reversal agreement equal direct counts
    q1 = [r for r in rows]
    self.assertEqual(a['q1']['raw']['n'], len(q1))
    self.assertEqual(a['q1']['raw']['correct'], sum(r['q1_correct'] for r in q1))
    agree = [r['q1']['reversed']['agree'] for r in q1]
    self.assertAlmostEqual(a['order']['Q1']['agreement'], sum(agree) / len(agree), places=5)
    q2 = [r for r in rows if r['q2']]
    rev2 = [r['q2']['reversed']['agree'] for r in q2 if 'agree' in r['q2']['reversed']]
    self.assertEqual(a['order']['Q2']['n_reversed'], len(rev2))
    self.assertEqual(a['order']['Q2']['skipped'].get('grouped', 0), sum(1 for r in q2 if r['q2']['grouped']))
    self.assertEqual(a['q2']['strict']['correct'], sum(r['q2_correct_strict'] for r in q2))
    # headline subset = reflector A rows
    self.assertEqual(m1['subsets']['headline']['n_rows'], sum(1 for r in rows if r['step'] % 4))
    # position bias numbers
    pb = a['position_bias_q2']
    self.assertEqual(sum(pb['chosen_deciles']), pb['n'])
    # calibration on Q1 = so1 ECE on the same vectors (all single pass)
    probs = [r['q1']['probs'] for r in q1]
    ys = [metrics.Q1_NAMES.index(r['gt_q1']) for r in q1]
    self.assertAlmostEqual(a['calibration']['Q1']['ece'], so1cal.expected_calibration_error(probs, ys), places=5)
    lo, hi = a['q1']['raw']['ci95']
    self.assertLessEqual(lo, a['q1']['raw']['acc'])
    self.assertGreaterEqual(hi, a['q1']['raw']['acc'])
    md = report.render_md({**m1, 'config': {'args': {'run_name': 'synthetic_rows'}}, 'items_summary': {}})
    self.assertIn('| headline |', md)
    self.assertIn('Caveat', md)

  def test_q2_skipped_apart(self):
    """Review fix: single-option skips are not in the headline Q2 strict / lenient accuracy."""
    def row(i, n, skipped, ok):
      q2 = {'n_options': n, 'probs': [1.0] if n == 1 else [0.6, 0.4], 'choice_index': 0, 'confidence': 1.0,
            'confidence_joint': 1.0, 'margin': 1.0, 'label_mass': None if skipped else 0.95,
            'label_mass_min': None if skipped else 0.95, 'top_nonlabel': None, 'grouped': False, 'groups': [],
            'playoff': None, 'reversed': None, 'call_ids': [], 'skipped_reason': skipped, 'option_uids': ['u']}
      return {'item_id': f'x{i}', 'episode_dir': f'e{i % 2}', 'task': 't', 'step': i, 'gt_q1': 'type',
              'gt_q1_status': 'ok', 'q1': None, 'gt_q2_status': 'ok', 'gt_q2_index': 0,
              'gt_q2_rule': 'type_single_editable' if skipped else 'hit_test', 'gt_quality': {},
              'q2': q2, 'q2_correct_strict': ok, 'q2_correct_lenient': ok, 'patterns': {}, 'n_candidates': n}
    rows = [row(0, 1, 'single_option', True), row(1, 1, 'single_option', True), row(2, 2, None, False),
            row(3, 2, None, True)]
    m = metrics.compute(rows, n_boot=50, seed=0)
    q2 = m['subsets']['all']['q2']
    self.assertEqual((q2['strict']['n'], q2['strict']['correct']), (2, 1))
    self.assertEqual((q2['lenient']['n'], q2['lenient']['correct']), (2, 1))
    self.assertEqual(q2['skipped']['n'], 2)
    self.assertEqual(q2['skipped']['by_reason'], {'single_option': 2})
    self.assertEqual((q2['strict_incl_skipped']['n'], q2['strict_incl_skipped']['correct']), (4, 3))
    md = report.render_md({**m, 'config': {'args': {'run_name': 'x', 'argument_mode': 'description'}},
                           'items_summary': {}})
    self.assertIn('model-decided', md)
    self.assertIn('Argument mode "description"', md)

  def test_q2_none_option(self):
    """v4: the none option. GT is never none: a none choice is a strict error, counted apart, and the
    best candidate ignoring none is scored too; a single candidate + none is a model decision."""
    def row(i, n, chose_none, best_ok, rev=None):
      probs = [0.2] + [0.0] * (n - 1) if chose_none else [0.7] + [0.1 / max(n - 1, 1)] * (n - 1)
      q2 = {'n_options': n, 'probs': probs, 'choice_index': -1 if chose_none else 0,
            'confidence': 0.8 if chose_none else 0.7, 'confidence_joint': 0.8 if chose_none else 0.7,
            'margin': 0.5, 'label_mass': 0.95, 'label_mass_min': 0.95, 'top_nonlabel': None, 'grouped': False,
            'groups': [], 'playoff': None, 'reversed': rev, 'call_ids': ['c'], 'skipped_reason': None,
            'option_uids': [f'u{j}' for j in range(n)], 'none_offered': True,
            'none_prob': 0.8 if chose_none else 0.2, 'chose_none': chose_none, 'best_index': 0}
      ok = (not chose_none) and best_ok
      return {'item_id': f'n{i}', 'episode_dir': f'e{i % 2}', 'task': 't', 'step': i, 'gt_q1': 'click',
              'gt_q1_status': 'ok', 'q1': None, 'gt_q2_status': 'ok', 'gt_q2_index': 0 if best_ok else 1,
              'gt_q2_uid': 'u0' if best_ok else 'u1', 'gt_q2_rule': 'hit_test', 'gt_quality': {},
              'q2': q2, 'q2_correct_strict': ok, 'q2_correct_lenient': ok, 'q2_chose_none': chose_none,
              'q2_correct_strict_ignoring_none': best_ok, 'patterns': {}, 'n_candidates': n}
    rev = {'call_id': 'r', 'probs_mapped': [0.2, 0.0, 0.0], 'choice_index': -1, 'agree': True, 'none_prob': 0.8}
    rows = [row(0, 3, True, True, rev), row(1, 3, False, True), row(2, 1, False, True), row(3, 3, True, False)]
    m = metrics.compute(rows, n_boot=50, seed=0)
    q2 = m['subsets']['all']['q2']
    self.assertEqual((q2['strict']['n'], q2['strict']['correct']), (4, 2))
    self.assertEqual(q2['skipped']['n'], 0)      # n=1 + none is a model decision
    no = q2['none_option']
    self.assertEqual((no['n_offered'], no['n_chose_none'], no['share_chose_none']), (4, 2, 0.5))
    self.assertEqual((no['strict_ignoring_none']['n'], no['strict_ignoring_none']['correct']), (4, 3))
    cal = m['subsets']['all']['calibration']['Q2']
    self.assertEqual(cal['n'], 4)                # none choices are scored (confidence 0.8, wrong)
    pb = m['subsets']['all']['position_bias_q2']
    self.assertEqual(pb['n_chose_none_excluded'], 2)
    self.assertEqual(m['subsets']['all']['q2_errors']['primary_first_match'].get('chose_none'), 2)
    md = report.render_md({**m, 'config': {'args': {'run_name': 'x', 'argument_mode': 'gt', 'q2_none': True}},
                           'items_summary': {}})
    self.assertIn('Q2 none option (v4)', md)
    self.assertIn('Argument mode "gt" (default, v4)', md)

  def test_bootstrap_cluster(self):
    ci = metrics.bootstrap_ci([1, 1, 1, 0, 0, 0], ['a', 'a', 'a', 'b', 'b', 'b'], 500, 0)
    self.assertEqual(len(ci), 2)
    self.assertLessEqual(ci[0], 0.0 + 1e-9)
    self.assertGreaterEqual(ci[1], 1.0 - 1e-9)
    self.assertEqual(metrics.bootstrap_ci([1, 0], ['a', 'b'], 100, 3), metrics.bootstrap_ci([1, 0], ['a', 'b'], 100, 3))


if __name__ == '__main__':
  unittest.main(verbosity=1)
