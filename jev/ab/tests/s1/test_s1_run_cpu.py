"""S1 runner on CPU, no weights (contract 9, S1 test 4 + pipeline checks). Model env only:
  CUDA_VISIBLE_DEVICES= <MPY> jev/ab/tests/s1/test_s1_run_cpu.py

1. --dry-run on --synthetic (tokenizer only): token statistics per branch, every item built.
2. Fake engine backend (deterministic CPU readout) on the fake S0 run, for each history mode:
   outputs exist, decision rows have the contract keys, the engine session log shows contiguous
   stage/commit steps, the committed action lines equal the S0 action lines, and every B request
   carried extractor_version.
Outputs under J/checks/ab/s1/runs/ (scratch).
"""
import sys
sys.dont_write_bytecode = True  # noqa: E402
from pathlib import Path
J = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(J))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import glob  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import unittest  # noqa: E402

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import make_fake_s0  # noqa: E402
from jev.ab.s1 import items, run_s1  # noqa: E402

RUNS = J / 'checks' / 'ab' / 's1' / 'runs'
ROW_KEYS = ['item_id', 'source', 'task', 'episode_dir', 'step', 'top_package', 'n_candidates',
            'keyboard_visible', 'popup_active', 'gt_q1', 'gt_q1_status', 'q1', 'q1_pred', 'q1_pred_masked',
            'q1_correct', 'q1_correct_masked', 'gt_q2_index', 'gt_q2_lenient', 'gt_q2_status', 'gt_q2_rule',
            'gt_quality', 'q2', 'q2_pred', 'q2_correct_strict', 'q2_correct_lenient', 'patterns', 'tokens',
            'call_ids', 'prompt_version', 'extractor_version']
REPORT = {}


def read_jsonl(p):
  with open(p, encoding='utf-8') as f:
    return [json.loads(line) for line in f if line.strip()]


class TestDryRun(unittest.TestCase):
  def test_dry_synthetic(self):
    rc = run_s1.main(['--synthetic', '--run-name', 'cpu_dry_synthetic', '--results-root', str(RUNS),
                      '--dry-run', '--overwrite', '--bootstrap', '50'])
    out = RUNS / 'cpu_dry_synthetic'
    self.assertEqual(rc, 0)
    rows = read_jsonl(out / 'decisions.jsonl')
    n_eval = sum(1 for it in items.items_from_probe() if it.gt_q1_status == 'ok')
    self.assertEqual(len(rows), n_eval)
    for r in rows:
      self.assertTrue(set(ROW_KEYS) <= set(r), set(ROW_KEYS) - set(r))
      self.assertIsNone(r['q1'])
      self.assertGreater(r['tokens']['q1_prompt'], r['tokens']['trunk'])
    import numpy as np
    def st(key):
      v = np.array([r['tokens'][key] for r in rows if r['tokens'].get(key)])
      return {'n': int(len(v)), 'min': int(v.min()), 'median': float(np.median(v)), 'p90': float(np.quantile(v, 0.9)),
              'max': int(v.max())} if len(v) else {'n': 0}
    REPORT['dry_synthetic_tokens'] = {k: st(k) for k in ('trunk', 'q1_prompt', 'q2_prompt', 'q2_forward_total')}
    REPORT['dry_synthetic_grouped_items'] = sum(1 for r in rows if r['tokens'].get('q2_grouped_calls'))
    for name in ('config.json', 'items.jsonl', 'items_summary.json', 'metrics.json', 'metrics.md',
                 'metrics_table.csv', 'errors.jsonl'):
      self.assertTrue((out / name).is_file(), name)


class TestFakeBackend(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.s0 = make_fake_s0.build(make_fake_s0.OUT_DEFAULT)

  def run_mode(self, history):
    name = f'cpu_fake_{history}'
    rc = run_s1.main(['--s0-run', str(self.s0), '--run-name', name, '--results-root', str(RUNS),
                      '--backend', 'fake', '--warmup', 'off', '--history', history, '--overwrite',
                      '--bootstrap', '50'])
    out = RUNS / name
    self.assertEqual(rc, 0, (out / 'errors.jsonl').read_text())
    return out

  def test_history_full(self):
    out = self.run_mode('full')
    rows = read_jsonl(out / 'decisions.jsonl')
    eps = items.episodes_from_s0(str(self.s0))
    evaluable = [it for ep in eps for it in ep.items() if it.gt_q1_status == 'ok']
    self.assertEqual(len(rows), len(evaluable))
    by_id = {r['item_id']: r for r in rows}
    for it in evaluable:
      r = by_id[it.item_id]
      self.assertIsNotNone(r['q1'])
      self.assertEqual(len(r['q1']['probs']), 12)
      self.assertIsNotNone(r['q1']['reversed'])
      if it.gt_q1 in ('click', 'long_press', 'type') and it.gt_q2_status == 'ok':
        self.assertIsNotNone(r['q2'], it.item_id)
        # v4: Q2 offers the none option (as live); the fake backend never picks it
        self.assertTrue(r['q2']['none_offered'] and r['q2_none_offered'], it.item_id)
        self.assertFalse(r['q2_chose_none'])
        self.assertIsNotNone(r['q2']['none_prob'])
        if it.gt_q1 == 'type':
          self.assertEqual(r['q2']['option_list'], 'editable')
          eds = [c['uid'] for c in it.screen['candidates'] if c['editable']]
          if len(eds) > 1:
            self.assertEqual(r['q2']['option_uids'], eds)
      else:
        self.assertIsNone(r['q2'])
    # engine log: every B record carries the extractor version; contiguous commits per session
    calls = read_jsonl(out / 'engine' / 'engine_calls.jsonl')
    b = [c for c in calls if c['agent'] == 'B' and not c.get('warmup')]
    self.assertTrue(b)
    self.assertTrue(all(c['extractor_version'] == 'r4f-v2' for c in b))
    sess_files = sorted(glob.glob(str(out / 'engine' / 'sessions' / '*.jsonl')))
    self.assertEqual(len(sess_files), len([ep for ep in eps if any(it.gt_q1_status == 'ok' for it in ep.items())]))
    lines_by_ep = {ep.episode_dir: [s.action_desc for s in ep.steps] for ep in eps}
    for sf in sess_files:
      ev = read_jsonl(sf)
      op = ev[0]
      self.assertEqual(op['event'], 'open')
      commits = [e for e in ev if e['event'] == 'commit']
      self.assertEqual([e['step'] for e in commits], list(range(len(commits))))
      acts = [s['text'] for e in commits for s in e['segments'] if s['kind'] == 'action']
      want = lines_by_ep[op['meta']['episode_dir']][:len(acts)]
      self.assertEqual(acts, [f'Action {k + 1}: {d}\n\n' for k, d in enumerate(want)])
    # trunk grows: the trunk of each row's Q1 call increases along an episode
    tr = [r['tokens']['trunk'] for r in rows if r['episode_dir'] == 'FakeS1Flow']
    self.assertEqual(tr, sorted(tr))
    m = json.loads((out / 'metrics.json').read_text())
    REPORT['fake_full'] = {'rows': len(rows), 'b_calls': len(b),
                           'q1_all': m['subsets']['all']['q1']['raw'],
                           'q2_all': m['subsets']['all']['q2']['strict']}

  def test_history_actions_only_and_none(self):
    out = self.run_mode('actions_only')
    rows_ao = read_jsonl(out / 'decisions.jsonl')
    out2 = self.run_mode('none')
    rows_n = read_jsonl(out2 / 'decisions.jsonl')
    self.assertEqual(len(rows_ao), len(rows_n))
    # history none: every item is shown as Update 1 on the bare trunk (system + task)
    tr_n = {r['tokens']['trunk'] for r in rows_n if r['episode_dir'] == 'FakeS1Flow'}
    self.assertEqual(len(tr_n), 1)
    ao = {r['item_id']: r['tokens']['trunk'] for r in rows_ao}
    from jev.ab import PROMPT_VERSION
    # (only rows of the current prompt version: an older cpu_fake_full run has a shorter system segment)
    full = {r['item_id']: r['tokens']['trunk'] for r in read_jsonl(RUNS / 'cpu_fake_full' / 'decisions.jsonl')
            if r.get('prompt_version') == PROMPT_VERSION} \
        if (RUNS / 'cpu_fake_full' / 'decisions.jsonl').is_file() else {}
    for k, v in ao.items():
      if k in full and k.endswith('step000') is False:
        self.assertLess(v, full[k])     # stand-in deltas of earlier steps are absent
    REPORT['fake_actions_only_rows'] = len(rows_ao)
    REPORT['fake_none_rows'] = len(rows_n)


def tearDownModule():
  RUNS.mkdir(parents=True, exist_ok=True)
  (RUNS / 'cpu_test_report.json').write_text(json.dumps(REPORT, indent=1))
  print(json.dumps(REPORT, indent=1))


if __name__ == '__main__':
  unittest.main(verbosity=1)
