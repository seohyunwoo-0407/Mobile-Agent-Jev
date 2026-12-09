#!/usr/bin/env python
"""Offline test 4: jev/tools/summarize_baseline.py.

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/baseline/tests/test_summarize.py

1. On the previous baseline's checkpoint (read-only) it must print 81.0 / 115:
   80 full successes + two 0.5 partials, SystemCopyToClipboard errored and excluded.
2. On the output of test_fake_run.py (run that first) it must join steps.jsonl with
   the server-style calls.jsonl.
"""
import sys

sys.dont_write_bytecode = True

import os  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)
from jev.tools import summarize_baseline as sb  # noqa: E402

OLD_CKPT = ('/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828/result/'
            'checkpoint/text_exp1_baseline/run_20261010T192941340311')
FAKE = os.path.join(J, 'checks', 's0', 'out', 'fake', 'results', 'rec')
N = 0


def check(name, cond, detail=''):
  global N
  N += 1
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
  if not cond:
    raise AssertionError(name + ' ' + str(detail))


def main():
  r = sb.main([OLD_CKPT, '--expected', '116', '--no-table'])['results']
  check('old baseline: 81.0 / 115', r['success_sum'] == 81.0 and r['completed'] == 115)
  check('old baseline: 80 full successes + two 0.5 partials',
        r['full_successes'] == 80 and sorted((p['task'], p['value']) for p in r['partials']) ==
        [('MarkorCreateNoteAndSms', 0.5), ('RetroSavePlaylist', 0.5)])
  check('old baseline: one errored task, excluded, cause identified',
        r['errored_excluded'] == 1 and r['errored'][0]['task'] == 'SystemCopyToClipboard'
        and r['errored'][0]['cause'] == 'execute_action_failed' and r['missing_tasks'] == 0)
  check('old baseline: mean steps over completed episodes', abs(r['mean_steps_completed'] - 1377 / 115) < 1e-9,
        f"{r['mean_steps_completed']:.2f}")
  if not os.path.isdir(FAKE):
    print('[SKIP] fake run output not found; run test_fake_run.py first')
  else:
    out = sb.main([FAKE, '--no-table'])
    r, c = out['results'], out['calls']
    check('fake run: 2.5 / 3 with one 0.5 partial and three errored tasks with causes',
          r['success_sum'] == 2.5 and r['completed'] == 3 and r['errored_excluded'] == 3
          and sorted(e['cause'] for e in r['errored']) ==
          ['execute_action_failed', 'manager_no_response', 'reflector_invalid_outcome'])
    check('fake run: per-role call counts over the final attempt of each task',
          c['n_steps'] == 15 and {k: (v['calls'], v['failed_calls']) for k, v in c['roles'].items()} ==
          {'manager': (23, 10), 'operator': (13, 0), 'reflector': (8, 0), 'notetaker': (1, 0)})
    check('fake run: token split per role (2550 vision tokens per image; Reflector has 2 images)',
          c['roles']['reflector']['vision_tokens'] == 8 * 5100
          and c['roles']['operator']['vision_tokens'] == 13 * 2550
          and c['roles']['manager']['vision_tokens'] == 13 * 2550
          and c['calls_matched_to_server_log'] == 35 and len(c['per_step']) == 15)
    check('fake run: per-step rows carry per-role sums',
          c['per_step'][1]['roles']['operator']['calls'] == 1
          and c['per_step'][1]['roles']['operator']['vision_tokens'] == 2550)
  print(f'\nALL {N} CHECKS PASSED')


if __name__ == '__main__':
  main()
