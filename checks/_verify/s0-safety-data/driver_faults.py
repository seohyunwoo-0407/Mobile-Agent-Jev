#!/usr/bin/env python
"""main_driver.py (real run_baseline.main with FakeEnv) plus fault injection in J's OWN
recording code, to check that a recording failure never changes the episode outcome.

FAULTS (comma list, env):
  rec_on_state      Recorder.on_state raises on its 2nd call
  rec_write_state   Recorder._write_state raises on its 3rd call (writer thread)
  rec_call_end      Recorder.call_end raises on its 4th call
  rec_fill_step     Recorder._fill_step raises on its 2nd call
  eplog_end_oserror EpisodeLog._append raises OSError on the 1st 'end' event (simulated NFS/disk error)
  eplog_begin_oserror EpisodeLog._append raises OSError on the 2nd 'begin' event
"""
import os
import sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main_driver  # noqa: E402  (patches run_baseline.make_env / prepare_process)
from jev.baseline import run_baseline  # noqa: E402

FAULTS = set(filter(None, os.environ.get('FAULTS', '').split(',')))
_prev_prepare = run_baseline.prepare_process


def _nth(fn, n, exc):
  count = {'n': 0}

  def wrapped(*a, **k):
    count['n'] += 1
    if count['n'] == n:
      raise exc
    return fn(*a, **k)
  wrapped.__name__ = fn.__name__
  return wrapped


def prepare(paths):
  info = _prev_prepare(paths)
  from jev.baseline import recorder, hooks
  R = recorder.Recorder
  if 'rec_on_state' in FAULTS:
    R.on_state = _nth(R.on_state, 2, RuntimeError('injected on_state failure'))
  if 'rec_write_state' in FAULTS:
    R._write_state = _nth(R._write_state, 3, RuntimeError('injected _write_state failure'))
  if 'rec_call_end' in FAULTS:
    R.call_end = _nth(R.call_end, 4, RuntimeError('injected call_end failure'))
  if 'rec_fill_step' in FAULTS:
    R._fill_step = _nth(R._fill_step, 2, RuntimeError('injected _fill_step failure'))
  E = hooks.EpisodeLog
  orig_append = E._append
  st = {'end': 0, 'begin': 0}

  def append(self, path, obj):
    ev = obj.get('event')
    if ev in st:
      st[ev] += 1
      if 'eplog_end_oserror' in FAULTS and ev == 'end' and st['end'] == 1:
        raise OSError(5, 'injected Input/output error (episodes.jsonl)')
      if 'eplog_begin_oserror' in FAULTS and ev == 'begin' and st['begin'] == 2:
        raise OSError(5, 'injected Input/output error (episodes.jsonl)')
    return orig_append(self, path, obj)
  E._append = append
  return info


run_baseline.prepare_process = prepare
if __name__ == '__main__':
  sys.exit(run_baseline.main(sys.argv[1:]))
