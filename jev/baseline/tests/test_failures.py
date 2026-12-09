#!/usr/bin/env python
"""Offline test 6 (review fixes): refusals before the device is touched, episode-log and
recorder write failures, unseeded-task bookkeeping.  No emulator, no model, no real adb.

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/baseline/tests/test_failures.py

Order matters: part 1 runs run_baseline.main() up to make_env (stubbed) and therefore does the
process setup (private TMPDIR, upstream pin) itself; the later parts reuse that process.
Scratch output: J/checks/s0/out/failures/.
"""
import sys

sys.dont_write_bytecode = True

import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import contextlib  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 's0', 'out', 'failures')
RESULTS = {}


def check(name, cond, detail=''):
  RESULTS[name] = bool(cond)
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
  if not cond:
    raise AssertionError(name + ' ' + str(detail))


class _MakeEnvReached(Exception):
  pass


def part1_main_refusals():
  from jev.baseline import run_baseline

  events = []

  def fake_make_env(args):
    events.append(('make_env', args.console_port))
    raise _MakeEnvReached()

  run_baseline.make_env = fake_make_env
  run_dir = os.path.join(OUT, 'run')
  runner = os.path.join(run_dir, 'runner')
  runtime = os.path.join(run_dir, 'runtime')
  os.makedirs(runner, exist_ok=True)
  os.makedirs(runtime, exist_ok=True)
  argv = ['--run-dir', run_dir, '--run-name', 'x', '--base-url', 'http://127.0.0.1:9/v1',
          '--console-port', '5590', '--grpc-port', '8590', '--tasks', 'ContactsAddContact']

  def run_main(extra=()):
    try:
      run_baseline.main(argv + list(extra))
      return 'returned'
    except _MakeEnvReached:
      return 'make_env'
    except SystemExit as e:
      return f'SystemExit: {e}'

  # (a) a live runner holds runner.pid -> refused before make_env (review finding 2)
  other = subprocess.Popen(['sleep', '60'])
  pidf = os.path.join(runner, 'runner.pid')
  open(pidf, 'w').write(str(other.pid))
  r = run_main()
  other.terminate()
  other.wait()
  check('live runner.pid: refused before make_env', r.startswith('SystemExit: another runner')
        and not events, r)
  check('the other runner\'s pid file is left as it was', open(pidf).read() == str(other.pid))
  os.remove(pidf)

  # (b) no emulator pid file for this run dir -> refused before make_env (finding 5)
  r = run_main()
  check('no runtime/emulator-<P>.pid: refused before make_env', 'was not started for this run dir'
        in r and not events, r)
  check('our runner.pid is released after a refusal', not os.path.exists(pidf))

  # (c) pid file naming a process of another user (pid 1)
  epidf = os.path.join(runtime, 'emulator-5590.pid')
  open(epidf, 'w').write('1')
  r = run_main()
  check('emulator pid owned by another user: refused', 'belongs to uid' in r and not events, r)

  # (d) our process, but without -port 5590 -grpc 8590 in its command line
  p = subprocess.Popen(['sleep', '60'])
  open(epidf, 'w').write(str(p.pid))
  r = run_main()
  p.terminate()
  p.wait()
  check('our process without -port/-grpc of this run: refused', 'is not an emulator with' in r
        and not events, r)

  # (e) a process that looks like our emulator (argv as start_emulator.sh launches it)
  fake = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', '-avd', 'X',
                           '-port', '5590', '-grpc', '8590', '-no-snapshot'])
  open(epidf, 'w').write(str(fake.pid))
  r = run_main()  # the real prepare_process (TMPDIR, upstream pin) runs here, once
  check('emulator started for this run dir (pid, owner, -port, -grpc): make_env reached',
        r == 'make_env' and events == [('make_env', 5590)], r)
  check('runner.pid released after the run ended (here: make_env raised)', not os.path.exists(pidf))
  events.clear()
  run_baseline.prepare_process = lambda paths: {}  # android_world is imported now
  # (f) --i-own-this-emulator skips the check
  open(epidf, 'w').write('1')
  r = run_main(['--i-own-this-emulator'])
  check('--i-own-this-emulator skips the ownership check', r == 'make_env', r)
  fake.terminate()
  fake.wait()


class _Task:
  complexity = 1

  def __init__(self, name, seed=1):
    self.name = name
    self.params = {'seed': seed}
    self.goal = f'goal of {name}'


class _Agent:
  def __init__(self):
    self.task_name = {}


def part2_episode_log_failures():
  from android_world import suite_utils
  from jev.baseline import hooks

  d = os.path.join(OUT, 'eplog')
  os.makedirs(d, exist_ok=True)
  calls = []

  def fake_run_task(task, run_episode, env, demo_mode):
    calls.append(task.name)
    run_episode(task)
    return {'goal': task.goal, 'is_successful': 1.0, 'episode_length': 3, 'run_time': 0.1,
            'exception_info': None}

  saved = suite_utils._run_task  # pylint: disable=protected-access
  suite_utils._run_task = fake_run_task  # pylint: disable=protected-access
  try:
    log = hooks.EpisodeLog(d, 'run')
    orig_append = log._append  # pylint: disable=protected-access
    n = {'begin': 0, 'end': 0}

    def failing_append(path, obj):
      ev = obj.get('event')
      if ev in n:
        n[ev] += 1
        if (ev == 'end' and n['end'] == 1) or (ev == 'begin' and n['begin'] == 2):
          raise OSError(5, 'injected Input/output error')
      return orig_append(path, obj)

    log._append = failing_append  # pylint: disable=protected-access
    names = ['A', 'RetroPlayingQueue', 'RetroPlaylistDuration', 'Z']
    restore = hooks.install_task_hooks(_Agent(), log, None, all_names=names,
                                       unseeded=['RetroPlaylistDuration'])
    err = io.StringIO()
    results = []
    with contextlib.redirect_stderr(err):
      for t in names:
        results.append(suite_utils._run_task(_Task(t), lambda task: None, None, False))  # pylint: disable=protected-access
    restore()
    check('episode-log write errors (end of task 1, begin of task 2) do not stop the suite',
          calls == names and all(r['is_successful'] == 1.0 for r in results), calls)
    check('both failures counted and logged with the task', log.n_write_errors == 2 and
          [json.loads(x)['task'] for x in open(log.write_errors_path)] == ['A', 'RetroPlayingQueue'])
    evs = [json.loads(x) for x in open(log.episodes_path)]
    check('remaining events written: 3 begin + 3 end',
          [(e['event'], e['task']) for e in evs] ==
          [('begin', 'A'), ('end', 'RetroPlayingQueue'), ('begin', 'RetroPlaylistDuration'),
           ('end', 'RetroPlaylistDuration'), ('begin', 'Z'), ('end', 'Z')], str([(e['event'], e['task']) for e in evs]))
    b = {e['task']: e for e in evs if e['event'] == 'begin'}
    check('begin events carry random_state_sha256 and the previous task',
          all(len(e['random_state_sha256']) == 16 for e in b.values())
          and b['RetroPlaylistDuration']['prev_task_in_process'] == 'RetroPlayingQueue')
    check('unseeded task directly after its predecessor: predecessor_ok, no warning',
          b['RetroPlaylistDuration']['predecessor_ok'] is True
          and b['RetroPlaylistDuration']['reseeds_random'] is False
          and 'does not reseed' not in err.getvalue())
    e = [x for x in evs if x['event'] == 'end' and x['task'] == 'Z'][0]
    check('end events carry random_state_after_init_sha256', len(e['random_state_after_init_sha256']) == 16)

    # resume-like: the unseeded task runs first in the process
    log2 = hooks.EpisodeLog(os.path.join(OUT, 'eplog2'), 'run')
    restore = hooks.install_task_hooks(_Agent(), log2, None, all_names=names,
                                       unseeded=['RetroPlaylistDuration'])
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
      suite_utils._run_task(_Task('RetroPlaylistDuration'), lambda task: None, None, False)  # pylint: disable=protected-access
    restore()
    ev = json.loads(open(log2.episodes_path).readline())
    check('unseeded task without its predecessor: predecessor_ok False and a warning',
          ev['predecessor_ok'] is False and ev['full_run_predecessor'] == 'RetroPlayingQueue'
          and 'does not reseed `random`' in err.getvalue())
  finally:
    suite_utils._run_task = saved  # pylint: disable=protected-access


def part3_recorder_write_error():
  import numpy as np
  from jev.baseline import recorder as recorder_lib

  d = os.path.join(OUT, 'rec')
  rec = recorder_lib.Recorder(d, 'run', asynchronous=False)
  os.makedirs(os.path.join(d, 'screens', 'T'), exist_ok=True)
  os.makedirs(os.path.join(d, 'trees', 'T'), exist_ok=True)
  entry = {'kind': 'before', 'tree': 'trees/T/step_001_before.json.gz',
           'screen': 'screens/T/step_001_before.png', 't_request': 0, 't_return': 0,
           'wait_to_stabilize': True, 'pixels_shape': [4, 4, 3]}
  ctx = {'task': 'T', 'instance': 0, 'attempt': 0, 'step': 1, 'run': 'run'}
  orig = rec._write_state_files  # pylint: disable=protected-access

  def half(entry_, ctx_, pixels, *rest):
    open(os.path.join(d, entry_['screen']), 'wb').write(b'png')
    raise OSError(28, 'injected No space left on device')

  rec._write_state_files = half  # pylint: disable=protected-access
  err = io.StringIO()
  with contextlib.redirect_stderr(err):
    rec._write_state(entry, ctx, np.zeros((4, 4, 3), np.uint8), None, None, None)  # pylint: disable=protected-access
  check('failed state write: entry has write_error, missing tree path set to None, written '
        'screen kept', entry.get('write_error', '').startswith('OSError') and entry['tree'] is None
        and entry['tree_intended'] == 'trees/T/step_001_before.json.gz'
        and entry['screen'] == 'screens/T/step_001_before.png', str(entry))
  line = json.loads(open(os.path.join(d, 'recorder_errors.jsonl')).readline())
  check('recorder_errors.jsonl line names task, step, kind and path',
        (line['task'], line['step'], line['kind'], line['tree']) ==
        ('T', 1, 'before', 'trees/T/step_001_before.json.gz'), str({k: line[k] for k in line if k != 'traceback'}))
  rec._write_state_files = orig  # pylint: disable=protected-access
  e2 = dict(entry, tree='trees/T/step_002_before.json.gz', screen='screens/T/step_002_before.png')
  for k in ('write_error', 'tree_intended'):
    e2.pop(k, None)
  rec._write_state(e2, dict(ctx, step=2), np.zeros((4, 4, 3), np.uint8), None, None, None)  # pylint: disable=protected-access
  check('a normal write has no write_error and both files exist', 'write_error' not in e2 and
        all(os.path.isfile(os.path.join(d, e2[k])) for k in ('tree', 'screen')))
  rec.close()


def main():
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  part1_main_refusals()
  part2_episode_log_failures()
  part3_recorder_write_error()
  with open(os.path.join(OUT, 'result.json'), 'w') as f:
    json.dump(RESULTS, f, indent=1)
  print(f'\nALL {len(RESULTS)} CHECKS PASSED')


if __name__ == '__main__':
  main()
