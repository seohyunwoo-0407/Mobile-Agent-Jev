#!/usr/bin/env python
"""Offline test 2: a task gets the same instance / seed / params / goal whether the
suite is run whole, by --tasks or by --shard i --num-shards n.  No emulator.

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/baseline/tests/test_shards.py

Each shard description is produced in a SEPARATE python process (as a real sharded
run would be), then compared with the full suite built in this process.
Scratch output: J/checks/s0/out/shards/.
"""
import sys

sys.dont_write_bytecode = True

import gzip  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 's0', 'out', 'shards')
OLD_CKPT = ('/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828/result/'
            'checkpoint/text_exp1_baseline/run_20261010T192941340311')
TS = re.compile(r'folder_\d{8}_\d{6}')
RESULTS = {}


def check(name, cond, detail=''):
  RESULTS[name] = bool(cond)
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
  if not cond:
    raise AssertionError(name + ' ' + str(detail))


def _setup(tag):
  from jev.baseline import bootstrap
  bootstrap.set_private_tmpdir(os.path.join(OUT, 'tmp', tag))
  bootstrap.pin_upstream()
  from absl import logging as absl_logging
  absl_logging.set_verbosity(absl_logging.ERROR)


def emit(argv_json, out_path):
  """Child mode: build the suite exactly as run_baseline.run_with_env would."""
  _setup('child')
  from jev.baseline import run_baseline
  from jev.baseline import tasks as tasks_lib
  args = run_baseline.parse_args(json.loads(argv_json))
  reg, all_names, selected = run_baseline.select_tasks(args)
  suite = tasks_lib.create_suite(reg, selected, args.n_task_combinations, args.task_random_seed,
                                 args.fixed_task_seed)
  with open(out_path, 'w') as f:
    json.dump({'selected': selected, 'order': list(suite.keys()),
               'desc': tasks_lib.describe_suite(suite)}, f)


def child(argv, name):
  out_path = os.path.join(OUT, name + '.json')
  subprocess.run([sys.executable, os.path.abspath(__file__), '--emit', json.dumps(argv), out_path],
                 check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                 env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
  return json.load(open(out_path))


def masked(d):
  """Description with the wall-clock folder name of MarkorCreateFolder masked."""
  return (d['task'], d['instance'], d['seed'], d['max_steps'],
          TS.sub('folder_<TS>', d['params_json']), TS.sub('folder_<TS>', d['goal_before_init']))


def retro_device_instances(tasks_lib, reg, names, unseeded):
  """What RetroPlaylistDuration writes to the device, per run order (device calls stubbed,
  the random consumption of the real initialize_task bodies is real).  Patches module
  functions of android_world, so it runs last.  Not emulated: random numbers consumed by
  the predecessor's is_successful / tear_down (none in the Retro code; device pulls only)."""
  import random
  import hashlib
  from android_world.task_evals import task_eval
  from android_world.task_evals.single import retro_music
  from android_world.task_evals.utils import user_data_generation

  written = []
  task_eval.TaskEval.initialize_device_time = lambda self, env: None
  task_eval.TaskEval._initialize_apps = lambda self, env: None  # pylint: disable=protected-access
  user_data_generation.clear_internal_storage = lambda env: None
  retro_music._clear_playlist_dbs = lambda env: None  # pylint: disable=protected-access
  retro_music._scan_music_directory = lambda env: None  # pylint: disable=protected-access
  user_data_generation.write_mp3_file_to_device = (
      lambda path, env, title=None, artist=None, duration_milliseconds=None:
      written.append((os.path.basename(path), artist, duration_milliseconds)))

  class Env:
    interaction_cache = ''

  retro = 'RetroPlaylistDuration'

  def signature(order):
    """Fresh suite of `order`; run the real init of the task right before Retro, then Retro's."""
    suite = tasks_lib.create_suite(reg, order, 1, 30, False)
    i = order.index(retro)
    random.seed(12345)  # arbitrary state left by whatever ran earlier in the process
    if i > 0:
      p = suite[order[i - 1]][0]
      try:
        p.initialize_task(Env())
      except Exception:  # pylint: disable=broad-except
        # needs a real device: keep at least the reseed TaskEval.initialize_task does
        random.seed(p.params['seed'])
    written.clear()
    suite[retro][0].initialize_task(Env())
    return hashlib.sha256(repr(written).encode()).hexdigest()[:12]

  full = signature(names)
  sigs = {}
  for n in (2, 3, 4, 8):
    for i in range(n):
      sel = tasks_lib.select_task_names(names, None, i, n, follow_predecessor=unseeded)
      if retro in sel:
        sigs[n] = signature(sel)
  check('RetroPlaylistDuration: same device files (durations/artists) in every shard layout as in '
        'the full run', all(s == full for s in sigs.values()), f'full {full}, shards {sigs}')
  old_stride = {}
  for n in (2, 3, 4, 8):
    sel = names[names.index(retro) % n::n]
    old_stride[n] = signature(sel)
  alone = signature([retro])
  check('without the predecessor (old plain stride, or --tasks/resume) the device files differ',
        all(s != full for s in old_stride.values()) and alone != full,
        f'old stride {old_stride}, alone {alone}')


def main():
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  _setup('parent')
  from jev.baseline import tasks as tasks_lib
  from android_world import suite_utils

  reg = tasks_lib.family_registry('android_world')
  names = tasks_lib.ordered_task_names(reg)
  full = tasks_lib.create_suite(reg, None, 1, 30, False)
  full_desc = {d['task']: d for d in tasks_lib.describe_suite(full)}
  check('116 tasks, suite order == fixed ordered list', len(names) == 116 and list(full.keys()) == names,
        f'{names[0]} ... {names[-1]}')
  upstream_full = suite_utils.create_suite(reg, n_task_combinations=1, seed=30, tasks=None,
                                           use_identical_params=False)
  check('our create_suite(None) == upstream create_suite(tasks=None) (order, seeds)',
        list(upstream_full.keys()) == names and all(
            upstream_full[n][0].params['seed'] == full[n][0].params['seed'] for n in names))
  time.sleep(1.2)  # make sure wall-clock derived params differ between processes

  # Tasks whose initialize_task() does not reseed `random` (review finding: RetroPlaylistDuration).
  unseeded = tasks_lib.unseeded_task_names(reg)
  check('unseeded-init detection finds exactly the known task(s)',
        unseeded == list(tasks_lib.KNOWN_UNSEEDED_TASKS), str(unseeded))
  RETRO = 'RetroPlaylistDuration'
  pred = names[names.index(RETRO) - 1]
  check('full-run predecessor of RetroPlaylistDuration reseeds in its own init',
        pred == 'RetroPlayingQueue' and pred not in unseeded, pred)
  check('predecessor_gaps: none for the full list, one for --tasks RetroPlaylistDuration alone',
        tasks_lib.predecessor_gaps(names, names, unseeded) == [] and
        [g['task'] for g in tasks_lib.predecessor_gaps(names, [RETRO], unseeded)] == [RETRO])

  base = ['--run-name', 'x', '--dry-run']
  total_budget = sum(d['max_steps'] for d in full_desc.values())
  wall_clock_seen = set()
  for n in (2, 3, 4, 8):
    seen = []
    budgets = []
    exact_diff = set()
    for i in range(n):
      r = child(base + ['--shard', str(i), '--num-shards', str(n)], f'shard_{i}of{n}')
      want = tasks_lib.select_task_names(names, None, i, n, follow_predecessor=unseeded)
      # plain stride, except that unseeded tasks move into their predecessor's shard
      plain = [t for t in names[i::n] if t not in unseeded]
      assert [t for t in want if t not in unseeded] == plain, (n, i)
      assert r['selected'] == r['order'] == want, (n, i)
      if RETRO in want:
        assert want[want.index(RETRO) - 1] == pred, (n, i, want)
      assert tasks_lib.predecessor_gaps(names, want, unseeded) == [], (n, i)
      budgets.append(sum(d['max_steps'] for d in r['desc']))
      for d in r['desc']:
        seen.append(d['task'])
        f = full_desc[d['task']]
        if d['fingerprint'] != f['fingerprint']:
          exact_diff.add(d['task'])
        assert masked(d) == masked(f), d['task']
    wall_clock_seen |= exact_diff
    check(f'n={n}: shards partition the 116 tasks (disjoint, complete); '
          f'{RETRO} runs directly after {pred} in its shard',
          sorted(seen) == names and len(seen) == 116)
    check(f'n={n}: every task has identical seed/params/goal/budget as in the full suite',
          exact_diff <= set(tasks_lib.WALL_CLOCK_TASKS),
          f'(byte-identical except {sorted(exact_diff)}; step budgets per shard {budgets} of {total_budget})')

  # --tasks subset, and --tasks combined with a shard
  subset = ['SystemWifiTurnOn', 'ContactsAddContact', 'MarkorCreateFolder', 'BrowserMaze',
            'SimpleCalendarEventsOnDate']
  r = child(base + ['--tasks', ','.join(subset)], 'tasks_subset')
  check('--tasks: fixed order kept and instances identical to the full suite',
        r['selected'] == sorted(subset) and all(masked(d) == masked(full_desc[d['task']]) for d in r['desc']))
  r = child(base + ['--tasks', ','.join(subset), '--shard', '1', '--num-shards', '2'], 'tasks_shard')
  check('--tasks + --shard: positions 1,3 of the selected list',
        r['selected'] == sorted(subset)[1::2] and all(masked(d) == masked(full_desc[d['task']]) for d in r['desc']))

  # The only non-reproducible instance: MarkorCreateFolder (datetime.now() in its params).
  check('MarkorCreateFolder is the one wall-clock dependent task (differs across processes)',
        wall_clock_seen == {'MarkorCreateFolder'}, str(sorted(wall_clock_seen)))
  from android_world.task_evals.single import markor
  import datetime as real_datetime

  class _Frozen(real_datetime.datetime):
    @classmethod
    def now(cls, tz=None):
      return cls(2026, 10, 10, 19, 29, 40)

  class _FakeDatetimeModule:
    datetime = _Frozen
    timedelta = real_datetime.timedelta

  saved = markor.datetime
  markor.datetime = _FakeDatetimeModule
  try:
    a = tasks_lib.describe_suite(tasks_lib.create_suite(reg, None, 1, 30, False))
    time.sleep(1.1)
    b = tasks_lib.describe_suite(tasks_lib.create_suite(reg, names[1::4], 1, 30, False))
  finally:
    markor.datetime = saved
  fa = {d['task']: d['fingerprint'] for d in a}
  check('with the clock frozen (test-only patch) MarkorCreateFolder is identical too',
        'MarkorCreateFolder' in [d['task'] for d in b] and all(fa[d['task']] == d['fingerprint'] for d in b),
        [d['params_json'] for d in b if d['task'] == 'MarkorCreateFolder'][0])

  # Same seeds as the previous baseline on this server (read-only checkpoint).
  if os.path.isdir(OLD_CKPT):
    n_same = n_ep = 0
    old_names = []
    for fn in sorted(os.listdir(OLD_CKPT)):
      if not fn.endswith('.pkl.gz'):
        continue
      for ep in pickle.load(gzip.open(os.path.join(OLD_CKPT, fn), 'rb')):
        old_names.append(ep['task_template'])
        if ep.get('exception_info') is None:
          n_ep += 1
          n_same += int(ep['seed'] == full_desc[ep['task_template']]['seed'])
    check('seeds equal those stored by the 2026-10-10 baseline', n_same == n_ep == 115,
          f'{n_same}/{n_ep} completed old episodes; old task set == ours: {sorted(old_names) == names}')
  else:
    print('[SKIP] old checkpoint not found:', OLD_CKPT)

  retro_device_instances(tasks_lib, reg, names, unseeded)

  with open(os.path.join(OUT, 'result.json'), 'w') as f:
    json.dump(RESULTS, f, indent=1)
  print(f'\nALL {len(RESULTS)} CHECKS PASSED')


if __name__ == '__main__':
  if len(sys.argv) > 1 and sys.argv[1] == '--emit':
    emit(sys.argv[2], sys.argv[3])
  else:
    main()
