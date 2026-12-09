#!/usr/bin/env python
"""Runs the real run_baseline.run_with_env() once against the fake device and the
fake model backend, and writes a trace of everything the backend and the device saw.

Used by test_fake_run.py (one process per run, because TMPDIR / sys.path / the
monkeypatches are process-global).

  fake_run_driver.py --mode record|norecord --run-name NAME --results-root DIR --trace OUT.json
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)

# task -> (script key in fake_world.SCRIPTS, value task.is_successful() returns)
PLAN = {
    'ContactsAddContact': ('flow', 1.0),
    '<answer>': ('answer', 0.5),          # resolved to the first question task
    'SystemWifiTurnOn': ('planner_finish', 1.0),
    'SystemCopyToClipboard': ('bad_app', 1.0),
    'SystemBluetoothTurnOn': ('bad_reflector', 1.0),
    'ClockStopWatchRunning': ('manager_500', 1.0),
}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--mode', choices=['record', 'norecord'], required=True)
  ap.add_argument('--run-name', required=True)
  ap.add_argument('--results-root', required=True)
  ap.add_argument('--trace', required=True)
  ap.add_argument('--skip', default='', help='comma-separated PLAN keys to leave out')
  a = ap.parse_args()

  from jev.baseline import run_baseline

  base = ['--run-name', a.run_name, '--results-root', a.results_root,
          '--base-url', 'http://127.0.0.1:9/v1', '--console-port', '5554', '--grpc-port', '8554']
  if a.mode == 'norecord':
    base.append('--no-record')
  args = run_baseline.parse_args(base)
  paths = run_baseline.resolve_paths(args)
  os.makedirs(paths['runtime'], exist_ok=True)
  run_baseline.prepare_process(paths)

  from android_world.agents import infer_ma3
  from jev.baseline import tasks as tasks_lib
  from jev.baseline.tests import fake_world

  # Resolve the question task and the goal -> script map from the real suite.
  reg = tasks_lib.family_registry('android_world')
  full = tasks_lib.create_suite(reg, None, 1, 30, False)
  answer_task = next(
      n for n, insts in full.items()
      if 'answer' in insts[0].goal.lower() and 'chrome' not in insts[0].goal.lower()
      and n not in PLAN)
  skip = {s for s in a.skip.split(',') if s}
  plan = {(answer_task if k == '<answer>' else k): v for k, v in PLAN.items() if k not in skip}
  goal_to_script = {full[name][0].goal: key for name, (key, _) in plan.items()}
  assert len(goal_to_script) == len(plan), 'goals must be distinct'
  for name, (key, _) in plan.items():
    g = full[name][0].goal.lower()
    assert 'chrome' not in g
    assert ('answer' in g) == (key == 'answer'), (name, g)

  args = run_baseline.parse_args(base + ['--tasks', ','.join(plan)])

  def stub_device_methods(suite):
    for name, insts in suite.items():
      for t in insts:
        value = plan[name][1]
        t.initialize_task = lambda env: None
        t.tear_down = lambda env: None
        t.is_successful = (lambda v: (lambda env: v))(value)

  env = fake_world.FakeEnv(fake_world.load_states())
  fake_world.install_fake_actuation(env)
  backend = fake_world.FakeBackend(goal_to_script).start()
  args.base_url = backend.base_url
  # Test-only: do not wait 20 s between the wrapper's retries of a failed call.
  infer_ma3.GUIOwlWrapper.RETRY_WAITING_SECONDS = 0.05
  try:
    summary = run_baseline.run_with_env(
        args, paths, env, agent_kwargs={'wait_after_action_seconds': 0.0},
        suite_hook=stub_device_methods)
  finally:
    backend.stop()
  env.close()
  if a.mode == 'record':
    backend.write_calls_jsonl(os.path.join(paths['run_dir'], 'server', 'calls.jsonl'))

  results = {}
  for fn in sorted(os.listdir(paths['checkpoint'])):
    if fn.endswith('.pkl.gz'):
      for ep in pickle.load(gzip.open(os.path.join(paths['checkpoint'], fn), 'rb')):
        ok = ep.get('exception_info') is None
        results[ep['task_template']] = {
            'is_successful': ep['is_successful'] if ok else None,
            'episode_length': ep['episode_length'] if ok else None,
            'errored': not ok,
            'goal': ep['goal'],
            'instance_id': ep.get('instance_id'),
            'agent_name': ep.get('agent_name'),
            'last_actions': (ep['episode_data'].get('last_action') if ok else None),
        }
  with open(a.trace, 'w', encoding='utf-8') as f:
    json.dump({
        'mode': a.mode, 'paths': paths, 'summary': summary, 'plan': plan,
        'answer_task': answer_task, 'goal_to_script': goal_to_script,
        'requests': backend.requests, 'env_calls': env.calls, 'actions': env.actions,
        'results': results, 'traj_dirs': sorted(os.listdir(paths['traj'])),
    }, f, ensure_ascii=False, indent=1, default=str)
  print('[driver] trace written:', a.trace)


if __name__ == '__main__':
  main()
