#!/usr/bin/env python
"""Three-way parity driver (no emulator, no GPU, no adb).

  --mode upstream : the REAL UP/run_ma35.py module, its absl flags and its _main(), with
                    env_launcher.load_and_setup_env replaced by the fake env
  --mode norecord : jev run_baseline.run_with_env(--no-record), production defaults (3.0 s wait)
  --mode record   : jev run_baseline.run_with_env (recording on), production defaults

Same fake device (jev/baseline/tests/fake_world.py) and scripted HTTP backend in all modes.
Writes a trace: HTTP request bodies (sha256 without jev_meta), device calls, actions, results.
"""
import sys
sys.dont_write_bytecode = True
import argparse, gzip, json, os, pickle, importlib.util, time

J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)

PLAN = {
    'ContactsAddContact': ('flow', 1.0),
    '<answer>': ('answer', 0.5),
    'SystemWifiTurnOn': ('planner_finish', 1.0),
    'SystemCopyToClipboard': ('bad_app', 1.0),
    'SystemBluetoothTurnOn': ('bad_reflector', 1.0),
    'ClockStopWatchRunning': ('manager_500', 1.0),
}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--mode', choices=['upstream', 'norecord', 'record'], required=True)
  ap.add_argument('--out', required=True)   # directory for this run
  a = ap.parse_args()
  out = os.path.abspath(a.out)
  os.makedirs(out, exist_ok=True)

  from jev.baseline import bootstrap
  from jev.baseline import run_baseline

  if a.mode == 'upstream':
    bootstrap.set_private_tmpdir(os.path.join(out, 'tmp'))
    bootstrap.pin_upstream()
  else:
    base = ['--run-dir', os.path.join(out, 'run'), '--run-name', 'threeway',
            '--base-url', 'http://127.0.0.1:9/v1', '--console-port', '5554']
    if a.mode == 'norecord':
      base.append('--no-record')
    args = run_baseline.parse_args(base)
    paths = run_baseline.resolve_paths(args)
    os.makedirs(paths['runtime'], exist_ok=True)
    run_baseline.prepare_process(paths)

  from android_world import suite_utils
  from android_world.agents import infer_ma3
  from android_world.env import env_launcher
  from jev.baseline import tasks as tasks_lib
  from jev.baseline.tests import fake_world

  reg = tasks_lib.family_registry('android_world')
  full = tasks_lib.create_suite(reg, None, 1, 30, False)
  answer_task = next(
      n for n, insts in full.items()
      if 'answer' in insts[0].goal.lower() and 'chrome' not in insts[0].goal.lower()
      and n not in PLAN)
  plan = {(answer_task if k == '<answer>' else k): v for k, v in PLAN.items()}
  goal_to_script = {full[name][0].goal: key for name, (key, _) in plan.items()}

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
  infer_ma3.GUIOwlWrapper.RETRY_WAITING_SECONDS = 0.05   # test-only (20 s upstream)
  extra = {}
  t0 = time.time()
  try:
    if a.mode == 'upstream':
      spec = importlib.util.spec_from_file_location(
          'up_run_ma35', os.path.join(bootstrap.UP_ROOT, 'run_ma35.py'))
      up = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(up)
      from absl import flags
      traj = os.path.join(out, 'traj')
      ckpt = os.path.join(out, 'checkpoint')
      os.makedirs(ckpt, exist_ok=True)
      flags.FLAGS(['run_ma35.py', '--suite_family=android_world', '--agent_name=mobile_agent_v3',
                   '--model=GUI-Owl-1.5-8B-Instruct', '--api_key=EMPTY',
                   '--base_url=' + backend.base_url, '--traj_output_path=' + traj,
                   '--checkpoint_dir=' + ckpt, '--tasks=' + ','.join(plan),
                   '--console_port=5554', '--grpc_port=8554'])
      launch_kwargs = {}

      def fake_load_and_setup_env(**kw):
        launch_kwargs.update(kw)
        return env
      env_launcher.load_and_setup_env = fake_load_and_setup_env
      orig_create = suite_utils.create_suite
      created = {}

      def create_and_stub(*args, **kw):
        s = orig_create(*args, **kw)
        stub_device_methods(s)
        created['suite'] = s
        return s
      suite_utils.create_suite = create_and_stub
      # capture the agent upstream builds
      orig_get_agent = up._get_agent
      holder = {}

      def get_agent(*args, **kw):
        ag = orig_get_agent(*args, **kw)
        holder['agent'] = ag
        return ag
      up._get_agent = get_agent
      up._main()
      ag = holder['agent']
      extra = {
          'launch_kwargs': launch_kwargs,
          'agent_class': type(ag).__name__, 'agent_name': ag.name,
          'transition_pause': ag.transition_pause,
          'wait_after_action_seconds': ag.wait_after_action_seconds,
          'client_timeout': str(ag.vllm.bot.timeout), 'client_max_retries': ag.vllm.bot.max_retries,
          'suite_family': created['suite'].suite_family,
          'suite_seeds': {n: i[0].params.get('seed') for n, i in created['suite'].items()},
          'suite_order': list(created['suite'].keys()),
      }
      checkpoint_dir, traj_dir = ckpt, traj
    else:
      args = run_baseline.parse_args(base + ['--tasks', ','.join(plan)])
      args.base_url = backend.base_url
      holder = {}
      orig_build = run_baseline.build_agent

      def build(*bargs, **bkw):
        ag = orig_build(*bargs, **bkw)
        holder['agent'] = ag
        return ag
      run_baseline.build_agent = build
      captured = {}
      orig_cs = tasks_lib.create_suite

      def cs(*cargs, **ckw):
        s = orig_cs(*cargs, **ckw)
        captured['suite'] = s
        return s
      tasks_lib.create_suite = cs
      summary = run_baseline.run_with_env(args, paths, env, suite_hook=stub_device_methods)
      env.close()
      ag = holder['agent']
      extra = {
          'summary': summary,
          'agent_class': type(ag).__name__, 'agent_name': ag.name,
          'transition_pause': ag.transition_pause,
          'wait_after_action_seconds': ag.wait_after_action_seconds,
          'client_timeout': str(ag.vllm.bot.timeout), 'client_max_retries': ag.vllm.bot.max_retries,
          'suite_family': captured['suite'].suite_family,
          'suite_seeds': {n: i[0].params.get('seed') for n, i in captured['suite'].items()},
          'suite_order': list(captured['suite'].keys()),
      }
      checkpoint_dir, traj_dir = paths['checkpoint'], paths['traj']
  finally:
    backend.stop()
  wall = time.time() - t0

  results = {}
  for fn in sorted(os.listdir(checkpoint_dir)):
    if fn.endswith('.pkl.gz'):
      for ep in pickle.load(gzip.open(os.path.join(checkpoint_dir, fn), 'rb')):
        ok = ep.get('exception_info') is None
        results[ep['task_template']] = {
            'is_successful': ep['is_successful'] if ok else None,
            'episode_length': ep['episode_length'] if ok else None,
            'errored': not ok,
            'exc_last': (str(ep.get('exception_info')).strip().splitlines()[-1] if not ok else None),
            'goal': ep['goal'], 'instance_id': ep.get('instance_id'),
            'agent_name': ep.get('agent_name'), 'seed': ep.get('seed') if ok else None,
            'last_actions': (ep['episode_data'].get('last_action') if ok else None),
            'action_outcomes': (ep['episode_data'].get('action_outcomes')[-1] if ok else None),
            'summary_history': (ep['episode_data'].get('summary_history')[-1] if ok else None),
            'important_notes': (ep['episode_data'].get('important_notes') if ok else None),
            'plan': (ep['episode_data'].get('plan') if ok else None),
        }
  with open(os.path.join(out, 'trace.json'), 'w', encoding='utf-8') as f:
    json.dump({
        'mode': a.mode, 'wall_s': wall, 'extra': extra, 'plan': plan,
        'requests': backend.requests, 'env_calls': env.calls, 'actions': env.actions,
        'results': results, 'traj_dirs': sorted(os.listdir(traj_dir)),
        'checkpoint_files': sorted(os.listdir(checkpoint_dir)),
    }, f, ensure_ascii=False, indent=1, default=str)
  print('[threeway] trace written', os.path.join(out, 'trace.json'), 'wall', round(wall, 1))


if __name__ == '__main__':
  main()
