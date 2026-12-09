#!/usr/bin/env python
"""Baseline entry script: the UNMODIFIED upstream Mobile-Agent-v3.5 loop on AndroidWorld.

Run with /home/hyunwoo/miniconda3/envs/android_world/bin/python (see
scripts/run_baseline.sh).  It does what UP/run_ma35.py:_main does for
--agent_name=mobile_agent_v3, with these additions applied from outside the
upstream tree (docs/UPSTREAM.md has the table):

  * private TMPDIR, sys.path pin on the pristine upstream clone, shared-ADB guard
  * model client timeout 30 s -> 1000 s
  * output directories created with makedirs; fixed checkpoint dir (resume = rerun)
  * --tasks / --shard i --num-shards n over the fixed ordered task list
  * trajectory folders named by task name; errored tasks logged with their cause
  * passive recording (steps.jsonl, trees/, screens/, calls.jsonl) and jev_meta on
    every model request; --no-record switches both off
  * before the device is touched: refuse if a runner of this run dir is alive
    (runner/runner.pid) or if emulator-<console-port> was not started for this run
    dir (runtime/emulator-<P>.pid: live, ours, '-port P -grpc G' in its cmdline;
    --i-own-this-emulator skips that check)
  * a task whose initialize_task does not reseed `random` stays directly after its
    alphabetical predecessor in a shard (tasks.py)

Outputs of one run:  <run_dir>/runner/{checkpoint,traj,trees,screens,launches}/,
steps.jsonl, calls.jsonl, episodes.jsonl, errors.jsonl; <run_dir>/runtime/.
<run_dir> = <results-root>/<run-name>[/shard-<i>of<n>].
"""
import sys

sys.dont_write_bytecode = True  # keep the upstream clone free of .pyc files

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import signal  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_J_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _J_ROOT not in sys.path:
  sys.path.insert(0, _J_ROOT)

from jev.baseline import bootstrap  # noqa: E402

DEFAULT_RESULTS_ROOT = os.path.join(bootstrap.J_ROOT, 'results', 'baseline')
SUPPORTED_AGENT = 'mobile_agent_v3'
# x86_64 build first (OLD/android_world/env/setup_device/apps.py); only used with
# --perform-emulator-setup.
_VLC_APKS_X86_FIRST = ('org.videolan.vlc_13050408.apk', 'org.videolan.vlc_13050407.apk')


def _bool(v: str) -> bool:
  if isinstance(v, bool):
    return v
  if v.lower() in ('1', 'true', 'yes', 'on'):
    return True
  if v.lower() in ('0', 'false', 'no', 'off'):
    return False
  raise argparse.ArgumentTypeError(f'not a boolean: {v}')


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  g = p.add_argument_group('run location')
  g.add_argument('--run-name', '--run_name', default='', help='name of the run (folder under --results-root)')
  g.add_argument('--results-root', '--results_root', default=DEFAULT_RESULTS_ROOT)
  g.add_argument('--run-dir', '--run_dir', default='',
                 help='explicit run dir (overrides --results-root/--run-name[/shard-..])')
  g = p.add_argument_group('same meaning and defaults as UP/run_ma35.py (previous baseline values)')
  g.add_argument('--suite-family', '--suite_family', default='android_world')
  g.add_argument('--agent-name', '--agent_name', default=SUPPORTED_AGENT)
  g.add_argument('--model', default='GUI-Owl-1.5-8B-Instruct')
  g.add_argument('--api-key', '--api_key', default='EMPTY')
  g.add_argument('--base-url', '--base_url', default='', help='e.g. http://127.0.0.1:8011/v1')
  g.add_argument('--console-port', '--console_port', type=int, default=None,
                 help='required (no default: 5554 is usually another user\'s first emulator)')
  g.add_argument('--grpc-port', '--grpc_port', type=int, default=None, help='required')
  g.add_argument('--i-own-this-emulator', '--i_own_this_emulator', action='store_true',
                 help='skip the check that emulator-<console-port> was started for this run dir '
                      'by scripts/start_emulator.sh (pid file, owner, -port/-grpc in its cmdline)')
  g.add_argument('--adb-path', '--adb_path', default=bootstrap.ADB_PATH)
  g.add_argument('--n-task-combinations', '--n_task_combinations', type=int, default=1)
  g.add_argument('--task-random-seed', '--task_random_seed', type=int, default=30)
  g.add_argument('--fixed-task-seed', '--fixed_task_seed', type=_bool, nargs='?', const=True, default=False)
  g.add_argument('--perform-emulator-setup', '--perform_emulator_setup', type=_bool, nargs='?',
                 const=True, default=False,
                 help='first-time app setup of an AVD (never on a -read-only emulator)')
  g.add_argument('--tasks', default='', help='comma-separated task names (default: all)')
  g = p.add_argument_group('sharding')
  g.add_argument('--shard', type=int, default=None, help='0-based shard index')
  g.add_argument('--num-shards', '--num_shards', type=int, default=None)
  g = p.add_argument_group('ports from the previous baseline / recording')
  g.add_argument('--client-timeout', '--client_timeout', type=float, default=1000.0,
                 help='OpenAI client timeout in seconds (upstream hard-codes 30)')
  g.add_argument('--no-record', '--no_record', action='store_true',
                 help='no state/step recording and no jev_meta: plain upstream agent')
  g.add_argument('--exec-screens', '--exec_screens', type=_bool, default=True,
                 help='also save the screenshot of the State fetched inside env.execute_action')
  g.add_argument('--dry-run', '--dry_run', action='store_true',
                 help='print the selected tasks and exit (no emulator, no model)')
  return p


def parse_args(argv=None) -> argparse.Namespace:
  args = build_parser().parse_args(argv)
  args.task_list = [t.strip() for t in args.tasks.split(',') if t.strip()] or None
  if args.agent_name != SUPPORTED_AGENT:
    raise SystemExit(f'only --agent-name={SUPPORTED_AGENT} is supported, got {args.agent_name}')
  if (args.shard is None) != (args.num_shards is None):
    raise SystemExit('--shard and --num-shards must be given together')
  if args.num_shards is not None and not 0 <= args.shard < args.num_shards:
    raise SystemExit(f'need 0 <= --shard < --num-shards, got {args.shard} of {args.num_shards}')
  if not args.run_dir and not args.run_name:
    raise SystemExit('--run-name (or --run-dir) is required')
  if not args.dry_run and not args.base_url:
    raise SystemExit('--base-url is required')
  if not args.dry_run and (args.console_port is None or args.grpc_port is None):
    raise SystemExit('--console-port and --grpc-port are required')
  return args


def resolve_paths(args) -> dict:
  shard_part = (f'shard-{args.shard}of{args.num_shards}' if args.num_shards is not None else '')
  if args.run_dir:
    run_dir = os.path.abspath(args.run_dir)
    label = args.run_name or os.path.relpath(run_dir, os.path.abspath(args.results_root))
  else:
    run_dir = os.path.join(os.path.abspath(args.results_root), args.run_name)
    label = args.run_name
    if shard_part:
      run_dir = os.path.join(run_dir, shard_part)
      label = f'{label}/{shard_part}'
  if not os.path.realpath(run_dir).startswith(os.path.realpath(bootstrap.J_ROOT) + os.sep):
    raise SystemExit(f'run dir must be inside {bootstrap.J_ROOT}: {run_dir}')
  runner = os.path.join(run_dir, 'runner')
  runtime = os.path.join(run_dir, 'runtime')
  return {
      'run_dir': run_dir,
      'run_label': label,
      'runner': runner,
      'runtime': runtime,
      'tmpdir': os.path.join(runtime, f'emulator-{args.console_port}'
                             if args.console_port is not None else 'dry-run'),
      'checkpoint': os.path.join(runner, 'checkpoint'),
      'traj': os.path.join(runner, 'traj'),
      'launches': os.path.join(runner, 'launches'),
      'pidfile': os.path.join(runner, 'runner.pid'),
  }


def prepare_process(paths) -> dict:
  """Steps that must precede the android_world import and the env creation."""
  tmp = bootstrap.set_private_tmpdir(paths['tmpdir'])
  aw_file = bootstrap.pin_upstream()

  # Same module-level settings as UP/run_ma35.py.
  from absl import logging as absl_logging  # pylint: disable=import-outside-toplevel

  absl_logging.set_verbosity(absl_logging.WARNING)
  # absl.app.run() (used by upstream) attaches the absl handler to the root logger;
  # do the same so warnings and tracebacks are formatted as in the old logs.
  absl_logging.use_absl_handler()
  os.environ['GRPC_VERBOSITY'] = 'ERROR'
  os.environ['GRPC_TRACE'] = 'none'

  # The import chain of UP/run_ma35.py (gui_owl is imported there too).
  from android_world import checkpointer  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
  from android_world import registry  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
  from android_world import suite_utils  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
  from android_world.agents import infer_ma3  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
  from android_world.agents import mobile_agent_v3  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
  from android_world.env import env_launcher  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import

  n_modules = bootstrap.assert_all_upstream()
  tmp_paths = bootstrap.assert_tmp_paths()
  bootstrap.install_adb_guard()
  info = {'tmpdir': tmp, 'android_world_file': aw_file, 'n_android_world_modules': n_modules,
          'tmp_paths': tmp_paths, 'adb_guard': bootstrap.adb_guard_installed()}
  print(f'[jev] android_world from {aw_file} ({n_modules} modules, all under upstream)')
  print(f'[jev] private TMPDIR {tmp}')
  print(f'[jev] adb guard installed: {info["adb_guard"]}')
  return info


def _upstream_commit() -> str:
  try:
    return subprocess.check_output(
        ['git', '-C', os.path.join(bootstrap.J_ROOT, 'upstream', 'MobileAgent'), 'rev-parse', 'HEAD'],
        stderr=subprocess.DEVNULL, timeout=10).decode().strip()
  except Exception as e:  # pylint: disable=broad-except
    return f'unknown ({type(e).__name__})'


def _acquire_pidfile(path) -> bool:
  """Writes our pid to `path`; refuses if a live process other than us holds it.

  Returns True if this call wrote the file (False: it already held our pid).
  """
  if os.path.exists(path):
    try:
      old = int(open(path).read().strip())
    except ValueError:
      old = None
    if old == os.getpid():
      return False
    if old:
      try:
        os.kill(old, 0)
        alive = True
      except ProcessLookupError:
        alive = False
      except PermissionError:
        alive = True
      if alive:
        raise SystemExit(f'another runner (pid {old}) is using this run dir: {path}')
  with open(path, 'w') as f:
    f.write(str(os.getpid()))
  return True


def _release_pidfile(path) -> None:
  try:
    if int(open(path).read().strip()) == os.getpid():
      os.remove(path)
  except (OSError, ValueError):
    pass


def check_emulator_ownership(paths, args) -> dict:
  """Refuses unless emulator-<console-port> was started for this run dir by us.

  Requires <run_dir>/runtime/emulator-<P>.pid (written by scripts/start_emulator.sh)
  naming a live process owned by this user whose command line has '-port P ' and
  '-grpc G '.  On the shared adb server `adb devices` also lists other users'
  emulators, so a wrong port would otherwise drive someone else's device.
  """
  p, g = args.console_port, args.grpc_port
  pidf = os.path.join(paths['runtime'], f'emulator-{p}.pid')
  hint = ('start it with scripts/start_emulator.sh --run-dir <this run dir>, or pass '
          '--i-own-this-emulator if you started it yourself')
  if not os.path.isfile(pidf):
    raise SystemExit(f'no {pidf}: emulator-{p} was not started for this run dir ({hint})')
  try:
    pid = int(open(pidf).read().strip())
  except ValueError as e:
    raise SystemExit(f'unreadable pid file {pidf}') from e
  try:
    st = os.stat(f'/proc/{pid}')
    cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\0', b' ').decode('utf-8', 'replace')
  except OSError as e:
    raise SystemExit(f'emulator pid {pid} from {pidf} is not running ({hint})') from e
  if st.st_uid != os.getuid():
    raise SystemExit(f'emulator pid {pid} from {pidf} belongs to uid {st.st_uid}, not to us')
  cmd += ' '
  if f'-port {p} ' not in cmd or f'-grpc {g} ' not in cmd:
    raise SystemExit(f'pid {pid} from {pidf} is not an emulator with -port {p} -grpc {g}: '
                     f'{cmd[:200]!r}')
  return {'pid': pid, 'pid_file': pidf, 'cmdline': cmd.strip()}


def select_tasks(args):
  """(task_registry, all_names, selected_names) for the given arguments."""
  from jev.baseline import tasks as tasks_lib  # pylint: disable=import-outside-toplevel

  task_registry = tasks_lib.family_registry(args.suite_family)
  all_names = tasks_lib.ordered_task_names(task_registry)
  selected = tasks_lib.select_task_names(
      all_names, args.task_list, args.shard, args.num_shards,
      follow_predecessor=tasks_lib.unseeded_task_names(task_registry))
  return task_registry, all_names, selected


def selection_warnings(task_registry, all_names, selected) -> list[dict]:
  """Unseeded tasks that will not run directly after their full-run predecessor."""
  from jev.baseline import tasks as tasks_lib  # pylint: disable=import-outside-toplevel

  gaps = tasks_lib.predecessor_gaps(all_names, selected, tasks_lib.unseeded_task_names(task_registry))
  for g in gaps:
    print(f"[jev] WARNING: {g['task']} does not reseed `random` in initialize_task and its "
          f"full-run predecessor {g['full_run_predecessor']} is not selected directly before it "
          f"(runs after {g['runs_after']!r}): its device instance will differ from the "
          'sequential 116-task run.', file=sys.stderr, flush=True)
  return gaps


def make_env(args):
  from android_world.env import env_launcher  # pylint: disable=import-outside-toplevel

  if not os.path.isfile(args.adb_path):
    raise SystemExit(f'adb binary not found: {args.adb_path}')
  if args.perform_emulator_setup:
    from android_world.env.setup_device import apps  # pylint: disable=import-outside-toplevel

    if set(apps.VlcApp.apk_names) != set(_VLC_APKS_X86_FIRST):
      raise SystemExit(f'unexpected upstream VLC apk list: {apps.VlcApp.apk_names}')
    apps.VlcApp.apk_names = _VLC_APKS_X86_FIRST
    print('[jev] --perform-emulator-setup: VLC apk order set to x86_64 first. The setup is '
          'lost if the emulator runs with -read-only.')
  # Same call as UP/run_ma35.py:_main; adb_path is always explicit.
  return env_launcher.load_and_setup_env(
      console_port=args.console_port,
      emulator_setup=args.perform_emulator_setup,
      adb_path=args.adb_path,
      grpc_port=args.grpc_port,
  )


def build_agent(args, paths, env, rec, agent_kwargs=None):
  """UP/run_ma35.py:_get_agent for mobile_agent_v3, plus timeout and recording."""
  from android_world.agents import infer_ma3  # pylint: disable=import-outside-toplevel
  from android_world.agents import mobile_agent_v3  # pylint: disable=import-outside-toplevel

  print('Initializing agent...')
  vllm = infer_ma3.GUIOwlWrapper(args.api_key, args.base_url, args.model)
  # Port of OLD infer_ma3.py `timeout=1000` without editing the file. The SDK's own
  # max_retries (2) is left as upstream has it.
  vllm.bot = vllm.bot.with_options(timeout=args.client_timeout)
  kwargs = dict(agent_kwargs or {})
  if rec is None:
    agent = mobile_agent_v3.MobileAgentV3_M3A(env, vllm, output_path=paths['traj'], **kwargs)
  else:
    from jev.baseline import hooks  # pylint: disable=import-outside-toplevel

    agent = hooks.RecordingMobileAgentV3(env, vllm, output_path=paths['traj'], **kwargs)
    agent._jev_rec = rec  # pylint: disable=protected-access
    vllm.bot = hooks.ClientProxy(vllm.bot, rec)
    hooks.install_env_hooks(env, rec)
  agent.name = args.agent_name
  return agent


def run_with_env(args, paths, env, agent_kwargs=None, suite_hook=None) -> dict:
  """Everything UP/run_ma35.py:_main does after the env exists.

  agent_kwargs / suite_hook exist for the offline tests only (shorter waits, device
  methods of the task objects stubbed); the launcher never passes them.
  """
  wall_t0 = time.time()
  for key in ('runner', 'checkpoint', 'traj', 'launches'):
    os.makedirs(paths[key], exist_ok=True)  # upstream uses single-level os.mkdir
  # main() already holds it; this covers direct calls (tests).
  own_pidfile = _acquire_pidfile(paths['pidfile'])
  try:
    return _run_with_env(args, paths, env, agent_kwargs, suite_hook, wall_t0)
  finally:
    if own_pidfile:
      _release_pidfile(paths['pidfile'])


def _run_with_env(args, paths, env, agent_kwargs, suite_hook, wall_t0) -> dict:
  from android_world import checkpointer as checkpointer_lib  # pylint: disable=import-outside-toplevel
  from android_world import suite_utils  # pylint: disable=import-outside-toplevel
  from jev.baseline import hooks  # pylint: disable=import-outside-toplevel
  from jev.baseline import tasks as tasks_lib  # pylint: disable=import-outside-toplevel

  n_task_combinations = args.n_task_combinations
  print('n_task_combinations: ', n_task_combinations)
  task_registry, all_names, selected = select_tasks(args)
  unseeded = tasks_lib.unseeded_task_names(task_registry)
  gaps = selection_warnings(task_registry, all_names, selected)
  suite = tasks_lib.create_suite(
      task_registry, selected,
      n_task_combinations=n_task_combinations,
      seed=args.task_random_seed,
      use_identical_params=args.fixed_task_seed,
  )
  suite.suite_family = args.suite_family
  if list(suite.keys()) != selected:
    raise RuntimeError('suite order differs from the selected task list')
  if suite_hook is not None:
    suite_hook(suite)

  rec = None
  if not args.no_record:
    from jev.baseline import recorder as recorder_lib  # pylint: disable=import-outside-toplevel

    rec = recorder_lib.Recorder(paths['runner'], paths['run_label'], exec_screens=args.exec_screens)
  agent = build_agent(args, paths, env, rec, agent_kwargs)
  agent.get_task_name(suite)
  agent.transition_pause = None

  checkpoint_dir = paths['checkpoint']
  stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
  launch = {
      'time': stamp,
      'argv': sys.argv,
      'args': {k: v for k, v in vars(args).items()},
      'paths': paths,
      'pid': os.getpid(),
      'host': socket.gethostname(),
      'python': sys.executable,
      'upstream_root': bootstrap.UP_ROOT,
      'upstream_commit': _upstream_commit(),
      'record': rec is not None,
      'client_timeout_s': agent.vllm.bot.timeout,
      'client_max_retries': agent.vllm.bot.max_retries,
      'wait_after_action_seconds': agent.wait_after_action_seconds,
      'transition_pause': agent.transition_pause,
      'agent_class': type(agent).__name__,
      'n_family_tasks': len(all_names),
      'selected_tasks': selected,
      'unseeded_tasks': unseeded,
      'unseeded_predecessor_gaps': gaps,
      'suite': tasks_lib.describe_suite(suite),
      'checkpoint_files_at_start': sorted(os.listdir(checkpoint_dir)),
  }
  with open(os.path.join(paths['launches'], f'launch_{stamp}_{os.getpid()}.json'), 'w',
            encoding='utf-8') as f:
    json.dump(launch, f, ensure_ascii=False, indent=1, default=str)

  episode_log = hooks.EpisodeLog(paths['runner'], paths['run_label'])
  restore = hooks.install_task_hooks(agent, episode_log, rec, all_names=all_names,
                                     unseeded=unseeded)
  print(f'[jev] run {paths["run_label"]}: {len(selected)} of {len(all_names)} tasks, '
        f'recording {"ON" if rec is not None else "OFF"}, run dir {paths["run_dir"]}')
  print(
      f'Starting eval with agent {args.agent_name} and writing to'
      f' {checkpoint_dir}'
  )
  suite_t0 = time.time()
  try:
    suite_utils.run(
        suite,
        agent,
        checkpointer=checkpointer_lib.IncrementalCheckpointer(checkpoint_dir),
        demo_mode=False,
    )
  finally:
    restore()
    if rec is not None:
      rec.close()
  print(
      f'Finished running agent {args.agent_name} on {args.suite_family}'
      f' family. Wrote to {checkpoint_dir}.'
  )
  now = time.time()
  summary = {
      'run_label': paths['run_label'],
      'n_selected': len(selected),
      'n_errored_this_launch': episode_log.n_errored,
      'episode_log_write_errors': episode_log.n_write_errors,
      'suite_seconds': round(now - suite_t0, 1),
      'total_seconds': round(now - wall_t0, 1),
      'recorder': None if rec is None else {
          'steps': rec.n_steps, 'states': rec.n_states, 'calls': rec.n_calls,
          'errors': rec.n_errors},
  }
  print('[jev] ' + json.dumps(summary))
  return summary


def main(argv=None) -> int:
  args = parse_args(argv)
  paths = resolve_paths(args)
  if args.dry_run:
    os.makedirs(paths['runtime'], exist_ok=True)
    prepare_process(paths)
    from jev.baseline import tasks as tasks_lib  # pylint: disable=import-outside-toplevel

    task_registry, all_names, selected = select_tasks(args)
    selection_warnings(task_registry, all_names, selected)
    suite = tasks_lib.create_suite(task_registry, selected, args.n_task_combinations,
                                   args.task_random_seed, args.fixed_task_seed)
    desc = tasks_lib.describe_suite(suite)
    print(f'[jev] dry run: {len(selected)} of {len(all_names)} tasks, '
          f'step budget {sum(d["max_steps"] for d in desc)}; run dir {paths["run_dir"]}')
    for d in desc:
      print(f'  {d["task"]:45s} seed={d["seed"]:<11} max_steps={d["max_steps"]:<4} {d["fingerprint"][:12]}')
    return 0

  # Both checks come before anything touches the device (make_env attaches to the
  # emulator, installs the a11y forwarder and changes device settings).
  os.makedirs(paths['runner'], exist_ok=True)
  _acquire_pidfile(paths['pidfile'])
  try:
    if args.i_own_this_emulator:
      args.emulator_check = 'skipped (--i-own-this-emulator)'
      print(f'[jev] emulator ownership check skipped for emulator-{args.console_port}')
    else:
      args.emulator_check = check_emulator_ownership(paths, args)
      print(f"[jev] emulator-{args.console_port} is ours: pid {args.emulator_check['pid']}")
    os.makedirs(paths['runtime'], exist_ok=True)
    prepare_process(paths)

    def _on_term(signum, frame):  # let finally-blocks flush the recorder
      del frame
      raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)

    env = make_env(args)
    summary = run_with_env(args, paths, env)
    env.close()
  finally:
    _release_pidfile(paths['pidfile'])
  rc = 0
  if summary['recorder'] and summary['recorder']['errors']:
    print(f'[jev] WARNING: {summary["recorder"]["errors"]} recorder error(s); see '
          f'{os.path.join(paths["runner"], "recorder_errors.jsonl")}', file=sys.stderr)
    rc = 3
  if summary['episode_log_write_errors']:
    print(f'[jev] WARNING: {summary["episode_log_write_errors"]} episode-log write error(s); see '
          f'{os.path.join(paths["runner"], "episode_log_errors.jsonl")}', file=sys.stderr)
    rc = 3
  return rc


if __name__ == '__main__':
  sys.exit(main())
