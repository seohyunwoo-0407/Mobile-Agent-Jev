#!/usr/bin/env python
"""A->B loop (S2) on AndroidWorld: entry script (contract ab-contract-v4, section 6.1).

Run with the android_world python (scripts/ab_run.sh does it):

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      -m jev.ab.orchestrator.run_ab --run-name NAME --engine-url http://127.0.0.1:8021 \
      --console-port 5554 --grpc-port 8554 [--tasks A,B] [--shard I --num-shards N]

The S0 runner code is reused by import and never edited: path resolution, pid file,
emulator-ownership check, process preparation (private TMPDIR, sys.path pin on the
upstream clone, adb guard that blocks `adb kill-server`), task selection / sharding,
env creation, EpisodeLog and the suite_utils._run_task hook.

Outputs: <results-root>/<run-name>[/shard-<i>of<n>]/runner/ (steps.jsonl, calls.jsonl,
trees/, screens/, episodes.jsonl, errors.jsonl, checkpoint/, launches/).
Resume = the same command (completed episodes are skipped; errored ones re-run).
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import signal  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402

_J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _J not in sys.path:
  sys.path.insert(0, _J)

from jev.baseline import bootstrap  # noqa: E402

DEFAULT_RESULTS_ROOT = os.path.join(bootstrap.J_ROOT, 'results', 'ab')


def _bool(v):
  if isinstance(v, bool):
    return v
  if v.lower() in ('1', 'true', 'yes', 'on'):
    return True
  if v.lower() in ('0', 'false', 'no', 'off'):
    return False
  raise argparse.ArgumentTypeError(f'not a boolean: {v}')


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  g = p.add_argument_group('run location')
  g.add_argument('--run-name', default='')
  g.add_argument('--run-dir', default='', help='explicit run dir (overrides root/name/shard)')
  g.add_argument('--results-root', default=DEFAULT_RESULTS_ROOT)
  g = p.add_argument_group('engine')
  g.add_argument('--engine-url', default='', help='e.g. http://127.0.0.1:8021')
  g.add_argument('--engine-timeout', type=float, default=900.0)
  g = p.add_argument_group('emulator and suite (same meaning as the S0 runner)')
  g.add_argument('--console-port', type=int, default=None)
  g.add_argument('--grpc-port', type=int, default=None)
  g.add_argument('--i-own-this-emulator', action='store_true')
  g.add_argument('--adb-path', default=bootstrap.ADB_PATH)
  g.add_argument('--suite-family', default='android_world')
  g.add_argument('--tasks', default='', help='comma-separated task names (default: all)')
  g.add_argument('--shard', type=int, default=None)
  g.add_argument('--num-shards', type=int, default=None)
  g.add_argument('--n-task-combinations', type=int, default=1)
  g.add_argument('--task-random-seed', type=int, default=30)
  g.add_argument('--fixed-task-seed', type=_bool, nargs='?', const=True, default=False)
  g = p.add_argument_group('agent')
  g.add_argument('--wait-after-action', type=float, default=3.0)
  g.add_argument('--extra-settle-s', type=float, default=0.0)
  g.add_argument('--type-mode', choices=('auto', 'always_tap'), default='auto')
  g.add_argument('--mask-q1', type=_bool, default=True)
  g.add_argument('--fallback-operator', type=_bool, default=False)
  g.add_argument('--fallback-threshold', type=float, default=0.5)
  g.add_argument('--b-reverse-check', type=_bool, default=False)
  g.add_argument('--alphabet', default=None, help='session override (default: the engine\'s)')
  g.add_argument('--q1-candidates', default=None, help='session override (default: engine\'s)')
  g.add_argument('--q2-none', type=_bool, default=None,
                 help="session override: offer B's Q2 the 'none of the elements above matches' option "
                      "(v4; default: the engine's, on)")
  g.add_argument('--record-after-state', type=_bool, default=True)
  g.add_argument('--replan-policy', choices=('every_step', 'shadow', 'rules'), default='every_step',
                 help='v5: every_step = A at every step; rules = A only when a rule fires, else B '
                      'continues A\'s Then list; shadow = A at every step, the rules and a B read of '
                      'the Then list are logged (offline evaluation)')
  g.add_argument('--replan-rules', default=None,
                 help='comma-separated rule names (default: agent.DEFAULT_REPLAN_RULES)')
  g.add_argument('--replan-q1-threshold', type=float, default=0.9)
  g.add_argument('--replan-q2-threshold', type=float, default=0.9)
  g.add_argument('--replan-max-skip', type=int, default=3)
  g.add_argument('--b-context', choices=('trunk', 'after_a'), default=None,
                 help='v8 session override: ask B after the trunk (spec) or right after A\'s turn (B sees the '
                      'screen)')
  g.add_argument('--q2-group-none', type=_bool, default=None,
                 help='v8 session override: grouped Q2 offers the none option in every group')
  g.add_argument('--a-format', choices=('short', 'long'), default=None,
                 help='v8 session override (2026-12-10): A section text; long = no length limits, '
                      'Observation first (raise the engine\'s --a-max-new-tokens with it)')
  g.add_argument('--a-cands', type=_bool, default=None,
                 help='v8 session override (2026-12-10): A also sees the screen-element list before writing; '
                      'B\'s Q1 does not repeat it')
  g.add_argument('--infeasible-guard', type=_bool, default=False,
                 help='v8 (2026-12-10): A\'s Status text says a missing app / element is no reason for infeasible '
                      '(session override), and infeasible at step 0 or with an action in Next does not end the episode')
  g.add_argument('--cascade', type=_bool, default=False,
                 help='v8 (2026-12-10): weak Q2 none -> B\'s best element; kept none / low element confidence / no '
                      'candidates on click or long_press -> operator coordinates (after A\'s turn)')
  g.add_argument('--cascade-threshold', type=float, default=0.5)
  g.add_argument('--none-accept', type=float, default=0.9)
  g.add_argument('--app-q2', type=_bool, default=False,
                 help='v8: open_app without an Argument -> B picks the app from the app list (not masked)')
  g.add_argument('--swipe-rule', choices=('v8', 'v9', 'v5'), default='v8',
                 help='v9 (2026-12-14): swipe from the centre of the scrollable region, 45%% of its size; no region '
                      'or cannot scroll that way -> not made (A is told); notification shade opened -> Back. '
                      'v5: as v9, a sideways swipe needs a sideways scroller, and a swipe the screen cannot make is '
                      'masked in Q1')
  g.add_argument('--swipe-names', choices=('finger', 'content', 'finger_v5'), default=None,
                 help='v9 session override: swipe_up/down named by finger motion or by content (show_below/above)')
  g.add_argument('--a-note', type=_bool, default=None,
                 help='v9 session override: A\'s instruction has the rule about the system note (needs --progress)')
  g.add_argument('--q2-scroll', type=_bool, default=False,
                 help='v9: Q2 none kept (element not on the screen) -> B picks a scroll direction instead of the '
                      'operator')
  g.add_argument('--progress', type=_bool, default=False,
                 help='v9: screen-change / revisit detection: note to A, blocked options in Q1 / Q2')
  g.add_argument('--stuck-limit', type=int, default=0,
                 help='v9: this many no-progress steps in a row end the episode (0 = never)')
  g.add_argument('--arg-reask', type=_bool, default=False,
                 help='v9: B reads type but A\'s Argument is none -> A\'s turn writes only the text (short decode)')
  g.add_argument('--no-infeasible-steps', type=int, default=0,
                 help='v9: infeasible before this step is not accepted (A asked once more with a note)')
  g.add_argument('--type-fix', type=_bool, default=False,
                 help='v9: currency sign dropped from a pure amount; typing again into the field just typed into clears it first')
  # v4 features (Notion v4 page; all off by default = v9 behaviour)
  g.add_argument('--verify-mode', choices=('off', 'shadow', 'enforce'), default='off',
                 help='v4 F1: V questions on the step prefix P (A\'s conclusion hidden); shadow = record only')
  g.add_argument('--verify-events', default='',
                 help='v4 F1: comma list of completion, infeasible, transition, pre_action')
  g.add_argument('--verify-accept', type=float, default=0.9,
                 help='v4 F1: A\'s done is accepted with V\'s P(A) >= this')
  g.add_argument('--reasoning-policy', choices=('off', 'risk'), default='off',
                 help='v4 F2: risk = one re-planning A call on a rejected done/infeasible, a held action, a stuck run')
  g.add_argument('--max-replans-per-step', type=int, default=1, help='v4 F2: re-planning A calls per step')
  g.add_argument('--subgoal-tracking', type=_bool, default=False,
                 help='v4 F3: Plan items pending / attempted / verified (B question + V check), shown to A')
  # v5 (brief "v5"; all off by default = v4 / v9 behaviour; see jev/ab/orchestrator/agent_v5.py)
  g.add_argument('--prefix-mode', choices=('legacy', 'shared'), default=None,
                 help='v5 session override: shared = the step prefix P (trunk, screen, elements) is built first and '
                      'A, V and the recovery call continue it')
  g.add_argument('--action-check', type=_bool, default=False,
                 help='v5 3.2: an operator tap / a type without a field already tried here without progress is not '
                      'executed')
  g.add_argument('--scroll-memory', type=_bool, default=False,
                 help='v5 3.3: a swipe that no longer moves the list, or a third reversal, is masked; A is told')
  g.add_argument('--none-policy', choices=('v9', 'classify'), default='v9',
                 help='v5 3.4: classify = B is asked why it chose none and the cause picks the route')
  g.add_argument('--input-fix', type=_bool, default=False,
                 help='v5 3.5: text checks (headers, no field, extension field, text position)')
  g.add_argument('--exec-verify', type=_bool, default=False,
                 help='v5 4.1: CPU check of the previous action; a definite FAIL goes to A\'s note')
  g.add_argument('--verify-policy', choices=('v4', 'v5'), default='v4',
                 help='v5 4.2-4.4: request conditions checked by the CPU, the v5 completion question, held actions '
                      'never executed')
  g.add_argument('--recovery-mode', choices=('retry', 'reasoning', 'manager'), default='retry',
                 help='v5 5.3/5.4: retry = A again with a note (v4); reasoning / manager = a recovery call on P')
  g.add_argument('--recovery-per-episode', type=int, default=0,
                 help='v5 5.5: recovery calls per episode (0 = no episode cap, v4)')
  g.add_argument('--stuck-recovery', choices=('note', 'off', 'recovery'), default='note',
                 help='v5: at the stuck limit: note (v4), off (end as stuck), recovery (a recovery call replaces A)')
  g.add_argument('--slow-triggers', default='',
                 help='v5 5.2: comma list of wrong_app, no_progress, none_plan')
  g.add_argument('--transition-policy', choices=('v5', 'shadow', 'v6'), default='v5',
                 help='v6: what blocks an action and counts as no progress: v5 (same screen + action), v6 (executed '
                      'transitions, confirmed progress, cycles, checked delivery), shadow (v5 decides, v6 is logged)')
  g.add_argument('--keep-ime-labels', default='Delete', help='comma-separated; "" = none')
  g.add_argument('--dry-run', action='store_true',
                 help='print tasks and step budgets (and /health if --engine-url); no device')
  return p


def parse_args(argv=None) -> argparse.Namespace:
  args = build_parser().parse_args(argv)
  args.task_list = [t.strip() for t in args.tasks.split(',') if t.strip()] or None
  args.keep_ime = tuple(t.strip() for t in args.keep_ime_labels.split(',') if t.strip())
  # Attributes read by the S0 helpers (resolve_paths, select_tasks, make_env).
  args.perform_emulator_setup = False
  if (args.shard is None) != (args.num_shards is None):
    raise SystemExit('--shard and --num-shards must be given together')
  if args.num_shards is not None and not 0 <= args.shard < args.num_shards:
    raise SystemExit(f'need 0 <= --shard < --num-shards, got {args.shard} of {args.num_shards}')
  if not args.run_dir and not args.run_name:
    raise SystemExit('--run-name (or --run-dir) is required')
  if not args.dry_run and not args.engine_url:
    raise SystemExit('--engine-url is required (unless --dry-run)')
  if not args.dry_run and (args.console_port is None or args.grpc_port is None):
    raise SystemExit('--console-port and --grpc-port are required')
  return args


def make_client(args):
  from jev.ab.engine.client import EngineClient  # pylint: disable=import-outside-toplevel

  return EngineClient(args.engine_url, timeout=args.engine_timeout)


def check_engine(client) -> dict:
  from jev.ab.core.prompts import PROMPT_VERSION  # pylint: disable=import-outside-toplevel

  health = client.health()
  if health.get('prompt_version') != PROMPT_VERSION:
    raise SystemExit(f"engine prompt_version {health.get('prompt_version')!r} != "
                     f'{PROMPT_VERSION!r} of this orchestrator: refusing to run')
  return health


def session_overrides(args) -> dict:
  out = {}
  if args.alphabet:
    out['alphabet'] = args.alphabet
  if args.q1_candidates:
    out['q1_candidates'] = args.q1_candidates
  if args.q2_none is not None:
    out['q2_none'] = bool(args.q2_none)
  if getattr(args, 'b_context', None):
    out['b_context'] = args.b_context
  if getattr(args, 'q2_group_none', None) is not None:
    out['q2_group_none'] = bool(args.q2_group_none)
  if getattr(args, 'a_format', None):
    out['a_format'] = args.a_format
  if getattr(args, 'a_cands', None) is not None:
    out['a_cands'] = bool(args.a_cands)
  if getattr(args, 'infeasible_guard', False):
    out['infeasible_guard'] = True
  if getattr(args, 'swipe_names', None):
    out['swipe_names'] = args.swipe_names
  if getattr(args, 'a_note', None) is not None:
    out['a_note'] = bool(args.a_note)
  if getattr(args, 'prefix_mode', None):
    out['prefix_mode'] = args.prefix_mode
  return out


def replan_kwargs(args) -> dict:
  from jev.ab.orchestrator.agent import DEFAULT_REPLAN_RULES  # pylint: disable=import-outside-toplevel

  rules = DEFAULT_REPLAN_RULES if args.replan_rules is None else tuple(
      r.strip() for r in args.replan_rules.split(',') if r.strip())
  return {'replan_policy': args.replan_policy, 'replan_rules': rules,
          'replan_q1_threshold': args.replan_q1_threshold,
          'replan_q2_threshold': args.replan_q2_threshold,
          'replan_max_skip': args.replan_max_skip}


def build_agent(args, env, client, rec, **extra):
  from jev.ab.orchestrator.agent import AbAgent  # pylint: disable=import-outside-toplevel

  return AbAgent(env, client, rec, name='ab_v2',
                 wait_after_action_seconds=args.wait_after_action,
                 extra_settle_seconds=args.extra_settle_s, type_mode=args.type_mode,
                 mask_q1=args.mask_q1, fallback_operator=args.fallback_operator,
                 fallback_threshold=args.fallback_threshold, reverse_check=args.b_reverse_check,
                 session_overrides=session_overrides(args),
                 record_after_state=args.record_after_state, keep_ime_labels=args.keep_ime,
                 app_q2=bool(getattr(args, 'app_q2', False)),
                 infeasible_guard=bool(getattr(args, 'infeasible_guard', False)),
                 cascade=bool(getattr(args, 'cascade', False)),
                 cascade_threshold=float(getattr(args, 'cascade_threshold', 0.5)),
                 none_accept=float(getattr(args, 'none_accept', 0.9)),
                 swipe_rule=getattr(args, 'swipe_rule', 'v8') or 'v8',
                 q2_scroll=bool(getattr(args, 'q2_scroll', False)),
                 progress=bool(getattr(args, 'progress', False)),
                 stuck_limit=int(getattr(args, 'stuck_limit', 0) or 0),
                 arg_reask=bool(getattr(args, 'arg_reask', False)),
                 no_infeasible_steps=int(getattr(args, 'no_infeasible_steps', 0) or 0),
                 type_fix=bool(getattr(args, 'type_fix', False)),
                 verify_mode=getattr(args, 'verify_mode', 'off') or 'off',
                 verify_events=tuple(e.strip() for e in (getattr(args, 'verify_events', '') or '').split(',')
                                     if e.strip()),
                 verify_accept=float(getattr(args, 'verify_accept', 0.9)),
                 reasoning_policy=getattr(args, 'reasoning_policy', 'off') or 'off',
                 max_replans_per_step=int(getattr(args, 'max_replans_per_step', 1)),
                 subgoal_tracking=bool(getattr(args, 'subgoal_tracking', False)),
                 action_check=bool(getattr(args, 'action_check', False)),
                 scroll_memory=bool(getattr(args, 'scroll_memory', False)),
                 none_policy=getattr(args, 'none_policy', 'v9') or 'v9',
                 input_fix=bool(getattr(args, 'input_fix', False)),
                 exec_verify=bool(getattr(args, 'exec_verify', False)),
                 verify_policy=getattr(args, 'verify_policy', 'v4') or 'v4',
                 recovery_mode=getattr(args, 'recovery_mode', 'retry') or 'retry',
                 recovery_per_episode=int(getattr(args, 'recovery_per_episode', 0) or 0),
                 stuck_recovery=getattr(args, 'stuck_recovery', 'note') or 'note',
                 slow_triggers=tuple(t.strip() for t in (getattr(args, 'slow_triggers', '') or '').split(',')
                                     if t.strip()),
                 transition_policy=getattr(args, 'transition_policy', 'v5') or 'v5',
                 **replan_kwargs(args), **extra)


def run_with_env(args, paths, env, client, health, agent_extra=None, suite_hook=None) -> dict:
  """Everything after the env exists (mirrors S0 run_baseline._run_with_env).

  agent_extra / suite_hook exist for the offline tests only.
  """
  from android_world import checkpointer as checkpointer_lib  # pylint: disable=import-outside-toplevel
  from android_world import suite_utils  # pylint: disable=import-outside-toplevel
  from jev.ab.core import candidates as candidates_lib  # pylint: disable=import-outside-toplevel
  from jev.ab.core.prompts import PROMPT_VERSION  # pylint: disable=import-outside-toplevel
  from jev.ab.orchestrator.recorder import AbRecorder  # pylint: disable=import-outside-toplevel
  from jev.baseline import hooks  # pylint: disable=import-outside-toplevel
  from jev.baseline import run_baseline as s0  # pylint: disable=import-outside-toplevel
  from jev.baseline import tasks as tasks_lib  # pylint: disable=import-outside-toplevel

  wall_t0 = time.time()
  for key in ('runner', 'checkpoint', 'launches'):
    os.makedirs(paths[key], exist_ok=True)
  task_registry, all_names, selected = s0.select_tasks(args)
  unseeded = tasks_lib.unseeded_task_names(task_registry)
  gaps = s0.selection_warnings(task_registry, all_names, selected)
  suite = tasks_lib.create_suite(task_registry, selected,
                                 n_task_combinations=args.n_task_combinations,
                                 seed=args.task_random_seed,
                                 use_identical_params=args.fixed_task_seed)
  suite.suite_family = args.suite_family
  if list(suite.keys()) != selected:
    raise RuntimeError('suite order differs from the selected task list')
  if suite_hook is not None:
    suite_hook(suite)

  rec = AbRecorder(paths['runner'], paths['run_label'])
  agent = build_agent(args, env, client, rec, **(agent_extra or {}))
  stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
  launch = {
      'time': stamp, 'argv': sys.argv, 'args': dict(vars(args)), 'paths': paths,
      'pid': os.getpid(), 'host': socket.gethostname(), 'python': sys.executable,
      'upstream_root': bootstrap.UP_ROOT, 'engine_url': args.engine_url,
      'engine_health': health, 'prompt_version': PROMPT_VERSION,
      'extractor_version': candidates_lib.EXTRACTOR_VERSION,
      'agent_class': type(agent).__name__,
      'agent_config': {k: getattr(agent, k) for k in (
          'wait_after_action_seconds', 'extra_settle_seconds', 'type_mode', 'mask_q1',
          'fallback_operator', 'fallback_threshold', 'reverse_check', 'session_overrides',
          'record_after_state', 'keep_ime_labels', 'transition_pause', 'replan_policy',
          'replan_rules', 'replan_q1_threshold', 'replan_q2_threshold', 'replan_max_skip', 'app_q2', 'infeasible_guard', 'cascade', 'cascade_threshold', 'none_accept',
          'swipe_rule', 'q2_scroll', 'progress', 'stuck_limit', 'arg_reask', 'no_infeasible_steps', 'type_fix',
          'verify_mode', 'verify_events', 'verify_accept', 'reasoning_policy', 'max_replans_per_step',
          'subgoal_tracking', 'action_check', 'scroll_memory', 'none_policy', 'input_fix', 'exec_verify',
          'verify_policy', 'recovery_mode', 'recovery_per_episode', 'stuck_recovery', 'slow_triggers',
          'transition_policy')},
      'n_family_tasks': len(all_names), 'selected_tasks': selected,
      'unseeded_tasks': unseeded, 'unseeded_predecessor_gaps': gaps,
      'suite': tasks_lib.describe_suite(suite),
      'checkpoint_files_at_start': sorted(os.listdir(paths['checkpoint'])),
  }
  with open(os.path.join(paths['launches'], f'launch_{stamp}_{os.getpid()}.json'), 'w',
            encoding='utf-8') as f:
    json.dump(launch, f, ensure_ascii=False, indent=1, default=str)

  episode_log = hooks.EpisodeLog(paths['runner'], paths['run_label'])
  restore = hooks.install_task_hooks(agent, episode_log, rec, all_names=all_names,
                                     unseeded=unseeded)
  print(f'[jev-ab] run {paths["run_label"]}: {len(selected)} of {len(all_names)} tasks, '
        f'engine {args.engine_url} ({health.get("backend")}), run dir {paths["run_dir"]}',
        flush=True)
  suite_t0 = time.time()
  try:
    suite_utils.run(suite, agent,
                    checkpointer=checkpointer_lib.IncrementalCheckpointer(paths['checkpoint']),
                    demo_mode=False)
  finally:
    restore()
    rec.guard(agent.close_session, 'run_end')
    rec.close()
  now = time.time()
  summary = {
      'run_label': paths['run_label'], 'n_selected': len(selected),
      'n_errored_this_launch': episode_log.n_errored,
      'episode_log_write_errors': episode_log.n_write_errors,
      'suite_seconds': round(now - suite_t0, 1), 'total_seconds': round(now - wall_t0, 1),
      'recorder': {'steps': rec.n_steps, 'states': rec.n_states, 'calls': rec.n_calls,
                   'errors': rec.n_errors},
  }
  print('[jev-ab] ' + json.dumps(summary), flush=True)
  return summary


def main(argv=None) -> int:
  from jev.baseline import run_baseline as s0  # pylint: disable=import-outside-toplevel

  args = parse_args(argv)
  paths = s0.resolve_paths(args)
  if args.dry_run:
    os.makedirs(paths['runtime'], exist_ok=True)
    s0.prepare_process(paths)
    from jev.baseline import tasks as tasks_lib  # pylint: disable=import-outside-toplevel

    task_registry, all_names, selected = s0.select_tasks(args)
    s0.selection_warnings(task_registry, all_names, selected)
    suite = tasks_lib.create_suite(task_registry, selected, args.n_task_combinations,
                                   args.task_random_seed, args.fixed_task_seed)
    desc = tasks_lib.describe_suite(suite)
    print(f'[jev-ab] dry run: {len(selected)} of {len(all_names)} tasks, step budget '
          f'{sum(d["max_steps"] for d in desc)}; run dir {paths["run_dir"]}')
    for d in desc:
      print(f'  {d["task"]:45s} seed={d["seed"]:<11} max_steps={d["max_steps"]:<4}')
    if args.engine_url:
      health = check_engine(make_client(args))
      print('[jev-ab] engine health: ' + json.dumps(health))
    return 0

  os.makedirs(paths['runner'], exist_ok=True)
  s0._acquire_pidfile(paths['pidfile'])  # pylint: disable=protected-access
  try:
    if args.i_own_this_emulator:
      args.emulator_check = 'skipped (--i-own-this-emulator)'
    else:
      args.emulator_check = s0.check_emulator_ownership(paths, args)
      print(f"[jev-ab] emulator-{args.console_port} is ours: pid {args.emulator_check['pid']}")
    os.makedirs(paths['runtime'], exist_ok=True)
    # private TMPDIR, upstream pin, adb guard (blocks `adb kill-server`): before make_env
    s0.prepare_process(paths)
    client = make_client(args)
    health = check_engine(client)

    def _on_term(signum, frame):
      del frame
      raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)
    env = s0.make_env(args)
    try:
      summary = run_with_env(args, paths, env, client, health)
    finally:
      env.close()
  finally:
    s0._release_pidfile(paths['pidfile'])  # pylint: disable=protected-access
  rc = 0
  if summary['recorder']['errors']:
    print(f"[jev-ab] WARNING: {summary['recorder']['errors']} recorder error(s); see "
          f"{os.path.join(paths['runner'], 'recorder_errors.jsonl')}", file=sys.stderr)
    rc = 3
  if summary['episode_log_write_errors']:
    rc = 3
  return rc


if __name__ == '__main__':
  sys.exit(main())
