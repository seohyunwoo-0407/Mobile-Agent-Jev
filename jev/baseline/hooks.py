"""Wrappers around the unmodified upstream objects (android_world python env).

Import only after bootstrap.pin_upstream().  Nothing here edits upstream code:

  ClientProxy            wraps GUIOwlWrapper.bot (the OpenAI client); adds jev_meta
                         through extra_body and reports request / response
  install_env_hooks      instance-level wrappers of env.get_state / env.execute_action
                         that report the State / JSONAction passing through
  RecordingMobileAgentV3 subclass of MobileAgentV3_M3A that brackets step() and
                         tags the State returned by get_post_transition_state()
  install_task_hooks     replaces suite_utils._run_task (a module global looked up
                         at call time) with a wrapper that knows the task name

All wrappers call the original first and return its result / re-raise its
exception unchanged; recorder callbacks go through Recorder.guard(), which
swallows recorder failures.
"""
import collections
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback

from android_world import constants
from android_world import suite_utils
from android_world.agents import mobile_agent_v3

from jev.baseline import errors as errors_lib
from jev.baseline import recorder as recorder_lib
from jev.baseline import tasks as tasks_lib


# ----------------------------------------------------------------- model client
class _CompletionsProxy:

  def __init__(self, inner, rec):
    self._inner = inner
    self._rec = rec

  def create(self, *args, **kwargs):
    rec = self._rec
    begun = rec.guard(rec.call_begin, kwargs)
    send = kwargs
    if begun is not None:
      meta, entry, prompt = begun
      send = dict(kwargs)
      extra_body = dict(send.get('extra_body') or {})
      extra_body['jev_meta'] = meta
      send['extra_body'] = extra_body
    try:
      response = self._inner.create(*args, **send)
    except BaseException as e:
      if begun is not None:
        rec.guard(rec.call_end, meta, entry, prompt, kwargs, None, e)
      raise
    if begun is not None:
      rec.guard(rec.call_end, meta, entry, prompt, kwargs, response, None)
    return response

  def __getattr__(self, name):
    return getattr(self._inner, name)


class _ChatProxy:

  def __init__(self, inner, rec):
    self._inner = inner
    self.completions = _CompletionsProxy(inner.completions, rec)

  def __getattr__(self, name):
    return getattr(self._inner, name)


class ClientProxy:
  """Stands in for the OpenAI client held in GUIOwlWrapper.bot."""

  def __init__(self, inner, rec):
    self._inner = inner
    self.chat = _ChatProxy(inner.chat, rec)

  def __getattr__(self, name):
    return getattr(self._inner, name)


# -------------------------------------------------------------------------- env
def install_env_hooks(env, rec) -> None:
  """Reports every State / action that passes through this env instance.

  env.execute_action() calls self.get_state() internally, which resolves to the
  instance wrapper as well, so the State used for the actuation is seen too.
  """
  if getattr(env, '_jev_env_hooks', False):
    return
  orig_get_state = env.get_state
  orig_execute_action = env.execute_action

  def get_state(*args, **kwargs):
    t0 = time.time()
    state = orig_get_state(*args, **kwargs)
    t1 = time.time()
    wait = kwargs.get('wait_to_stabilize', args[0] if args else False)
    rec.guard(rec.on_state, state, t0, t1, wait)
    return state

  def execute_action(action):
    rec.guard(rec.on_execute_begin, action)
    error = None
    try:
      return orig_execute_action(action)
    except BaseException as e:
      error = e
      raise
    finally:
      rec.guard(rec.on_execute_end, error)

  env.get_state = get_state
  env.execute_action = execute_action
  env._jev_env_hooks = True  # pylint: disable=protected-access


# ------------------------------------------------------------------------ agent
class RecordingMobileAgentV3(mobile_agent_v3.MobileAgentV3_M3A):
  """MobileAgentV3_M3A with step() bracketed by the recorder. No logic of its own."""

  _jev_rec = None

  def get_post_transition_state(self):
    rec = self._jev_rec
    if rec is None:
      return super().get_post_transition_state()
    rec.guard(rec.set_state_hint, 'before')
    try:
      return super().get_post_transition_state()
    finally:
      rec.guard(rec.set_state_hint, None)

  def step(self, goal):
    rec = self._jev_rec
    if rec is None:
      return super().step(goal)
    # Same expression upstream uses for step_idx at the top of step().
    rec.guard(rec.begin_step, len(self.info_pool.action_history), goal)
    try:
      result = super().step(goal)
    except BaseException as e:
      rec.guard(rec.end_step, None, e, self.info_pool)
      raise
    rec.guard(rec.end_step, result, None, self.info_pool)
    return result


# --------------------------------------------------------------------- episodes
def _nan_to_none(v):
  if isinstance(v, float) and math.isnan(v):
    return None
  try:
    if v is not None and v != v:  # numpy NaN
      return None
  except Exception:  # pylint: disable=broad-except
    pass
  if hasattr(v, 'item'):
    try:
      return v.item()
    except Exception:  # pylint: disable=broad-except
      return str(v)
  return v


def random_state_sha256() -> str:
  """Short hash of the global `random` state (does not consume random numbers)."""
  return hashlib.sha256(repr(random.getstate()).encode('ascii')).hexdigest()[:16]


class EpisodeLog:
  """episodes.jsonl (begin/end events) and errors.jsonl. Written in both modes.

  A failed write (e.g. a transient NFS error) never reaches the suite loop: it is
  printed, appended to episode_log_errors.jsonl if possible, counted in
  n_write_errors, and the episode / checkpoint proceed as upstream would.
  """

  def __init__(self, runner_dir, run_label):
    self.dir = os.path.abspath(runner_dir)
    os.makedirs(self.dir, exist_ok=True)
    self.run_label = run_label
    self.episodes_path = os.path.join(self.dir, 'episodes.jsonl')
    self.errors_path = os.path.join(self.dir, 'errors.jsonl')
    self.write_errors_path = os.path.join(self.dir, 'episode_log_errors.jsonl')
    self._attempts = collections.Counter()
    if os.path.exists(self.episodes_path):
      with open(self.episodes_path, encoding='utf-8') as f:
        for line in f:
          try:
            ev = json.loads(line)
          except ValueError:
            continue
          if ev.get('event') == 'begin':
            self._attempts[(ev.get('task'), ev.get('instance'))] += 1
    self.n_errored = 0
    self.n_write_errors = 0

  def _append(self, path, obj):
    with open(path, 'a', encoding='utf-8') as f:
      f.write(json.dumps(obj, ensure_ascii=False, default=str) + '\n')
      f.flush()
      os.fsync(f.fileno())

  def note_write_error(self, where, ctx=None):
    """Records a failed episode-log write; never raises."""
    self.n_write_errors += 1
    tb = traceback.format_exc()
    ident = {k: (ctx or {}).get(k) for k in ('task', 'instance', 'attempt', 'episode_dir')}
    print(f'[jev] ERROR writing the episode log ({where}, {ident}); the run continues:\n{tb}',
          file=sys.stderr, flush=True)
    try:
      with open(self.write_errors_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps({'time': recorder_lib._iso(time.time()), 'where': where,  # pylint: disable=protected-access
                            **ident, 'traceback': tb}, default=str) + '\n')
    except Exception:  # pylint: disable=broad-except
      pass

  def _safe_append(self, path, obj, where, ctx):
    try:
      self._append(path, obj)
    except Exception:  # pylint: disable=broad-except
      self.note_write_error(where, ctx)

  def begin(self, task, instance, extra=None) -> dict:
    key = (task.name, instance)
    attempt = self._attempts[key]
    self._attempts[key] += 1
    episode_dir = task.name
    if instance:
      episode_dir += f'_i{instance}'
    if attempt:
      episode_dir += f'__retry{attempt}'
    now = time.time()
    try:
      goal = task.goal
    except Exception as e:  # pylint: disable=broad-except
      goal = f'<unavailable: {type(e).__name__}: {e}>'
    ctx = {
        'run': self.run_label,
        'task': task.name,
        'instance': instance,
        'attempt': attempt,
        'episode_dir': episode_dir,
        't_start': now,
        'seed': task.params.get(constants.EpisodeConstants.SEED),
        'complexity': task.complexity,
        'max_steps': suite_utils._allocate_step_budget(task.complexity),  # pylint: disable=protected-access
        'initialized': False,
        'goal': None,
        'random_state_after_init_sha256': None,
    }
    try:
      pj = tasks_lib.params_json(task.params)
    except Exception as e:  # pylint: disable=broad-except
      pj = f'<params_json failed: {type(e).__name__}: {e}>'
    self._safe_append(self.episodes_path, {
        'event': 'begin', **ctx, **(extra or {}),
        'time': recorder_lib._iso(now),  # pylint: disable=protected-access
        'goal_before_init': goal,
        'params_json': pj,
    }, 'episodes.jsonl begin', ctx)
    return ctx

  def end(self, ctx, task, result, device_error=None) -> None:
    now = time.time()
    exc_info = result.get(constants.EpisodeConstants.EXCEPTION_INFO)
    errored = exc_info is not None
    cause = errors_lib.classify_exception(exc_info) if errored else ''
    ev = {
        'event': 'end',
        **{k: ctx[k] for k in ('run', 'task', 'instance', 'attempt', 'episode_dir',
                               't_start', 'seed', 'max_steps', 'initialized',
                               'random_state_after_init_sha256')},
        't_end': now,
        'time': recorder_lib._iso(now),  # pylint: disable=protected-access
        'goal': result.get(constants.EpisodeConstants.GOAL),
        'is_successful': _nan_to_none(result.get(constants.EpisodeConstants.IS_SUCCESSFUL)),
        'episode_length': _nan_to_none(result.get(constants.EpisodeConstants.EPISODE_LENGTH)),
        'run_time': _nan_to_none(result.get(constants.EpisodeConstants.RUN_TIME)),
        'errored': errored,
        'error_cause': cause,
        'error_last_line': errors_lib.last_line(exc_info),
    }
    self._safe_append(self.episodes_path, ev, 'episodes.jsonl end', ctx)
    if errored:
      self.n_errored += 1
      self._safe_append(self.errors_path, {
          'time': ev['time'],
          **{k: ctx[k] for k in ('run', 'task', 'instance', 'attempt', 'episode_dir')},
          'goal': ev['goal'],
          'cause': cause,
          'cause_help': errors_lib.CAUSE_HELP.get(cause, ''),
          'last_line': ev['error_last_line'],
          'device_error': device_error,
          'excluded_from_denominator': True,
          'traceback': str(exc_info),
      }, 'errors.jsonl', ctx)
      print(f"[jev] ERRORED task {ctx['task']} (attempt {ctx['attempt']}): cause={cause}; "
            f"{ev['error_last_line']}  -> excluded from the success denominator "
            '(upstream behaviour)', flush=True)


def install_task_hooks(agent, episode_log, rec=None, all_names=None, unseeded=()):
  """Wraps suite_utils._run_task. Returns a function that restores the original.

  The inner hook runs where OLD's agent.begin_episode(task.name) ran: after
  task.initialize_task(), before agent.reset() / set_max_steps().  It only sets
  the trajectory-folder name (agent.task_name[goal] = task name; upstream keys
  that dict by the goal string, which 9 tasks share and 6 tasks change during
  initialize_task) and tells the recorder which task is running.

  The outer part logs the episode (begin / end events; a log-write failure is
  caught, see EpisodeLog), a hash of the global `random` state at episode begin
  and after initialize_task, and warns when a task whose initialize_task does
  not reseed `random` (tasks_lib.unseeded_task_names) does not run directly
  after its alphabetical predecessor in this process (--tasks without it, or a
  resume that skips the checkpointed predecessor): its device instance then
  differs from the sequential 116-task run.
  """
  original = suite_utils._run_task  # pylint: disable=protected-access
  seen = collections.Counter()
  unseeded = set(unseeded)
  names = list(all_names or [])
  pred = {names[i]: names[i - 1] for i in range(1, len(names))}
  state = {'prev': None}

  def _run_task(task, run_episode, env, demo_mode):
    instance = seen[task.name]
    seen[task.name] += 1
    prev = state['prev']
    state['prev'] = task.name
    extra = {'random_state_sha256': None, 'prev_task_in_process': prev,
             'reseeds_random': task.name not in unseeded}
    try:
      extra['random_state_sha256'] = random_state_sha256()
      if task.name in unseeded:
        expected = pred.get(task.name)
        extra['full_run_predecessor'] = expected
        extra['predecessor_ok'] = prev == expected
        if prev != expected:
          print(f'[jev] WARNING: {task.name}.initialize_task() does not reseed `random`; it runs '
                f'after {prev!r} instead of its full-run predecessor {expected!r} in this '
                'process, so the songs/durations it writes to the device differ from the '
                'sequential 116-task run (random_state_sha256 in episodes.jsonl).',
                file=sys.stderr, flush=True)
    except Exception:  # pylint: disable=broad-except
      episode_log.note_write_error('episode begin bookkeeping', {'task': task.name})
    try:
      ctx = episode_log.begin(task, instance, extra)
    except Exception:  # pylint: disable=broad-except
      episode_log.note_write_error('episodes.jsonl begin', {'task': task.name})
      ctx = {'run': episode_log.run_label, 'task': task.name, 'instance': instance,
             'attempt': None, 'episode_dir': task.name + (f'_i{instance}' if instance else ''),
             't_start': time.time(), 'seed': None, 'complexity': None, 'max_steps': None,
             'initialized': False, 'goal': None, 'random_state_after_init_sha256': None}

    def run_episode_hooked(t):
      ctx['initialized'] = True
      ctx['goal'] = t.goal
      try:
        ctx['random_state_after_init_sha256'] = random_state_sha256()
      except Exception:  # pylint: disable=broad-except
        pass
      agent.task_name[t.goal] = t.name
      if rec is not None:
        rec.guard(rec.begin_episode, ctx['task'], ctx['instance'], ctx['attempt'],
                  ctx['episode_dir'], t.goal, ctx['max_steps'])
      return run_episode(t)

    try:
      result = original(task, run_episode_hooked, env, demo_mode)
    finally:
      device_error = None
      if rec is not None:
        device_error = rec.last_execute_error
        rec.guard(rec.end_episode)
    try:
      episode_log.end(ctx, task, result, device_error=device_error)
    except Exception:  # pylint: disable=broad-except
      episode_log.note_write_error('episodes.jsonl end', ctx)
    return result

  suite_utils._run_task = _run_task  # pylint: disable=protected-access

  def restore():
    suite_utils._run_task = original  # pylint: disable=protected-access

  return restore
