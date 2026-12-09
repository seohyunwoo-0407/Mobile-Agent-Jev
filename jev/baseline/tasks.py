"""Task selection (--tasks / --shard) and suite description.

Import only after bootstrap.pin_upstream().

When sharding can and cannot change a task instance
  upstream suite_utils.create_suite() instantiates EVERY task of the family, each
  with its own seed sha256(f'{seed}_{name}_{i}') % 2**32 fed to random.seed()
  right before generate_random_params(), and only then filters by `tasks`.  So
  the params of a task do not depend on which other tasks are selected.  We
  therefore pass the selected names straight to upstream create_suite(tasks=...).

  What a task writes to the device in initialize_task() is seed-determined only
  if its initialize_task() chain reaches TaskEval.initialize_task(), the one place
  that reseeds `random` with params['seed'] (UP task_evals/task_eval.py:153-157).
  One task of the 116 does not: RetroPlaylistDuration (UP retro_music.py:260-284,
  no super() call) draws its mp3 durations and artists from whatever global
  `random` state the previous task left.  In the sequential 116-task run that is
  the state after its alphabetical predecessor (RetroPlayingQueue, which reseeds
  in its own init).  Such tasks are found generically by unseeded_task_names()
  and select_task_names() keeps each of them in the shard of its alphabetical
  predecessor, directly after it, so a shard reproduces the full-run state.  It
  cannot help when the predecessor does not run in the same process (a --tasks
  list without it, or a resume where the predecessor is already checkpointed);
  predecessor_gaps() reports those cases and hooks.py warns at run time and logs
  a hash of random.getstate() at every episode begin.
  Other known exception (not seed-determined, with or without sharding):
  MarkorCreateFolder puts datetime.now() into its folder name.
"""
import dataclasses
import hashlib
import inspect
import json

from android_world import registry as registry_lib
from android_world import suite_utils

# Tasks whose params contain wall-clock values taken at create_suite() time.
WALL_CLOCK_TASKS = ('MarkorCreateFolder',)
# What unseeded_task_names() returns for the android_world family at UP c4cd0a8f
# (checked by tests/test_shards.py; the selection code uses the detected list).
KNOWN_UNSEEDED_TASKS = ('RetroPlaylistDuration',)


def _init_reaches_reseed(cls) -> bool:
  """True if cls.initialize_task() (following its super() calls) runs TaskEval.initialize_task.

  Static check on the source of each initialize_task override along the MRO: an
  override that neither calls super().initialize_task nor <Base>.initialize_task(self
  ends the chain.
  """
  from android_world.task_evals import task_eval  # pylint: disable=import-outside-toplevel

  for c in cls.__mro__:
    if 'initialize_task' not in c.__dict__:
      continue
    if c is task_eval.TaskEval:
      return True
    try:
      src = inspect.getsource(c.__dict__['initialize_task'])
    except (OSError, TypeError):
      return False
    if 'super().initialize_task' not in src and '.initialize_task(self' not in src:
      return False
  return False


def unseeded_task_names(task_registry) -> list[str]:
  """Tasks whose initialize_task() does not reseed `random` (see module docstring)."""
  return sorted(n for n, cls in task_registry.items() if not _init_reaches_reseed(cls))


def predecessor_gaps(all_names, run_order, unseeded) -> list[dict]:
  """Unseeded tasks in run_order that do not directly follow their full-list predecessor."""
  pred = {all_names[i]: all_names[i - 1] for i in range(1, len(all_names))}
  out = []
  for i, n in enumerate(run_order):
    if n in unseeded and pred.get(n) is not None:
      prev = run_order[i - 1] if i > 0 else None
      if prev != pred[n]:
        out.append({'task': n, 'full_run_predecessor': pred[n], 'runs_after': prev})
  return out


def family_registry(family: str):
  return registry_lib.TaskRegistry().get_registry(family=family)


def ordered_task_names(task_registry) -> list[str]:
  """The fixed task order: alphabetical, as create_suite() sorts the suite."""
  return sorted(task_registry.keys())


def select_task_names(
    all_names: list[str],
    tasks: list[str] | None = None,
    shard: int | None = None,
    num_shards: int | None = None,
    follow_predecessor=(),
) -> list[str]:
  """Subset of the fixed ordered list.

  --tasks keeps the listed names (in the fixed order, not the order given);
  --shard i --num-shards n then keeps positions i, i+n, i+2n, ... of that list
  (0-based i).  Striding spreads the apps (the list is alphabetical, so a
  contiguous block would put all tasks of one app in one shard).
  Exception: a task in `follow_predecessor` (unseeded_task_names()) whose
  full-list predecessor directly precedes it in the (--tasks filtered) list goes
  to that predecessor's shard, where it runs directly after it.
  """
  names = list(all_names)
  if tasks:
    unknown = [t for t in tasks if t not in all_names]
    if unknown:
      raise ValueError(f'unknown task name(s): {unknown}')
    if len(set(tasks)) != len(tasks):
      raise ValueError('duplicate names in --tasks')
    wanted = set(tasks)
    names = [n for n in names if n in wanted]
  if (shard is None) != (num_shards is None):
    raise ValueError('--shard and --num-shards must be given together')
  if num_shards is not None:
    if num_shards < 1 or not 0 <= shard < num_shards:
      raise ValueError(f'need 0 <= shard < num_shards, got {shard} of {num_shards}')
    follow = set(follow_predecessor)
    pred = {all_names[i]: all_names[i - 1] for i in range(1, len(all_names))}
    anchor = {}
    for i, n in enumerate(names):
      if n in follow and i > 0 and names[i - 1] == pred.get(n):
        anchor[n] = anchor[names[i - 1]]
      else:
        anchor[n] = i
    names = [n for n in names if anchor[n] % num_shards == shard]
  return names


def create_suite(
    task_registry,
    names: list[str] | None,
    n_task_combinations: int = 1,
    seed: int | None = 30,
    use_identical_params: bool = False,
):
  """Upstream create_suite with the same arguments UP/run_ma35.py passes.

  names=None (or the complete list) means the whole family, as upstream does
  when --tasks is absent.
  """
  tasks = None
  if names is not None and list(names) != ordered_task_names(task_registry):
    tasks = list(names)
  return suite_utils.create_suite(
      task_registry,
      n_task_combinations=n_task_combinations,
      seed=seed,
      tasks=tasks,
      use_identical_params=use_identical_params,
  )


def _plain(o):
  """JSON fallback that is stable across processes (no memory addresses)."""
  if dataclasses.is_dataclass(o) and not isinstance(o, type):
    return {'__dataclass__': type(o).__name__, **dataclasses.asdict(o)}
  if isinstance(o, (set, frozenset)):
    return sorted(_plain(x) if not isinstance(x, (str, int, float)) else x for x in o)
  if isinstance(o, bytes):
    return {'__bytes_sha256__': hashlib.sha256(o).hexdigest(), 'len': len(o)}
  if hasattr(o, 'tobytes') and hasattr(o, 'mode') and hasattr(o, 'size'):  # PIL image
    return {'__image_sha256__': hashlib.sha256(o.tobytes()).hexdigest(),
            'mode': o.mode, 'size': list(o.size)}
  if hasattr(o, 'isoformat'):
    return o.isoformat()
  if hasattr(o, 'tolist'):
    return o.tolist()
  if hasattr(o, '__dict__'):
    return {'__class__': type(o).__name__, **vars(o)}
  return repr(o)


def params_json(params) -> str:
  return json.dumps(params, default=_plain, sort_keys=True, ensure_ascii=False)


def describe_suite(suite) -> list[dict]:
  """One dict per task instance: what identifies the instance, before init."""
  out = []
  for name, instances in suite.items():
    for i, task in enumerate(instances):
      pj = params_json(task.params)
      try:
        goal = task.goal
      except Exception as e:  # pylint: disable=broad-except
        goal = f'<goal unavailable before initialize_task: {type(e).__name__}: {e}>'
      out.append({
          'task': name,
          'instance': i,
          'seed': task.params.get('seed'),
          'complexity': task.complexity,
          'max_steps': suite_utils._allocate_step_budget(task.complexity),  # pylint: disable=protected-access
          'goal_before_init': goal,
          'params_json': pj,
          'fingerprint': hashlib.sha256(
              (name + '\0' + str(i) + '\0' + pj + '\0' + goal).encode('utf-8')).hexdigest(),
      })
  return out
