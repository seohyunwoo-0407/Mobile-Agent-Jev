"""RetroPlaylistDuration.initialize_task() does not call super().initialize_task(), so it is
never reseeded: the mp3 durations / artists it writes to the device come from whatever the
global `random` state is when it starts.  Show that this state (hence the task instance on
the device) depends on which task ran before it, i.e. on sharding / --tasks / resume.

Device functions are stubbed; the random consumption of the real initialize_task bodies is real.
Not emulated: random consumed by the predecessor's is_successful / tear_down (device pulls).
"""
import sys, os, random, hashlib
sys.dont_write_bytecode = True
J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
from jev.baseline import bootstrap
bootstrap.set_private_tmpdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmp_retro'))
bootstrap.pin_upstream()
from jev.baseline import tasks as tasks_lib
from android_world.task_evals import task_eval
from android_world.task_evals.single import retro_music
from android_world.task_evals.utils import user_data_generation

written = []
task_eval.TaskEval.initialize_device_time = lambda self, env: None
task_eval.TaskEval._initialize_apps = lambda self, env: None
user_data_generation.clear_internal_storage = lambda env: None
retro_music._clear_playlist_dbs = lambda env: None
retro_music._scan_music_directory = lambda env: None
user_data_generation.write_mp3_file_to_device = (
    lambda path, env, title=None, artist=None, duration_milliseconds=None:
    written.append((os.path.basename(path), artist, duration_milliseconds)))


class Env:  # only env.interaction_cache is touched by the base initialize_task
  interaction_cache = ''


reg = tasks_lib.family_registry('android_world')
names = tasks_lib.ordered_task_names(reg)
T = 'RetroPlaylistDuration'
pos = names.index(T)
print('position of', T, 'in the alphabetical list:', pos, '| full-run predecessor:', names[pos - 1])


def durations_after(pred_name, run_pred_init):
  """Fresh suite; optionally run the predecessor's real initialize_task; then T's."""
  suite = tasks_lib.create_suite(reg, None, 1, 30, False)
  if pred_name is not None:
    pred = suite[pred_name][0]
    if run_pred_init:
      try:
        pred.initialize_task(Env())
      except Exception as e:  # other predecessors need a device; fall back to the reseed only
        random.seed(pred.params['seed'])
        return durations_after_state(suite, note=f'(pred init needs device: {type(e).__name__}; seed only)')
    else:
      random.seed(pred.params['seed'])   # what TaskEval.initialize_task leaves behind at least
  return durations_after_state(suite)


def durations_after_state(suite, note=''):
  written.clear()
  t = suite[T][0]
  t.initialize_task(Env())
  sig = hashlib.sha256(repr(written).encode()).hexdigest()[:12]
  return sig, [w[2] for w in written[:4]], [w[1] for w in written[:3]], t.params['seed'], t.goal, note


ref = durations_after(names[pos - 1], run_pred_init=True)
print('FULL RUN ORDER  pred=%-28s sig=%s first durations(ms)=%s artists=%s' % (names[pos - 1], ref[0], ref[1], ref[2]))
ref2 = durations_after(names[pos - 1], run_pred_init=True)
print('  repeat (determinism of this emulation): sig=%s' % ref2[0])
seen = {ref[0]}
for n in (2, 3, 4, 8):
  shard = pos % n
  sel = tasks_lib.select_task_names(names, None, shard, n)
  i = sel.index(T)
  pred = sel[i - 1] if i > 0 else None
  r = durations_after(pred, run_pred_init=False)
  seen.add(r[0])
  print('num_shards=%d shard=%d pred=%-28s sig=%s first durations(ms)=%s artists=%s  same params/seed/goal as full: %s'
        % (n, shard, pred, r[0], r[1], r[2], (r[3], r[4]) == (ref[3], ref[4])))
r = durations_after(None, run_pred_init=False)
seen.add(r[0])
print('first task of a process (--tasks %s, or resume starting here): sig=%s first durations(ms)=%s' % (T, r[0], r[1]))
print('distinct device instances of the same (seed, params, goal):', len(seen))
