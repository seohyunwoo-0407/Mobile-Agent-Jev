#!/usr/bin/env python
"""Accessibility-tree probe against the PRISTINE upstream android_world_v3.5 code.

Run with /home/hyunwoo/miniconda3/envs/android_world/bin/python.

Phases
  timing : create the env exactly like run_ma35.py (emulator_setup=False), call the
           state getters the baseline loop uses, time them, dump the states.
  crawl  : for a list of tasks (seed 30, android_world family) initialise the task,
           reset to home like episode_runner/agent.reset, record the state, open the
           task's first app, then take up to N random clicks on visible clickable
           nodes (bbox centre), record every state, tear the task down.

Outputs (all under --out):
  timing.json, probe_states.jsonl          (timing phase)
  states.jsonl, forests.jsonl, errors.jsonl, tasks.jsonl, screens/*.png  (crawl)

Nothing is imported from outside upstream except the python env's site-packages
(android_env etc.).  No model, no GPU.
"""
import argparse
import dataclasses
import json
import os
import random
import re
import sys
import time
import traceback

UP = ('/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/'
      'Mobile-Agent-v3.5/android_world_v3.5')
sys.path.insert(0, UP)
import android_world  # noqa: E402

assert os.path.realpath(android_world.__file__).startswith(
    os.path.realpath(UP) + os.sep), android_world.__file__

os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GRPC_TRACE'] = 'none'

from absl import logging as absl_logging  # noqa: E402

absl_logging.set_verbosity(absl_logging.WARNING)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from google.protobuf import json_format  # noqa: E402

from android_world import registry  # noqa: E402
from android_world import suite_utils  # noqa: E402
from android_world.agents import base_agent  # noqa: E402
from android_world.env import adb_utils  # noqa: E402
from android_world.env import env_launcher  # noqa: E402
from android_world.env import interface  # noqa: E402
from android_world.env import representation_utils  # noqa: E402

try:
  from android_world.agents import m3a_utils  # noqa: E402
  _validate = m3a_utils.validate_ui_element
  _VALIDATE_SRC = 'upstream m3a_utils.validate_ui_element'
except Exception as _e:  # pylint: disable=broad-except
  _validate = None
  _VALIDATE_SRC = f'import failed: {_e!r}'

ADB_PATH = os.path.expanduser('~/Android/Sdk/platform-tools/adb')

# Task order: one task per app first (21 apps), then a second task for apps
# that have several tasks.  30 in total.
TASKS = [
    'AudioRecorderRecordAudio', 'BrowserMultiply', 'CameraTakePhoto',
    'ClockTimerEntry', 'ContactsAddContact', 'ExpenseAddSingle',
    'FilesDeleteFile', 'MarkorCreateNote', 'NotesIsTodo', 'OsmAndFavorite',
    'RecipeAddSingleRecipe', 'RetroCreatePlaylist',
    'SaveCopyOfReceiptTaskEval', 'SimpleCalendarAddOneEvent',
    'SimpleDrawProCreateDrawing', 'SimpleSmsReply',
    'SportsTrackerActivitiesOnDate', 'SystemWifiTurnOn',
    'SystemCopyToClipboard', 'TasksDueOnDate', 'VlcCreatePlaylist',
    # second round
    'ExpenseDeleteMultiple', 'MarkorEditNote', 'RecipeDeleteMultipleRecipes',
    'SimpleCalendarDeleteEvents', 'SimpleSmsSendReceivedAddress',
    'SystemBluetoothTurnOn', 'FilesMoveFile', 'ContactsNewContactDraft',
    'ClockStopWatchRunning',
]

# Labels the random crawler must not click (would break the probe itself or
# change global device state).  The emulator is started with -read-only, so
# nothing persists anyway; this is defence in depth.
_DENY = re.compile(
    r'airplane|flight mode|factory|erase|reset|uninstall|developer|power off|'
    r'restart|reboot|shut ?down|emergency|force stop|disable|'
    r'clear (storage|data|cache)|language|locale|font size|display size|'
    r'screen lock|accessibility|usb debugging|bug report|turn off',
    re.I)
_SYSTEMUI = 'com.android.systemui'


class _ProbeAgent(base_agent.EnvironmentInteractingAgent):
  """Only used to call the upstream get_post_transition_state() verbatim."""

  def step(self, goal):
    raise NotImplementedError


def _jsonable(o):
  if isinstance(o, (np.integer,)):
    return int(o)
  if isinstance(o, (np.floating,)):
    return float(o)
  if isinstance(o, np.ndarray):
    return o.tolist()
  return str(o)


def _forest_dict(forest):
  if forest is None:
    return None
  return json_format.MessageToDict(forest, preserving_proto_field_name=True)


def _window_summary(forest):
  out = []
  if forest is None:
    return out
  for w in forest.windows:
    nodes = w.tree.nodes
    pk = ''
    for n in nodes:
      if n.package_name:
        pk = n.package_name
        break
    out.append(dict(
        id=w.id, window_type=int(w.window_type), title=w.title, layer=w.layer,
        is_active=w.is_active, is_focused=w.is_focused, n_nodes=len(nodes),
        package=pk,
        bounds=[w.bounds_in_screen.left, w.bounds_in_screen.top,
                w.bounds_in_screen.right, w.bounds_in_screen.bottom]))
  return out


class Recorder:

  def __init__(self, env, out, states_name):
    self.env = env
    self.out = out
    os.makedirs(os.path.join(out, 'screens'), exist_ok=True)
    self.f_states = open(os.path.join(out, states_name), 'a')
    self.f_forest = open(
        os.path.join(out, states_name.replace('states', 'forests')), 'a')
    self.n = 0

  def record(self, state, *, prefix, task, app, step, action, read_s,
             extra=None):
    env = self.env
    sid = f'{prefix}_{task}_{step:02d}'
    t = time.time()
    logical = env.logical_screen_size
    t_logical = time.time() - t
    t = time.time()
    physical = env.device_screen_size
    t_physical = time.time() - t
    t = time.time()
    fg = env.foreground_activity_name
    t_fg = time.time() - t
    try:
      orientation = env.orientation
    except Exception as e:  # pylint: disable=broad-except
      orientation = repr(e)
    png = os.path.join('screens', sid + '.png')
    Image.fromarray(state.pixels).save(os.path.join(self.out, png))
    ui = [dataclasses.asdict(e) for e in state.ui_elements]
    rec = dict(
        state_id=sid, task=task, app=app, step=step, action=action,
        screenshot=png, pixels_shape=list(state.pixels.shape),
        logical_screen_size=list(logical),
        physical_screen_size=list(physical), orientation=orientation,
        foreground_activity=fg,
        read_seconds=read_s, t_logical_size=t_logical,
        t_physical_size=t_physical, t_foreground=t_fg,
        forest_is_none=state.forest is None,
        n_windows=(len(state.forest.windows) if state.forest is not None
                   else 0),
        n_forest_nodes=(sum(len(w.tree.nodes) for w in state.forest.windows)
                        if state.forest is not None else 0),
        windows=_window_summary(state.forest),
        n_ui_elements=len(ui), ui_elements=ui, wall_time=time.time())
    if extra:
      rec.update(extra)
    self.f_states.write(json.dumps(rec, default=_jsonable) + '\n')
    self.f_states.flush()
    self.f_forest.write(json.dumps(
        dict(state_id=sid, forest=_forest_dict(state.forest)),
        default=_jsonable) + '\n')
    self.f_forest.flush()
    self.n += 1
    return rec


def make_env(console, grpc):
  t = time.time()
  env = env_launcher.load_and_setup_env(
      console_port=console, emulator_setup=False, adb_path=ADB_PATH,
      grpc_port=grpc)
  return env, time.time() - t


def _times(fn, n):
  out = []
  last = None
  for _ in range(n):
    t = time.time()
    last = fn()
    out.append(time.time() - t)
  return out, last


def timing_phase(env, out, t_env):
  rec = Recorder(env, out, 'probe_states.jsonl')
  agent = _ProbeAgent(env)
  agent.transition_pause = None  # run_ma35.py line: agent.transition_pause = None
  res = dict(
      android_world_file=android_world.__file__,
      validate_ui_element=_VALIDATE_SRC,
      env_create_seconds=t_env, screens={})

  def measure(name):
    r = {}
    ts, st = _times(lambda: env.get_state(wait_to_stabilize=False), 10)
    r['get_state_no_stabilize_s'] = ts
    r['n_ui_elements'] = len(st.ui_elements)
    r['forest_is_none'] = st.forest is None
    rec.record(st, prefix='probe', task=name, app=name, step=0,
               action=dict(type='none'), read_s=ts[-1])
    ts, st2 = _times(lambda: agent.get_post_transition_state(), 5)
    r['get_post_transition_state_pause_None_s'] = ts
    ts, st3 = _times(lambda: env.get_state(wait_to_stabilize=True), 5)
    r['get_state_stabilize_s'] = ts
    rec.record(st3, prefix='probe', task=name, app=name, step=1,
               action=dict(type='none_stable'), read_s=ts[-1])
    # Breakdown.
    ts, forest = _times(lambda: env.controller.get_a11y_forest(), 10)
    r['get_a11y_forest_only_s'] = ts
    ts, els = _times(
        lambda: representation_utils.forest_to_ui_elements(
            forest, exclude_invisible_elements=True), 10)
    r['forest_to_ui_elements_s'] = ts
    try:
      raw = env.controller._original_env  # pylint: disable=protected-access
      ts, _ = _times(lambda: raw.step(interface._get_no_op_action()), 10)  # pylint: disable=protected-access
      r['raw_android_env_step_pixels_only_s'] = ts
    except Exception as e:  # pylint: disable=broad-except
      r['raw_android_env_step_pixels_only_s'] = repr(e)
    ts, _ = _times(lambda: env.logical_screen_size, 5)
    r['logical_screen_size_s'] = ts
    ts, _ = _times(lambda: env.device_screen_size, 5)
    r['device_screen_size_s'] = ts
    ts, _ = _times(lambda: env.foreground_activity_name, 5)
    r['foreground_activity_name_s'] = ts
    r['logical_screen_size'] = list(env.logical_screen_size)
    r['device_screen_size'] = list(env.device_screen_size)
    r['foreground_activity'] = env.foreground_activity_name
    res['screens'][name] = r
    print(name, {k: (round(float(np.median(v)), 3) if isinstance(v, list)
                     and v and isinstance(v[0], float) else v)
                 for k, v in r.items()}, flush=True)

  env.reset(go_home=True)
  env.hide_automation_ui()
  time.sleep(2.0)
  measure('home')
  for app in ('settings', 'markor', 'simple calendar pro'):
    try:
      adb_utils.launch_app(app, env.controller)
      time.sleep(3.0)
      measure(app.replace(' ', '_'))
    except Exception:  # pylint: disable=broad-except
      res['screens'][app] = dict(error=traceback.format_exc())
      print('ERROR', app, traceback.format_exc(), flush=True)
  adb_utils.press_home_button(env.controller)
  with open(os.path.join(out, 'timing.json'), 'w') as f:
    json.dump(res, f, indent=1, default=_jsonable)


def _clip_center(b, w, h):
  x0, x1 = max(b[0], 0), min(b[2], w)
  y0, y1 = max(b[1], 0), min(b[3], h)
  return int((x0 + x1) / 2), int((y0 + y1) / 2)


def click_candidates(forest, screen_wh):
  """Visible, enabled, clickable raw-forest nodes with an on-screen bbox.

  Superset of the clickable UIElements: forest_to_ui_elements() drops
  non-leaf nodes that have no content description and are not scrollable.
  """
  w, h = screen_wh
  cands = []
  for win in forest.windows:
    nodes = {n.unique_id: n for n in win.tree.nodes}

    def desc_text(n, depth=0):
      parts = []
      if n.text:
        parts.append(n.text)
      if n.content_description:
        parts.append(n.content_description)
      if depth < 6:
        for c in n.child_ids:
          if c in nodes:
            parts.extend(desc_text(nodes[c], depth + 1))
      return parts

    for n in win.tree.nodes:
      if not (n.is_clickable and n.is_visible_to_user and n.is_enabled):
        continue
      b = n.bounds_in_screen
      if (b.left >= b.right or b.top >= b.bottom or b.left >= w or
          b.right <= 0 or b.top >= h or b.bottom <= 0):
        continue
      label = ' | '.join(desc_text(n))[:200]
      in_ui = bool((not n.child_ids) or n.content_description or
                   n.is_scrollable)
      cands.append(dict(
          unique_id=n.unique_id, window_id=win.id,
          window_type=int(win.window_type), package=n.package_name,
          class_name=n.class_name, text=n.text,
          content_description=n.content_description,
          resource_name=n.view_id_resource_name, label_with_descendants=label,
          bbox=[b.left, b.top, b.right, b.bottom], in_ui_elements=in_ui,
          n_children=len(n.child_ids)))
  return cands


def crawl_task(env, rec, name, task, rng, n_clicks, errors_f):
  info = dict(task=name, goal=None, app_names=None, ok_init=False,
              ok_teardown=False, n_states=0, t_start=time.time())
  try:
    info['app_names'] = list(task.app_names)
    info['goal'] = task.goal
  except Exception:  # pylint: disable=broad-except
    info['goal_error'] = traceback.format_exc()
  app = info['app_names'][0] if info['app_names'] else None
  activity = adb_utils.get_adb_activity(app) if app else None
  target_pkg = adb_utils.extract_package_name(activity) if activity else None
  info['target_activity'] = activity
  info['target_pkg'] = target_pkg

  def log_error(where):
    tb = traceback.format_exc()
    errors_f.write(json.dumps(dict(task=name, where=where, error=tb,
                                   wall_time=time.time())) + '\n')
    errors_f.flush()
    print(f'  ERROR in {where}: {tb.splitlines()[-1]}', flush=True)

  step = 0

  def read_and_record(action, stabilize_timing=False):
    nonlocal step
    t = time.time()
    st = env.get_state(wait_to_stabilize=False)
    dt = time.time() - t
    extra = {}
    # Second read right after: was the tree settled?
    t = time.time()
    st2 = env.get_state(wait_to_stabilize=False)
    extra['reread_seconds'] = time.time() - t
    extra['reread_ui_equal'] = bool(st.ui_elements == st2.ui_elements)
    extra['reread_pixels_equal'] = bool(np.array_equal(st.pixels, st2.pixels))
    extra['reread_n_ui_elements'] = len(st2.ui_elements)
    if stabilize_timing:
      t = time.time()
      st3 = env.get_state(wait_to_stabilize=True)
      extra['stable_read_seconds'] = time.time() - t
      extra['stable_ui_equal_first'] = bool(st.ui_elements == st3.ui_elements)
    extra['target_pkg'] = target_pkg
    r = rec.record(st, prefix='crawl', task=name, app=app, step=step,
                   action=action, read_s=dt, extra=extra)
    step += 1
    info['n_states'] += 1
    return st, r

  try:
    t = time.time()
    task.initialize_task(env)
    info['init_seconds'] = time.time() - t
    info['ok_init'] = True
  except Exception:  # pylint: disable=broad-except
    info['init_seconds'] = time.time() - t
    log_error('initialize_task')

  if info['ok_init']:
    try:
      # Same as episode_runner.run_episode -> MobileAgentV3_M3A.reset(True).
      env.reset(go_home=True)
      env.hide_automation_ui()
      time.sleep(2.0)
      st, r = read_and_record(dict(type='reset_go_home'),
                              stabilize_timing=True)
      if app:
        adb_utils.launch_app(app, env.controller)
        time.sleep(3.0)  # the baseline loop waits 3 s after an action
        st, r = read_and_record(dict(type='open_app', app_name=app),
                                stabilize_timing=True)
      clicks = 0
      backs = 0
      relaunches = 0
      while clicks < n_clicks:
        fg_pkg = (r['foreground_activity'] or '').split('/')[0]
        if target_pkg and fg_pkg != target_pkg:
          if backs < 6:
            adb_utils.press_back_button(env.controller)
            backs += 1
            time.sleep(2.0)
            st, r = read_and_record(dict(type='back', reason='left_app',
                                         foreground_pkg=fg_pkg))
            fg_pkg = (r['foreground_activity'] or '').split('/')[0]
            if fg_pkg == target_pkg:
              continue
          if relaunches < 2:
            adb_utils.launch_app(app, env.controller)
            relaunches += 1
            time.sleep(3.0)
            st, r = read_and_record(dict(type='open_app', app_name=app,
                                         reason='relaunch_after_leaving'))
            continue
          break
        wh = tuple(r['logical_screen_size'])
        cands = click_candidates(st.forest, wh)
        usable = [c for c in cands if c['package'] != _SYSTEMUI and
                  not _DENY.search(c['label_with_descendants'] or '')]
        if not usable:
          if backs < 6:
            adb_utils.press_back_button(env.controller)
            backs += 1
            time.sleep(2.0)
            st, r = read_and_record(dict(type='back',
                                         reason='no_click_candidate',
                                         n_candidates=len(cands)))
            continue
          break
        c = rng.choice(usable)
        x, y = _clip_center(c['bbox'], *wh)
        adb_utils.tap_screen(x, y, env.controller)
        clicks += 1
        time.sleep(2.0)
        st, r = read_and_record(dict(
            type='click', x=x, y=y, target=c, n_candidates=len(cands),
            n_usable=len(usable)))
    except Exception:  # pylint: disable=broad-except
      log_error('crawl')

  try:
    t = time.time()
    task.tear_down(env)
    info['teardown_seconds'] = time.time() - t
    info['ok_teardown'] = True
  except Exception:  # pylint: disable=broad-except
    info['teardown_seconds'] = time.time() - t
    log_error('tear_down')
  info['t_end'] = time.time()
  info['seconds'] = info['t_end'] - info['t_start']
  return info


def crawl_phase(env, out, args):
  rec = Recorder(env, out, 'states.jsonl')
  errors_f = open(os.path.join(out, 'errors.jsonl'), 'a')
  tasks_path = os.path.join(out, 'tasks.jsonl')
  done = set()
  if os.path.exists(tasks_path):
    for line in open(tasks_path):
      done.add(json.loads(line)['task'])
  tasks_f = open(tasks_path, 'a')
  names = args.tasks.split(',') if args.tasks else TASKS
  names = names[:args.max_tasks]
  reg = registry.TaskRegistry().get_registry(
      registry.TaskRegistry.ANDROID_WORLD_FAMILY)
  # Same call as run_ma35.py (n_task_combinations=1, seed=30).
  suite = suite_utils.create_suite(
      reg, n_task_combinations=1, seed=args.task_seed, tasks=names,
      use_identical_params=False)
  deadline = time.time() + args.budget_min * 60
  for name in names:
    if name in done:
      print('skip (done)', name, flush=True)
      continue
    if time.time() > deadline:
      print('time budget exhausted before', name, flush=True)
      tasks_f.write(json.dumps(dict(task=name, skipped='time_budget')) + '\n')
      tasks_f.flush()
      continue
    if name not in suite:
      print('not in suite', name, flush=True)
      continue
    print(f'=== {name}  (remaining {deadline - time.time():.0f}s)', flush=True)
    rng = random.Random(f'{args.crawl_seed}_{name}')
    try:
      info = crawl_task(env, rec, name, suite[name][0], rng, args.steps,
                        errors_f)
    except Exception:  # pylint: disable=broad-except
      info = dict(task=name, fatal=traceback.format_exc())
      print('  FATAL', traceback.format_exc(), flush=True)
    tasks_f.write(json.dumps(info, default=_jsonable) + '\n')
    tasks_f.flush()
    print(f'  init_ok={info.get("ok_init")} states={info.get("n_states")}'
          f' init={info.get("init_seconds", -1):.1f}s'
          f' teardown={info.get("teardown_seconds", -1):.1f}s'
          f' total={info.get("seconds", -1):.1f}s', flush=True)
  try:
    adb_utils.press_home_button(env.controller)
  except Exception:  # pylint: disable=broad-except
    pass
  print('crawl finished, states recorded this run:', rec.n, flush=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--console', type=int, default=5560)
  ap.add_argument('--grpc', type=int, default=8560)
  ap.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
  ap.add_argument('--phase', choices=['timing', 'crawl', 'all'], default='all')
  ap.add_argument('--budget_min', type=float, default=45.0)
  ap.add_argument('--max_tasks', type=int, default=30)
  ap.add_argument('--steps', type=int, default=6)
  ap.add_argument('--task_seed', type=int, default=30)
  ap.add_argument('--crawl_seed', type=int, default=0)
  ap.add_argument('--tasks', default='')
  args = ap.parse_args()
  print('android_world from', android_world.__file__, flush=True)
  env, t_env = make_env(args.console, args.grpc)
  print(f'env created in {t_env:.1f}s', flush=True)
  try:
    if args.phase in ('timing', 'all'):
      timing_phase(env, args.out, t_env)
    if args.phase in ('crawl', 'all'):
      crawl_phase(env, args.out, args)
  finally:
    env.close()
  print('DONE', flush=True)


if __name__ == '__main__':
  main()
