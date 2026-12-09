"""Fake device for the offline A->B orchestrator tests (no emulator, no adb, no GPU).

Import only after jev.baseline.bootstrap.pin_upstream().

FakeEnv subclasses the REAL upstream interface.AsyncAndroidEnv and replaces only the
device primitives (_get_state, reset, hide_automation_ui, display_message,
logical_screen_size); get_state(), _get_stable_state() (with short sleeps) and
execute_action() are the upstream methods, and actuation.execute_adb_action is replaced
by FakeEnv.actuate, which records the JSONAction and moves to the next screen.

Screens are real States recorded by checks/a11y_probe (1080x2400 screenshot + forest proto
rebuilt from the saved dict), plus one synthetic forest ('ZERO': an app window with no
actionable node).  A screen entry may be {'first': A, 'then': B}: the stable read returns
A, every later read returns B (used for the no-app-content re-read).

FakeTask has the TaskEval attributes suite_utils / EpisodeLog / install_task_hooks use.
(Ideas from jev/baseline/tests/fake_world.py; nothing imported from it.)
"""
from __future__ import annotations

import copy
import json
import os
import re
import stat

import numpy as np
from PIL import Image
from google.protobuf import json_format

from android_env.proto.a11y import android_accessibility_forest_pb2
from android_world.env import actuation
from android_world.env import interface
from android_world.env import representation_utils

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
PROBE = os.path.join(J, 'checks', 'a11y_probe')

SCREENS = {
    'HOME': 'crawl_ContactsAddContact_00',
    'CONTACTS': 'crawl_ContactsAddContact_01',         # h_region scroller
    'SLIDER': 'crawl_ClockTimerEntry_08',              # h_region slider
    'KB': 'crawl_MarkorCreateNote_05',                 # keyboard shown, 1 editable
    'MARKOR_EDIT': 'crawl_MarkorCreateNote_02',        # 1 editable, can scroll up, no keyboard
    'ED3': 'crawl_ExpenseDeleteMultiple_04',           # 3 editables
    'BIG': 'crawl_SimpleCalendarAddOneEvent_01',       # 51 candidates -> grouped Q2
    'NOAPP': 'crawl_VlcCreatePlaylist_04',             # no app content
    'WIFI': 'crawl_SystemWifiTurnOn_01',
}


def _zero_forest_dict():
  """An app window whose only node is a non-actionable container: 0 candidates."""
  return {'windows': [{
      'bounds_in_screen': {'right': 1080, 'bottom': 2400}, 'id': 900,
      'window_type': 'TYPE_APPLICATION', 'is_active': True, 'is_focused': True,
      'tree': {'nodes': [{'bounds_in_screen': {'right': 1080, 'bottom': 2400},
                          'class_name': 'android.widget.FrameLayout',
                          'package_name': 'com.example.blank', 'is_visible_to_user': True,
                          'is_enabled': True, 'window_id': 900}]}}]}


def load_screens() -> dict:
  """name -> {'state_id', 'pixels', 'forest' (proto), 'forest_dict'}."""
  want = {v: k for k, v in SCREENS.items()}
  dicts = {}
  with open(os.path.join(PROBE, 'forests.jsonl'), encoding='utf-8') as f:
    for line in f:
      m = re.match(r'\{"state_id": "([^"]+)"', line)
      if m and m.group(1) in want:
        dicts[m.group(1)] = json.loads(line)['forest']
  out = {}
  for name, sid in SCREENS.items():
    pixels = np.array(Image.open(os.path.join(PROBE, 'screens', sid + '.png')).convert('RGB'))
    forest = json_format.ParseDict(dicts[sid],
                                   android_accessibility_forest_pb2.AndroidAccessibilityForest())
    out[name] = {'state_id': sid, 'pixels': pixels, 'forest': forest, 'forest_dict': dicts[sid]}
  zd = _zero_forest_dict()
  out['ZERO'] = {'state_id': 'synthetic_zero',
                 'pixels': np.full((2400, 1080, 3), 200, dtype=np.uint8),
                 'forest': json_format.ParseDict(
                     zd, android_accessibility_forest_pb2.AndroidAccessibilityForest()),
                 'forest_dict': json_format.MessageToDict(
                     json_format.ParseDict(
                         zd, android_accessibility_forest_pb2.AndroidAccessibilityForest()),
                     preserving_proto_field_name=True)}
  return out


class _NoController:
  """Any use of the controller would be a device call the fake does not expect."""

  def __getattr__(self, name):
    raise AssertionError(f'unexpected controller access: {name}')


class FakeEnv(interface.AsyncAndroidEnv):

  def __init__(self, screens: dict):
    super().__init__(_NoController())
    self.screens_db = screens
    self.plan = ['HOME']          # screen names of the current episode, advanced per actuation
    self.pos = 0
    self.calls = []
    self.actions = []             # (episode tag, step-free JSONAction dict) per actuation
    self.fail_actuation = {}      # actuation index (in this episode) -> exception message
    self.fail_display = False     # display_message raises (overlay broadcast failure)
    self.n_actuations = 0
    self._stable_done = False
    self._last_pixels = None
    self.tag = None

  # ---- episode control (called by FakeTask.initialize_task)
  def set_plan(self, tag, plan, fail_actuation=None, fail_display=False):
    self.tag = tag
    self.plan = list(plan)
    self.pos = 0
    self.n_actuations = 0
    self.fail_actuation = dict(fail_actuation or {})
    self.fail_display = fail_display
    self._stable_done = False
    self._prior_state = None

  def current_name(self):
    entry = self.plan[min(self.pos, len(self.plan) - 1)]
    if isinstance(entry, dict):
      return entry['then'] if self._stable_done else entry['first']
    return entry

  # ---- device primitives
  def reset(self, go_home: bool = False):
    self.calls.append(f'reset(go_home={go_home})')
    self.interaction_cache = ''
    self._prior_state = None

  def _get_state(self):
    name = self.current_name()
    self.calls.append(f'_get_state[{name}]')
    sc = self.screens_db[name]
    if self._last_pixels is not None:   # a driver that reuses its frame buffer
      self._last_pixels[:] = 0
    fresh = sc['pixels'].copy()
    self._last_pixels = fresh
    forest = copy.deepcopy(sc['forest'])
    ui = representation_utils.forest_to_ui_elements(forest, exclude_invisible_elements=True)
    return interface.State(pixels=fresh, forest=forest, ui_elements=ui, auxiliaries={})

  def _get_stable_state(self, stability_threshold=3, sleep_duration=0.01, timeout=1.0):
    st = super()._get_stable_state(stability_threshold, sleep_duration, timeout)
    self._stable_done = True
    return st

  def hide_automation_ui(self) -> None:
    self.calls.append('hide_automation_ui')

  def display_message(self, message: str, header: str = '') -> None:
    self.calls.append(f'display_message({header!r}, {message!r})')
    if self.fail_display:
      raise RuntimeError('fake adb: broadcast failed (exit status 255)')

  @property
  def logical_screen_size(self):
    return (1080, 2400)

  def close(self) -> None:
    self.calls.append('close')

  # ---- actuation layer (replaces actuation.execute_adb_action)
  def actuate(self, action, ui_elements, screen_size, controller):
    del ui_elements, controller
    assert tuple(screen_size) == (1080, 2400)
    idx = self.n_actuations
    self.n_actuations += 1
    d = {k: v for k, v in vars(action).items() if v is not None}
    self.actions.append((self.tag, d))
    self.calls.append(f'actuate({action!r})')
    if idx in self.fail_actuation:
      raise RuntimeError(self.fail_actuation[idx])
    self.pos += 1
    self._stable_done = False


def install_fake_actuation(env: FakeEnv):
  """interface.AsyncAndroidEnv.execute_action looks up actuation.execute_adb_action at call time."""
  actuation.execute_adb_action = env.actuate


class FakeTask:
  """What suite_utils._run_task, EpisodeLog and install_task_hooks use of a TaskEval."""

  start_on_home_screen = False

  def __init__(self, name, goal, complexity, plan, success=None, fail_actuation=None,
               fail_display=False, seed=1234, fail_init=None):
    self.name = name
    self._goal = goal
    self.complexity = complexity
    self.plan = plan
    self.success = success or (lambda env: False)
    self.fail_actuation = fail_actuation
    self.fail_display = fail_display
    self.fail_init = fail_init
    self.params = {'seed': seed, 'goal': goal}
    self.initialized = 0
    self.torn_down = 0

  @property
  def goal(self):
    return self._goal

  def initialize_task(self, env):
    self.initialized += 1
    if self.fail_init:
      raise RuntimeError(self.fail_init)
    env.set_plan(self.name, self.plan, self.fail_actuation, self.fail_display)

  def is_successful(self, env):
    return 1.0 if self.success(env) else 0.0

  def tear_down(self, env):
    del env
    self.torn_down += 1


def make_fake_adb(directory: str) -> tuple[str, str]:
  """An `adb` executable that logs its arguments and fails device commands. (path, log)."""
  os.makedirs(directory, exist_ok=True)
  fake = os.path.join(directory, 'adb')
  log = os.path.join(directory, 'calls.log')
  with open(fake, 'w') as f:
    f.write('#!/bin/bash\n'
            f'echo "$@" >> "{log}"\n'
            'for a in "$@"; do if [ "$a" = "-s" ]; then echo "fake device error"; exit 1; fi; done\n'
            'exit 0\n')
  os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
  return fake, log
