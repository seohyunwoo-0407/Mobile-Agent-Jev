"""Passive recorder for the baseline run (android_world python env).

Import only after bootstrap.pin_upstream().

It never calls the device and never changes what the agent receives: hooks.py
hands it the objects the agent itself obtained (State, JSONAction, request,
response) and it stores copies.

Main-thread cost per observation is a pixel copy (about 1 ms), a protobuf
SerializeToString and a few dict operations.  PNG / gzip encoding and all file
writes run on one background thread in submission order, so a line in
steps.jsonl is only written after every file it refers to is complete.

Files under <run_dir>/runner/
  steps.jsonl                              one line per agent step (format jev.step.v1)
  calls.jsonl                              one line per model request attempt, with the prompt text
  trees/<episode>/step_NNN_<kind>.json.gz  forest dict + ui_elements (format jev.tree.v1)
  screens/<episode>/step_NNN_<kind>.png    env pixels, lossless
  recorder_errors.jsonl                    only if the recorder itself failed somewhere
kind: before = State returned by agent.get_post_transition_state() (the Operator's
               screenshot is saved by upstream from this very object)
      exec   = State env.execute_action() fetched right before the actuation
      after  = State the agent fetched after the 3 s wait (Reflector's 2nd image)
"""
import atexit
import base64
import dataclasses
import datetime
import gzip
import hashlib
import json
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np
from PIL import Image
from google.protobuf import json_format

from android_world.agents import mobile_agent_v3
from android_world.agents import mobile_agent_v3_agent as roles_lib

TREE_FORMAT = 'jev.tree.v1'
STEP_FORMAT = 'jev.step.v1'
CALL_FORMAT = 'jev.call.v1'

ROLES = ('manager', 'operator', 'reflector', 'notetaker')

# Distinguishing clause of each role prompt (mobile_agent_v3_agent.py lines 82,
# 223, 312, 355).  Manager, Operator and Reflector share the same FIRST sentence,
# so the 'Your goal is to ...' clause is what tells them apart.
ROLE_MARKERS = (
    ('manager', 'Your goal is to track progress and devise high-level plans'),
    ('operator', 'Your goal is to decide the next action to perform'),
    ('reflector', 'Your goal is to verify whether the last action produced the expected behavior'),
    ('notetaker', 'Your goal is to take notes of important content'),
)
_ROLE_HEAD_CHARS = 400  # the clause sits in the first line of the prompt


def detect_role(prompt_text) -> str:
  """Role of a predict_mm call, from its prompt.  'unknown' if no single match."""
  if not isinstance(prompt_text, str):
    return 'unknown'
  head = prompt_text[:_ROLE_HEAD_CHARS]
  hits = [role for role, marker in ROLE_MARKERS if marker in head]
  return hits[0] if len(hits) == 1 else 'unknown'


def forest_to_dict(forest):
  """Same call as checks/a11y_probe/probe.py:_forest_dict."""
  if forest is None:
    return None
  return json_format.MessageToDict(forest, preserving_proto_field_name=True)


def _jsonable(o):
  if isinstance(o, np.integer):
    return int(o)
  if isinstance(o, np.floating):
    return float(o)
  if isinstance(o, np.ndarray):
    return o.tolist()
  if isinstance(o, (set, frozenset, tuple)):
    return list(o)
  if isinstance(o, bytes):
    return {'__bytes_b64__': base64.b64encode(o).decode('ascii')}
  if dataclasses.is_dataclass(o) and not isinstance(o, type):
    return dataclasses.asdict(o)
  return str(o)


def _dumps(obj) -> str:
  return json.dumps(obj, ensure_ascii=False, default=_jsonable)


def _iso(t: float) -> str:
  return datetime.datetime.fromtimestamp(t).isoformat(timespec='milliseconds')


def action_to_dict(action) -> dict:
  """Non-null fields of a JSONAction (what JSONAction.json_str() keeps)."""
  return {k: v for k, v in vars(action).items() if v is not None}


class _Writer:
  """Runs submitted jobs in order on one background thread."""

  def __init__(self, on_error, asynchronous=True, max_pending=64):
    self._on_error = on_error
    self._async = asynchronous
    self._closed = False
    if asynchronous:
      # Bounded: one pending job can hold a 7.8 MB screenshot.
      self._q = queue.Queue(maxsize=max_pending)
      self._thread = threading.Thread(target=self._loop, name='jev-recorder', daemon=True)
      self._thread.start()

  def _run(self, fn, args):
    try:
      fn(*args)
    except Exception:  # pylint: disable=broad-except
      self._on_error('writer:' + getattr(fn, '__name__', '?'), traceback.format_exc())

  def _loop(self):
    while True:
      item = self._q.get()
      try:
        if item is None:
          return
        self._run(*item)
      finally:
        self._q.task_done()

  def submit(self, fn, *args):
    if self._closed:
      self._on_error('writer:submit', 'submit after close: ' + getattr(fn, '__name__', '?'))
      return
    if self._async:
      self._q.put((fn, args))
    else:
      self._run(fn, args)

  def flush(self):
    if self._async and not self._closed:
      self._q.join()

  def close(self):
    if self._closed:
      return
    if self._async:
      self._q.join()
      self._q.put(None)
      self._thread.join(timeout=60)
    self._closed = True


class Recorder:
  """Collects one record per agent step.  All public methods are called by hooks.py."""

  def __init__(self, runner_dir, run_label, exec_screens=True, asynchronous=True,
               png_compress_level=1):
    self.dir = os.path.abspath(runner_dir)
    self.run_label = run_label
    self.exec_screens = exec_screens
    self.png_compress_level = png_compress_level
    os.makedirs(os.path.join(self.dir, 'trees'), exist_ok=True)
    os.makedirs(os.path.join(self.dir, 'screens'), exist_ok=True)
    self._steps_f = open(os.path.join(self.dir, 'steps.jsonl'), 'a', encoding='utf-8')
    self._calls_f = open(os.path.join(self.dir, 'calls.jsonl'), 'a', encoding='utf-8')
    self._err_lock = threading.Lock()
    self.n_errors = 0
    self.n_steps = 0
    self.n_states = 0
    self.n_calls = 0
    self._writer = _Writer(self._note_error, asynchronous=asynchronous)
    self._episode = None
    self._step = None
    self._state_hint = None
    self._in_execute = False
    self._loose_calls = 0
    self._seq = 0
    self._exec_rec = None
    self._warned_shape = False
    self.last_execute_error = None
    atexit.register(self.close)

  # ---------------------------------------------------------------- safety
  def _note_error(self, where, tb, ctx=None):
    with self._err_lock:
      self.n_errors += 1
      try:
        with open(os.path.join(self.dir, 'recorder_errors.jsonl'), 'a', encoding='utf-8') as f:
          f.write(_dumps({'time': _iso(time.time()), 'where': where, **(ctx or {}),
                          'traceback': tb}) + '\n')
      except Exception:  # pylint: disable=broad-except
        pass
    print(f'[jev-recorder] ERROR in {where} (run continues, record incomplete):\n{tb}',
          file=sys.stderr, flush=True)

  def guard(self, fn, *args, **kwargs):
    """Runs a recorder callback; a recorder failure must never reach the agent."""
    t = time.perf_counter()
    try:
      return fn(*args, **kwargs)
    except Exception:  # pylint: disable=broad-except
      self._note_error(getattr(fn, '__name__', '?'), traceback.format_exc())
      return None
    finally:
      if self._step is not None:
        self._step['record_overhead_s'] += time.perf_counter() - t

  # --------------------------------------------------------------- episode
  def begin_episode(self, task, instance, attempt, episode_dir, goal, max_steps):
    self._episode = {
        'task': task, 'instance': instance, 'attempt': attempt,
        'episode_dir': episode_dir, 'goal': goal, 'max_steps': max_steps,
        'n_step_calls': 0,
    }
    self._step = None
    self.last_execute_error = None
    os.makedirs(os.path.join(self.dir, 'trees', episode_dir), exist_ok=True)
    os.makedirs(os.path.join(self.dir, 'screens', episode_dir), exist_ok=True)

  def end_episode(self):
    self._episode = None
    self._step = None
    self._state_hint = None
    self._in_execute = False
    self.last_execute_error = None
    self.flush()

  # ------------------------------------------------------------------ step
  def begin_step(self, step_idx, goal):
    ep = self._episode or {}
    now = time.time()
    self._step = {
        'format': STEP_FORMAT,
        'run': self.run_label,
        'task': ep.get('task'),
        'instance': ep.get('instance'),
        'attempt': ep.get('attempt'),
        'episode_dir': ep.get('episode_dir'),
        'step': step_idx,
        'step_call_n': ep.get('n_step_calls'),
        'max_steps': ep.get('max_steps'),
        'goal': goal,
        't_start': now,
        't_start_iso': _iso(now),
        'record_overhead_s': 0.0,
        'states': {},
        'calls': [],
        'executed': None,
    }
    if self._episode is not None:
      self._episode['n_step_calls'] += 1
    self._state_hint = None
    self._in_execute = False

  def set_state_hint(self, hint):
    self._state_hint = hint

  def on_state(self, state, t_request, t_return, wait_to_stabilize):
    """A State the agent (or env.execute_action) just obtained from the env."""
    step = self._step
    if step is None:
      return
    if self._in_execute:
      kind = 'exec'
    elif self._state_hint:
      kind = self._state_hint
    elif step['executed'] is not None:
      kind = 'after'
    else:
      kind = 'other'
    if kind in step['states']:
      n = 2
      while f'{kind}_{n}' in step['states']:
        n += 1
      kind = f'{kind}_{n}'
    self._seq += 1
    shape = tuple(np.shape(state.pixels))
    if shape[:2] != (2400, 1080) and not self._warned_shape:
      # upstream step() hard-codes width 1080 / height 2400 for the coordinate scaling
      self._warned_shape = True
      print(f'[jev-recorder] WARNING: screenshot shape {shape} is not (2400, 1080, 3); upstream '
            'converts 0-1000 coordinates with a fixed 1080x2400', file=sys.stderr, flush=True)
    ep_dir = step['episode_dir'] or '_no_episode'
    stem = f"step_{step['step']:03d}_{kind}"
    save_pixels = not (kind.startswith('exec') and not self.exec_screens)
    # Copies are taken NOW: these are the env's own objects.
    pixels = np.array(state.pixels, copy=True) if save_pixels else None
    forest = state.forest
    forest_bytes = forest.SerializeToString() if forest is not None else None
    forest_cls = type(forest) if forest is not None else None
    ui_elements = list(state.ui_elements) if state.ui_elements is not None else None
    entry = {
        'kind': kind,
        'seq': self._seq,
        't_request': t_request,
        't_return': t_return,
        'fetch_s': round(t_return - t_request, 4),
        'wait_to_stabilize': bool(wait_to_stabilize),
        'tree': os.path.join('trees', ep_dir, stem + '.json.gz'),
        'screen': os.path.join('screens', ep_dir, stem + '.png') if save_pixels else None,
        'pixels_shape': list(np.shape(state.pixels)),
        'forest_is_none': forest is None,
        'n_ui_elements': len(ui_elements) if ui_elements is not None else None,
    }
    step['states'][kind] = entry
    self.n_states += 1
    self._writer.submit(self._write_state, entry, dict(
        task=step['task'], instance=step['instance'], attempt=step['attempt'],
        step=step['step'], run=self.run_label), pixels, forest_cls, forest_bytes,
        ui_elements)

  def on_execute_begin(self, action):
    step = self._step
    if step is None:
      return
    rec = {'action': action_to_dict(action), 'repr': repr(action), 't_start': time.time(),
           't_end': None, 'error': None}
    if step['executed'] is None:
      step['executed'] = rec
    else:  # upstream executes once per step; keep anything else visible
      step.setdefault('executed_extra', []).append(rec)
    self._in_execute = True
    self._exec_rec = rec

  def on_execute_end(self, error):
    self._in_execute = False
    step = self._step
    if step is None:
      return
    rec = self._exec_rec
    self._exec_rec = None
    if rec is None:
      return
    rec['t_end'] = time.time()
    rec['duration_s'] = round(rec['t_end'] - rec['t_start'], 4)
    if error is not None:
      rec['error'] = f'{type(error).__name__}: {error}'
      self.last_execute_error = {'step': step['step'], 'action': rec['repr'],
                                 'error': rec['error'][:4000]}

  # ----------------------------------------------------------- model calls
  def call_begin(self, kwargs):
    """Returns (jev_meta, entry) for a chat.completions.create() about to be sent."""
    messages = kwargs.get('messages') or []
    prompt = None
    n_images = 0
    try:
      for item in messages[0]['content']:
        if item.get('type') == 'text' and prompt is None:
          prompt = item.get('text')
        elif item.get('type') == 'image_url':
          n_images += 1
    except Exception:  # pylint: disable=broad-except
      pass
    role = detect_role(prompt)
    step = self._step
    ep = self._episode or {}
    if step is not None:
      call_index = len(step['calls'])
      step_idx = step['step']
    else:
      call_index = self._loose_calls
      self._loose_calls += 1
      step_idx = -1
    meta = {
        'run': self.run_label,
        'task': ep.get('task') or '',
        'step': step_idx,
        'role': role,
        'call_index': call_index,
    }
    now = time.time()
    entry = {
        'call_index': call_index,
        'role': role,
        'n_images': n_images,
        'prompt_chars': len(prompt) if isinstance(prompt, str) else None,
        't_start': now,
        't_end': None,
        'ok': None,
    }
    if step is not None:
      step['calls'].append(entry)
    self.n_calls += 1
    return meta, entry, prompt

  def call_end(self, meta, entry, prompt, kwargs, response, error):
    now = time.time()
    entry['t_end'] = now
    entry['latency_s'] = round(now - entry['t_start'], 4)
    entry['ok'] = error is None
    if error is not None:
      entry['error'] = f'{type(error).__name__}: {error}'[:2000]
    else:
      try:
        choice = response.choices[0]
        entry['output'] = choice.message.content
        entry['finish_reason'] = choice.finish_reason
        usage = getattr(response, 'usage', None)
        if usage is not None:
          entry['usage'] = {
              'prompt_tokens': getattr(usage, 'prompt_tokens', None),
              'completion_tokens': getattr(usage, 'completion_tokens', None),
          }
        entry['response_id'] = getattr(response, 'id', None)
        jev = getattr(response, 'jev', None)
        if jev is None:
          jev = (getattr(response, 'model_extra', None) or {}).get('jev')
        if jev is not None:
          jev = dict(jev)
          entry['jev'] = jev
          entry['call_id'] = jev.get('call_id')
      except Exception:  # pylint: disable=broad-except
        entry['parse_error'] = traceback.format_exc()
    ctx = dict(run=self.run_label, task=meta['task'], step=meta['step'],
               instance=(self._episode or {}).get('instance'),
               attempt=(self._episode or {}).get('attempt'))
    # Image hashing and the calls.jsonl line happen on the writer thread; it
    # also fills entry['image_sha256'] before the step line is serialised.
    self._writer.submit(self._write_call, entry, ctx, prompt, kwargs.get('messages'),
                        kwargs.get('model'))

  # -------------------------------------------------------------- end step
  def end_step(self, result, exc, info_pool):
    step = self._step
    if step is None:
      return
    try:
      self._fill_step(step, result, exc, info_pool)
    except Exception:  # pylint: disable=broad-except
      # Keep what was collected (states, calls, executed action) even if the
      # derived fields could not be built.
      step['fill_error'] = traceback.format_exc()
      self._note_error('_fill_step', step['fill_error'])
    finally:
      step['call_ids'] = [c.get('call_id') for c in step['calls']]
      step['record_overhead_s'] = round(step['record_overhead_s'], 5)
      self._step = None
      self._state_hint = None
      self._in_execute = False
      self.n_steps += 1
      self._writer.submit(self._write_step, step)

  def _fill_step(self, step, result, exc, info_pool):
    now = time.time()
    step['t_end'] = now
    step['duration_s'] = round(now - step['t_start'], 4)
    width = getattr(info_pool, 'width', 1080)
    height = getattr(info_pool, 'height', 2400)
    step['screen_size_used'] = [width, height]

    def last_ok(role):
      for c in reversed(step['calls']):
        if c['role'] == role and c.get('ok'):
          return c
      return None

    def n_calls(role):
      return sum(1 for c in step['calls'] if c['role'] == role)

    for role in ROLES:
      c = last_ok(role)
      step[role] = {
          'called': n_calls(role) > 0,
          'n_attempts': n_calls(role),
          'call_index': c['call_index'] if c else None,
          'raw': c.get('output') if c else None,
      }

    # Parsed with upstream's own (pure) parsers on the same text upstream parsed.
    raw = step['manager']['raw']
    if isinstance(raw, str):
      step['manager']['parsed'] = roles_lib.Manager().parse_response(raw)
    raw = step['operator']['raw']
    if isinstance(raw, str):
      op = step['operator']
      parsed = roles_lib.Executor().parse_response(raw)
      op['parsed'] = parsed
      op['thought'] = parsed['thought']
      op['description'] = parsed['description']
      op['action_str'] = parsed['action']
      op['well_formed'] = bool(parsed['thought']) and bool(parsed['action'])
      try:
        action_json = json.loads(parsed['action'])
      except Exception as e:  # pylint: disable=broad-except
        action_json = None
        op['action_json_error'] = f'{type(e).__name__}: {e}'
      op['action_json'] = action_json
      if isinstance(action_json, dict):
        op['action_type'] = action_json.get('action')
        op['coordinate_1000'] = action_json.get('coordinate')
        op['coordinate2_1000'] = action_json.get('coordinate2')
        op['text'] = action_json.get('text')
        op['button'] = action_json.get('button')
      if op['well_formed']:
        try:
          conv = mobile_agent_v3.convert_fc_action_to_json_action(parsed['action'], width, height)
          op['converted'] = action_to_dict(conv)
        except Exception as e:  # pylint: disable=broad-except
          op['converted'] = None
          op['convert_error'] = f'{type(e).__name__}: {e}'
    raw = step['reflector']['raw']
    if isinstance(raw, str):
      parsed = roles_lib.ActionReflector().parse_response(raw)
      step['reflector']['parsed'] = parsed
      outcome = parsed['outcome']
      step['reflector']['outcome'] = (
          'A' if 'A' in outcome else 'B' if 'B' in outcome else 'C' if 'C' in outcome else None)
    raw = step['notetaker']['raw']
    if isinstance(raw, str):
      step['notetaker']['parsed'] = roles_lib.Notetaker().parse_response(raw)

    # What was actually sent to the device (pixel coordinates).
    ex = step['executed']
    device = None
    if ex is not None:
      a = ex['action']
      device = {'action_type': a.get('action_type'), 'x': a.get('x'), 'y': a.get('y'),
                'swipe': a.get('direction') if isinstance(a.get('direction'), list) else None,
                'text': a.get('text'), 'app_name': a.get('app_name')}
    step['device_action'] = device

    if exc is not None:
      step['result'] = {'status': 'exception', 'done': None,
                        'exception': f'{type(exc).__name__}: {exc}'[:4000]}
    else:
      step['result'] = {'status': 'ok', 'done': bool(result.done)}
    pool = None
    try:
      pool = result.data if result is not None else dataclasses.asdict(info_pool)
    except Exception:  # pylint: disable=broad-except
      pool = None
    if isinstance(pool, dict):
      def last(key):
        v = pool.get(key)
        return v[-1] if isinstance(v, list) and v else None
      step['info_pool'] = {
          'plan': pool.get('plan'),
          'completed_plan': pool.get('completed_plan'),
          'progress_status': pool.get('progress_status'),
          'important_notes': pool.get('important_notes'),
          'finish_thought': pool.get('finish_thought'),
          'error_flag_plan': pool.get('error_flag_plan'),
          'last_action': pool.get('last_action'),
          'last_action_thought': pool.get('last_action_thought'),
          'last_summary': pool.get('last_summary'),
          'n_actions': len(pool.get('action_history') or []),
          'action_history_last': last('action_history'),
          'summary_history_last': last('summary_history'),
          'action_outcome': last('action_outcomes'),
          'error_description': last('error_descriptions'),
      }
      # exc is None: upstream finished the step, so its bookkeeping is complete.
      if exc is None:
        step['action_outcome'] = last('action_outcomes')
        op = step['operator']
        if op['called'] and 'parsed' in op:
          op['matches_info_pool'] = (
              pool.get('last_action_thought') == op['thought']
              and pool.get('last_summary') == op['description'])
    step['finished_by_planner'] = bool(
        exc is None and step['manager']['called'] and not step['operator']['called']
        and result is not None and result.done)

  # ------------------------------------------------- writer-thread methods
  def _write_state(self, entry, ctx, pixels, forest_cls, forest_bytes, ui_elements):
    """Writes one State; on failure marks the entry instead of leaving dangling paths.

    The steps.jsonl line holding `entry` is serialised later on the same thread, so
    it carries 'write_error' and has 'tree' / 'screen' set to None for every file
    that does not exist (the intended paths stay in 'tree_intended' /
    'screen_intended').
    """
    try:
      self._write_state_files(entry, ctx, pixels, forest_cls, forest_bytes, ui_elements)
    except Exception as e:  # pylint: disable=broad-except
      entry['write_error'] = f'{type(e).__name__}: {e}'
      for key in ('tree', 'screen'):
        rel = entry.get(key)
        if rel is not None and not os.path.isfile(os.path.join(self.dir, rel)):
          entry[key + '_intended'] = rel
          entry[key] = None
      self._note_error('writer:_write_state', traceback.format_exc(), {
          **{k: ctx.get(k) for k in ('task', 'instance', 'attempt', 'step')},
          'kind': entry.get('kind'), 'tree': entry.get('tree_intended', entry.get('tree')),
          'screen': entry.get('screen_intended', entry.get('screen'))})

  def _write_state_files(self, entry, ctx, pixels, forest_cls, forest_bytes, ui_elements):
    forest_dict = None
    n_nodes = 0
    n_windows = 0
    if forest_bytes is not None:
      forest = forest_cls.FromString(forest_bytes)
      forest_dict = forest_to_dict(forest)
      n_windows = len(forest.windows)
      n_nodes = sum(len(w.tree.nodes) for w in forest.windows)
    pixels_sha = None
    if pixels is not None:
      pixels_sha = hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()
      path = os.path.join(self.dir, entry['screen'])
      if pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[2] in (3, 4):
        tmp = path + '.tmp'
        Image.fromarray(pixels).save(tmp, format='PNG', compress_level=self.png_compress_level)
        os.replace(tmp, path)
      else:  # unexpected layout: keep it lossless anyway
        npy = path[:-4] + '.npy'
        with open(npy + '.tmp', 'wb') as f:
          np.save(f, pixels)
        os.replace(npy + '.tmp', npy)
        entry['screen'] = os.path.relpath(npy, self.dir)
    tree = {
        'format': TREE_FORMAT,
        **ctx,
        'kind': entry['kind'],
        't_request': entry['t_request'],
        't_return': entry['t_return'],
        'wait_to_stabilize': entry['wait_to_stabilize'],
        'screenshot': entry['screen'],
        'pixels_shape': entry['pixels_shape'],
        'pixels_sha256': pixels_sha,
        'n_windows': n_windows,
        'n_forest_nodes': n_nodes,
        # json_format.MessageToDict(forest, preserving_proto_field_name=True), as probe.py
        'forest': forest_dict,
        # Lossless original: AndroidAccessibilityForest.SerializeToString()
        'forest_pb_b64': (base64.b64encode(forest_bytes).decode('ascii')
                          if forest_bytes is not None else None),
        'ui_elements': ([dataclasses.asdict(e) for e in ui_elements]
                        if ui_elements is not None else None),
    }
    path = os.path.join(self.dir, entry['tree'])
    tmp = path + '.tmp'
    with gzip.open(tmp, 'wt', encoding='utf-8', compresslevel=5) as f:
      f.write(_dumps(tree))
    os.replace(tmp, path)
    entry['pixels_sha256'] = pixels_sha
    entry['n_windows'] = n_windows
    entry['n_forest_nodes'] = n_nodes

  def _write_call(self, entry, ctx, prompt, messages, model):
    shas = []
    try:
      for item in messages[0]['content']:
        if item.get('type') != 'image_url':
          continue
        url = item['image_url']['url']
        payload = url.split(',', 1)[1] if ',' in url else url
        # sha256 of the decoded bytes = the name the server stores the image under
        shas.append(hashlib.sha256(base64.b64decode(payload)).hexdigest())
    except Exception:  # pylint: disable=broad-except
      entry['image_hash_error'] = traceback.format_exc()
    entry['image_sha256'] = shas
    entry['prompt_sha256'] = (
        hashlib.sha256(prompt.encode('utf-8')).hexdigest() if isinstance(prompt, str) else None)
    line = {'format': CALL_FORMAT, **ctx, 'model': model, **entry, 'prompt': prompt}
    self._calls_f.write(_dumps(line) + '\n')
    self._calls_f.flush()

  def _write_step(self, step):
    self._steps_f.write(_dumps(step) + '\n')
    self._steps_f.flush()
    os.fsync(self._steps_f.fileno())

  # ------------------------------------------------------------------ misc
  def flush(self):
    self._writer.flush()

  def close(self):
    try:
      self._writer.close()
    finally:
      for f in (self._steps_f, self._calls_f):
        try:
          f.close()
        except Exception:  # pylint: disable=broad-except
          pass
