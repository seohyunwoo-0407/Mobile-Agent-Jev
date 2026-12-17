"""AbRecorder: screens, trees, steps.jsonl and the merged per-call log of the A->B loop.

Contract ab-contract-v4 section 6.6.  Files under <run_dir>/runner/:

  steps.jsonl                                   jev.ab.step.v1, one line per AbAgent.step()
  calls.jsonl                                   jev.ab.callstep.v1, one line per engine call:
                                                every key of the engine CallRecord + executed
                                                action, action line, screenshot / tree paths,
                                                Q1 mask, termination (spec 8)
  trees/<episode_dir>/step_NNN_<kind>.json.gz   jev.tree.v1 (same keys as the S0 recorder)
  screens/<episode_dir>/step_NNN_<kind>.png     env pixels, lossless; kind: before,
                                                before_reread, after
  recorder_errors.jsonl                         only if the recorder itself failed

All paths inside steps.jsonl and calls.jsonl are relative to runner/ (as in S0's
steps.jsonl, so `runner/<path>` is the file).  engine_calls.jsonl (written by the engine)
stays the raw timing log; join key = call_id.

The tree writer is a re-implementation of the S0 format (jev/baseline/recorder.py is
not imported).  The `before` PNG is written synchronously (the engine reads it for the A
call); everything else goes through one ordered background thread, and a steps.jsonl /
calls.jsonl line is written only after every file it names was written (a file that
failed is named as null, the intended path is kept in '<key>_intended').

Import only after jev.baseline.bootstrap.pin_upstream() is NOT required: this module
needs numpy, PIL and (lazily) google.protobuf only.
"""
from __future__ import annotations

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

TREE_FORMAT = 'jev.tree.v1'
STEP_FORMAT = 'jev.ab.step.v1'
CALLSTEP_FORMAT = 'jev.ab.callstep.v1'


def iso(t: float) -> str:
  return datetime.datetime.fromtimestamp(t).isoformat(timespec='milliseconds')


def jsonable(o):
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
  if hasattr(o, 'to_dict') and callable(o.to_dict):
    return o.to_dict()
  if dataclasses.is_dataclass(o) and not isinstance(o, type):
    return dataclasses.asdict(o)
  return str(o)


def dumps(obj) -> str:
  return json.dumps(obj, ensure_ascii=False, default=jsonable)


def forest_counts(forest_dict) -> tuple[int, int]:
  """(n_windows, n_nodes) of a forest dict (MessageToDict form)."""
  if not forest_dict:
    return 0, 0
  wins = forest_dict.get('windows') or []
  return len(wins), sum(len(((w.get('tree') or {}).get('nodes')) or []) for w in wins)


class _Writer:
  """Runs submitted jobs in submission order on one background thread."""

  def __init__(self, on_error, asynchronous=True, max_pending=64):
    self._on_error = on_error
    self._async = asynchronous
    self._closed = False
    if asynchronous:
      self._q = queue.Queue(maxsize=max_pending)  # one pending job can hold a 7.8 MB frame
      self._thread = threading.Thread(target=self._loop, name='jev-ab-recorder', daemon=True)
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
      self._thread.join(timeout=120)
    self._closed = True


class AbRecorder:
  """Collects one record per AbAgent.step().  Methods used by jev.baseline.hooks.install_task_hooks:
  guard, begin_episode, end_episode and the attribute last_execute_error (S0 signatures)."""

  def __init__(self, runner_dir: str, run_label: str, *, asynchronous: bool = True,
               png_compress_level: int = 1):
    self.dir = os.path.abspath(runner_dir)
    self.run_label = run_label
    self.png_compress_level = png_compress_level
    os.makedirs(os.path.join(self.dir, 'trees'), exist_ok=True)
    os.makedirs(os.path.join(self.dir, 'screens'), exist_ok=True)
    self._steps_f = open(os.path.join(self.dir, 'steps.jsonl'), 'a', encoding='utf-8')
    self._calls_f = open(os.path.join(self.dir, 'calls.jsonl'), 'a', encoding='utf-8')
    self._err_lock = threading.Lock()
    self._writer = _Writer(self._note_error, asynchronous=asynchronous)
    self._agent = None
    self.episode = None
    self.last_execute_error = None
    self.n_errors = 0
    self.n_steps = 0
    self.n_states = 0
    self.n_calls = 0
    self._closed = False

  # ------------------------------------------------------------------ safety
  def _note_error(self, where, tb, ctx=None):
    with self._err_lock:
      self.n_errors += 1
      try:
        with open(os.path.join(self.dir, 'recorder_errors.jsonl'), 'a', encoding='utf-8') as f:
          f.write(dumps({'time': iso(time.time()), 'where': where, **(ctx or {}),
                         'traceback': tb}) + '\n')
      except Exception:  # pylint: disable=broad-except
        pass
    print(f'[jev-ab-recorder] ERROR in {where} (run continues, record incomplete):\n{tb}',
          file=sys.stderr, flush=True)

  def note_error(self, where: str, message: str, ctx: dict | None = None) -> None:
    """Public: records a non-fatal problem (e.g. a failed session close)."""
    self._note_error(where, message, ctx)

  def guard(self, fn, *args, **kwargs):
    """Runs a callback; a recorder failure never reaches the agent or the suite loop."""
    try:
      return fn(*args, **kwargs)
    except Exception:  # pylint: disable=broad-except
      self._note_error(getattr(fn, '__name__', '?'), traceback.format_exc())
      return None

  # ----------------------------------------------------------------- episode
  def attach_agent(self, agent) -> None:
    self._agent = agent

  def begin_episode(self, task, instance, attempt, episode_dir, goal, max_steps):
    self.episode = {'run': self.run_label, 'task': task, 'instance': instance,
                    'attempt': attempt, 'episode_dir': episode_dir, 'goal': goal,
                    'max_steps': max_steps, 'n_step_calls': 0}
    self.last_execute_error = None
    os.makedirs(os.path.join(self.dir, 'trees', episode_dir), exist_ok=True)
    os.makedirs(os.path.join(self.dir, 'screens', episode_dir), exist_ok=True)

  def end_episode(self):
    """Closes the agent's engine session (if any) and flushes the files."""
    try:
      if self._agent is not None:
        self._agent.close_session('end_episode')
    finally:
      self.episode = None
      self.last_execute_error = None
      self.flush()

  def episode_meta(self, goal: str | None = None) -> dict:
    """meta for EngineClient.open_session (contract 5.6)."""
    ep = self.episode or {}
    return {'run': self.run_label, 'task': ep.get('task') or '',
            'instance': ep.get('instance') if ep.get('instance') is not None else 0,
            'attempt': ep.get('attempt') if ep.get('attempt') is not None else 0,
            'episode_dir': ep.get('episode_dir') or '_no_episode',
            'goal': goal if goal is not None else (ep.get('goal') or '')}

  # -------------------------------------------------------------------- step
  def begin_step(self, step: int, goal: str) -> dict:
    ep = self.episode or {}
    if self.episode is not None:
      self.episode['n_step_calls'] += 1
    now = time.time()
    return {
        'format': STEP_FORMAT,
        'run': self.run_label,
        'task': ep.get('task'),
        'instance': ep.get('instance'),
        'attempt': ep.get('attempt'),
        'episode_dir': ep.get('episode_dir') or '_no_episode',
        'step': step,
        'max_steps': ep.get('max_steps'),
        'goal': goal,
        'session_id': None,
        'prompt_version': None,
        'extractor_version': None,
        't_start': now,
        't_end': None,
        'duration_s': None,
        'timing': {k: None for k in (
            'gap_s', 'extra_settle_s', 'state_before_s', 'reread_s', 'extract_s', 'stage_s',
            'plan_q1_s', 'plan_q2_s', 'a_s', 'q1_s', 'q2_s', 'app_s', 'op_s', 'execute_s', 'wait_s',
            'state_after_s', 'commit_s', 'record_s',
            'a_retry_s', 'arg_s', 'scroll_s', 'shade_back_s',    # v9
            'verify_s', 'repair_s', 'subgoal_s',                   # v4 (verification / re-planning / sub-goals)
            'recover_s', 'none_cause_s',                           # v5 (recovery call, B's none-cause question)
            'reobserve_s', 'recheck_s')},                          # v6 (second look; fresh read before a risky tap)
        'states': {'before': None, 'before_reread': None, 'after': None},
        'screen_used': None,
        'screen': None,
        'candidates': [],
        'call_ids': {'a': None, 'q1': [], 'q2': [], 'op': None},
        'a': None,
        'termination': None,
        'q1': None,
        'q2': None,
        'argument_check': None,
        'app_question': None,  # v8: B's app question (open_app without an Argument; agent app_q2)
        'policy': None,        # v5: replan policy record (agent._policy_begin and the step's path)
        'progress': None,      # v9: revisit detection (agent progress): note to A, blocked keys, stuck run
        'v4': None,            # v4 features (agent verify_mode / reasoning_policy / subgoal_tracking)
        'v5': None,            # v5 (agent v5 options: execution / goal checks, recovery, input and scroll checks)
        'v6': None,            # v6 (agent transition_policy): outcome of the last action, progress, blocked, attempt
        'q2_none': False,      # v4: B's Q2 chose 'none of the elements above matches' (no device action)
        'outcome': None,       # v4: 'executed' | 'not_executed' | 'q2_none' | 'terminated'
        'action': None,
        'action_line': None,
        'argument_non_ascii': False,
        'answers_so_far': [],
        'commit': None,
        'result': None,
        '_calls': [],          # [(slot, CallRecord)] in call order; not serialised as such
        '_record_s': 0.0,
    }

  def save_state(self, st: dict, kind: str, state, forest_dict, t_request: float,
                 t_return: float, wait_to_stabilize: bool, sync_png: bool = False) -> dict:
    """Stores one State as screens/<ep>/step_NNN_<kind>.png + trees/<ep>/step_NNN_<kind>.json.gz.

    Copies are taken now (the env may reuse its arrays).  With sync_png the PNG exists
    when this returns (and a failure raises: the A call needs the file).  Returns the
    entry that goes to st['states'][kind]; entry['_abs_screen'] is the absolute PNG path.
    """
    t0 = time.perf_counter()
    ep_dir = st['episode_dir']
    stem = f"step_{st['step']:03d}_{kind}"
    screen_rel = os.path.join('screens', ep_dir, stem + '.png')
    tree_rel = os.path.join('trees', ep_dir, stem + '.json.gz')
    os.makedirs(os.path.join(self.dir, 'screens', ep_dir), exist_ok=True)
    os.makedirs(os.path.join(self.dir, 'trees', ep_dir), exist_ok=True)
    pixels = np.array(state.pixels, copy=True)
    forest = state.forest
    forest_bytes = None
    if forest is not None and hasattr(forest, 'SerializeToString'):
      forest_bytes = forest.SerializeToString()
    ui_elements = list(state.ui_elements) if state.ui_elements is not None else None
    n_windows, n_nodes = forest_counts(forest_dict)
    entry = {
        'tree': tree_rel,
        'screen': screen_rel,
        't_request': t_request,
        't_return': t_return,
        'fetch_s': round(t_return - t_request, 6),
        'wait_to_stabilize': bool(wait_to_stabilize),
        'n_windows': n_windows,
        'n_forest_nodes': n_nodes,
        'pixels_shape': list(pixels.shape),
        'pixels_sha256': None,
        '_abs_screen': os.path.join(self.dir, screen_rel),
    }
    st['states'][kind] = entry
    self.n_states += 1
    ctx = {'run': self.run_label, 'task': st['task'], 'instance': st['instance'],
           'attempt': st['attempt'], 'step': st['step']}
    if sync_png:
      self._write_png(entry, pixels)
      self._writer.submit(self._write_tree_job, entry, ctx, kind, forest_dict, forest_bytes,
                          ui_elements, None)
    else:
      self._writer.submit(self._write_tree_job, entry, ctx, kind, forest_dict, forest_bytes,
                          ui_elements, pixels)
    st['_record_s'] += time.perf_counter() - t0
    return entry

  def add_calls(self, st: dict, slot: str, records) -> None:
    """slot: 'a' | 'q1' | 'q2' | 'op' (v4: 'v' | 'sg'; v5: 'r' | 'nc').  records: one CallRecord dict or a list."""
    if records is None:
      return
    if isinstance(records, dict):
      records = [records]
    for r in records:
      st['_calls'].append((slot, r))
      self.n_calls += 1

  def note_execute_error(self, st: dict, action_repr: str, error: str) -> None:
    self.last_execute_error = {'step': st['step'], 'action': action_repr, 'error': error[:4000]}

  def end_step(self, st: dict, result, exc) -> None:
    """Finalises the step record; the lines are written after the step's files."""
    now = time.time()
    st['t_end'] = now
    st['duration_s'] = round(now - st['t_start'], 6)
    if exc is not None:
      st['result'] = {'status': 'exception', 'done': None,
                      'exception': f'{type(exc).__name__}: {exc}'[:4000]}
    else:
      st['result'] = {'status': 'ok', 'done': bool(getattr(result, 'done', False)),
                      'exception': None}
    st['timing']['record_s'] = round(st.pop('_record_s', 0.0), 6)
    self.n_steps += 1
    self._writer.submit(self._write_step_job, st)

  # ------------------------------------------------------- writer-thread jobs
  def _write_png(self, entry, pixels):
    path = entry['_abs_screen']
    entry['pixels_sha256'] = hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()
    tmp = path + '.tmp'
    Image.fromarray(pixels).save(tmp, format='PNG', compress_level=self.png_compress_level)
    os.replace(tmp, path)

  def _write_tree_job(self, entry, ctx, kind, forest_dict, forest_bytes, ui_elements, pixels):
    try:
      if pixels is not None:
        self._write_png(entry, pixels)
      tree = {
          'format': TREE_FORMAT,
          **ctx,
          'kind': kind,
          't_request': entry['t_request'],
          't_return': entry['t_return'],
          'wait_to_stabilize': entry['wait_to_stabilize'],
          'screenshot': entry['screen'],
          'pixels_shape': entry['pixels_shape'],
          'pixels_sha256': entry['pixels_sha256'],
          'n_windows': entry['n_windows'],
          'n_forest_nodes': entry['n_forest_nodes'],
          'forest': forest_dict,
          'forest_pb_b64': (base64.b64encode(forest_bytes).decode('ascii')
                            if forest_bytes is not None else None),
          'ui_elements': ([dataclasses.asdict(e) if dataclasses.is_dataclass(e) else e
                           for e in ui_elements] if ui_elements is not None else None),
      }
      path = os.path.join(self.dir, entry['tree'])
      tmp = path + '.tmp'
      with gzip.open(tmp, 'wt', encoding='utf-8', compresslevel=5) as f:
        f.write(dumps(tree))
      os.replace(tmp, path)
    except Exception as e:  # pylint: disable=broad-except
      entry['write_error'] = f'{type(e).__name__}: {e}'
      for rel in (entry.get('tree'), entry.get('screen')):
        if rel and os.path.exists(os.path.join(self.dir, rel) + '.tmp'):
          try:
            os.remove(os.path.join(self.dir, rel) + '.tmp')
          except OSError:
            pass
      for key in ('tree', 'screen'):
        rel = entry.get(key)
        if rel is not None and not os.path.isfile(os.path.join(self.dir, rel)):
          entry[key + '_intended'] = rel
          entry[key] = None
      self._note_error('writer:_write_tree_job', traceback.format_exc(),
                       {**ctx, 'kind': kind})

  @staticmethod
  def _public_state(entry):
    if entry is None:
      return None
    return {k: v for k, v in entry.items() if not k.startswith('_')}

  def merged_call_lines(self, st: dict) -> list[dict]:
    """calls.jsonl lines of one step (contract 6.6): CallRecord keys + step context."""
    states = st['states']
    used = states.get(st.get('screen_used') or 'before')
    after = states.get('after')
    q1 = st.get('q1') or {}
    q1_mask = None
    if q1:
      q1_mask = {'allowed': q1.get('allowed'), 'masked_probs': q1.get('masked_probs'),
                 'choice': q1.get('choice'), 'mask_changed': q1.get('mask_changed')}
    out = []
    for slot, r in st['_calls']:
      line = dict(r) if isinstance(r, dict) else {'record': r}
      line['call_format'] = line.get('format')
      line['format'] = CALLSTEP_FORMAT
      line['slot'] = slot
      line['executed_action'] = st.get('action')
      line['action_line'] = st.get('action_line')
      line['screen_used'] = st.get('screen_used')
      line['screenshot_before'] = used.get('screen') if used else None
      line['screenshot_after'] = after.get('screen') if after else None
      line['tree_before'] = used.get('tree') if used else None
      line['tree_after'] = after.get('tree') if after else None
      line['q1_mask'] = q1_mask if slot == 'q1' else None
      # spec 8 "B: 후보 수" on every line (review fix): screen candidates of the screen used.
      scr = st.get('screen') or {}
      line['n_screen_candidates'] = scr.get('n_candidates')
      line['n_screen_editable'] = scr.get('n_editable')
      line['termination'] = st.get('termination')
      line['step_result'] = st.get('result')
      out.append(line)
    return out

  def _write_step_job(self, st):
    calls = self.merged_call_lines(st)
    rec = {k: v for k, v in st.items() if not k.startswith('_')}
    rec['states'] = {k: self._public_state(v) for k, v in st['states'].items()}
    self._steps_f.write(dumps(rec) + '\n')
    self._steps_f.flush()
    os.fsync(self._steps_f.fileno())
    for line in calls:
      self._calls_f.write(dumps(line) + '\n')
    self._calls_f.flush()

  # -------------------------------------------------------------------- misc
  def flush(self):
    self._writer.flush()

  def close(self):
    if self._closed:
      return
    self._closed = True
    try:
      self._writer.close()
    finally:
      for f in (self._steps_f, self._calls_f):
        try:
          f.close()
        except Exception:  # pylint: disable=broad-except
          pass
