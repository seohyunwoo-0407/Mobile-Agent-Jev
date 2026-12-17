"""Scripted stand-in for the A->B engine (offline orchestrator tests; no model, no GPU).

FakeEngineClient has the method set and return shapes of jev.ab.engine.client.EngineClient
(contract 5.6): health, open_session, a, b, operator, commit, trunk, close.  It also checks
the engine's ordering rules (5.3: run_a needs step == last committed + 1, B / operator /
commit need the pending step) and raises FakeEngineClientError(status, code, message) like
the real client, so an orchestrator that calls in the wrong order fails the tests.

Scripts are keyed by goal:

  script = {
    'a':  {step: text | {'text': str, 'finish_reason': 'stop'|'length'} | {'raise': R}},
    'q1': {step: name | {'choice': name, 'conf': float} | {'probs': [12 floats]} | {'raise': R}},
    'q2': {step: {'match': substring of a candidate body} | {'uid': uid} | {'index': i}
                 (+ optional 'conf': float) | {'none': True} (v4: B picks the none option)
                 | {'raise': R}},
    'op': {step: {'x_1000': int, 'y_1000': int} | {'text': unparseable output} | {'raise': R}},
    'a_retry': {step: text}   (v9: A called again at the same step, e.g. with the early-infeasible note)
    'arg':     {step: text}   (v9: the argument question's output; default empty)
    'scroll':  {step: {'index': i}}   (v9: the scroll-direction question; default option 0)
    'a_repair': {step: text}  (v4 features: A's re-planning call, purpose 'repair:<reason>')
    'v':       {step: {question: 'A'|'B'|'C' | {'probs': [3 floats]}}}  (v4 features: V; default A 0.95)
    'subgoal': {step: {'index': i}}   (v4 features: B's sub-goal question; default option 0)
    'none_cause': {step: {'index': i}}  (v5: why B chose none; options in the order the agent sends)
    'r':       {step: text}   (v5: the recovery call's output; B then looks up 'r_q1' / 'r_q2' first)
  }
  R = 'timeout' (raises TimeoutError, what urllib raises on a read timeout) or
      'http_500' / 'http_409' (FakeEngineClientError with that status).

Defaults when a step has no entry: A writes Status done; Q1 = 'wait'; Q2 = option 0;
operator = centre of the screen.  Every request is appended to `requests`.
FakeEngineHTTPServer serves the same fake over the HTTP API of contract 5.6 (stdlib only),
so the real client.py can be exercised without the engine.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import math
import os
import re
import threading
import time
import uuid

from jev.ab.core.prompts import PROMPT_VERSION
from jev.ab.core.parse_a import parse_a

Q1_NAMES = ['click', 'long_press', 'type', 'swipe_up', 'swipe_down', 'swipe_left', 'swipe_right',
            'back', 'home', 'open_app', 'answer', 'wait']
ALPHABET_SIZE = {'AZ26': 26, 'AZaz09_62': 62}
ALPHABET_CHARS = {'AZ26': 'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
                  'AZaz09_62': ('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
                                '0123456789')}
DONE_TEXT = ('### Status ###\ndone\n### Next ###\nFinish.\n### Argument ###\nnone\n'
             '### Observation ###\nDone.\n### Plan ###\nunchanged')


class FakeEngineClientError(Exception):
  """Same attributes as jev.ab.engine.client.EngineClientError."""

  def __init__(self, status: int, code: str, message: str):
    super().__init__(f'HTTP {status} {code}: {message}')
    self.status = status
    self.code = code
    self.message = message


def a_text(observation='ok', plan='unchanged', next_='Do it.', argument=None, status='continue',
           then=None):
  """A well-formed A output (same layout as core.prompts.delta_standin_text, v5 field order).
  then: None (written 'none') or a list of 'action | argument' lines."""
  then_txt = '' if then is None else '### Then ###\n' + ('\n'.join(then) if then else 'none') + '\n'
  return (f'### Status ###\n{status}\n### Next ###\n{next_}\n'
          f'### Argument ###\n{argument if argument is not None else "none"}\n'
          f'{then_txt}'
          f'### Observation ###\n{observation}\n### Plan ###\n{plan}')


def _ntok(text: str) -> int:
  return (len(text or '') + 3) // 4


def _raise(spec):
  if spec == 'timeout':
    raise TimeoutError('timed out (fake engine)')
  m = re.fullmatch(r'http_(\d+)', str(spec))
  if m:
    status = int(m.group(1))
    code = {409: 'bad_step_order', 404: 'unknown_session'}.get(status, 'model_error')
    raise FakeEngineClientError(status, code, 'scripted failure')
  raise FakeEngineClientError(500, 'model_error', f'scripted failure {spec!r}')


def _plan_groups(n: int, size: int) -> list[tuple[int, int]]:
  if n <= 0:
    return []
  g = math.ceil(n / size)
  base, extra = divmod(n, g)
  out, off = [], 0
  for i in range(g):
    ln = base + (1 if i < extra else 0)
    out.append((off, ln))
    off += ln
  return out


def _dist(n: int, choice: int, conf: float) -> list[float]:
  if n == 1:
    return [1.0]
  rest = (1.0 - conf) / (n - 1)
  return [round(conf if i == choice else rest, 6) for i in range(n)]


def _margin(probs):
  s = sorted(probs, reverse=True)
  return round(s[0] - s[1], 6) if len(s) > 1 else 1.0


class _Session:

  def __init__(self, sid, meta, config):
    self.sid = sid
    self.meta = dict(meta)
    self.config = config
    self.trunk_tokens = 900 + _ntok(meta.get('goal', ''))
    self.trunk_version = 0
    self.last_committed = -1
    self.pending_step = None
    self.pending_tokens = 0
    self.pending_source = None   # v5: 'A' | 'stage' (code-written Update)
    self.n_calls = 0
    self.lines = []           # committed action lines, in order
    self.script_calls = {}    # (script key, step) -> calls so far (list-valued script entries)


def sess_pending_none(fake, sid, step) -> bool:
  """v5: whether a recovery call at `step` stands in for A (no A call / staged Update of the step yet)."""
  sess = fake.sessions.get(sid)
  return sess is None or sess.pending_step != step


class FakeEngineClient:
  """In-process scripted engine with the EngineClient interface."""

  def __init__(self, scripts: dict | None = None, *, log_dir: str | None = None,
               alphabet: str = 'AZ26', q1_candidates: str = 'unlabeled',
               allowed_image_root: str | None = None, latency_s: float = 0.0,
               q2_none: bool = True):
    self.scripts = dict(scripts or {})
    self.q2_none = bool(q2_none)
    self.log_dir = log_dir
    self.alphabet = alphabet
    self.q1_candidates = q1_candidates
    self.allowed_image_root = allowed_image_root
    self.latency_s = latency_s
    self.sessions: dict[str, _Session] = {}
    self.closed: list[str] = []
    self.requests: list[dict] = []
    self.seq = 0
    self._lock = threading.Lock()
    if log_dir:
      os.makedirs(log_dir, exist_ok=True)

  # ------------------------------------------------------------------ helpers
  def _script(self, sess, key, step):
    """v5: while a code-written Update is staged, B looks up 'plan_q1' / 'plan_q2' first."""
    sc = self.scripts.get(sess.meta.get('goal'), {})
    if key in ('q1', 'q2') and sess.pending_source == 'stage':
      v = sc.get('plan_' + key, {}).get(step)
      if v is not None:
        return v
    if key in ('q1', 'q2') and sess.pending_source == 'R':     # v5: after a recovery call
      v = sc.get('r_' + key, {}).get(step)
      if v is not None:
        return v
    v = sc.get(key, {}).get(step)
    if isinstance(v, list):      # v4 features: one entry per call of the step (B asked again after a re-plan)
      n = sess.script_calls.get((key, step), 0)
      sess.script_calls[(key, step)] = n + 1
      return v[min(n, len(v) - 1)] if v else None
    return v

  def _sess(self, sid) -> _Session:
    if sid not in self.sessions:
      raise FakeEngineClientError(404, 'unknown_session', sid)
    return self.sessions[sid]

  def _check_image(self, path):
    if not os.path.isabs(path):
      raise FakeEngineClientError(400, 'path_not_allowed', f'not absolute: {path}')
    if self.allowed_image_root and not os.path.realpath(path).startswith(
        os.path.realpath(self.allowed_image_root) + os.sep):
      raise FakeEngineClientError(400, 'path_not_allowed', path)
    if not os.path.isfile(path):
      raise FakeEngineClientError(400, 'image_not_found', path)
    with open(path, 'rb') as f:
      return hashlib.sha256(f.read()).hexdigest()

  def _record(self, sess, step, agent, *, question=None, stage=None, group_index=None,
              order='given', prompt_text_tokens=0, vision_tokens=0, output_tokens=0,
              output_text=None, finish_reason=None, image=None, a=None, b=None, op=None,
              extractor_version=None):
    self.seq += 1
    sess.n_calls += 1
    now = time.time()
    call_id = f'{self.seq:06d}-{uuid.uuid4().hex[:8]}'
    shared = sess.trunk_tokens + (sess.pending_tokens if agent != 'A' else 0)
    prompt = sess.trunk_tokens + prompt_text_tokens + vision_tokens + (
        sess.pending_tokens if agent != 'A' else 0)
    prefill = round(0.0005 * prompt, 6)
    decode = round(0.02 * output_tokens, 6)
    rec = {
        'format': 'jev.ab.call.v1', 'call_id': call_id, 'seq': self.seq,
        'time': time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(now)), 'time_unix': now,
        'warmup': False, 'session_id': sess.sid,
        **{k: sess.meta.get(k) for k in ('run', 'task', 'instance', 'attempt', 'episode_dir')},
        'step': step, 'agent': agent, 'branch': 'B' if agent == 'B' else agent,
        'question': question, 'stage': stage, 'group_index': group_index, 'order': order,
        'backend': 'fake', 'prompt_version': PROMPT_VERSION,
        'extractor_version': extractor_version,
        'trunk_version': sess.trunk_version, 'trunk_tokens': sess.trunk_tokens,
        'shared_tokens': shared, 'prompt_tokens': prompt, 'vision_tokens': vision_tokens,
        'text_tokens': prompt - vision_tokens,
        'branch_text_tokens': prompt - sess.trunk_tokens - vision_tokens,
        'computed_text_tokens': prompt - vision_tokens, 'computed_vision_tokens': vision_tokens,
        'branch_segments': [], 'prompt_sha256': hashlib.sha256(
            f'{sess.sid}:{step}:{agent}:{question}:{self.seq}'.encode()).hexdigest(),
        'output_tokens': output_tokens,
        'output_token_ids': list(range(output_tokens)) if agent in ('A', 'OP') else None,
        'output_text': output_text, 'finish_reason': finish_reason,
        'lock_wait_s': 0.0, 'preprocess_s': 0.001 if image else 0.0, 'prefill_s': prefill,
        'decode_s': decode, 'readout_s': 0.0001 if agent == 'B' else None,
        'total_s': round(prefill + decode + 0.001, 6), 'image': image, 'a': a, 'b': b, 'op': op,
        'kv': {'reused_tokens': None, 'saved_tokens': None, 'discarded_tokens': None,
               'cache_len_before': None, 'cache_len_after': None},
        'gpu_name': 'fake', 'cuda_visible_devices': '', 'error': None,
    }
    if self.log_dir:
      with open(os.path.join(self.log_dir, 'engine_calls.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return rec

  def _req(self, kind, **kw):
    with self._lock:
      self.requests.append({'kind': kind, 't': time.time(), **kw})
    if self.latency_s:
      time.sleep(self.latency_s)

  # ---------------------------------------------------------------------- API
  def health(self) -> dict:
    self._req('health')
    return {'status': 'ok', 'server': 'jev.ab.engine', 'backend': 'fake', 'model': 'fake',
            'prompt_version': PROMPT_VERSION, 'extractor_version_expected': 'r4f-v2',
            'alphabet': self.alphabet, 'q1_candidates': self.q1_candidates, 'gpu_name': 'fake',
            'cuda_visible_devices': '', 'busy': False, 'n_sessions': len(self.sessions),
            'calls_served': self.seq, 'log_dir': self.log_dir or '', 'pid': os.getpid(),
            'a_repair': {'a_trim_leaks': True, 'a_status_completion': False,
                         'a_status_max_new_tokens': 4},
            'a_max_new_tokens': 120, 'a_max_new_tokens_first': 120, 'q2_none': self.q2_none}

  def open_session(self, meta: dict, overrides: dict | None = None) -> dict:
    self._req('open_session', meta=dict(meta), overrides=overrides)
    missing = [k for k in ('run', 'task', 'instance', 'attempt', 'episode_dir', 'goal')
               if k not in meta]
    if missing:
      raise FakeEngineClientError(400, 'bad_request', f'meta misses {missing}')
    cfg = {'alphabet': self.alphabet, 'q1_candidates': self.q1_candidates,
           'reverse_check': False, 'q2_none': self.q2_none}
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    sid = 's' + uuid.uuid4().hex[:12]
    self.sessions[sid] = _Session(sid, meta, cfg)
    return {'session_id': sid, 'trunk_tokens': self.sessions[sid].trunk_tokens,
            'trunk_version': 0, 'prompt_version': PROMPT_VERSION, 'config': cfg}

  def a(self, sid: str, step: int, image_path: str, extractor_version: str | None = None,
        candidates: list | None = None, keyboard_visible: bool = False, note: list | None = None,
        goals: list | None = None, purpose: str | None = None) -> dict:
    self._req('a', sid=sid, step=step, image_path=image_path, extractor_version=extractor_version,
              note=list(note) if note else None, goals=list(goals) if goals else None, purpose=purpose)
    sess = self._sess(sid)
    if step != sess.last_committed + 1:
      raise FakeEngineClientError(409, 'bad_step_order',
                                  f'a(step={step}) after commit {sess.last_committed}')
    sha = self._check_image(image_path)
    retry = sess.pending_step == step and sess.pending_source == 'A'
    spec = ((self._script(sess, 'a_repair', step) if (purpose or '').startswith('repair') else None)
            or (self._script(sess, 'a_retry', step) if retry else None) or self._script(sess, 'a', step))
    if spec is None:
      spec = DONE_TEXT
    if isinstance(spec, dict) and 'raise' in spec:
      _raise(spec['raise'])
    text = spec if isinstance(spec, str) else spec['text']
    finish = 'stop' if isinstance(spec, str) else spec.get('finish_reason', 'stop')
    from jev.ab.core.prompts import a_field_order  # pylint: disable=import-outside-toplevel
    fields = parse_a(text, truncated=(finish == 'length'),
                     order_fields=a_field_order(sess.config.get('a_format') or 'short'))
    out_tok = _ntok(text) + 1
    delta = _ntok(text)
    image = {'path': image_path, 'sha256': sha, 'received_size': [1080, 2400],
             'resized_size': [1092, 2408], 'processed_size': [1088, 2400],
             'grid_thw': [1, 150, 68]}
    a_info = {'fields': fields.to_dict(), 'delta_tokens': delta, 'delta_ws_stripped': 0,
              'delta_over_80': delta > 80 and step > 0, 'content_tokens': max(0, delta - 23),
              'max_new_tokens': 120, 'truncated': finish == 'length',
              'truncated_missing': ([f for f in fields.cut_fields
                                     if f'missing:{f}' in fields.parse_errors or
                                     (f == 'plan' and fields.plan is None)]
                                    if finish == 'length' else []),
              'cut_fields': list(fields.cut_fields), 'plan_state': fields.plan_state,
              'blank_lines': fields.blank_lines,
              'status_missing': 'missing:status' in fields.parse_errors, 'repair': None}
    rec = self._record(sess, step, 'A', prompt_text_tokens=280, vision_tokens=2550,
                       output_tokens=out_tok, output_text=text, finish_reason=finish,
                       image=image, a=a_info, extractor_version=extractor_version)
    sess.pending_step = step
    sess.pending_tokens = 5 + delta
    sess.pending_source = 'A'
    return {'call_id': rec['call_id'], 'text': text, 'fields': fields.to_dict(),
            'output_tokens': out_tok, 'finish_reason': finish, 'delta_tokens': delta,
            'record': rec}

  def _decision(self, question, n, option_names, option_uids, probs, choice, call_ids,
                alphabet, *, grouped=False, groups=None, playoff=None, reversed_=None,
                conf=None, conf_joint=None, option_list=None, skipped=None, none_offered=False,
                none_prob=None, chose_none=False, best=None):
    c = conf if conf is not None else (probs[choice] if 0 <= choice < len(probs) else 0.0)
    return {'question': question, 'n_options': n, 'option_names': option_names,
            'option_uids': option_uids, 'probs': probs, 'choice_index': choice,
            'confidence': round(c, 6),
            'confidence_joint': round(conf_joint if conf_joint is not None else c, 6),
            'margin': _margin(probs) if probs and skipped is None else 1.0,
            'label_mass': 0.99 if skipped is None else None,
            'label_mass_min': 0.98 if skipped is None else None,
            'top_nonlabel': ({'id': 198, 'text': '\n', 'prob': 0.001} if skipped is None
                             else None),
            'grouped': grouped, 'groups': groups or [], 'playoff': playoff,
            'reversed': reversed_, 'call_ids': call_ids, 'alphabet': alphabet,
            'skipped_reason': skipped, 'option_list': option_list,
            'none_offered': bool(none_offered), 'none_prob': none_prob,
            'chose_none': bool(chose_none),
            'best_index': best if best is not None else (choice if choice >= 0 else None)}

  def b(self, sid: str, step: int, question: str, candidates: list, keyboard_visible: bool,
        action_type: str | None = None, argument: str | None = None,
        reverse_check: bool | None = None, option_list: str | None = None,
        extractor_version: str | None = None) -> dict:
    self._req('b', sid=sid, step=step, question=question, candidates=list(candidates),
              keyboard_visible=keyboard_visible, action_type=action_type, argument=argument,
              reverse_check=reverse_check, option_list=option_list,
              extractor_version=extractor_version)
    sess = self._sess(sid)
    if sess.pending_step != step:
      raise FakeEngineClientError(409, 'no_pending_delta', f'b(step={step})')
    for c in candidates:
      if set(c) != {'uid', 'body'}:
        raise FakeEngineClientError(400, 'bad_request', f'candidate keys {sorted(c)}')
    rc = sess.config.get('reverse_check') if reverse_check is None else reverse_check
    alphabet = sess.config.get('alphabet', 'AZ26')
    cand_tok = sum(_ntok(c['body']) + 2 for c in candidates) + 12
    if question == 'Q1':
      spec = self._script(sess, 'q1', step)
      if isinstance(spec, dict) and 'raise' in spec:
        _raise(spec['raise'])
      if spec is None:
        spec = 'wait'
      if isinstance(spec, str):
        spec = {'choice': spec, 'conf': 0.9}
      if 'probs' in spec:
        probs = [round(float(p), 6) for p in spec['probs']]
      else:
        probs = _dist(12, Q1_NAMES.index(spec['choice']), spec.get('conf', 0.9))
      choice = max(range(12), key=lambda i: (probs[i], -i))
      b_info = {'n_options': 12, 'alphabet': 'AZ26', 'labels': list('ABCDEFGHIJKL'),
                'label_ids': list(range(32, 44)), 'option_uids': None, 'option_list': None,
                'q1_candidates_effective': sess.config.get('q1_candidates', 'unlabeled'),
                'label_logits': [round(math.log(max(p, 1e-9)), 4) for p in probs],
                'probs': probs, 'choice_index': choice, 'choice_label': 'ABCDEFGHIJKL'[choice],
                'confidence': probs[choice], 'margin': _margin(probs), 'label_mass': 0.99,
                'top_nonlabel': None, 'top5': [], 'action_type': None, 'argument': None}
      recs = [self._record(sess, step, 'B', question='Q1', stage='single',
                           prompt_text_tokens=cand_tok + 110, b=b_info,
                           extractor_version=extractor_version)]
      rev = None
      if rc:
        recs.append(self._record(sess, step, 'B', question='Q1', stage='single',
                                 order='reversed', prompt_text_tokens=cand_tok + 110, b=b_info,
                                 extractor_version=extractor_version))
        rev = {'call_id': recs[-1]['call_id'], 'probs_mapped': probs, 'choice_index': choice,
               'agree': True}
      dec = self._decision('Q1', 12, list(Q1_NAMES), None, probs, choice,
                           [r['call_id'] for r in recs], 'AZ26', reversed_=rev)
      return {'decision': dec, 'records': recs}

    if question != 'Q2':
      raise FakeEngineClientError(400, 'bad_request', f'question {question!r}')
    if action_type not in ('click', 'long_press', 'type', 'open_app', 'scroll', 'subgoal', 'none_cause'):
      raise FakeEngineClientError(400, 'bad_request', f'action_type {action_type!r}')
    n = len(candidates)
    uids = [c['uid'] for c in candidates]
    # v8: the app question (action_type open_app) never offers the none option; v9: nor the scroll question
    none = bool(sess.config.get('q2_none', True)) and action_type not in ('open_app', 'scroll', 'subgoal',
                                                                           'none_cause')
    if n == 0:
      return {'decision': self._decision('Q2', 0, None, [], [], -1, [], alphabet, conf=0.0,
                                         conf_joint=0.0, option_list=option_list,
                                         skipped='no_options'), 'records': []}
    if n == 1 and not none:
      return {'decision': self._decision('Q2', 1, None, uids, [1.0], 0, [], alphabet,
                                         conf=1.0, conf_joint=1.0, option_list=option_list,
                                         skipped='single_option', best=0), 'records': []}
    spec = (self._script(sess, 'app', step) if action_type == 'open_app' else
            self._script(sess, 'scroll', step) or {'index': 0} if action_type == 'scroll' else
            self._script(sess, 'subgoal', step) or {'index': 0} if action_type == 'subgoal' else
            self._script(sess, 'none_cause', step) or {'index': 0} if action_type == 'none_cause' else None) \
        or self._script(sess, 'q2', step) or {'index': 0}
    if 'raise' in spec:
      _raise(spec['raise'])
    conf = float(spec.get('conf', 0.9))
    pick_none = bool(spec.get('none')) and none
    if pick_none:
      target = 0
    elif 'uid' in spec:
      target = uids.index(spec['uid'])
    elif 'match' in spec:
      hits = [i for i, c in enumerate(candidates) if spec['match'] in c['body']]
      if not hits:
        raise AssertionError(f"fake q2: no candidate body contains {spec['match']!r}: "
                             f"{[c['body'] for c in candidates]}")
      target = hits[0]
    else:
      target = int(spec['index'])
    size = ALPHABET_SIZE.get(alphabet, 26)
    b_common = {'alphabet': alphabet, 'option_list': option_list, 'action_type': action_type,
                'argument': argument}
    nx = {'none_offered': none}
    if n + (1 if none else 0) <= size:
      m = n + (1 if none else 0)
      full = _dist(m, n if pick_none else target, conf)
      if 'probs' in spec:          # v9 tests: an explicit distribution over the options (+ none last)
        full = [round(float(p), 6) for p in spec['probs']]
        if len(full) != m:
          raise AssertionError(f'fake q2 probs: {len(full)} values for {m} options')
      probs = full[:n]
      none_p = full[n] if none else None
      choice = -1 if pick_none else target
      b_info = {**b_common, 'n_options': m, 'labels': list(ALPHABET_CHARS[alphabet][:m]),
                'option_uids': uids, 'probs': full, 'choice_index': n if pick_none else target,
                'confidence': conf, 'none_index': n if none else None, 'none_prob': none_p,
                'chose_none': pick_none}
      recs = [self._record(sess, step, 'B', question='Q2', stage='single',
                           prompt_text_tokens=cand_tok + 40, b=b_info,
                           extractor_version=extractor_version)]
      rev = None
      if rc:
        recs.append(self._record(sess, step, 'B', question='Q2', stage='single',
                                 order='reversed', prompt_text_tokens=cand_tok + 40, b=b_info,
                                 extractor_version=extractor_version))
        rev = {'call_id': recs[-1]['call_id'], 'probs_mapped': probs, 'choice_index': choice,
               'agree': True}
        if none:
          rev['none_prob'] = none_p
      dec = self._decision('Q2', n, None, uids, probs, choice, [r['call_id'] for r in recs],
                           alphabet, reversed_=rev, option_list=option_list, conf=conf,
                           none_prob=none_p, chose_none=pick_none,
                           best=(max(range(n), key=lambda i: (probs[i], -i)) if pick_none else target),
                           **nx)
      return {'decision': dec, 'records': recs}
    # grouped: one call per group (no none option), then a play-off over the group winners + none
    plan = _plan_groups(n, size)
    probs, groups, recs, winners = [], [], [], []
    for gi, (off, ln) in enumerate(plan):
      inside = off <= target < off + ln
      w = (target - off) if inside else 0
      p = _dist(ln, w, conf if inside else 0.6)
      probs.extend(p)
      r = self._record(sess, step, 'B', question='Q2', stage='group', group_index=gi,
                       prompt_text_tokens=cand_tok // len(plan) + 40,
                       b={**b_common, 'n_options': ln, 'option_uids': uids[off:off + ln],
                          'probs': p, 'choice_index': w, 'none_index': None, 'none_prob': None,
                          'chose_none': False}, extractor_version=extractor_version)
      recs.append(r)
      groups.append({'offset': off, 'size': ln, 'call_id': r['call_id'],
                     'winner_index': off + w, 'winner_prob': p[w]})
      winners.append(off + w)
    G = len(winners)
    pw = winners.index(target) if target in winners else 0
    pfull = _dist(G + (1 if none else 0), G if pick_none else pw, conf)
    pp = pfull[:G]
    none_p = pfull[G] if none else None
    r = self._record(sess, step, 'B', question='Q2', stage='playoff',
                     prompt_text_tokens=G * 10 + 40,
                     b={**b_common, 'n_options': len(pfull),
                        'option_uids': [uids[i] for i in winners], 'probs': pfull,
                        'choice_index': G if pick_none else pw, 'none_index': G if none else None,
                        'none_prob': none_p, 'chose_none': pick_none},
                     extractor_version=extractor_version)
    recs.append(r)
    dec = self._decision('Q2', n, None, uids, probs, -1 if pick_none else target,
                         [x['call_id'] for x in recs],
                         alphabet, grouped=True, groups=groups,
                         playoff={'call_id': r['call_id'], 'member_indices': winners,
                                  'probs': pp, 'none_prob': none_p},
                         reversed_={'skipped': 'grouped'} if rc else None,
                         conf=pfull[G] if pick_none else pp[pw],
                         conf_joint=(pfull[G] if pick_none else pp[pw] * conf),
                         option_list=option_list, none_prob=none_p, chose_none=pick_none,
                         best=winners[max(range(G), key=lambda i: (pp[i], -i))], **nx)
    return {'decision': dec, 'records': recs}

  def operator(self, sid: str, step: int, image_path: str, action_type: str) -> dict:
    self._req('operator', sid=sid, step=step, image_path=image_path, action_type=action_type)
    sess = self._sess(sid)
    if sess.pending_step != step:
      raise FakeEngineClientError(409, 'no_pending_delta', f'operator(step={step})')
    sha = self._check_image(image_path)
    spec = self._script(sess, 'op', step) or {'x_1000': 500, 'y_1000': 500}
    if 'raise' in spec:
      _raise(spec['raise'])
    if 'text' in spec:
      text = spec['text']
      parsed = {'ok': False, 'x_1000': None, 'y_1000': None, 'error': 'no coordinate'}
    else:
      act = 'click' if action_type == 'type' else action_type
      text = json.dumps({'action': act, 'coordinate': [spec['x_1000'], spec['y_1000']]})
      parsed = {'ok': True, 'x_1000': int(spec['x_1000']), 'y_1000': int(spec['y_1000']),
                'error': None}
    rec = self._record(sess, step, 'OP', prompt_text_tokens=60, vision_tokens=2550,
                       output_tokens=_ntok(text), output_text=text, finish_reason='stop',
                       image={'path': image_path, 'sha256': sha}, op={'parsed': parsed})
    return {'call_id': rec['call_id'], 'text': text, 'parsed': parsed, 'record': rec}

  def arg(self, sid: str, step: int, extractor_version: str | None = None) -> dict:
    """v9: the argument question (text to type) right after A's turn."""
    self._req('arg', sid=sid, step=step)
    sess = self._sess(sid)
    if sess.pending_step != step:
      raise FakeEngineClientError(409, 'no_pending_delta', f'arg(step={step})')
    text = self._script(sess, 'arg', step) or ''
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), '')
    rec = self._record(sess, step, 'ARG', prompt_text_tokens=40, vision_tokens=0,
                       output_tokens=_ntok(text) if text else 1, output_text=text, finish_reason='stop',
                       op={'kind': 'argument', 'line': line})
    return {'call_id': rec['call_id'], 'text': text, 'line': line or None, 'record': rec}

  def verify(self, sid: str, step: int, image_path: str, question: str, candidates: list | None = None,
             keyboard_visible: bool = False, facts: list | None = None, params: dict | None = None,
             extractor_version: str | None = None, event: str | None = None,
             conditions: list | None = None) -> dict:
    """v4 features: V (A/B/C readout on the step prefix P; the current A's turn is not in its input)."""
    self._req('verify', sid=sid, step=step, image_path=image_path, question=question, facts=list(facts or []),
              params=dict(params or {}), event=event, conditions=list(conditions or []))
    sess = self._sess(sid)
    if step != sess.last_committed + 1:
      raise FakeEngineClientError(409, 'bad_step_order', f'verify(step={step}) after commit {sess.last_committed}')
    from jev.ab.core import prompts as P  # pylint: disable=import-outside-toplevel
    if question not in P.V_QUESTIONS:
      raise FakeEngineClientError(400, 'bad_request', f'question {question!r}')
    sha = self._check_image(image_path)
    spec = (self._script(sess, 'v', step) or {}).get(question, 'A')
    if isinstance(spec, dict) and 'raise' in spec:
      _raise(spec['raise'])
    if isinstance(spec, str):
      probs = _dist(3, 'ABC'.index(spec), 0.95)
    else:
      probs = [round(float(x), 6) for x in spec['probs']]
    choice = 'ABC'[max(range(3), key=lambda i: (probs[i], -i))]
    v = {'question': question, 'event': event,
         'version': P.V5_PROMPT_VERSION if question in P.V5_QUESTION_NAMES else P.V4_PROMPT_VERSION,
         'labels': list('ABC'), 'probs': probs, 'choice': choice, 'confidence': max(probs),
         'margin': _margin(probs), 'label_mass': 0.99, 'label_logits': None,
         'p_len': sess.trunk_tokens + 2600, 'facts': list(facts or []), 'params': dict(params or {}),
         'conditions': list(conditions or [])}
    rec = self._record(sess, step, 'V', question='V', prompt_text_tokens=60, vision_tokens=2550,
                       image={'path': image_path, 'sha256': sha}, extractor_version=extractor_version)
    rec['v'] = v
    return {'call_id': rec['call_id'], 'choice': choice, 'probs': probs, 'confidence': max(probs),
            'margin': v['margin'], 'label_mass': v['label_mass'], 'label_logits': None,
            'p_len': v['p_len'], 'reused_tokens': 0, 'prefill_s': rec['prefill_s'], 'p_build_s': 0.0,
            'record': rec}

  def recover(self, sid: str, step: int, image_path: str, mode: str, reason: str, candidates: list | None = None,
              keyboard_visible: bool = False, evidence: list | None = None, rejected: str | None = None,
              failed: list | None = None, plan: str | None = None, last_action: str | None = None,
              note: list | None = None, extractor_version: str | None = None) -> dict:
    """v5 F2: the recovery call (script key 'r': text per step, or a list per call). Replaces the staged Update
    when its output parses; B then looks up 'r_q1' / 'r_q2' first."""
    self._req('recover', sid=sid, step=step, mode=mode, reason=reason, evidence=list(evidence or []),
              rejected=rejected, failed=list(failed or []), note=list(note) if note else None,
              replaced_a=sess_pending_none(self, sid, step))
    sess = self._sess(sid)
    if step != sess.last_committed + 1:
      raise FakeEngineClientError(409, 'bad_step_order', f'recover(step={step}) after commit {sess.last_committed}')
    if mode not in ('reasoning', 'manager'):
      raise FakeEngineClientError(400, 'bad_request', f'mode {mode!r}')
    sha = self._check_image(image_path)
    text = self._script(sess, 'r', step) or ''
    if isinstance(text, dict) and 'raise' in text:
      _raise(text['raise'])
    from jev.ab.core import prompts as P  # pylint: disable=import-outside-toplevel
    from jev.ab.core.recovery import parse_recovery  # pylint: disable=import-outside-toplevel
    parsed = parse_recovery(text, mode)
    staged = None
    if parsed['ok']:
      staged = P.update_text_long(parsed['observation'], parsed['status'], parsed['next'], parsed['argument'],
                                  parsed['plan'])
    rec = self._record(sess, step, 'R', stage=mode, prompt_text_tokens=400, vision_tokens=2550,
                       output_tokens=_ntok(text) + 1, output_text=text, finish_reason='stop',
                       image={'path': image_path, 'sha256': sha}, extractor_version=extractor_version)
    rec['r'] = {'mode': mode, 'reason': reason, 'evidence': list(evidence or []), 'rejected': rejected,
                'failed': list(failed or []), 'parsed': parsed, 'staged_text': staged}
    rec['p_build_s'] = 0.0
    n = None
    if staged is not None:
      sess.pending_step = step
      sess.pending_tokens = 5 + _ntok(staged)
      sess.pending_source = 'R'
      sess.staged_texts = getattr(sess, 'staged_texts', []) + [(step, staged)]
      n = _ntok(staged)
    return {'call_id': rec['call_id'], 'text': text, 'parsed': parsed, 'staged': staged is not None,
            'staged_tokens': n, 'record': rec}

  def stage(self, sid: str, step: int, delta_text: str) -> dict:
    self._req('stage', sid=sid, step=step, delta_text=delta_text)
    sess = self._sess(sid)
    if step != sess.last_committed + 1:
      raise FakeEngineClientError(409, 'bad_step_order',
                                  f'stage(step={step}) after commit {sess.last_committed}')
    if not isinstance(delta_text, str):
      raise FakeEngineClientError(400, 'bad_request', 'delta text must be a string')
    sess.pending_step = step
    sess.pending_tokens = 5 + _ntok(delta_text)
    sess.pending_source = 'stage'
    sess.staged_texts = getattr(sess, 'staged_texts', []) + [(step, delta_text)]
    return {'staged_tokens': _ntok(delta_text)}

  def commit(self, sid: str, step: int, action_desc: str) -> dict:
    self._req('commit', sid=sid, step=step, action_desc=action_desc)
    sess = self._sess(sid)
    if sess.pending_step != step:
      raise FakeEngineClientError(409, 'no_pending_delta', f'commit(step={step})')
    added = sess.pending_tokens + _ntok(f'Action {step + 1}: {action_desc}\n\n')
    sess.trunk_tokens += added
    sess.trunk_version += 1
    sess.last_committed = step
    sess.pending_step = None
    sess.pending_tokens = 0
    sess.pending_source = None
    sess.lines.append(action_desc)
    return {'trunk_tokens': sess.trunk_tokens, 'trunk_version': sess.trunk_version,
            'committed_tokens': added}

  def trunk(self, sid: str) -> dict:
    self._req('trunk', sid=sid)
    sess = self._sess(sid)
    return {'trunk_tokens': sess.trunk_tokens, 'trunk_version': sess.trunk_version,
            'segments': [{'kind': 'action', 'step': i, 'n_tokens': _ntok(t), 'text': t}
                         for i, t in enumerate(sess.lines)]}

  def close(self, sid: str) -> dict:
    self._req('close', sid=sid)
    sess = self._sess(sid)
    del self.sessions[sid]
    self.closed.append(sid)
    return {'closed': True, 'n_calls': sess.n_calls, 'trunk_tokens': sess.trunk_tokens}


class FakeEngineHTTPServer:
  """The HTTP API of contract 5.6 in front of a FakeEngineClient (127.0.0.1, ephemeral port).

  Errors: {"detail": {"code", "message"}} with the client error's status.  A scripted
  'timeout' makes the handler sleep `timeout_sleep_s` (so the client's own timeout fires).
  """

  def __init__(self, fake: FakeEngineClient, timeout_sleep_s: float = 5.0):
    self.fake = fake
    srv = self

    class Handler(http.server.BaseHTTPRequestHandler):

      def log_message(self, fmt, *args):  # silence
        del fmt, args

      def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        try:
          self.send_response(code)
          self.send_header('Content-Type', 'application/json')
          self.send_header('Content-Length', str(len(data)))
          self.end_headers()
          self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
          pass

      def _dispatch(self, method):
        body = {}
        if method in ('POST',):
          n = int(self.headers.get('Content-Length') or 0)
          body = json.loads(self.rfile.read(n) or b'{}') if n else {}
        try:
          obj = srv.route(method, self.path, body)
          self._send(200, obj)
        except FakeEngineClientError as e:
          self._send(e.status, {'detail': {'code': e.code, 'message': e.message}})
        except TimeoutError:
          time.sleep(timeout_sleep_s)
          self._send(504, {'detail': {'code': 'model_error', 'message': 'late'}})

      def do_GET(self):  # pylint: disable=invalid-name
        self._dispatch('GET')

      def do_POST(self):  # pylint: disable=invalid-name
        self._dispatch('POST')

      def do_DELETE(self):  # pylint: disable=invalid-name
        self._dispatch('DELETE')

    self._httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    self.port = self._httpd.server_address[1]
    self.url = f'http://127.0.0.1:{self.port}'
    self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

  def start(self):
    self._thread.start()
    return self

  def stop(self):
    self._httpd.shutdown()
    self._httpd.server_close()

  def route(self, method, path, body):
    f = self.fake
    if method == 'GET' and path == '/health':
      return f.health()
    if method == 'POST' and path == '/v1/ab/sessions':
      return f.open_session(body.get('meta') or {}, body.get('overrides'))
    m = re.fullmatch(r'/v1/ab/sessions/([^/]+)(?:/(a|b|operator|commit|trunk|stage|arg|verify|recover))?', path)
    if not m:
      raise FakeEngineClientError(404, 'bad_request', f'no route {method} {path}')
    sid, what = m.group(1), m.group(2)
    if method == 'DELETE' and what is None:
      return f.close(sid)
    if method == 'GET' and what == 'trunk':
      return f.trunk(sid)
    if method == 'POST' and what == 'a':
      return f.a(sid, body['step'], body['image_path'],
                 extractor_version=body.get('extractor_version'), note=body.get('note'),
                 goals=body.get('goals'), purpose=body.get('purpose'))
    if method == 'POST' and what == 'verify':
      return f.verify(sid, body['step'], body['image_path'], body['question'], candidates=body.get('candidates'),
                      keyboard_visible=body.get('keyboard_visible', False), facts=body.get('facts'),
                      params=body.get('params'), extractor_version=body.get('extractor_version'),
                      event=body.get('event'), conditions=body.get('conditions'))
    if method == 'POST' and what == 'recover':
      return f.recover(sid, body['step'], body['image_path'], body['mode'], body['reason'],
                       candidates=body.get('candidates'), keyboard_visible=body.get('keyboard_visible', False),
                       evidence=body.get('evidence'), rejected=body.get('rejected'), failed=body.get('failed'),
                       plan=body.get('plan'), last_action=body.get('last_action'), note=body.get('note'),
                       extractor_version=body.get('extractor_version'))
    if method == 'POST' and what == 'arg':
      return f.arg(sid, body['step'], extractor_version=body.get('extractor_version'))
    if method == 'POST' and what == 'b':
      return f.b(sid, body['step'], body['question'], body['candidates'],
                 body['keyboard_visible'], action_type=body.get('action_type'),
                 argument=body.get('argument'), reverse_check=body.get('reverse_check'),
                 option_list=body.get('option_list'),
                 extractor_version=body.get('extractor_version'))
    if method == 'POST' and what == 'operator':
      return f.operator(sid, body['step'], body['image_path'], body['action_type'])
    if method == 'POST' and what == 'commit':
      return f.commit(sid, body['step'], body['action_desc'])
    if method == 'POST' and what == 'stage':
      return f.stage(sid, body['step'], body['delta_text'])
    raise FakeEngineClientError(404, 'bad_request', f'no route {method} {path}')
