"""AbAgent: the A->B loop as an AndroidWorld EnvironmentInteractingAgent.

Contract ab-contract-v4 section 6.2.  One step() =
  state (stable) -> candidates (CORE, from the raw forest) -> A (screen + trunk -> Update k)
  -> [A says done / infeasible: end the episode, executing A's answer on done]
  -> B Q1 (action type; post-hoc mask) -> B Q2 (target) when Q1 in {click, long_press, type}
  -> [fallback operator, flag] -> execute -> 3 s wait -> after state -> commit the action line.

Only A ends an episode (spec 3.6).  B's `answer` sets the answer and the loop continues.
The step budget int(10 * complexity) is enforced by episode_runner (one step() = one unit).
An exception from the engine client propagates (the episode is recorded as errored, as in
S0); the recorder writes what the step collected in a finally.

Import only after jev.baseline.bootstrap.pin_upstream() (subclasses the upstream base agent).
"""
from __future__ import annotations

import hashlib
import json
import time

from android_world.agents import base_agent

from jev.ab.core import actions as actions_lib
from jev.ab.core import candidates as candidates_lib
from jev.ab.core import forest as forest_lib
from jev.ab.core import prompts as prompts_lib
from jev.ab.core import render as render_lib
from jev.ab.core.prompts import PROMPT_VERSION
from jev.ab.core.types import AFields, BDecision
from jev.ab.orchestrator import execute as execute_lib

REREAD_SLEEP_S = 1.0

# v5 replan policy (user, 2026-12-09: rule-based first; an agent C only if the rules miss too much).
REPLAN_POLICIES = ('every_step', 'shadow', 'rules')
# Pre-step rules: no model call. queue_empty (no Then action left, incl. step 0) always fires.
PRE_RULES = ('queue_empty', 'max_skip', 'screen_unchanged', 'prev_failed', 'app_changed')
# Rules on B's reading of the code-written Update.
# v6: type_mismatch = the action type the Then line starts with (None if it starts with none) differs
# from B's raw Q1 choice.
IN_RULES = ('q2_none', 'q1_low_conf', 'q2_low_conf', 'arg_missing', 'no_target', 'type_mismatch')
DEFAULT_REPLAN_RULES = ('max_skip', 'screen_unchanged', 'prev_failed', 'q2_none', 'q1_low_conf',
                        'q2_low_conf', 'arg_missing', 'no_target', 'type_mismatch')


def _r6(v):
  return None if v is None else round(float(v), 6)


def _editable(c) -> bool:
  return bool(c.editable)


def _bbox_list(c):
  return [int(v) for v in c.bbox] if c is not None else None


def screen_signature(sc) -> str:
  """v5: a hash of what the candidate list shows (labels, types, boxes, states, keyboard, package),
  for the 'screen_unchanged' rule. Same candidates -> same signature."""
  items = [(c.label, c.etype, [int(v) for v in c.bbox], bool(c.checked), bool(c.selected),
            bool(c.empty_field), c.context) for c in sc.candidates]
  blob = json.dumps([items, bool(sc.keyboard_visible), sc.top_package], ensure_ascii=False,
                    sort_keys=True, default=str)
  return hashlib.sha1(blob.encode('utf-8')).hexdigest()[:16]


class AbAgent(base_agent.EnvironmentInteractingAgent):
  """A->B loop agent.  `client` has the jev.ab.engine.client.EngineClient interface."""

  def __init__(self, env, client, recorder, *, name: str = 'ab_v2',
               wait_after_action_seconds: float = 3.0, extra_settle_seconds: float = 0.0,
               type_mode: str = 'auto', mask_q1: bool = True, fallback_operator: bool = False,
               fallback_threshold: float = 0.5, reverse_check: bool = False,
               session_overrides: dict | None = None, record_after_state: bool = True,
               keep_ime_labels=('Delete',), chrome_init=None, sleep=time.sleep,
               replan_policy: str = 'every_step', replan_rules=DEFAULT_REPLAN_RULES,
               replan_q1_threshold: float = 0.9, replan_q2_threshold: float = 0.9,
               replan_max_skip: int = 3, app_q2: bool = False):
    super().__init__(env, name=name, transition_pause=None)
    if type_mode not in ('auto', 'always_tap'):
      raise ValueError(f'type_mode must be auto or always_tap, got {type_mode!r}')
    self.client = client
    self.rec = recorder
    self.wait_after_action_seconds = float(wait_after_action_seconds)
    self.extra_settle_seconds = float(extra_settle_seconds)
    self.type_mode = type_mode
    self.mask_q1 = bool(mask_q1)
    self.fallback_operator = bool(fallback_operator)
    self.fallback_threshold = float(fallback_threshold)
    self.reverse_check = bool(reverse_check)
    self.session_overrides = dict(session_overrides or {})
    self.record_after_state = bool(record_after_state)
    self.keep_ime_labels = tuple(keep_ime_labels or ())
    if replan_policy not in REPLAN_POLICIES:
      raise ValueError(f'replan_policy must be one of {REPLAN_POLICIES}, got {replan_policy!r}')
    unknown = set(replan_rules or ()) - set(PRE_RULES) - set(IN_RULES)
    if unknown:
      raise ValueError(f'unknown replan rules {sorted(unknown)}')
    self.replan_policy = replan_policy
    self.replan_rules = tuple(sorted(set(replan_rules or ())))
    self.replan_q1_threshold = float(replan_q1_threshold)
    self.replan_q2_threshold = float(replan_q2_threshold)
    self.replan_max_skip = int(replan_max_skip)
    # v8: open_app without an Argument is not masked; B picks the app from the 20 app lines (Q2 'open_app')
    self.app_q2 = bool(app_q2)
    # chrome_init(agent) replaces the upstream Chrome first-run handling (tests only).
    self._chrome_init = chrome_init
    self._sleep = sleep
    self.task_name = {}            # goal -> task name (set by install_task_hooks)
    self.transition_pause = None   # stable state read, as S0
    self._reset_episode_state()
    recorder.attach_agent(self)
    # Hide the coordinates overlay, as the old agent does in __init__.
    self.env.hide_automation_ui()

  # ----------------------------------------------------------------- episode
  def _reset_episode_state(self):
    self.session_id = None
    self.session_config = None
    self.history = []           # one dict per completed (committed) step
    self.answers = []           # answer texts executed in this episode, in order
    self._screen_wh = None
    self._last_action_end = None
    # v5 replan policy state
    self._queue = []            # A's Then actions not yet done: [{'text', 'argument'}]
    self._skips = 0             # steps done from the queue since A's last call
    self._prev_sig = None
    self._prev_pkg = None
    self._prev_outcome = None

  def close_session(self, reason: str = '') -> None:
    """Closes the open engine session; a failure is recorded, never raised."""
    sid = self.session_id
    self.session_id = None
    if sid is None:
      return
    try:
      self.client.close(sid)
    except Exception as e:  # pylint: disable=broad-except
      self.rec.note_error('close_session', f'{type(e).__name__}: {e}',
                          {'session_id': sid, 'reason': reason})

  def reset(self, go_home_on_reset: bool = False):
    super().reset(go_home_on_reset)
    self.env.hide_automation_ui()
    self.close_session('reset')
    self._reset_episode_state()

  def _screen_size(self):
    if self._screen_wh is None:
      wh = self.env.logical_screen_size
      self._screen_wh = (int(wh[0]), int(wh[1]))
    return self._screen_wh

  def _ensure_session(self, goal: str):
    if self.session_id is not None:
      return
    meta = self.rec.episode_meta(goal)
    resp = self.client.open_session(meta, self.session_overrides or None)
    self.session_id = resp['session_id']
    self.session_config = resp.get('config') or {}
    pv = resp.get('prompt_version')
    if pv is not None and pv != PROMPT_VERSION:
      raise RuntimeError(f'engine prompt_version {pv!r} != {PROMPT_VERSION!r}')

  # -------------------------------------------------------------------- step
  def step(self, goal: str) -> base_agent.AgentInteractionResult:
    s = len(self.history)
    st = self.rec.begin_step(s, goal)
    result = None
    exc = None
    try:
      result = self._step(goal, s, st)
      return result
    except BaseException as e:
      exc = e
      raise
    finally:
      self.rec.end_step(st, result, exc)

  def _get_state(self, st, kind, wait_to_stabilize, sync_png=False):
    t_req = time.time()
    if kind == 'before':
      state = self.get_post_transition_state()
    else:
      state = self.env.get_state(wait_to_stabilize=wait_to_stabilize)
    t_ret = time.time()
    forest_dict = forest_lib.to_forest_dict(state.forest)
    entry = self.rec.save_state(st, kind, state, forest_dict, t_req, t_ret,
                                wait_to_stabilize, sync_png=sync_png)
    return state, forest_dict, entry, t_ret - t_req

  def _extract(self, forest_dict):
    return candidates_lib.extract(forest_dict, self._screen_size(),
                                  keep_ime_labels=self.keep_ime_labels)

  def _skipped_q2(self, reason: str, option_list: str | None) -> BDecision:
    alphabet = (self.session_config or {}).get('alphabet') or 'AZ26'
    return BDecision(question='Q2', n_options=0, option_names=None, option_uids=[], probs=[],
                     choice_index=-1, confidence=0.0, confidence_joint=0.0, margin=0.0,
                     label_mass=None, label_mass_min=None, top_nonlabel=None, grouped=False,
                     groups=[], playoff=None, reversed=None, call_ids=[], alphabet=alphabet,
                     skipped_reason=reason, option_list=option_list)

  def _step(self, goal: str, s: int, st: dict) -> base_agent.AgentInteractionResult:
    tm = st['timing']
    st['prompt_version'] = PROMPT_VERSION
    st['extractor_version'] = candidates_lib.EXTRACTOR_VERSION
    screen_wh = self._screen_size()

    # Old agent: Chrome first-run screens are handled before step 0 of a Chrome task.
    if s == 0 and 'chrome' in goal.lower():
      if self._chrome_init is not None:
        self._chrome_init(self)
      else:
        from android_world.agents import mobile_agent_v3  # pylint: disable=import-outside-toplevel

        mobile_agent_v3.MobileAgentV3_M3A.initialize_chrome(self)

    # 1. state
    if s > 0 and self.extra_settle_seconds > 0:
      self._sleep(self.extra_settle_seconds)
      tm['extra_settle_s'] = _r6(self.extra_settle_seconds)
    t_req = time.time()
    tm['gap_s'] = _r6(t_req - self._last_action_end) if self._last_action_end is not None else None
    state, forest_dict, _, dt = self._get_state(st, 'before', True, sync_png=True)
    tm['state_before_s'] = _r6(dt)

    # 2. candidates
    t0 = time.perf_counter()
    sc = self._extract(forest_dict)
    tm['extract_s'] = _r6(time.perf_counter() - t0)
    used = 'before'
    if not sc.app_content:
      t1 = time.perf_counter()
      self._sleep(REREAD_SLEEP_S)
      state, forest_dict, _, _ = self._get_state(st, 'before_reread', False, sync_png=True)
      sc = self._extract(forest_dict)
      tm['reread_s'] = _r6(time.perf_counter() - t1)
      used = 'before_reread'
    st['screen_used'] = used
    screen_png = st['states'][used]['_abs_screen']
    cands = list(sc.candidates)
    n = len(cands)
    eds = [c for c in cands if _editable(c)]
    st['screen'] = {
        'screen_wh': list(screen_wh), 'keyboard_visible': sc.keyboard_visible,
        'popup_active': sc.popup_active, 'popup_modal': sc.popup_modal,
        'popup_area_frac': sc.popup_area_frac, 'app_content': sc.app_content,
        'top_package': sc.top_package, 'scroll': sc.scroll, 'n_candidates': n,
        'n_editable': len(eds), 'n_raw': sc.n_raw, 'dropped': sc.dropped}
    st['candidates'] = [c.to_dict() for c in cands]
    st['answers_so_far'] = list(self.answers)

    # 3. replan policy (v5): continue A's Then list without A, or call A
    self._ensure_session(goal)
    sid = self.session_id
    st['session_id'] = sid
    sig = screen_signature(sc)
    pol = self._policy_begin(s, sig, sc)
    st['policy'] = pol
    payload = [{'uid': c.uid, 'body': render_lib.candidate_body(c, screen_wh)} for c in cands]
    prev = None
    if self.history:
      h = self.history[-1]
      prev = {'q1': h['q1'], 'target_uid': h['target_uid'], 'target_bbox': h['target_bbox'],
              'executed': h['executed']}
    plan_b = None
    use_plan = False
    if self.replan_policy != 'every_step' and self._queue and (
        self.replan_policy == 'shadow' or not pol['pre_fired']):
      sub = dict(self._queue[0])
      text = prompts_lib.plan_update_text(sub['text'], sub['argument'], self._queue[1:])
      t0 = time.perf_counter()
      sr = self.client.stage(sid, s, text)
      tm['stage_s'] = _r6(time.perf_counter() - t0)
      plan_b = self._run_b(st, s, sid, sc, cands, payload, screen_png, arg=sub['argument'],
                           prefix='plan_', allow_fallback=False)
      trig = self._in_triggers(plan_b, sub)
      fired = [k for k in IN_RULES if trig[k] and k in self.replan_rules]
      pol['plan_b'] = {'substep': sub, 'update_text': text,
                       'staged_tokens': (sr or {}).get('staged_tokens'),
                       'q1': plan_b['q1'], 'q2': plan_b['q2'], 'choice': plan_b['choice'],
                       'target_uid': plan_b['target'].uid if plan_b['target'] is not None else None,
                       'argument_check': plan_b['argument_check']}
      pol['in'] = trig
      pol['in_fired'] = fired
      use_plan = self.replan_policy == 'rules' and not fired
    pol['a_called'] = not use_plan
    pol['path'] = ('plan' if use_plan else 'A_after_plan' if plan_b is not None and self.replan_policy == 'rules'
                   else 'A')
    pol['a_reasons'] = ([] if use_plan else ['every_step'] if self.replan_policy == 'every_step'
                        else list(pol['pre_fired']) + list(pol.get('in_fired') or [])
                        if self.replan_policy == 'rules' else ['shadow'])

    fields = None
    if use_plan:
      b = plan_b
      sub = pol['plan_b']['substep']
      arg = sub['argument']
      next_text = sub['text']
      st['a'] = None
      st['q1'], st['q2'], st['argument_check'] = b['q1'], b['q2'], b['argument_check']
      self._queue.pop(0)
      self._skips += 1
    else:
      # 4. A
      t0 = time.perf_counter()
      a_resp = self.client.a(sid, s, screen_png, extractor_version=candidates_lib.EXTRACTOR_VERSION)
      tm['a_s'] = _r6(time.perf_counter() - t0)
      self.rec.add_calls(st, 'a', a_resp.get('record'))
      st['call_ids']['a'] = a_resp.get('call_id')
      # Integration: the engine may add a short Status-completion call (stage 'status_completion').
      extra = a_resp.get('extra_records') or []
      self.rec.add_calls(st, 'a', extra)
      if extra:
        st['call_ids']['a_extra'] = [r.get('call_id') for r in extra]
      fields = AFields.from_dict(a_resp['fields'])
      a_rec = a_resp.get('record') or {}
      a_info = a_rec.get('a') or {}
      st['a'] = {'fields': fields.to_dict(), 'output_tokens': a_resp.get('output_tokens'),
                 'finish_reason': a_resp.get('finish_reason'),
                 'delta_tokens': a_resp.get('delta_tokens'),
                 'content_tokens': a_info.get('content_tokens'),
                 'truncated': a_resp.get('finish_reason') == 'length',
                 'generated_fields': a_info.get('fields'),
                 'repair': a_info.get('repair'),
                 # v4: max_new_tokens, cut fields, Plan state, blank lines, and the Status-missing flag
                 # (a missing Status is treated as 'continue'; A is not called again)
                 'max_new_tokens': a_info.get('max_new_tokens'),
                 'cut_fields': list(fields.cut_fields or []),
                 'plan_state': fields.plan_state,
                 'blank_lines': fields.blank_lines,
                 'status_missing': 'missing:status' in (fields.parse_errors or []),
                 'then_steps': list(fields.then_steps or [])}
      arg = fields.argument
      next_text = fields.next
      self._queue = [dict(d) for d in (fields.then_steps or [])]
      self._skips = 0
      pol['queue_after_a'] = [dict(d) for d in self._queue]

      # termination (only A ends the episode)
      if fields.status in ('done', 'infeasible'):
        if plan_b is not None:
          pol['shadow'] = self._compare(plan_b, None, fields)
        pol['queue_after'] = [dict(d) for d in self._queue]
        return self._terminate(st, fields, sc)

      # 5. B (Q1, Q2, fallback) on A's Update
      b = self._run_b(st, s, sid, sc, cands, payload, screen_png, arg=arg, prefix='',
                      allow_fallback=True)
      st['q1'], st['q2'], st['argument_check'] = b['q1'], b['q2'], b['argument_check']
      st['app_question'] = b['app_question']
      arg = b['argument']             # v8: the app B picked, if A left the Argument out
      if plan_b is not None:
        pol['shadow'] = self._compare(plan_b, b, fields)
    choice, target, via, invalid = b['choice'], b['target'], b['via'], b['invalid']

    # 7. action, execution, wait
    rec = execute_lib.build_action(choice, sc=sc, argument=arg, target=target, via=via,
                                   tap_override=b['tap_override'], prev=prev,
                                   type_mode=self.type_mode, invalid_reason=invalid,
                                   next_text=next_text)
    q2_none = rec.invalid_reason == 'q2_none'
    st['q2_none'] = q2_none
    st['outcome'] = ('q2_none' if q2_none else 'executed' if rec.json_action is not None
                     else 'not_executed')
    t0 = time.perf_counter()
    execute_lib.execute(self.env, rec)
    tm['execute_s'] = _r6(time.perf_counter() - t0)
    if rec.error:
      self.rec.note_execute_error(st, repr(rec.json_action), rec.error)
    if rec.q1 == 'answer' and execute_lib.answer_is_set(self.env, rec.argument):
      self.answers.append(rec.argument)
    t0 = time.perf_counter()
    if not q2_none:   # v4: nothing was done on the device, so there is nothing to wait for
      self._sleep(self.wait_after_action_seconds)
    tm['wait_s'] = _r6(time.perf_counter() - t0)
    self._last_action_end = time.time()
    st['action'] = rec.to_dict()
    st['argument_non_ascii'] = execute_lib.is_non_ascii(arg)
    st['answers_so_far'] = list(self.answers)
    line = execute_lib.action_line(rec, sc)
    st['action_line'] = line
    if q2_none or not rec.executed or rec.error:
      # A's Next could not be carried out: its Then list no longer fits; A re-plans next step.
      self._queue = []
    self._prev_outcome = {'q2_none': q2_none, 'executed': bool(rec.executed), 'error': bool(rec.error),
                          'q1': rec.q1}
    pol['queue_after'] = [dict(d) for d in self._queue]

    # 8. after state
    if self.record_after_state:
      _, _, _, dt = self._get_state(st, 'after', False)
      tm['state_after_s'] = _r6(dt)

    # 9. commit (on the plan path the staged Update is the code-written one)
    t0 = time.perf_counter()
    cm = self.client.commit(sid, s, line)
    tm['commit_s'] = _r6(time.perf_counter() - t0)
    st['commit'] = {'trunk_tokens': cm.get('trunk_tokens'), 'trunk_version': cm.get('trunk_version')}
    self.history.append({'step': s, 'q1': rec.q1, 'target_uid': rec.target_uid,
                         'target_bbox': _bbox_list(target), 'executed': rec.executed,
                         'action_line': line})

    # 10. B's actions never end the episode
    data = {'ab': {'step': s, 'q1': rec.q1, 'executed': rec.executed, 'action_line': line,
                   'terminated_by': None, 'a_called': pol['a_called']}}
    return base_agent.AgentInteractionResult(False, data)

  # ------------------------------------------------------------ replan policy (v5)
  def _policy_begin(self, s: int, sig: str, sc) -> dict:
    """Pre-step rules (no model call). Every rule is evaluated and logged; only the enabled ones fire."""
    po = self._prev_outcome or {}
    pre = {
        'queue_empty': not self._queue,
        'max_skip': self._skips >= self.replan_max_skip,
        'screen_unchanged': (s > 0 and self._prev_sig is not None and sig == self._prev_sig
                             and bool(po.get('executed'))),
        'prev_failed': s > 0 and bool(po) and (bool(po.get('q2_none')) or not po.get('executed')
                                               or bool(po.get('error'))),
        'app_changed': (s > 0 and self._prev_pkg is not None and sc.top_package != self._prev_pkg),
    }
    fired = [k for k in PRE_RULES if pre[k] and (k == 'queue_empty' or k in self.replan_rules)]
    pol = {'mode': self.replan_policy, 'screen_sig': sig, 'top_package': sc.top_package,
           'queue_before': [dict(d) for d in self._queue], 'skips_before': self._skips,
           'pre': pre, 'pre_fired': fired, 'in': None, 'in_fired': None, 'plan_b': None,
           'shadow': None, 'a_called': None, 'path': None, 'a_reasons': None,
           'thresholds': {'q1': self.replan_q1_threshold, 'q2': self.replan_q2_threshold,
                          'max_skip': self.replan_max_skip},
           'rules': sorted(self.replan_rules)}
    self._prev_sig = sig
    self._prev_pkg = sc.top_package
    return pol

  def _in_triggers(self, b: dict, sub: dict) -> dict:
    """Rules on B's reading of the code-written Update (before anything is executed)."""
    q1 = b['q1'] or {}
    conf1 = q1.get('confidence_masked')
    if conf1 is None:
      conf1 = q1.get('confidence_raw')
    q2 = b['q2']
    dec = (q2 or {}).get('decision') or {}
    raw_choice = (b['argument_check'] or {}).get('raw_choice')
    return {
        'q1_low_conf': conf1 is not None and conf1 < self.replan_q1_threshold,
        'arg_missing': sub.get('argument') is None and (raw_choice in actions_lib.ARG_TYPES
                                                       or b['choice'] in actions_lib.ARG_TYPES),
        'q2_none': bool(b['invalid'] == 'q2_none'),
        'q2_low_conf': (q2 is not None and b['invalid'] != 'q2_none' and dec.get('skipped_reason') is None
                        and (dec.get('confidence') or 0.0) < self.replan_q2_threshold),
        'no_target': q2 is not None and dec.get('skipped_reason') in ('no_editable', 'no_options'),
        'type_mismatch': sub.get('action') is None or sub.get('action') != raw_choice,
        'then_action': sub.get('action'),
        'q1_conf': conf1,
        'q2_conf': dec.get('confidence') if q2 is not None else None,
    }

  @staticmethod
  def _compare(plan_b: dict, b, fields) -> dict:
    """Shadow label: would continuing the Then list have done what A's fresh Update led to?"""
    out = {'a_status': fields.status if fields is not None else None,
           'plan_choice': plan_b['choice'],
           'plan_target_uid': plan_b['target'].uid if plan_b['target'] is not None else None,
           'plan_invalid': plan_b['invalid']}
    if b is None:
      out.update({'a_choice': None, 'a_target_uid': None, 'a_invalid': None, 'same_q1': False,
                  'same_action': False, 'replan_needed': True})
      return out
    out['a_choice'] = b['choice']
    out['a_target_uid'] = b['target'].uid if b['target'] is not None else None
    out['a_invalid'] = b['invalid']
    out['a_argument'] = fields.argument
    out['plan_argument'] = (plan_b.get('argument'))
    same_q1 = plan_b['choice'] == b['choice']
    same_target = out['plan_target_uid'] == out['a_target_uid']
    same_arg = (actions_lib.normalize_answer(plan_b.get('argument'))
                == actions_lib.normalize_answer(fields.argument)) if b['choice'] in actions_lib.ARG_TYPES else True
    same = same_q1 and same_target and same_arg and plan_b['invalid'] == b['invalid']
    out.update({'same_q1': same_q1, 'same_target': same_target, 'same_arg': same_arg,
                'same_action': same, 'replan_needed': not same})
    return out

  # -------------------------------------------------------------------- B (Q1, Q2, fallback)
  def _run_b(self, st, s, sid, sc, cands, payload, screen_png, *, arg, prefix: str,
             allow_fallback: bool) -> dict:
    """B on the staged Update: Q1 (post-hoc mask), Q2 when Q1 in {click, long_press, type},
    fallback operator (flag; A path only). `prefix` '' (A path) or 'plan_' names the timing keys
    and the call slots."""
    tm = st['timing']
    screen_wh = self._screen_size()
    n = len(cands)
    eds = [c for c in cands if _editable(c)]
    t0 = time.perf_counter()
    q1_resp = self.client.b(sid, s, 'Q1', payload, sc.keyboard_visible,
                            reverse_check=self.reverse_check,
                            extractor_version=candidates_lib.EXTRACTOR_VERSION)
    tm[prefix + 'q1_s'] = _r6(time.perf_counter() - t0)
    self.rec.add_calls(st, prefix + 'q1', q1_resp.get('records'))
    raw = BDecision.from_dict(q1_resp['decision'])
    st['call_ids'][prefix + 'q1'] = list(raw.call_ids or [])
    names = list(raw.option_names or actions_lib.Q1_NAMES)
    if names != list(actions_lib.Q1_NAMES):
      raise RuntimeError(f'engine Q1 option names {names} != {actions_lib.Q1_NAMES}')
    fb_on = self.fallback_operator and allow_fallback
    allowed = actions_lib.q1_allowed(arg, n, fb_on)
    if self.app_q2 and arg is None:
      allowed['open_app'] = None     # v8: the app question below supplies the app
    if self.mask_q1:
      masked, choice_index, changed = actions_lib.apply_q1_mask(list(raw.probs), allowed)
      masked = [round(float(p), 6) for p in masked]
      conf_masked = masked[choice_index]
    else:
      masked, choice_index, changed, conf_masked = None, raw.choice_index, False, None
    choice = names[choice_index]
    q1 = {'raw': raw.to_dict(), 'allowed': allowed, 'masked_probs': masked,
          'choice': choice, 'choice_index': choice_index, 'mask_changed': bool(changed),
          'confidence_raw': raw.confidence, 'confidence_masked': conf_masked}
    # Review fix (logging only): A wrote an Argument although B chose an action that takes none
    # (spec 3.3: Argument is "none" unless type / open_app / answer). The post-hoc mask cannot
    # act on such steps; counted by summarize_ab.
    raw_choice = names[raw.choice_index] if 0 <= raw.choice_index < len(names) else None
    argument_check = {
        'argument_given': arg is not None,
        'argument_on_non_arg_action': arg is not None and choice not in actions_lib.ARG_TYPES,
        'arg_action_without_argument': arg is None and choice in actions_lib.ARG_TYPES,
        # v4: B's RAW Q1 read an argument action although A wrote none (the mask then moved it to another
        # type, so the masked choice above can never show it)
        'raw_choice': raw_choice,
        'raw_arg_action_without_argument': arg is None and raw_choice in actions_lib.ARG_TYPES}

    target = None
    tap_override = None
    via = 'B'
    invalid = None
    q2 = None
    app_q = None
    if self.app_q2 and choice == 'open_app' and arg is None:
      # v8: A wrote open_app without the app name: B picks it from the app list (no none option)
      app_payload = [{'uid': nm, 'body': ln} for nm, ln in zip(actions_lib.APP_NAMES, actions_lib.APP_LINES)]
      t0 = time.perf_counter()
      app_resp = self.client.b(sid, s, 'Q2', app_payload, sc.keyboard_visible, action_type='open_app',
                               argument=None, reverse_check=False, option_list='all',
                               extractor_version=candidates_lib.EXTRACTOR_VERSION)
      tm[prefix + 'app_s'] = _r6(time.perf_counter() - t0)
      self.rec.add_calls(st, prefix + 'q2', app_resp.get('records'))
      app_dec = BDecision.from_dict(app_resp['decision'])
      st['call_ids'][prefix + 'app'] = list(app_dec.call_ids or [])
      ci = app_dec.choice_index
      app_name = actions_lib.APP_NAMES[ci] if 0 <= ci < len(actions_lib.APP_NAMES) else None
      app_q = {'decision': app_dec.to_dict(), 'app': app_name, 'confidence': app_dec.confidence}
      if app_name is not None:
        arg = app_name
    need_arg = choice in actions_lib.ARG_TYPES and arg is None
    if choice in actions_lib.Q2_TYPES and not need_arg:
      if choice == 'type' and self.type_mode == 'auto':
        options, option_list = eds, 'editable'
      else:
        options, option_list = cands, 'all'
      decision = None
      if options:
        opt_payload = [{'uid': c.uid, 'body': render_lib.candidate_body(c, screen_wh)}
                       for c in options]
        t0 = time.perf_counter()
        q2_resp = self.client.b(sid, s, 'Q2', opt_payload, sc.keyboard_visible,
                                action_type=choice,
                                argument=arg if choice == 'type' else None,
                                reverse_check=self.reverse_check, option_list=option_list,
                                extractor_version=candidates_lib.EXTRACTOR_VERSION)
        tm[prefix + 'q2_s'] = _r6(time.perf_counter() - t0)
        self.rec.add_calls(st, prefix + 'q2', q2_resp.get('records'))
        decision = BDecision.from_dict(q2_resp['decision'])
        st['call_ids'][prefix + 'q2'] = list(decision.call_ids or [])
        if decision.chose_none:
          # v4: B found no listed element for the Next line. No device action; the action line says so
          # and A re-plans at the next step (one screen read per step; the step counts to the budget).
          invalid = 'q2_none'
        elif 0 <= decision.choice_index < len(options):
          target = options[decision.choice_index]
          if decision.option_uids and decision.option_uids[decision.choice_index] != target.uid:
            raise RuntimeError('engine Q2 option_uids do not match the candidates sent')
      else:
        decision = self._skipped_q2('no_editable' if choice == 'type' else 'no_options',
                                    option_list)
      q2 = {'decision': decision.to_dict(), 'option_list': option_list,
            'choice_uid': target.uid if target is not None else None, 'fallback': None,
            'chose_none': bool(decision.chose_none)}
      # The fallback operator (flag, off by default) never overrides a none choice (v4).
      if (fb_on and choice in execute_lib.TAP_TYPES and invalid != 'q2_none'
          and (n == 0 or decision.confidence_joint < self.fallback_threshold)):
        t0 = time.perf_counter()
        op = self.client.operator(sid, s, screen_png, choice)
        tm['op_s'] = _r6(time.perf_counter() - t0)
        self.rec.add_calls(st, 'op', op.get('record'))
        st['call_ids']['op'] = op.get('call_id')
        parsed = op.get('parsed') or {}
        fb = {'call_id': op.get('call_id'), 'parsed': parsed, 'tap': None, 'target_uid': None,
              'trigger_confidence_joint': (decision.confidence_joint if n > 0 else None)}
        via = 'fallback_operator'
        if parsed.get('ok') and parsed.get('x_1000') is not None and parsed.get('y_1000') is not None:
          tap_override = tuple(render_lib.from_1000(parsed['x_1000'], parsed['y_1000'], screen_wh))
          hit = candidates_lib.hit_test(sc, tap_override[0], tap_override[1])
          target = cands[hit] if hit is not None else None
          fb['tap'] = list(tap_override)
          fb['target_uid'] = target.uid if target is not None else None
        else:
          invalid = 'fallback_unparseable'
          target = None
        q2['fallback'] = fb
    return {'q1': q1, 'q2': q2, 'argument_check': argument_check, 'choice': choice,
            'target': target, 'tap_override': tap_override, 'via': via, 'invalid': invalid,
            'argument': arg, 'app_question': app_q}

  def _terminate(self, st: dict, fields: AFields, sc) -> base_agent.AgentInteractionResult:
    """A's Status done / infeasible: end the episode (no B call, no commit)."""
    s = st['step']
    answered = False
    answer_text = None
    line = None
    if fields.status == 'done':
      terminated_by = 'A_done'
      last = self.answers[-1] if self.answers else None
      if (fields.argument is not None
          and actions_lib.normalize_answer(fields.argument) != last):
        rec = execute_lib.build_action('answer', sc=sc, argument=fields.argument,
                                       via='answer_on_done')
        t0 = time.perf_counter()
        execute_lib.execute(self.env, rec)
        st['timing']['execute_s'] = _r6(time.perf_counter() - t0)
        if rec.error:
          self.rec.note_execute_error(st, repr(rec.json_action), rec.error)
        if execute_lib.answer_is_set(self.env, rec.argument):
          self.answers.append(rec.argument)
        answered = True
        answer_text = fields.argument
        line = execute_lib.action_line(rec, sc)
        st['action'] = rec.to_dict()
        st['action_line'] = line
        st['argument_non_ascii'] = execute_lib.is_non_ascii(fields.argument)
    else:
      terminated_by = 'A_infeasible'
    st['termination'] = {'reason': fields.status, 'terminated_by': terminated_by,
                         'answered_on_done': answered, 'answer_text': answer_text}
    st['outcome'] = 'terminated'
    st['answers_so_far'] = list(self.answers)
    data = {'ab': {'step': s, 'q1': 'answer' if answered else None,
                   'executed': answered and st['action']['executed'],
                   'action_line': line, 'terminated_by': terminated_by}}
    return base_agent.AgentInteractionResult(True, data)
