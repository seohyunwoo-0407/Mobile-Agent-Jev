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
from jev.ab.core import checks as checks_lib
from jev.ab.core import forest as forest_lib
from jev.ab.core import progress as progress_lib
from jev.ab.core import prompts as prompts_lib
from jev.ab.core import render as render_lib
from jev.ab.core import subgoals as subgoals_lib
from jev.ab.core.prompts import PROMPT_VERSION
from jev.ab.core.types import AFields, BDecision
from jev.ab.orchestrator import execute as execute_lib
from jev.ab.orchestrator.agent_v5 import V5Mixin
from jev.ab.orchestrator.agent_v6 import V6_REFUSED, V6Mixin

V5_REFUSED = ('held', 'blocked_by_progress', 'no_text_field')   # v5: not executed by a check -> no progress

REREAD_SLEEP_S = 1.0

# v4 (user, 2026-12-14, Notion "v4"): verification, re-planning and sub-goal tracking (all off by default).
VERIFY_MODES = ('off', 'shadow', 'enforce')
VERIFY_EVENTS = ('completion', 'infeasible', 'transition', 'pre_action')
REASONING_POLICIES = ('off', 'risk')
STUCK_REPAIRS_MAX = 2      # v4: re-planning calls on a stuck run per episode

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


def _element_conf(decision, idx: int):
  """v8 cascade: B's confidence in element idx with the none option left out (single pass: its share of the
  element probs; grouped: confidence_joint, or the element's prob when none was overruled)."""
  probs = list(decision.probs or [])
  if decision.grouped or not probs or not 0 <= idx < len(probs):
    if decision.chose_none and 0 <= idx < len(probs):
      return round(float(probs[idx]), 6)
    return round(float(decision.confidence_joint), 6)
  tot = sum(float(p) for p in probs)
  return round(float(probs[idx]) / tot, 6) if tot > 0 else 0.0


def _next_names_action(next_text) -> bool:
  """A's Next names an action (not none / n/a / an answer)."""
  nx = ' '.join(str(next_text or '').split()).lower().strip(' .')
  return bool(nx) and nx not in ('none', 'n/a', '-') and not nx.startswith('answer')


def _guard_infeasible(step: int, next_text) -> bool:
  """v8 infeasible guard: ignore A's infeasible at step 0, or when its Next names an action (not none / an answer)."""
  if step == 0:
    return True
  return _next_names_action(next_text)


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


class AbAgent(V6Mixin, V5Mixin, base_agent.EnvironmentInteractingAgent):
  """A->B loop agent.  `client` has the jev.ab.engine.client.EngineClient interface."""

  def __init__(self, env, client, recorder, *, name: str = 'ab_v2',
               wait_after_action_seconds: float = 3.0, extra_settle_seconds: float = 0.0,
               type_mode: str = 'auto', mask_q1: bool = True, fallback_operator: bool = False,
               fallback_threshold: float = 0.5, reverse_check: bool = False,
               session_overrides: dict | None = None, record_after_state: bool = True,
               keep_ime_labels=('Delete',), chrome_init=None, sleep=time.sleep,
               replan_policy: str = 'every_step', replan_rules=DEFAULT_REPLAN_RULES,
               replan_q1_threshold: float = 0.9, replan_q2_threshold: float = 0.9,
               replan_max_skip: int = 3, app_q2: bool = False, infeasible_guard: bool = False,
               cascade: bool = False, cascade_threshold: float = 0.5, none_accept: float = 0.9,
               swipe_rule: str = 'v8', q2_scroll: bool = False, progress: bool = False, stuck_limit: int = 0,
               arg_reask: bool = False, no_infeasible_steps: int = 0, type_fix: bool = False,
               verify_mode: str = 'off', verify_events=(), verify_accept: float = 0.9,
               reasoning_policy: str = 'off', max_replans_per_step: int = 1, subgoal_tracking: bool = False,
               action_check: bool = False, scroll_memory: bool = False, none_policy: str = 'v9',
               input_fix: bool = False, verify_policy: str = 'v4', exec_verify: bool = False,
               recovery_mode: str = 'retry', recovery_per_episode: int = 0, stuck_recovery: str = 'note',
               slow_triggers=(), transition_policy: str = 'v5'):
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
    # v8 (user, 2026-12-10): A's infeasible does not end the episode at step 0, nor when A's Next names an
    # action; B carries out the Next instead (st['a']['infeasible_overridden']).
    self.infeasible_guard = bool(infeasible_guard)
    # v8 cascade (user, 2026-12-10): B's Q2 none counts only with none_prob >= none_accept (else B's best element);
    # a click / long_press whose element confidence (none excluded) is below cascade_threshold, or a kept none,
    # or no candidates, goes to the operator (coordinates; asked after A's turn, on A's KV with backend a_kv).
    self.cascade = bool(cascade)
    self.cascade_threshold = float(cascade_threshold)
    self.none_accept = float(none_accept)
    # v9 (user, 2026-12-14; 44-task failure analysis), all off by default:
    # swipe_rule 'v9': swipes inside the scroll region only, never from the top edge; a vertical swipe the screen
    #   cannot make is not made (actions.swipe_path_v9); a swipe that still opened the notification shade is undone
    #   with Back and reported to A.
    if swipe_rule not in ('v8', 'v9', 'v5'):
      raise ValueError(f'swipe_rule must be v8, v9 or v5, got {swipe_rule!r}')
    self.swipe_rule = swipe_rule
    # q2_scroll: with the cascade, a kept none (B: the element is not on the screen) scrolls to find it (B picks the
    #   direction among those the screen can scroll) instead of asking the operator; no direction -> operator.
    self.q2_scroll = bool(q2_scroll)
    # progress: revisit detection (core.progress): a note to A about a previous action that made no progress, B
    #   never picks an action already tried on this screen without progress, and (stuck_limit > 0) the episode
    #   ends after stuck_limit no-progress steps in a row.
    self.progress = bool(progress)
    self.stuck_limit = int(stuck_limit)
    # arg_reask: B read a type action but A's Argument is none -> A's turn is asked for only the text to type.
    self.arg_reask = bool(arg_reask)
    # no_infeasible_steps: A's infeasible is not accepted in the first N steps; with no action in its Next, A is
    #   asked once more with a note (prompts.INFEASIBLE_EARLY_NOTE).
    self.no_infeasible_steps = int(no_infeasible_steps)
    # type_fix: a type text that is only a currency amount loses its sign; re-typing into the same (non-empty)
    #   field clears the field first (execute.build_action).
    self.type_fix = bool(type_fix)
    # v4 Feature 1 (verify_mode, verify_events): V questions on the step prefix P (the current A's conclusion is not
    #   in V's input). completion: A's done is accepted only with P(A) >= verify_accept; infeasible: only with V's
    #   choice A (a real obstacle); pre_action: a tap on a hard-to-undo target is held when V's P(A) < verify_accept;
    #   transition: CPU facts about the previous action (wrong app, field text, checked state) go to A's note and V.
    #   'shadow' records V's answers and changes nothing.
    # v4 Feature 2 (reasoning_policy 'risk'): a rejected done / infeasible, a held action, or a stuck run (before the
    #   episode would end: V first checks whether the request is already complete) gets one re-planning A call on
    #   the same screen (the same prefix P, a repair note), at most max_replans_per_step per step and never twice
    #   for the same reason, sub-goal and screen.
    # v4 Feature 3 (subgoal_tracking): A's Plan items with status pending / attempted / verified (B's sub-goal
    #   question after A's turn, V's sub-goal check at the next step); A sees the status block after its note.
    if verify_mode not in VERIFY_MODES:
      raise ValueError(f'verify_mode must be one of {VERIFY_MODES}, got {verify_mode!r}')
    bad = set(verify_events or ()) - set(VERIFY_EVENTS)
    if bad:
      raise ValueError(f'unknown verify events {sorted(bad)}')
    if reasoning_policy not in REASONING_POLICIES:
      raise ValueError(f'reasoning_policy must be one of {REASONING_POLICIES}, got {reasoning_policy!r}')
    self.verify_mode = verify_mode
    self.verify_events = tuple(e for e in VERIFY_EVENTS if e in set(verify_events or ()))
    self.verify_accept = float(verify_accept)
    self.reasoning_policy = reasoning_policy
    self.max_replans_per_step = int(max_replans_per_step) if reasoning_policy != 'off' else 0
    self.subgoal_tracking = bool(subgoal_tracking)
    # v5 (user, 2026-12-14, brief "v5"): see agent_v5 (all off by default)
    self._v5_init(action_check=action_check, scroll_memory=scroll_memory, none_policy=none_policy,
                  input_fix=input_fix, verify_policy=verify_policy, exec_verify=exec_verify,
                  recovery_mode=recovery_mode, recovery_per_episode=recovery_per_episode,
                  stuck_recovery=stuck_recovery, slow_triggers=slow_triggers)
    # v6 (user, 2026-12-17, Notion "v6"): see agent_v6 ('v5' = off)
    self._v6_init(transition_policy)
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
    self._progress = progress_lib.ProgressTracker()   # v9
    self._cur_prog = None                              # v9: this step's progress info (B reads it)
    self._subgoals = subgoals_lib.SubgoalTracker()     # v4
    self._repair_keys = set()                          # v4: (reason, goal_id, screen) re-planned already
    self._prev_sc = None                               # v4: the previous step's screen (transition facts)
    self._prev_app_label = None                        # v4: the app a launcher tap meant to open
    self._v5_reset()                                   # v5
    self._v6_reset()                                   # v6 (with policy 'v6' self._progress is the v6 tracker)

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
    if self._v6_on():
      state, forest_dict, sc, used = self._v6_look(st, state, forest_dict, sc, used)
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
    a_note = []
    self._cur_prog = None
    if self.progress:
      ui_sig = progress_lib.ui_signature(forest_dict, screen_wh, pixels=getattr(state, 'pixels', None))
      closed = self._v6_close(st, ui_sig, sc) if self._v6_on() else self._progress.observe(ui_sig)
      a_note = self._progress.note_lines()
      prog = {'ui_sig': ui_sig, 'prev': ({k: closed[k] for k in ('step', 'key', 'unchanged', 'count', 'new_screen',
                                                                 'no_progress', 'refused', 'post_action')}
                                         if closed is not None else None),
              'note': list(a_note), 'blocked': sorted(self._progress.blocked(ui_sig)),
              'repeated_type': self._progress.repeated_type(3), 'stuck_run': self._progress.stuck_run()}
      st['progress'] = prog
      self._cur_prog = prog
    payload = [{'uid': c.uid, 'body': render_lib.candidate_body(c, screen_wh)} for c in cands]
    # v4: transition facts about the previous action, the sub-goal check (V on P, before A)
    v4 = self._v4_begin(st, s, sid, sc, payload, screen_png, sig)
    if v4 is not None and self.verify_mode == 'enforce' and v4['facts']:
      a_note = list(a_note) + list(v4['facts'])
    # v5: execution check of the previous action, scroll memory, slow-path trigger (notes go to A)
    v5 = self._v5_begin(st, s, goal, sc, sig)
    if self._v6_on():
      self._v6_trigger(st, v5)
    a_note = list(a_note) + self._v5_note(v5)
    if self.progress and self.stuck_limit > 0 and self._cur_prog['stuck_run'] >= self.stuck_limit:
      if self.stuck_recovery == 'note':
        res = self._v4_stuck(st, s, sid, sc, payload, screen_png, goal, v4)
      else:
        res = self._v5_stuck(st, s, v5, v4)
      if res is None:
        return self._terminate_stuck(st, self._cur_prog)
      if isinstance(res, base_agent.AgentInteractionResult):
        return res
      if res:
        a_note = list(a_note) + [res]     # v4: the stuck repair note goes into this step's A call
    goals = self._subgoals.status_lines() if self.subgoal_tracking else []
    prev = None
    if self.history:
      h = self.history[-1]
      prev = {'q1': h['q1'], 'target_uid': h['target_uid'], 'target_bbox': h['target_bbox'],
              'executed': h['executed'], 'argument': h.get('argument')}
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
      # 4. A (v5: a slow-path trigger at the start of the step may add a retry note or replace A by a recovery call)
      a_resp = None
      if v5 is not None and v5.get('trigger'):
        a_resp, extra_note = self._v5_replace_a(st, s, sid, sc, payload, screen_png, a_note, v5, v4)
        if extra_note:
          a_note = list(a_note) + [extra_note]
      t0 = time.perf_counter()
      a_kw = {'note': list(a_note)} if a_note else {}
      if goals:
        a_kw['goals'] = list(goals)
      if a_resp is None:
        a_resp = self.client.a(sid, s, screen_png, extractor_version=candidates_lib.EXTRACTOR_VERSION,
                               candidates=payload, keyboard_visible=sc.keyboard_visible, **a_kw)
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
      if a_resp.get('replaced_by'):
        st['a']['replaced_by'] = a_resp['replaced_by']     # v5: a recovery call stood in for A
      arg = fields.argument
      next_text = fields.next
      self._queue = [dict(d) for d in (fields.then_steps or [])]
      self._skips = 0
      pol['queue_after_a'] = [dict(d) for d in self._queue]

      # v9: no infeasible in the first steps; without an action in Next, A is asked once more with a note
      if (fields.status == 'infeasible' and s < self.no_infeasible_steps
          and not _next_names_action(fields.next)):
        t0 = time.perf_counter()
        a_resp = self.client.a(sid, s, screen_png, extractor_version=candidates_lib.EXTRACTOR_VERSION,
                               candidates=payload, keyboard_visible=sc.keyboard_visible,
                               note=list(a_note) + [prompts_lib.INFEASIBLE_EARLY_NOTE],
                               **({'goals': list(goals)} if goals else {}))
        tm['a_retry_s'] = _r6(time.perf_counter() - t0)
        self.rec.add_calls(st, 'a', a_resp.get('record'))
        st['call_ids']['a_retry'] = a_resp.get('call_id')
        first = st['a']
        fields = AFields.from_dict(a_resp['fields'])
        a_info = (a_resp.get('record') or {}).get('a') or {}
        st['a'] = dict(first, fields=fields.to_dict(), output_tokens=a_resp.get('output_tokens'),
                       finish_reason=a_resp.get('finish_reason'), delta_tokens=a_resp.get('delta_tokens'),
                       content_tokens=a_info.get('content_tokens'),
                       truncated=a_resp.get('finish_reason') == 'length', cut_fields=list(fields.cut_fields or []),
                       plan_state=fields.plan_state, blank_lines=fields.blank_lines,
                       first_try={'fields': first['fields'], 'output_tokens': first.get('output_tokens')},
                       infeasible_retry=True)
        arg = fields.argument
        next_text = fields.next
      if v4 is not None:
        if v4.get('stuck_repair') is not None:
          v4['stuck_repair']['call_id'] = st['call_ids'].get('a')
        if self.subgoal_tracking:
          v4['plan_update'] = self._subgoals.update_plan(fields.plan, s)
      # termination (only A ends the episode)
      if fields.status == 'infeasible' and s < self.no_infeasible_steps and _next_names_action(fields.next):
        st['a']['infeasible_overridden'] = 'early'
      elif fields.status == 'infeasible' and self.infeasible_guard and _guard_infeasible(s, fields.next):
        st['a']['infeasible_overridden'] = True
      elif fields.status in ('done', 'infeasible'):
        if plan_b is not None:
          pol['shadow'] = self._compare(plan_b, None, fields)
        pol['queue_after'] = [dict(d) for d in self._queue]
        end = (self._v5_end if self.verify_policy == 'v5' else self._v4_end)(
            st, s, sid, sc, payload, screen_png, goal, fields, a_note, goals, v4)
        if end is None or end[0] == 'terminate':
          res = self._terminate(st, end[1] if end else fields, sc)
          if end is not None:
            st['termination'].update(end[2])
          return res
        fields = end[1]               # v4: re-planned Update (continue)
        arg = fields.argument
        next_text = fields.next

      # 5. B (Q1, Q2, fallback) on A's Update
      b = self._run_b(st, s, sid, sc, cands, payload, screen_png, arg=arg, prefix='',
                      allow_fallback=True)
      st['q1'], st['q2'], st['argument_check'] = b['q1'], b['q2'], b['argument_check']
      st['app_question'] = b['app_question']
      arg = b['argument']             # v8: the app B picked, if A left the Argument out
      if plan_b is not None:
        pol['shadow'] = self._compare(plan_b, b, fields)
      self._v5_ab_mismatch(st, fields, b)
      # v5: B's none cause 'wrong_plan' -> one recovery on the same screen, B again
      npl = self._v5_none_plan(st, s, sid, sc, cands, payload, screen_png, goal, b, fields, a_note, goals, v4)
      if npl is not None:
        if npl[0] == 'terminate':
          res = self._terminate(st, npl[1], sc)
          st['termination'].update(dict(npl[2] or {}, after_none_plan=True))
          return res
        _, b, fields = npl
        st['q1'], st['q2'], st['argument_check'] = b['q1'], b['q2'], b['argument_check']
        st['app_question'] = b['app_question']
        arg = b['argument']
        next_text = fields.next
      # v4: a tap on a hard-to-undo target is checked first (V on P); held -> one re-planning A call, B again
      pre = (self._v5_pre_action if self.verify_policy == 'v5' else self._v4_pre_action)(
          st, s, sid, sc, cands, payload, screen_png, b, fields, a_note, goals, v4)
      if pre is not None:
        if pre[0] == 'terminate':
          res = self._terminate(st, pre[1], sc)
          st['termination'].update({'verified': None, 'unresolved': True, 'after_hold': True})
          return res
        _, b, fields = pre
        st['q1'], st['q2'], st['argument_check'] = b['q1'], b['q2'], b['argument_check']
        st['app_question'] = b['app_question']
        arg = b['argument']
        next_text = fields.next
      self._v4_subgoal_question(st, s, sid, sc, v4)
    choice, target, via, invalid = b['choice'], b['target'], b['via'], b['invalid']
    # v5 input checks (sanitized text, no text field, extension field, where the text goes in a non-empty field)
    arg, invalid, t_intent = self._v5_input(st, sc, goal, choice, arg, target, invalid, next_text)

    # 7. action, execution, wait
    rec = execute_lib.build_action(choice, sc=sc, argument=arg, target=target, via=via,
                                   tap_override=b['tap_override'], prev=prev,
                                   type_mode=self.type_mode, invalid_reason=invalid,
                                   next_text=next_text, swipe_rule=self.swipe_rule, type_fix=self.type_fix,
                                   type_intent=t_intent, retype_own_only=self.input_fix)
    if self._v6_on():
      self._v6_before_execute(st, s, sc, rec, target)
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
    if not q2_none and rec.invalid_reason != 'target_stale':   # v4: nothing was done on the device, so there is nothing to wait for
      self._sleep(self.wait_after_action_seconds)
    tm['wait_s'] = _r6(time.perf_counter() - t0)
    self._last_action_end = time.time()
    st['action'] = rec.to_dict()
    st['argument_non_ascii'] = execute_lib.is_non_ascii(arg)
    st['answers_so_far'] = list(self.answers)
    swipe_names = (self.session_config or {}).get('swipe_names') or 'finger'

    # 8. after state (v9: a swipe that opened the notification shade is undone with Back)
    forest_after = None
    if self.record_after_state:
      _, forest_after, _, dt = self._get_state(st, 'after', False)
      tm['state_after_s'] = _r6(dt)
    if self.swipe_rule in ('v9', 'v5') and rec.executed and rec.q1.startswith('swipe_'):
      if forest_after is None:
        _, forest_after, _, _ = self._get_state(st, 'after', False)
      if candidates_lib.scroll_regions(forest_after, screen_wh).get('shade_open'):
        t0 = time.perf_counter()
        try:
          execute_lib.press_back(self.env)
          rec.post_action = 'shade_closed'
        except Exception as e:  # pylint: disable=broad-except
          rec.post_action = 'shade_close_failed'
          self.rec.note_execute_error(st, 'navigate_back (shade)', f'{type(e).__name__}: {e}')
        self._sleep(1.0)
        _, forest_after, _, _ = self._get_state(st, 'after_back', False)
        tm['shade_back_s'] = _r6(time.perf_counter() - t0)
        st['action'] = rec.to_dict()
    line = execute_lib.action_line(rec, sc, swipe_names)
    st['action_line'] = line
    if q2_none or not rec.executed or rec.error:
      # A's Next could not be carried out: its Then list no longer fits; A re-plans next step.
      self._queue = []
    self._prev_outcome = {'q2_none': q2_none, 'executed': bool(rec.executed), 'error': bool(rec.error),
                          'q1': rec.q1}
    pol['queue_after'] = [dict(d) for d in self._queue]
    if self.progress and self._cur_prog is not None:
      ident = progress_lib.element_ident(target, rec.tap if target is None else None)
      key = progress_lib.action_key(rec.q1, ident, rec.argument, rec.app_name)
      refused = rec.invalid_reason if rec.invalid_reason in (
          ('no_scroll_region', 'cannot_scroll') + (V5_REFUSED if self._v5_on() else ())
          + (V6_REFUSED if self._v6_on() else ())) else None
      if self._v6_on():
        self._v6_add(st, s, self._cur_prog['ui_sig'], key, line, rec, target, sc, refused)
      else:
        self._progress.add(s, self._cur_prog['ui_sig'], key, rec.q1, line, bool(rec.executed), refused=refused,
                           post_action=rec.post_action)
      self._cur_prog['key'] = key

    # 9. commit (on the plan path the staged Update is the code-written one)
    t0 = time.perf_counter()
    cm = self.client.commit(sid, s, line)
    tm['commit_s'] = _r6(time.perf_counter() - t0)
    st['commit'] = {'trunk_tokens': cm.get('trunk_tokens'), 'trunk_version': cm.get('trunk_version')}
    self.history.append({'step': s, 'q1': rec.q1, 'target_uid': rec.target_uid,
                         'target_bbox': _bbox_list(target), 'executed': rec.executed,
                         'action_line': line, 'argument': rec.argument, 'app_name': rec.app_name})
    self._v4_after(st, s, sc, rec, target, v4)
    self._v5_after(st, s, sc, sig, rec, target, fields)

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
    cascade_on = self.cascade and allow_fallback
    raw_name = names[raw.choice_index] if 0 <= raw.choice_index < len(names) else None
    arg_q = None
    if self.arg_reask and allow_fallback and raw_name == 'type' and arg is None:
      # v9: B read a type action but A's Argument is none: ask A's turn for only the text to type
      t0 = time.perf_counter()
      ar = self.client.arg(sid, s, extractor_version=candidates_lib.EXTRACTOR_VERSION)
      tm[prefix + 'arg_s'] = _r6(time.perf_counter() - t0)
      self.rec.add_calls(st, prefix + 'arg', ar.get('record'))
      st['call_ids'][prefix + 'arg'] = ar.get('call_id')
      new_arg = actions_lib.normalize_argument(ar.get('line'))
      new_arg, why = self._v5_sanitize_arg_reask(new_arg)
      arg_q = {'call_id': ar.get('call_id'), 'text': ar.get('text'), 'argument': new_arg}
      if why:
        arg_q['sanitized'] = why
      if new_arg is not None:
        arg = new_arg
    allowed = actions_lib.q1_allowed(arg, n, fb_on or cascade_on)
    if self.app_q2 and arg is None:
      allowed['open_app'] = None     # v8: the app question below supplies the app
    prog = self._cur_prog if (self.progress and allow_fallback) else None
    if prog is not None:
      # v9: an action type without a target that was already tried on this screen without progress, or the same
      # action three times in a row without a new screen, is not offered again
      for key in prog['blocked']:
        if key in progress_lib.NO_TARGET_TYPES and allowed.get(key) is None:
          allowed[key] = 'no_progress'
      rt = prog.get('repeated_type')
      if rt in progress_lib.NO_TARGET_TYPES and allowed.get(rt) is None:
        allowed[rt] = 'repeated'
    v5_mask = self._v5_q1_allowed(allowed, sc, arg, prog)    # v5: impossible swipes, scroll memory, type checks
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
    if arg_q is not None:
      q1['arg_reask'] = arg_q
    if v5_mask:
      q1['v5_mask'] = v5_mask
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
    none_plan = False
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
      # v9 progress: an element already tried with this action on this screen without progress is skipped
      # (its option drops out of the argmax; the none option stays in it)
      best_free = decision.best_index
      masked_alt = False
      forced_none = False
      if prog is not None and prog['blocked'] and options and len(decision.probs or []) == len(options):
        bset = set(prog['blocked'])
        ftext = execute_lib.normalize_type_text(arg) if (self.type_fix and choice == 'type') else arg
        bl = [i for i, c in enumerate(options)
              if progress_lib.action_key(choice, progress_lib.element_ident(c), ftext) in bset]
        if bl:
          probs = [float(p) for p in decision.probs]
          free = [i for i in range(len(options)) if i not in bl]
          alt = max(free, key=lambda i: (probs[i], -i)) if free else None
          pm = {'blocked_indices': bl, 'alt_index': alt, 'alt_prob': _r6(probs[alt]) if alt is not None else None,
                'result': None}
          if target is not None and options.index(target) in bl:
            pm['was_index'] = options.index(target)
            if alt is None or (decision.none_prob is not None and decision.none_prob >= probs[alt]):
              target, invalid, forced_none = None, 'q2_none', True
              pm['result'] = 'none'
            else:
              target, masked_alt = options[alt], True
              pm['result'] = 'alt'
          elif decision.best_index in bl:
            best_free = alt
            pm['result'] = 'best_index_moved'
          q2['progress_mask'] = pm
      # v8 cascade: overrule a weak none, then decide whether the operator takes over.
      op_reason = None
      if cascade_on:
        cas = {'none_prob': decision.none_prob, 'none_accept': self.none_accept,
               'threshold': self.cascade_threshold, 'none_overruled': False, 'element_conf': None,
               'reason': None}
        if decision.chose_none and not forced_none and decision.none_prob is not None \
            and decision.none_prob < self.none_accept \
            and best_free is not None and 0 <= best_free < len(options):
          target = options[best_free]
          invalid = None
          cas['none_overruled'] = True
        if target is not None:
          cas['element_conf'] = _element_conf(decision, options.index(target))
        if choice in execute_lib.TAP_TYPES:
          if not options:
            op_reason = 'no_candidates'
          elif invalid == 'q2_none':
            op_reason = 'none'
          elif (not masked_alt and cas['element_conf'] is not None
                and cas['element_conf'] < self.cascade_threshold):
            op_reason = 'low_conf'
        # v5 none_policy 'classify': why B chose none (one question), routed instead of the v9 rules below
        nc = None
        if self.none_policy == 'classify' and invalid == 'q2_none' and not forced_none \
            and choice in execute_lib.TAP_TYPES + ('type',):
          nc = self._v5_none_cause(st, s, sid, sc, prefix)
          q2['none_cause'] = nc
          cause = nc['cause']
          if cause == 'on_screen':
            op_reason = 'none_on_screen' if choice in execute_lib.TAP_TYPES else None
            nc['route'] = 'operator' if op_reason else 'none'
          elif cause == 'off_screen':
            sq = self._scroll_for_target(st, s, sid, sc, prefix)
            q2['scroll'] = sq
            if sq['choice'] is not None:
              choice, target, invalid, via, op_reason = sq['choice'], None, None, 'scroll_for_target', None
              nc['route'] = 'scroll'
            else:
              op_reason = 'none_no_scroll' if choice in execute_lib.TAP_TYPES else None
              nc['route'] = 'operator' if op_reason else 'none'
          elif cause == 'other_name' and best_free is not None and 0 <= best_free < len(options):
            target, invalid, op_reason = options[best_free], None, None
            nc['route'] = 'reselect'
            nc['reselected_uid'] = target.uid
          else:
            op_reason = None
            none_plan = cause == 'wrong_plan'
            nc['route'] = 'recovery' if none_plan else 'none'
        # v9 q2_scroll: the element is not on the screen -> scroll to find it (B picks the direction)
        if nc is None and self.q2_scroll and invalid == 'q2_none' and choice in execute_lib.TAP_TYPES + ('type',):
          sq = self._scroll_for_target(st, s, sid, sc, prefix)
          q2['scroll'] = sq
          if sq['choice'] is not None:
            choice, target, invalid, via, op_reason = sq['choice'], None, None, 'scroll_for_target', None
        cas['reason'] = op_reason
        q2['cascade'] = cas
        q2['choice_uid'] = target.uid if target is not None else None
      # The fallback operator (flag, off by default) never overrides a none choice (v4).
      if op_reason is not None or (
          fb_on and choice in execute_lib.TAP_TYPES and invalid != 'q2_none'
          and (n == 0 or decision.confidence_joint < self.fallback_threshold)):
        t0 = time.perf_counter()
        op = self.client.operator(sid, s, screen_png, choice)
        tm['op_s'] = _r6(time.perf_counter() - t0)
        self.rec.add_calls(st, 'op', op.get('record'))
        st['call_ids']['op'] = op.get('call_id')
        parsed = op.get('parsed') or {}
        fb = {'call_id': op.get('call_id'), 'parsed': parsed, 'tap': None, 'target_uid': None,
              'trigger_confidence_joint': (decision.confidence_joint if n > 0 else None),
              'reason': op_reason or 'fallback_threshold'}
        invalid = None
        via = 'fallback_operator'
        if parsed.get('ok') and parsed.get('x_1000') is not None and parsed.get('y_1000') is not None:
          tap_override = tuple(render_lib.from_1000(parsed['x_1000'], parsed['y_1000'], screen_wh))
          hit = candidates_lib.hit_test(sc, tap_override[0], tap_override[1])
          target = cands[hit] if hit is not None else None
          fb['tap'] = list(tap_override)
          fb['target_uid'] = target.uid if target is not None else None
          blocked_key = self._v5_check_tap(choice, target, tap_override, prog)   # v5 (3.2)
          if blocked_key is not None:
            invalid = 'blocked_by_progress'
            fb['blocked'] = blocked_key
        else:
          invalid = 'fallback_unparseable'
          target = None
        q2['fallback'] = fb
    return {'q1': q1, 'q2': q2, 'argument_check': argument_check, 'choice': choice,
            'target': target, 'tap_override': tap_override, 'via': via, 'invalid': invalid,
            'argument': arg, 'app_question': app_q, 'none_plan': none_plan}

  def _scroll_dirs(self, sc, blocked=()) -> list:
    """v9: the swipes (finger names) that scroll this screen: the vertical region's flags (web pages and the
    launcher: both ways), the sideways scroller's flags; actions blocked on this screen are left out."""
    scroll = sc.scroll or {}
    out = []
    v = scroll.get('v_region')
    free = scroll.get('webview') or sc.top_package in actions_lib.LAUNCHER_PACKAGES
    if free or (v and v.get('can_down')):
      out.append('swipe_up')
    if free or (v and v.get('can_up')):
      out.append('swipe_down')
    h = scroll.get('h_scroll')
    if h and h.get('can_right'):
      out.append('swipe_left')
    if h and h.get('can_left'):
      out.append('swipe_right')
    return [d for d in out if d not in set(blocked)]

  def _scroll_for_target(self, st, s, sid, sc, prefix) -> dict:
    """v9 q2_scroll: B's none was kept (the element is not on the screen): B picks the scroll direction among the
    ones the screen can make (one option: taken without a call). No direction -> choice None (operator)."""
    blocked = (self._cur_prog or {}).get('blocked') or []
    dirs = self._scroll_dirs(sc, blocked)
    out = {'options': dirs, 'choice': None, 'decision': None}
    if len(dirs) == 1:
      out['choice'] = dirs[0]
    elif len(dirs) > 1:
      payload = [{'uid': d, 'body': prompts_lib.SCROLL_DIR_TEXT[d]} for d in dirs]
      t0 = time.perf_counter()
      resp = self.client.b(sid, s, 'Q2', payload, sc.keyboard_visible, action_type='scroll', argument=None,
                           reverse_check=False, option_list='all',
                           extractor_version=candidates_lib.EXTRACTOR_VERSION)
      st['timing'][prefix + 'scroll_s'] = _r6(time.perf_counter() - t0)
      self.rec.add_calls(st, prefix + 'q2', resp.get('records'))
      dec = BDecision.from_dict(resp['decision'])
      st['call_ids'][prefix + 'scroll'] = list(dec.call_ids or [])
      ci = dec.choice_index
      out['decision'] = dec.to_dict()
      out['choice'] = dirs[ci] if 0 <= ci < len(dirs) else dirs[0]
    return out

  def _terminate_stuck(self, st: dict, prog: dict, by: str = 'stuck') -> base_agent.AgentInteractionResult:
    """v9 progress: stuck_limit no-progress steps in a row end the episode before A is called.
    v4: by 'stuck_goal_met' when V first found the request already complete."""
    s = st['step']
    st['termination'] = {'reason': 'stuck', 'terminated_by': by, 'answered_on_done': False,
                         'answer_text': None, 'stuck_run': prog.get('stuck_run')}
    st['outcome'] = 'terminated'
    st['answers_so_far'] = list(self.answers)
    data = {'ab': {'step': s, 'q1': None, 'executed': False, 'action_line': None, 'terminated_by': by}}
    return base_agent.AgentInteractionResult(True, data)

  # ------------------------------------------------------------ v4: verification, re-planning, sub-goals
  def _v4_on(self) -> bool:
    return self.verify_mode != 'off' or self.subgoal_tracking or self.max_replans_per_step > 0

  def _goal_id(self):
    sg = self._subgoals
    if self.subgoal_tracking and sg.current is not None and sg.current < len(sg.items):
      return sg.items[sg.current]['goal_id']
    return None

  def _can_repair(self, key) -> bool:
    return (self._repairs < self.max_replans_per_step and key not in self._repair_keys
            and (self.recovery_per_episode <= 0 or self._recoveries < self.recovery_per_episode))

  def _verify(self, st, s, sid, sc, payload, screen_png, question, event, facts=None, params=None,
              conditions=None) -> dict:
    t0 = time.perf_counter()
    kw = {'conditions': list(conditions)} if conditions is not None else {}
    resp = self.client.verify(sid, s, screen_png, question, candidates=payload, keyboard_visible=sc.keyboard_visible,
                              facts=list(facts or []), params=dict(params or {}),
                              extractor_version=candidates_lib.EXTRACTOR_VERSION, event=event, **kw)
    dt = time.perf_counter() - t0
    tm = st['timing']
    tm['verify_s'] = _r6((tm.get('verify_s') or 0.0) + dt)
    self.rec.add_calls(st, 'v', resp.get('record'))
    st['call_ids'].setdefault('v', []).append(resp.get('call_id'))
    vr = {'event': event, 'question': question, 'choice': resp.get('choice'),
          'probs': [round(float(x), 6) for x in (resp.get('probs') or [])], 'call_id': resp.get('call_id'),
          'p_len': resp.get('p_len'), 'reused_tokens': resp.get('reused_tokens'),
          'prefill_s': resp.get('prefill_s'), 's': _r6(dt), 'facts': list(facts or []),
          'params': dict(params or {})}
    if conditions is not None or 'margin' in resp:     # v5: readout details and the request conditions
      vr.update({'margin': resp.get('margin'), 'label_mass': resp.get('label_mass'),
                 'label_logits': resp.get('label_logits'), 'p_build_s': resp.get('p_build_s'),
                 'conditions': list(conditions or [])})
    st['v4']['verify'].append(vr)
    return vr

  def _repair(self, st, s, sid, sc, payload, screen_png, a_note, goals, reason, key, old: AFields, **kw) -> AFields:
    """v4 Feature 2: one re-planning A call on the same screen (same prefix P; the note says what was found).
    Its Update replaces the rejected one (staged; the rejected one is never committed)."""
    self._repairs += 1
    self._recoveries += 1
    self._repair_keys.add(key)
    note_text = prompts_lib.repair_note_text(reason, **kw)
    t0 = time.perf_counter()
    resp = self.client.a(sid, s, screen_png, extractor_version=candidates_lib.EXTRACTOR_VERSION, candidates=payload,
                         keyboard_visible=sc.keyboard_visible, note=list(a_note) + [note_text],
                         goals=list(goals) if goals else None, purpose=f'repair:{reason}')
    dt = time.perf_counter() - t0
    tm = st['timing']
    tm['repair_s'] = _r6((tm.get('repair_s') or 0.0) + dt)
    self.rec.add_calls(st, 'a', resp.get('record'))
    st['call_ids'].setdefault('repair', []).append(resp.get('call_id'))
    new = AFields.from_dict(resp['fields'])
    rr = resp.get('record') or {}
    st['v4']['repair'].append({
        'reason': reason, 'key': [str(x) for x in key], 'call_id': resp.get('call_id'), 'note': note_text,
        'rejected': {'status': old.status, 'next': old.next, 'argument': old.argument},
        'fields': new.to_dict(), 'output_tokens': resp.get('output_tokens'), 'prefill_s': rr.get('prefill_s'),
        'decode_s': rr.get('decode_s'), 'reused_tokens': (rr.get('kv') or {}).get('reused_tokens'), 's': _r6(dt)})
    st['a'] = dict(st['a'] or {}, fields=new.to_dict(), output_tokens=resp.get('output_tokens'),
                   delta_tokens=resp.get('delta_tokens'), repaired=reason,
                   rejected_fields=old.to_dict())
    if self.subgoal_tracking:
      st['v4']['plan_update'] = self._subgoals.update_plan(new.plan, s)
    return new

  def _v4_begin(self, st, s, sid, sc, payload, screen_png, sig):
    if not self._v4_on():
      return None
    self._repairs = 0
    v4 = {'version': prompts_lib.V4_PROMPT_VERSION, 'verify': [], 'repair': [], 'facts': [],
          'subgoal_check': None, 'subgoal_q': None, 'plan_update': None, 'held': None, 'stuck': None,
          'stuck_repair': None, 'subgoals': None,
          'screen_key': (self._cur_prog or {}).get('ui_sig') or sig}
    st['v4'] = v4
    if self.verify_mode != 'off' and 'transition' in self.verify_events and self.history:
      h = self.history[-1]
      prev = {'q1': h['q1'], 'executed': h['executed'], 'target_uid': h['target_uid'],
              'argument': h.get('argument'), 'app_name': h.get('app_name')}
      v4['facts'] = checks_lib.transition_facts(prev, self._prev_sc, sc, self._prev_app_label)
    if self.subgoal_tracking:
      i = self._subgoals.to_check()
      if i is not None:
        it = self._subgoals.items[i]
        vr = self._verify(st, s, sid, sc, payload, screen_png, 'subgoal', 'subgoal',
                          params={'subgoal': it['condition']})
        status = self._subgoals.check_result(i, vr['choice'], s, vr['probs'])
        v4['subgoal_check'] = {'index': i, 'goal_id': it['goal_id'], 'choice': vr['choice'], 'status': status}
    return v4

  def _v4_stuck(self, st, s, sid, sc, payload, screen_png, goal, v4):
    """Stuck run at its limit. None -> end as stuck; an AgentInteractionResult -> end (request already complete);
    a string -> the repair note for this step's A call."""
    if v4 is None or self.verify_mode == 'off' or 'completion' not in self.verify_events:
      return None
    q = 'completion_answer' if checks_lib.is_question(goal) else 'completion'
    vr = self._verify(st, s, sid, sc, payload, screen_png, q, 'stuck', facts=v4['facts'])
    met = vr['probs'][0] >= self.verify_accept
    v4['stuck'] = {'choice': vr['choice'], 'p_a': vr['probs'][0], 'met': met}
    if self.verify_mode != 'enforce':
      return None
    if met:
      return self._terminate_stuck(st, self._cur_prog, by='stuck_goal_met')
    key = ('stuck', self._goal_id(), v4['screen_key'])
    n_stuck = sum(1 for k in self._repair_keys if k[0] == 'stuck')
    if not self._can_repair(key) or n_stuck >= STUCK_REPAIRS_MAX:
      return None
    self._repairs += 1
    self._repair_keys.add(key)
    acts = [e['desc'] for e in self._progress.entries[-self.stuck_limit:] if e.get('desc')]
    note = prompts_lib.repair_note_text('stuck', actions='; '.join(acts) or 'the same actions')
    v4['stuck_repair'] = {'note': note, 'key': [str(x) for x in key], 'call_id': None}
    v4['repair'].append({'reason': 'stuck', 'key': [str(x) for x in key], 'note': note, 'in_a_call': True})
    return note

  def _v4_end(self, st, s, sid, sc, payload, screen_png, goal, fields, a_note, goals, v4):
    """A's done / infeasible. None -> v9 behaviour. ('terminate', fields, info) or ('continue', fields, info)."""
    if v4 is None or self.verify_mode == 'off':
      return None
    ev = 'completion' if fields.status == 'done' else 'infeasible'
    if ev not in self.verify_events:
      return None
    if ev == 'completion':
      q = 'completion_answer' if checks_lib.is_question(goal) else 'completion'
      vr = self._verify(st, s, sid, sc, payload, screen_png, q, 'completion', facts=v4['facts'])
      ok = vr['probs'][0] >= self.verify_accept
      reason = 'completion' if vr['choice'] == 'B' else 'completion_unclear'
    else:
      vr = self._verify(st, s, sid, sc, payload, screen_png, 'infeasible', 'infeasible', facts=v4['facts'])
      ok = vr['choice'] == 'A'
      reason = 'infeasible'
    vr['accepted'] = ok
    if self.verify_mode == 'shadow' or ok:
      return ('terminate', fields, {'verified': ok})
    key = (ev, self._goal_id(), v4['screen_key'])
    if not self._can_repair(key):
      return ('terminate', fields, {'verified': False, 'unresolved': True, 'no_budget': True})
    new = self._repair(st, s, sid, sc, payload, screen_png, a_note, goals, reason, key, fields)
    if new.status in ('done', 'infeasible'):
      return ('terminate', new, {'verified': False, 'unresolved': True, 'after_repair': True})
    return ('continue', new, {})

  def _v4_pre_action(self, st, s, sid, sc, cands, payload, screen_png, b, fields, a_note, goals, v4):
    """None -> go on with b. ('terminate', fields) or ('b', new_b, new_fields) after a held action."""
    if v4 is None or self.verify_mode == 'off' or 'pre_action' not in self.verify_events:
      return None
    if b['choice'] not in ('click', 'long_press') or b['invalid'] is not None or b['target'] is None:
      return None
    ref = render_lib.candidate_ref(b['target'], tuple(sc.screen_wh))
    if not checks_lib.is_hard_to_undo(ref):
      return None
    desc = f"{b['choice']} {ref}"
    vr = self._verify(st, s, sid, sc, payload, screen_png, 'pre_action', 'pre_action', facts=v4['facts'],
                      params={'action': desc})
    hold = vr['probs'][0] < self.verify_accept     # offline (v9 44): correct deletes >= 0.997, wrong ones 0.68-0.93
    v4['held'] = {'action': desc, 'choice': vr['choice'], 'hold': hold, 'repaired': False}
    if self.verify_mode != 'enforce' or not hold:
      return None
    key = ('pre_action', self._goal_id(), v4['screen_key'])
    if not self._can_repair(key):
      v4['held']['executed_anyway'] = 'no_budget'
      return None
    new = self._repair(st, s, sid, sc, payload, screen_png, a_note, goals, 'pre_action', key, fields, action=desc)
    v4['held']['repaired'] = True
    v4['held']['first_b'] = {'q1': b['q1'], 'q2': b['q2']}
    # the held B's call ids move to call_ids['held_b'] (the B asked again fills q1 / q2 / ... anew)
    ci = st['call_ids']
    held = ci.setdefault('held_b', [])
    for k in ('q1', 'q2', 'app', 'scroll', 'op', 'arg'):
      v = ci.get(k)
      held.extend([x for x in (v if isinstance(v, list) else [v]) if x])
    ci['q1'], ci['q2'], ci['op'] = [], [], None
    for k in ('app', 'scroll', 'arg'):
      ci.pop(k, None)
    if new.status in ('done', 'infeasible'):
      return ('terminate', new)
    b2 = self._run_b(st, s, sid, sc, cands, payload, screen_png, arg=new.argument, prefix='', allow_fallback=True)
    return ('b', b2, new)

  def _v4_subgoal_question(self, st, s, sid, sc, v4):
    """B's sub-goal question (after A's turn, on A's KV): which plan item the step works on."""
    if v4 is None or not self.subgoal_tracking:
      return
    items = self._subgoals.items
    if not items:
      self._subgoals.set_current(None, s)
      return
    if len(items) == 1:
      self._subgoals.set_current(0, s)
      v4['subgoal_q'] = {'index': 0, 'probs': [1.0], 'call_ids': []}
      return
    pl = [{'uid': f'g{i}', 'body': t} for i, t in enumerate(self._subgoals.bodies())]
    t0 = time.perf_counter()
    resp = self.client.b(sid, s, 'Q2', pl, sc.keyboard_visible, action_type='subgoal', argument=None,
                         reverse_check=False, option_list='all', extractor_version=candidates_lib.EXTRACTOR_VERSION)
    st['timing']['subgoal_s'] = _r6(time.perf_counter() - t0)
    self.rec.add_calls(st, 'sg', resp.get('records'))
    dec = resp.get('decision') or {}
    st['call_ids'].setdefault('subgoal', []).extend(dec.get('call_ids') or [])
    idx = dec.get('choice_index')
    idx = idx if isinstance(idx, int) and 0 <= idx < len(items) else None
    self._subgoals.set_current(idx, s)
    v4['subgoal_q'] = {'index': idx, 'probs': dec.get('probs'), 'call_ids': dec.get('call_ids')}

  def _v4_after(self, st, s, sc, rec, target, v4):
    if v4 is None:
      return
    if self.subgoal_tracking:
      if rec.executed:
        self._subgoals.mark_attempted(s)
      v4['subgoals'] = self._subgoals.to_dict()
    self._prev_sc = sc
    self._prev_app_label = (target.label if (rec.q1 == 'click' and target is not None
                                             and sc.top_package in actions_lib.LAUNCHER_PACKAGES) else None)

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
