"""v6 stage 1 (Notion "v6", 2026-12-17): --transition-policy, a mixin of AbAgent. Default 'v5' = nothing here runs.

  v5      the v5 rule: an action is blocked on a screen after one unchanged try or two tries (core.progress)
  shadow  v5 decides; the v6 tracker runs next to it and is only logged (no extra screen read, no behaviour change)
  v6      core.transitions decides: what an action did, confirmed progress, cycles, re-sends. A is still called every
          step and the F2 budget, the stuck limit and the completion / infeasible / pre-action checks are unchanged.

What changes in a step with 'v6':
  1. a delete / send (or a failed delivery) whose effect is not visible yet gets one more screen read before A.
  2. blocked actions, the note to A, the no-progress run (stuck, F2 trigger) come from the transition tracker; the
     scroll memory starts anew when progress was confirmed.
  3. a delete / send that removed another item than the one opened: a fact for A, the F2 trigger 'effect_mismatch', and
     no further delete / send in that step.
  4. before an action is sent: its target must belong to the newest screen read; a hard-to-undo tap (and the tap that
     confirms it) is looked up again on a fresh read (moved: tapped at its new place; gone / other screen: not sent).
     Every action is sent at most once.
st['v6'] records all of it, with the v5 decision next to the v6 one.
"""
from __future__ import annotations

import time

from jev.ab.core import actions as actions_lib
from jev.ab.core import checks as checks_lib
from jev.ab.core import progress as progress_lib
from jev.ab.core import render as render_lib
from jev.ab.core import transitions as tr
from jev.ab.orchestrator import execute as execute_lib

TRANSITION_POLICIES = tr.POLICIES
V6_REFUSED = ('target_stale', 'risky_resend', 'held_mismatch')
RECHECK_SLEEP_S = 1.0


def _r6(v):
  return None if v is None else round(float(v), 6)


class V6Mixin:

  # ------------------------------------------------------------------ setup
  def _v6_init(self, transition_policy: str = 'v5'):
    if transition_policy not in TRANSITION_POLICIES:
      raise ValueError(f'transition_policy must be one of {TRANSITION_POLICIES}, got {transition_policy!r}')
    if transition_policy != 'v5' and not self.progress:
      raise ValueError("transition_policy 'shadow' / 'v6' needs progress")
    self.transition_policy = transition_policy

  def _v6_on(self) -> bool:
    return self.transition_policy != 'v5'

  def _v6_decides(self) -> bool:
    return self.transition_policy == 'v6'

  def _v6_reset(self):
    """After the v5 trackers were made: self._progress is the one that decides."""
    self._tt = None
    self._v5_tracker = self._progress
    self._v6_last = None            # the last action and its screen
    self._v6_cur = None             # this step's screen signature and execution check
    self._v6_epoch = 0
    if self._v6_on():
      self._tt = tr.TransitionTracker()
      if self._v6_decides():
        self._progress = self._tt

  # ------------------------------------------------------------------ step begin
  def _v6_evidence(self, state, forest_dict, sc) -> dict:
    sig = progress_lib.ui_signature(forest_dict, self._screen_size(), pixels=getattr(state, 'pixels', None))
    last = self._v6_last
    ev = None
    if last is not None:
      ev = checks_lib.exec_verify(last['prev'], last['sc'], sc, last['sig'], sig, last['app_label'])
    return {'sig': sig, 'ev': ev}

  def _v6_look(self, st, state, forest_dict, sc, used):
    """One more screen read when the last delete / send / failed delivery cannot be confirmed on this one."""
    cur = self._v6_evidence(state, forest_dict, sc)
    outcome, again = self._tt.preview(cur['sig'], sc, cur['ev'])
    info = {'outcome_before': outcome, 'wanted': bool(again), 'done': False}
    if again and self._v6_decides():
      t0 = time.perf_counter()
      self._sleep(RECHECK_SLEEP_S)
      state2, forest2, _, _ = self._get_state(st, 'before_recheck', False, sync_png=True)
      sc2 = self._extract(forest2)
      st['timing']['reobserve_s'] = _r6(time.perf_counter() - t0)
      info['done'] = True
      if sc2.app_content:
        state, forest_dict, sc, used = state2, forest2, sc2, 'before_recheck'
        cur = self._v6_evidence(state, forest_dict, sc)
        info['outcome_after'] = self._tt.preview(cur['sig'], sc, cur['ev'])[0]
    cur['look'] = info
    self._v6_cur = cur
    return state, forest_dict, sc, used

  def _v6_close(self, st, ui_sig, sc):
    """Closes the last action in both trackers. Returns the entry of the tracker that decides."""
    tt = self._tt
    snap = tt.snapshots.observe(sc)
    n_facts = len(tt.facts)
    closed = tt.observe(ui_sig, sc, (self._v6_cur or {}).get('ev'))
    closed5 = self._v5_tracker.observe(ui_sig)
    if self._v6_decides() and tt.epoch > self._v6_epoch:
      self._scrolls = []                       # confirmed progress: the scroll memory starts anew
    self._v6_epoch = tt.epoch
    why = tt.blocked_why(ui_sig)
    st['v6'] = {'version': tr.TRANSITIONS_VERSION, 'policy': self.transition_policy, 'snapshot_id': snap,
                'state_key': ui_sig, 'epoch': tt.epoch, 'subject': tt.subject_label(),
                'look': (self._v6_cur or {}).get('look'), 'exec': (self._v6_cur or {}).get('ev'),
                'closed': tt.closed_record(closed), 'new_facts': [dict(f) for f in tt.facts[n_facts:]],
                'n_facts': len(tt.facts), 'blocked_v5': sorted(self._v5_tracker.blocked(ui_sig)), 'blocked_v6': why,
                'stuck_v5': self._v5_tracker.stuck_run(), 'stuck_v6': tt.stuck_run(), 'mismatch_fact': None,
                'attempt': None, 'pre_exec': None}
    if closed is not None and closed.get('effect_mismatch') == 'other_item':
      st['v6']['mismatch_fact'] = f"After the previous action {closed['evidence']}."
    return closed if self._v6_decides() else closed5

  def _v6_trigger(self, st, v5):
    """Another item than the one opened went away: A is told, and the slow path may take this step's A call."""
    if not self._v6_decides() or v5 is None:
      return
    fact = (st.get('v6') or {}).get('mismatch_fact')
    if not fact:
      return
    v5['facts'].append(fact)
    if self.slow_triggers and not v5.get('trigger'):
      v5['trigger'] = 'effect_mismatch'

  # ------------------------------------------------------------------ before the action is sent
  def _v6_risky(self, rec, target, sc):
    if rec.q1 not in tr.TAPS or target is None:
      return None
    return checks_lib.hard_to_undo_v5(target, sc, render_lib.candidate_ref(target, tuple(sc.screen_wh)))

  def _v6_key(self, rec, target) -> str:
    ident = progress_lib.element_ident(target, rec.tap if target is None else None)
    return progress_lib.action_key(rec.q1, ident, rec.argument, rec.app_name)

  @staticmethod
  def _v6_refuse(rec, reason: str):
    rec.invalid_reason = reason
    rec.json_action = None

  def _v6_before_execute(self, st, s, sc, rec, target):
    """The common check of every action (B, operator, recovery) right before it is sent; may refuse or move it."""
    tt, v6 = self._tt, st['v6']
    key = self._v6_key(rec, target)
    risky = self._v6_risky(rec, target, sc)
    commit = tt.is_commit(rec.q1, getattr(target, 'label', None))
    info = {'key': key, 'risky': risky, 'commit': commit, 'recheck': None, 'refused': None}
    v6['pre_exec'] = info
    attempt = tt.begin_attempt(s, v6['snapshot_id'], key, target)
    v6['attempt'] = attempt
    why = (v6['blocked_v6'] or {}).get(key)
    if not self._v6_decides():
      info['would_recheck'] = bool(rec.json_action is not None and (risky or commit))
      if rec.json_action is not None:
        tt.send_once(attempt)
      return
    if rec.invalid_reason == 'blocked_by_progress' and why == 'risky_resend':
      rec.invalid_reason = 'risky_resend'
    if rec.json_action is None:
      return
    bad = tt.snapshots.check(v6['snapshot_id'], getattr(target, 'uid', None))
    if bad is not None:
      info['refused'] = bad
      return self._v6_refuse(rec, 'target_stale')
    if risky or commit:
      if v6['mismatch_fact']:
        info['refused'] = 'held_mismatch'
        return self._v6_refuse(rec, 'held_mismatch')
      t0 = time.perf_counter()
      _, forest, _, _ = self._get_state(st, 'pre_exec', False)
      chk = tr.recheck_target(target, sc, self._extract(forest))
      st['timing']['recheck_s'] = _r6(time.perf_counter() - t0)
      now = chk.pop('target')
      info['recheck'] = dict(chk, bbox=[int(v) for v in now.bbox] if now is not None else None)
      if chk['status'] == 'stale':
        info['refused'] = chk['reason']
        return self._v6_refuse(rec, 'target_stale')
      if chk['status'] == 'moved':
        dx = int(now.tap[0]) - int(target.tap[0])
        dy = int(now.tap[1]) - int(target.tap[1])
        rec.tap = (int(rec.tap[0]) + dx, int(rec.tap[1]) + dy)
        rec.json_action = execute_lib.json_action_dict(rec)
    if not tt.send_once(attempt):
      info['refused'] = 'already_sent'
      self._v6_refuse(rec, 'target_stale')

  # ------------------------------------------------------------------ after the action
  def _v6_add(self, st, s, ui_sig, key, line, rec, target, sc, refused):
    """The action goes into both trackers."""
    self._v5_tracker.add(s, ui_sig, key, rec.q1, line, bool(rec.executed), refused=refused,
                         post_action=rec.post_action)
    pre = (st.get('v6') or {}).get('pre_exec') or {}
    e = self._tt.add(s, ui_sig, key, rec.q1, line, bool(rec.executed), refused=refused, post_action=rec.post_action,
                     sc=sc, target=target, argument=rec.argument, risky=pre.get('risky'), error=rec.error,
                     attempt=(st.get('v6') or {}).get('attempt'))
    app_label = (target.label if (rec.q1 == 'click' and target is not None
                                  and sc.top_package in actions_lib.LAUNCHER_PACKAGES) else None)
    self._v6_last = {'prev': {'q1': rec.q1, 'executed': bool(rec.executed), 'target_uid': rec.target_uid,
                              'argument': rec.argument, 'app_name': rec.app_name,
                              'type_intent': (rec.type_fix or {}).get('intent'),
                              'invalid_reason': rec.invalid_reason},
                     'sc': sc, 'sig': ui_sig, 'app_label': app_label}
    return e
