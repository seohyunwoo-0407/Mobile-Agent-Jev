"""v5 (user, 2026-12-14, brief "v5"): the agent's v5 options, a mixin of AbAgent. Every option is off by default, so
v9 / v4 runs are unchanged.

  action_check      (3.2) an operator / fallback tap on an element already tried on this screen without progress, and
                    a type without a field already tried with the same text, are not executed
  scroll_memory     (3.3) per list: a swipe direction that no longer moves the list is not offered on that screen; a
                    list scrolled back and forth twice is not reversed again; A's note says what was scrolled
  none_policy       (3.4) 'classify': a kept Q2 none is followed by one cause question (B, on A's KV):
                    on_screen -> operator, off_screen -> scroll, other_name -> B's best element, wrong_plan -> F2
  input_fix         (3.5) the typed / answered text is cut before any '### ... ###' header; a type with no text field
                    on a screen without the keyboard is refused; a file name's extension is not typed when an
                    extension field shows it; the field's existing text is kept (prepend / append / replace intent
                    read from A's Next, or the request for a large editor); type_fix clears only the agent's own text
  exec_verify       (4.1) CPU check of the previous action (PASS / FAIL / UNKNOWN); a definite FAIL goes to A's note
  verify_policy     (4.2 / 4.3 / 4.4) 'v5': request conditions checked by the CPU at a done, the v5 completion question
                    with the evidence, A accepted only on V=A and no definite CPU mismatch; the pre-action check never
                    executes a held action (no budget, the same action again, or held again after the re-plan)
  recovery_mode     (5.3 / 5.4) 'retry' (v4: A again with a note), 'reasoning' (recovery call on P), 'manager' (the S0
                    Manager's re-planning call on P; its first plan item is the Next)
  recovery_per_episode  (5.5) at most this many recovery calls per episode (0: no episode cap; v4)
  stuck_recovery    'note' (v4), 'off' (v9: the episode ends at the stuck limit), 'recovery' (a recovery call
                    replaces A at the stuck limit)
  slow_triggers     (5.2) extra F2 triggers: 'wrong_app' (the previous action brought a wrong app to the front),
                    'no_progress' (a no-progress run one step before the stuck limit), 'none_plan' (B's none cause:
                    the plan does not fit the screen). A recovery for wrong_app / no_progress / stuck replaces A.
"""
from __future__ import annotations

import re
import time

from jev.ab.core import actions as actions_lib
from jev.ab.core import candidates as candidates_lib
from jev.ab.core import checks as checks_lib
from jev.ab.core import progress as progress_lib
from jev.ab.core import prompts as prompts_lib
from jev.ab.core import render as render_lib
from jev.ab.core.parse_a import then_action
from jev.ab.core.types import AFields, BDecision

NONE_POLICIES = ('v9', 'classify')
VERIFY_POLICIES = ('v4', 'v5')
RECOVERY_MODES = ('retry', 'reasoning', 'manager')
STUCK_RECOVERIES = ('note', 'off', 'recovery')
SLOW_TRIGGERS = ('wrong_app', 'no_progress', 'none_plan')
REPLACE_A_REASONS = ('wrong_app', 'no_progress', 'stuck', 'effect_mismatch')   # the last one: v6 only
SWIPES = ('swipe_up', 'swipe_down', 'swipe_left', 'swipe_right')
OPPOSITE = {'swipe_up': 'swipe_down', 'swipe_down': 'swipe_up', 'swipe_left': 'swipe_right',
            'swipe_right': 'swipe_left'}
EXT_FIELD_RE = re.compile(r'^\.\w{1,5}$')
EXT_TAIL_RE = re.compile(r'(\.\w{1,5})$')
SCREEN_TEXT_MAX = 4000
SCREEN_TEXT_SOURCES = ('text', 'cd', 'desc', 'desc_nested', 'contained')
PING_PONG_REVERSALS = 2


def _r6(v):
  return None if v is None else round(float(v), 6)


class V5Mixin:
  """Methods and state of the v5 options (AbAgent calls _v5_init from its constructor)."""

  # ------------------------------------------------------------------ setup
  def _v5_init(self, *, action_check=False, scroll_memory=False, none_policy='v9', input_fix=False,
               verify_policy='v4', exec_verify=False, recovery_mode='retry', recovery_per_episode=0,
               stuck_recovery='note', slow_triggers=()):
    if none_policy not in NONE_POLICIES:
      raise ValueError(f'none_policy must be one of {NONE_POLICIES}, got {none_policy!r}')
    if verify_policy not in VERIFY_POLICIES:
      raise ValueError(f'verify_policy must be one of {VERIFY_POLICIES}, got {verify_policy!r}')
    if recovery_mode not in RECOVERY_MODES:
      raise ValueError(f'recovery_mode must be one of {RECOVERY_MODES}, got {recovery_mode!r}')
    if stuck_recovery not in STUCK_RECOVERIES:
      raise ValueError(f'stuck_recovery must be one of {STUCK_RECOVERIES}, got {stuck_recovery!r}')
    bad = set(slow_triggers or ()) - set(SLOW_TRIGGERS)
    if bad:
      raise ValueError(f'unknown slow triggers {sorted(bad)}')
    if none_policy == 'classify' and not self.cascade:
      raise ValueError("none_policy 'classify' needs the cascade (the operator takes the on-screen cause)")
    self.action_check = bool(action_check)
    self.scroll_memory = bool(scroll_memory)
    self.none_policy = none_policy
    self.input_fix = bool(input_fix)
    self.verify_policy = verify_policy
    self.exec_verify = bool(exec_verify)
    self.recovery_mode = recovery_mode
    self.recovery_per_episode = int(recovery_per_episode)
    self.stuck_recovery = stuck_recovery
    self.slow_triggers = tuple(t for t in SLOW_TRIGGERS if t in set(slow_triggers or ()))

  def _v5_reset(self):
    self._v5_constraints = None
    self._visited = set()          # packages in front during the episode
    self._typed = []               # texts typed (executed)
    self._screen_texts = set()     # element texts seen on any screen (capped)
    self._last_type = None         # the last typing: text, field, whether the field had text, what it shows after
    self._v5_last = None           # the previous step's action and screen (execution check)
    self._scrolls = []             # scroll memory of the current list
    self._v5_mask = {}             # this step's Q1 masks from the scroll memory
    self._recoveries = 0           # recovery / re-planning calls in this episode
    self._repairs = 0
    self._last_plan = None

  def _v5_on(self) -> bool:
    return (self.action_check or self.scroll_memory or self.none_policy != 'v9' or self.input_fix
            or self.verify_policy != 'v4' or self.exec_verify or self.recovery_mode != 'retry'
            or self.recovery_per_episode > 0 or self.stuck_recovery != 'note' or bool(self.slow_triggers)
            or self.swipe_rule == 'v5')

  def _v5_can_recover(self, key) -> bool:
    return (self._repairs < self.max_replans_per_step and key not in self._repair_keys
            and (self.recovery_per_episode <= 0 or self._recoveries < self.recovery_per_episode))

  # ------------------------------------------------------------------ step begin
  def _v5_begin(self, st, s, goal, sc, sig):
    """Episode records, the execution check of the previous action, the scroll memory, the slow-path trigger that
    replaces A. Returns the v5 step dict (st['v5']) or None (v5 off)."""
    if not self._v5_on():
      return None
    v5 = {'version': prompts_lib.V5_PROMPT_VERSION, 'checks_version': checks_lib.V5_CHECKS_VERSION,
          'exec': None, 'facts': [], 'notes': [], 'trigger': None, 'trigger_why': None, 'trigger_skipped': None,
          'scroll': None, 'input': None, 'none_cause': None, 'completion': None, 'pre_action': None, 'recovery': [],
          'action_check': None, 'ab_mismatch': None, 'recoveries_before': self._recoveries, 'recoveries_after': None}
    st['v5'] = v5
    if self._v5_constraints is None:
      self._v5_constraints = checks_lib.goal_constraints(goal) if self.verify_policy == 'v5' else []
      v5['constraints'] = [dict(c) for c in self._v5_constraints]
    if sc.top_package:
      self._visited.add(sc.top_package)
    for c in sc.candidates:
      if c.label and c.label_source in SCREEN_TEXT_SOURCES and len(self._screen_texts) < SCREEN_TEXT_MAX:
        self._screen_texts.add(c.label[:300])
    last = self._v5_last
    if last is not None:
      prev = last['prev']
      if prev.get('q1') == 'type' and prev.get('executed') and self._last_type is not None:
        after = next((c for c in sc.candidates if c.uid == prev.get('target_uid')), None)
        if after is not None and after.editable and after.label_source == 'text':
          self._last_type['shown'] = after.label
      if self.exec_verify:
        ev = checks_lib.exec_verify(prev, last['sc'], sc, last['sig'], sig, last['app_label'])
        v5['exec'] = ev
        if ev['status'] == 'FAIL' and ev['definite'] and ev['fact']:
          v5['facts'].append(ev['fact'])
        if ev['check'] == 'app' and ev['status'] == 'FAIL' and ev['definite'] and 'wrong_app' in self.slow_triggers:
          v5['trigger'] = 'wrong_app'
    if 'no_progress' in self.slow_triggers and self.progress and self._cur_prog is not None and not v5['trigger']:
      run = int(self._cur_prog.get('stuck_run') or 0)
      prev = self._cur_prog.get('prev') or {}
      # a cycle: the previous action was already done on this same screen and the screens it led to came back here
      # (the screens in between can differ a little, so the no-progress run alone needs a second round)
      cycle = int(prev.get('count') or 0) >= 2 and not prev.get('unchanged') and not prev.get('refused')
      if (run >= 2 or cycle) and (self.stuck_limit <= 0 or run < self.stuck_limit):
        v5['trigger'] = 'no_progress'
        v5['trigger_why'] = 'run' if run >= 2 else 'cycle'
    self._v5_mask = {}
    if self.scroll_memory:
      v5['scroll'] = self._scroll_begin(sc, sig)
      v5['notes'] += v5['scroll']['note']
    return v5

  def _v5_note(self, v5) -> list:
    """Lines for this step's A note (execution facts, scroll memory)."""
    if v5 is None:
      return []
    return list(v5['facts']) + list(v5['notes'])

  def _scroll_begin(self, sc, sig) -> dict:
    ent = [e for e in self._scrolls if e['pkg'] == sc.top_package]
    self._scrolls = ent
    if ent and ent[-1].get('changed') is None:
      ent[-1]['changed'] = sig != ent[-1]['sig_before']
    mask = {}
    last_by_dir = {}
    for e in ent:
      last_by_dir[e['dir']] = e
    ends = [d for d, e in last_by_dir.items() if e.get('changed') is False and e['sig_before'] == sig]
    for d in ends:
      mask[d] = 'scroll_end'
    moved = [e['dir'] for e in ent if e.get('executed') and e.get('changed')]
    reversals = sum(1 for i in range(1, len(moved)) if moved[i] == OPPOSITE.get(moved[i - 1]))
    ping = None
    if reversals >= PING_PONG_REVERSALS and moved:
      ping = OPPOSITE[moved[-1]]
      mask.setdefault(ping, 'ping_pong')
    self._v5_mask = mask
    note = []
    if len(ent) >= 2 or mask:
      counts = {}
      for e in ent:
        counts[e['dir']] = counts.get(e['dir'], 0) + 1
      parts = [f"{d} {n} time{'s' if n > 1 else ''}" for d, n in counts.items()]
      line = f"Scrolling on this screen so far: {', '.join(parts)}."
      if ends:
        line += f" {' and '.join(ends)} no longer move{'s' if len(ends) == 1 else ''} the list: its end is reached."
      if ping:
        line += (" The list has been scrolled back and forth; look at the elements now on the screen before "
                 "scrolling again.")
      note.append(line)
    return {'entries': [dict(e) for e in ent], 'mask': dict(mask), 'reversals': reversals, 'note': note}

  # ------------------------------------------------------------------ B hooks
  def _v5_q1_allowed(self, allowed: dict, sc, arg, prog) -> dict:
    """v5 additions to the Q1 mask (only options still allowed are changed). Returns the reasons added."""
    added = {}
    if self.swipe_rule == 'v5':
      for nm in SWIPES:
        if allowed.get(nm) is None and not actions_lib.swipe_possible(nm, sc, 'v5'):
          allowed[nm] = added[nm] = 'no_scroll_region'
    for nm, why in (self._v5_mask or {}).items():
      if allowed.get(nm) is None:
        allowed[nm] = added[nm] = why
    if self.action_check and prog is not None and allowed.get('type') is None and arg is not None \
        and not any(c.editable for c in sc.candidates):
      if progress_lib.action_key('type', None, arg) in set(prog.get('blocked') or ()):
        allowed['type'] = added['type'] = 'no_progress'
    return added

  def _v5_sanitize_arg_reask(self, new_arg):
    if not self.input_fix or new_arg is None:
      return new_arg, None
    return checks_lib.sanitize_argument(new_arg)

  def _v5_check_tap(self, choice, target, tap, prog):
    """3.2: the key of a tap decided by the operator, or None when it may be executed."""
    if not self.action_check or prog is None or not prog.get('blocked'):
      return None
    key = progress_lib.action_key(choice, progress_lib.element_ident(target, tap if target is None else None))
    return key if key in set(prog['blocked']) else None

  def _v5_none_cause(self, st, s, sid, sc, prefix) -> dict:
    """3.4: B's none-cause question (one readout after A's turn; no none option). Returns {'cause', 'decision'}."""
    payload = [{'uid': c, 'body': prompts_lib.NONE_CAUSE_TEXT[c]} for c in prompts_lib.NONE_CAUSES]
    t0 = time.perf_counter()
    resp = self.client.b(sid, s, 'Q2', payload, sc.keyboard_visible, action_type='none_cause', argument=None,
                         reverse_check=False, option_list='all', extractor_version=candidates_lib.EXTRACTOR_VERSION)
    tm = st['timing']
    tm['none_cause_s'] = _r6((tm.get('none_cause_s') or 0.0) + time.perf_counter() - t0)
    self.rec.add_calls(st, 'nc', resp.get('records'))
    dec = BDecision.from_dict(resp['decision'])
    st['call_ids'].setdefault(prefix + 'none_cause', []).extend(dec.call_ids or [])
    ci = dec.choice_index
    cause = prompts_lib.NONE_CAUSES[ci] if 0 <= ci < len(prompts_lib.NONE_CAUSES) else 'wrong_plan'
    out = {'cause': cause, 'probs': [round(float(p), 6) for p in (dec.probs or [])], 'confidence': dec.confidence,
           'route': None}
    if st.get('v5') is not None:
      st['v5']['none_cause'] = out
    return out

  # ------------------------------------------------------------------ input (3.5)
  def _v5_input(self, st, sc, goal, choice, arg, target, invalid, next_text):
    """(argument, invalid_reason, type_intent) after the input checks."""
    if not self.input_fix:
      return arg, invalid, None
    info = {}
    intent = None
    if choice in ('type', 'answer') and arg is not None:
      new, why = checks_lib.sanitize_argument(arg)
      if why:
        info['sanitized'] = {'from': arg, 'to': new, 'reason': why}
        arg = new
    if choice == 'type' and invalid is None:
      if target is None and not sc.keyboard_visible and not any(c.editable for c in sc.candidates):
        invalid = 'no_text_field'
        info['refused'] = 'no_text_field'
      if arg:
        m = EXT_TAIL_RE.search(arg)
        if m and len(arg) > len(m.group(1)):
          ext = m.group(1).lower()
          # a separate extension field: an editable field holding only an extension (whatever it shows now, e.g.
          # ".txt" before the file type is switched), or a text equal to the typed extension
          fld = [c for c in sc.candidates if c.label and EXT_FIELD_RE.match(c.label.strip())
                 and (c.editable or c.label.strip().lower() == ext) and (target is None or c.uid != target.uid)]
          if fld and ext[1:2].isalpha():
            shown = fld[0].label.strip()
            info['extension_stripped'] = {'from': arg, 'ext': ext, 'field_uid': fld[0].uid, 'field_shows': shown}
            arg = arg[:-len(ext)]
      intent, src = checks_lib.type_intent(next_text, goal, target, self._screen_size()[1])
      if intent:
        info['type_intent'] = {'intent': intent, 'source': src}
    if st.get('v5') is not None:
      st['v5']['input'] = info or None
    return arg, invalid, intent

  # ------------------------------------------------------------------ recovery (F2)
  def _v5_failed_here(self) -> list:
    """Actions that already failed on the current screen (progress record)."""
    prog = self._cur_prog or {}
    sig = prog.get('ui_sig')
    out = []
    if sig is None:
      return out
    for e in self._progress.entries:
      if e['sig_before'] == sig and (e.get('no_progress') or e.get('refused')) and e.get('desc'):
        if e['desc'] not in out:
          out.append(e['desc'])
    return out[-5:]

  @staticmethod
  def _fields_from_parsed(p: dict) -> AFields:
    return AFields(observation=p.get('observation'), plan=p.get('plan'), next=p.get('next'),
                   argument=actions_lib.normalize_argument(p.get('argument')),
                   status=p.get('status') or 'continue', status_raw=p.get('status'),
                   argument_raw=p.get('argument'), parse_errors=list(p.get('parse_errors') or []),
                   well_formed=bool(p.get('ok')))

  def _v5_call_recover(self, st, s, sid, sc, payload, screen_png, reason, key, *, evidence=(), rejected=None,
                       note=None):
    """One recovery call (mode reasoning / manager). Its Update replaces the staged one when it parses. Returns the
    new AFields or None."""
    self._repairs += 1
    self._recoveries += 1
    self._repair_keys.add(key)
    failed = self._v5_failed_here()
    last_action = self.history[-1]['action_line'] if self.history else None
    t0 = time.perf_counter()
    resp = self.client.recover(sid, s, screen_png, self.recovery_mode, reason, candidates=payload,
                               keyboard_visible=sc.keyboard_visible, evidence=list(evidence or []), rejected=rejected,
                               failed=failed, plan=self._last_plan, last_action=last_action,
                               note=list(note) if note else None, extractor_version=candidates_lib.EXTRACTOR_VERSION)
    dt = time.perf_counter() - t0
    tm = st['timing']
    tm['recover_s'] = _r6((tm.get('recover_s') or 0.0) + dt)
    self.rec.add_calls(st, 'r', resp.get('record'))
    st['call_ids'].setdefault('recover', []).append(resp.get('call_id'))
    parsed = resp.get('parsed') or {}
    rr = resp.get('record') or {}
    st['v5']['recovery'].append({
        'reason': reason, 'mode': self.recovery_mode, 'key': [str(x) for x in key], 'call_id': resp.get('call_id'),
        'evidence': list(evidence or []), 'rejected': rejected, 'failed': failed, 'replaces_a': note is not None,
        'parsed': parsed, 'staged': bool(resp.get('staged')), 'output_tokens': rr.get('output_tokens'),
        'prefill_s': rr.get('prefill_s'), 'decode_s': rr.get('decode_s'), 'p_build_s': rr.get('p_build_s'),
        'reused_tokens': (rr.get('kv') or {}).get('reused_tokens'), 's': _r6(dt)})
    if not resp.get('staged'):
      return None
    return self._fields_from_parsed(parsed)

  def _v5_recover(self, st, s, sid, sc, payload, screen_png, a_note, goals, reason, key, old, *, evidence=(),
                  rejected=None, note_kw=None):
    """The slow path on the same screen: mode 'retry' (v4 re-planning A call with a note) or a recovery call.
    Returns the new AFields (staged, read by B) or None (recovery output did not parse; the old Update stays)."""
    if self.recovery_mode == 'retry':
      new = self._repair(st, s, sid, sc, payload, screen_png, a_note, goals, reason, key, old, **(note_kw or {}))
      st['v5']['recovery'].append({'reason': reason, 'mode': 'retry', 'key': [str(x) for x in key],
                                   'call_id': (st['call_ids'].get('repair') or [None])[-1],
                                   'evidence': list(evidence or []), 'rejected': rejected})
      return new
    new = self._v5_call_recover(st, s, sid, sc, payload, screen_png, reason, key, evidence=evidence,
                                rejected=rejected)
    if new is not None:
      st['a'] = dict(st['a'] or {}, fields=new.to_dict(), recovered=reason, rejected_fields=old.to_dict())
    return new

  def _v5_stuck(self, st, s, v5, v4):
    """stuck_recovery 'off' / 'recovery' at the stuck limit. None -> the episode ends as stuck; '' -> a recovery call
    replaces A (v5['trigger'] = 'stuck'); a string -> the retry note for this step's A call."""
    if self.stuck_recovery == 'off' or v5 is None or v4 is None:
      return None
    key = ('stuck', None, v4['screen_key'])
    if not self._v5_can_recover(key):
      v5['trigger_skipped'] = 'stuck:no_budget'
      return None
    v5['trigger'] = 'stuck'
    return ''

  def _v5_replace_a(self, st, s, sid, sc, payload, screen_png, a_note, v5, v4):
    """A slow-path trigger at the start of the step (wrong_app, no_progress, stuck). Returns (a_resp-like dict or
    None, note line or None): mode 'retry' adds a note to this step's A call; a recovery call stands in for A."""
    reason = v5.get('trigger')
    if reason not in REPLACE_A_REASONS or v4 is None:
      return None, None
    key = (reason, None, v4['screen_key'])
    if not self._v5_can_recover(key):
      v5['trigger_skipped'] = f'{reason}:no_budget'
      return None, None
    acts = [e['desc'] for e in self._progress.entries[-max(2, self.stuck_limit):] if e.get('desc')]
    evidence = list(v5['facts'])
    if reason in ('no_progress', 'stuck'):
      evidence += [f"No progress after: {'; '.join(acts) or 'the last actions'}"]
      last = self._progress.last_closed()
      if v5.get('trigger_why') == 'cycle' and last is not None and last.get('desc'):
        evidence += [f"{last['desc']} has now been done {last['count']} times on this same screen; the screens it "
                     "led to came back here"]
    if self.recovery_mode == 'retry':
      self._repairs += 1
      self._recoveries += 1
      self._repair_keys.add(key)
      if reason == 'wrong_app':
        note = prompts_lib.repair_note_text('wrong_app', evidence='; '.join(v5['facts']) or 'wrong app in front')
      elif reason == 'effect_mismatch':
        note = prompts_lib.repair_note_text('effect_mismatch', evidence='; '.join(v5['facts']))
      else:
        note = prompts_lib.repair_note_text('stuck' if reason == 'stuck' else 'no_progress',
                                            actions='; '.join(acts) or 'the same actions')
      v5['recovery'].append({'reason': reason, 'mode': 'retry', 'key': [str(x) for x in key], 'note': note,
                             'in_a_call': True})
      return None, note
    new = self._v5_call_recover(st, s, sid, sc, payload, screen_png, reason, key, evidence=evidence,
                                rejected=None, note=list(a_note) if a_note else [])
    if new is None:
      return None, None                    # the output did not parse: A is called as usual
    rec = st['v5']['recovery'][-1]
    return {'fields': new.to_dict(), 'record': None, 'call_id': rec['call_id'],
            'output_tokens': rec.get('output_tokens'), 'finish_reason': None, 'delta_tokens': None,
            'extra_records': [], 'replaced_by': reason}, None

  # ------------------------------------------------------------------ completion (4.2 / 4.3)
  def _v5_end(self, st, s, sid, sc, payload, screen_png, goal, fields, a_note, goals, v4):
    """A's done / infeasible with verify_policy 'v5'. None -> v9 behaviour; ('terminate', fields, info) or
    ('continue', fields, info)."""
    if v4 is None or self.verify_mode == 'off':
      return None
    ev = 'completion' if fields.status == 'done' else 'infeasible'
    if ev not in self.verify_events:
      return None
    v5 = st['v5']
    facts = list(v4['facts']) + list(v5['facts'])
    if ev == 'completion':
      cond = checks_lib.goal_check(self._v5_constraints or [], self._visited, self._typed, self._screen_texts,
                                   self._last_type)
      lines = [f"{c['status']}: {c['text']}" + (f" ({c['evidence']})" if c.get('evidence') else '') for c in cond]
      definite = [c for c in cond if c['status'] == 'FAIL' and c['definite']]
      q = 'completion_answer_v5' if checks_lib.is_question_v5(goal) else 'completion_v5'
      vr = self._verify(st, s, sid, sc, payload, screen_png, q, 'completion', facts=facts, conditions=lines)
      p_a = vr['probs'][0] if vr['probs'] else 0.0
      if definite:
        ok, reason = False, 'goal_mismatch'
      elif vr['choice'] == 'A':
        ok, reason = True, None
      else:
        ok, reason = False, 'completion' if vr['choice'] == 'B' else 'completion_unclear'
      v5['completion'] = {'conditions': cond, 'definite_fail': [c['id'] for c in definite], 'v_choice': vr['choice'],
                          'p_a': p_a, 'accepted': ok, 'reason': reason, 'v4_policy_accept': p_a >= self.verify_accept}
      evidence = ([f"{c['text']}: {c['evidence']}" for c in definite] if definite else
                  [f"the verifier chose {vr['choice']} (A: complete, B: contradicted, C: not established)"])
      note_kw = {'evidence': '; '.join(evidence)} if reason == 'goal_mismatch' else {}
    else:
      vr = self._verify(st, s, sid, sc, payload, screen_png, 'infeasible', 'infeasible', facts=facts)
      ok = vr['choice'] == 'A'
      reason = None if ok else 'infeasible'
      v5['completion'] = {'event': 'infeasible', 'v_choice': vr['choice'], 'accepted': ok}
      evidence = [f"the verifier chose {vr['choice']} for the obstacle question"]
      note_kw = {}
    vr['accepted'] = ok
    if self.verify_mode == 'shadow' or ok:
      return ('terminate', fields, {'verified': ok})
    key = (reason, None, v4['screen_key'])
    if not self._v5_can_recover(key):
      return ('terminate', fields, {'verified': False, 'unresolved': True, 'no_budget': True})
    rejected = f"Status {fields.status}; Next: {fields.next or 'none'}"
    new = self._v5_recover(st, s, sid, sc, payload, screen_png, a_note, goals, reason, key, fields, evidence=evidence,
                           rejected=rejected, note_kw=note_kw)
    if new is None:
      return ('terminate', fields, {'verified': False, 'unresolved': True, 'recovery_unparsed': True})
    if new.status in ('done', 'infeasible'):
      return ('terminate', new, {'verified': False, 'unresolved': True, 'after_repair': True})
    return ('continue', new, {})

  # ------------------------------------------------------------------ pre-action (4.4)
  def _v5_risky(self, b, sc):
    if b['choice'] not in ('click', 'long_press') or b['invalid'] is not None or b['target'] is None:
      return None
    ref = render_lib.candidate_ref(b['target'], tuple(sc.screen_wh))
    if checks_lib.hard_to_undo_v5(b['target'], sc, ref) is None:
      return None
    return f"{b['choice']} {ref}"

  @staticmethod
  def _held(b):
    return dict(b, invalid='held')

  def _v5_pre_action(self, st, s, sid, sc, cands, payload, screen_png, b, fields, a_note, goals, v4):
    """None -> go on with b. ('terminate', fields) or ('b', b, fields); a held action is never executed: b comes
    back with invalid 'held' (no budget, the re-planned action is the same, or it is held again)."""
    if v4 is None or self.verify_mode == 'off' or 'pre_action' not in self.verify_events:
      return None
    desc = self._v5_risky(b, sc)
    if desc is None:
      return None
    facts = list(v4['facts']) + list(st['v5']['facts'])
    vr = self._verify(st, s, sid, sc, payload, screen_png, 'pre_action', 'pre_action', facts=facts,
                      params={'action': desc})
    p_a = vr['probs'][0] if vr['probs'] else 0.0
    hold = p_a < self.verify_accept
    info = {'first_action': desc, 'p_a': p_a, 'choice': vr['choice'], 'hold': hold,
            'hold_reason': 'p_a_below_accept' if hold else None, 'replanned': None, 'same': None,
            'final_verify': None, 'executed': True, 'result': 'passed' if not hold else None}
    st['v5']['pre_action'] = info
    v4['held'] = {'action': desc, 'choice': vr['choice'], 'hold': hold, 'repaired': False}
    if self.verify_mode != 'enforce' or not hold:
      if hold:
        info['result'] = 'shadow'
      return None
    key = ('pre_action', None, v4['screen_key'])
    if not self._v5_can_recover(key):
      info.update(executed=False, result='held_no_budget')
      return ('b', self._held(b), fields)
    new = self._v5_recover(st, s, sid, sc, payload, screen_png, a_note, goals, 'pre_action', key, fields,
                           evidence=[f"the check before the action found that {desc} may not match the request"],
                           rejected=desc, note_kw={'action': desc})
    v4['held']['repaired'] = True
    v4['held']['first_b'] = {'q1': b['q1'], 'q2': b['q2']}
    self._v5_hold_b_ids(st, with_none_cause=True)
    if new is None:
      info.update(executed=False, result='held_unparsed')
      return ('b', self._held(b), fields)
    if new.status in ('done', 'infeasible'):
      info.update(executed=False, result=f'recovery_{new.status}')
      return ('terminate', new)
    b2 = self._run_b(st, s, sid, sc, cands, payload, screen_png, arg=new.argument, prefix='', allow_fallback=True)
    t1, t2 = b['target'], b2['target']
    same = (b2['choice'] == b['choice'] and t1 is not None and t2 is not None and t1.uid == t2.uid
            and b2['invalid'] is None)
    info['replanned'] = {'choice': b2['choice'], 'target_uid': t2.uid if t2 is not None else None,
                         'invalid': b2['invalid'], 'next': new.next}
    info['same'] = same
    if same:
      info.update(executed=False, result='held_same')
      return ('b', self._held(b2), new)
    desc2 = self._v5_risky(b2, sc)
    if desc2 is not None:
      vr2 = self._verify(st, s, sid, sc, payload, screen_png, 'pre_action', 'pre_action', facts=facts,
                         params={'action': desc2})
      p2 = vr2['probs'][0] if vr2['probs'] else 0.0
      info['final_verify'] = {'action': desc2, 'p_a': p2, 'choice': vr2['choice'], 'hold': p2 < self.verify_accept}
      if p2 < self.verify_accept:
        info.update(executed=False, result='held_again')
        return ('b', self._held(b2), new)
    info.update(executed=True, result='replanned')
    return ('b', b2, new)

  # ------------------------------------------------------------------ none -> plan (5.2)
  def _v5_none_plan(self, st, s, sid, sc, cands, payload, screen_png, goal, b, fields, a_note, goals, v4):
    """B's none cause 'wrong_plan': one recovery on the same screen. Returns None (nothing done) or
    ('terminate', fields, info) / ('b', b, fields)."""
    if not b.get('none_plan') or 'none_plan' not in self.slow_triggers or v4 is None or fields is None:
      return None
    key = ('none_plan', None, v4['screen_key'])
    if not self._v5_can_recover(key):
      st['v5']['trigger_skipped'] = 'none_plan:no_budget'
      return None
    new = self._v5_recover(st, s, sid, sc, payload, screen_png, a_note, goals, 'none_plan', key, fields,
                           evidence=['no listed screen element fits the planned action'],
                           rejected=f"Next: {fields.next or 'none'}", note_kw={'action': fields.next or 'none'})
    if new is None:
      return None
    if new.status in ('done', 'infeasible'):
      end = (self._v5_end(st, s, sid, sc, payload, screen_png, goal, new, a_note, goals, v4)
             if self.verify_policy == 'v5' else self._v4_end(st, s, sid, sc, payload, screen_png, goal, new, a_note,
                                                              goals, v4))
      if end is None or end[0] == 'terminate':
        return ('terminate', end[1] if end else new, end[2] if end else {})
      new = end[1]
    self._v5_hold_b_ids(st, with_none_cause=False)     # the none cause call stays: it led to the recovery
    b2 = self._run_b(st, s, sid, sc, cands, payload, screen_png, arg=new.argument, prefix='', allow_fallback=True)
    return ('b', b2, new)

  @staticmethod
  def _v5_hold_b_ids(st, with_none_cause: bool):
    """The first B pass of the step is replaced (held action re-planned, none_plan recovery): its call ids move to
    call_ids['held_b'] so that the B asked again fills q1 / q2 / ... anew and every call still joins its step."""
    ci = st['call_ids']
    held = ci.setdefault('held_b', [])
    keys = ('q1', 'q2', 'app', 'scroll', 'op', 'arg') + (('none_cause',) if with_none_cause else ())
    for k in keys:
      v = ci.get(k)
      held.extend([x for x in (v if isinstance(v, list) else [v]) if x])
    ci['q1'], ci['q2'], ci['op'] = [], [], None
    for k in keys[2:]:
      if k != 'op':
        ci.pop(k, None)

  # ------------------------------------------------------------------ logging / step end
  def _v5_ab_mismatch(self, st, fields, b):
    if st.get('v5') is None or fields is None:
      return
    a_type = then_action(fields.next)
    raw = (b.get('argument_check') or {}).get('raw_choice')
    if a_type is not None and raw is not None and a_type != raw and not (
        a_type.startswith('swipe_') and raw.startswith('swipe_')):
      st['v5']['ab_mismatch'] = {'a_type': a_type, 'b_raw': raw, 'b_choice': b['choice']}

  def _v5_after(self, st, s, sc, sig, rec, target, fields):
    if st.get('v5') is None:
      return
    prev = {'q1': rec.q1, 'executed': bool(rec.executed), 'target_uid': rec.target_uid, 'argument': rec.argument,
            'app_name': rec.app_name, 'type_intent': (rec.type_fix or {}).get('intent'),
            'invalid_reason': rec.invalid_reason}
    app_label = (target.label if (rec.q1 == 'click' and target is not None
                                  and sc.top_package in actions_lib.LAUNCHER_PACKAGES) else None)
    self._v5_last = {'prev': prev, 'sc': sc, 'sig': sig, 'app_label': app_label}
    if rec.executed and rec.q1 == 'type' and rec.argument:
      self._typed.append(rec.argument)
      self._last_type = {'text': rec.argument, 'target_uid': rec.target_uid,
                         'non_empty_before': bool(target is not None and not target.empty_field), 'shown': None}
    if self.scroll_memory:
      if rec.q1 and rec.q1.startswith('swipe_'):
        self._scrolls.append({'step': s, 'dir': rec.q1, 'pkg': sc.top_package, 'sig_before': sig,
                              'executed': bool(rec.executed), 'changed': None if rec.executed else False})
      elif rec.executed and rec.q1 not in ('wait', 'answer'):
        self._scrolls = []
    if fields is not None and fields.plan:
      self._last_plan = fields.plan
    st['v5']['recoveries_after'] = self._recoveries
