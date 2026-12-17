"""ActionRecord construction, ActionRecord -> JSONAction, execution and the answer path.

Contract ab-contract-v4 sections 6.3 (action mapping, invalid combinations) and 6.4
(execution, answer path).  `build_action` is pure (CORE only); `to_json_action` and
`execute` import android_world lazily (call them only after bootstrap.pin_upstream()).

JSONAction = android_world.agents.new_json_action.JSONAction: the env.json_action class
rejects coordinate swipes (env-a11y check), the new one accepts `direction=[x1, y1, x2, y2]`
and upstream actuation turns it into `adb shell input swipe x1 y1 x2 y2 500`.

Upstream actuation semantics that matter here (UP android_world/env/actuation.py):
  click        input tap x y
  long_press   input swipe x y x y 1000
  input_text   with x, y: tap, sleep 1 s; then type word by word and ALWAYS press Enter;
               never clears; non-ASCII latin is transliterated, CJK / emoji dropped
  swipe        input swipe x1 y1 x2 y2 500  (finger motion)
  open_app     adb_utils.launch_app(name)   (only canonical names reach it, see build_action)
  wait         sleep 1 s
  every actuation ends with a 2 s sleep; `answer` only sets env.interaction_cache and shows
  an overlay (display_message shells out with the raw text and can raise after the cache
  was set).
"""
from __future__ import annotations

import re
import time

from jev.ab.core import actions as actions_lib
from jev.ab.core import render as render_lib
from jev.ab.core.types import ActionRecord

TAP_TYPES = ('click', 'long_press')


def _xy(p) -> tuple[int, int]:
  return (int(p[0]), int(p[1]))


def _at_ref(tap, screen_wh) -> str:
  return render_lib.point_ref(tap[0], tap[1], screen_wh)


def h_region_kind(sc) -> str | None:
  """'slider' | 'scroller' of the screen's horizontal swipe region (for describe_action)."""
  reg = (sc.scroll or {}).get('h_region')
  return reg.get('kind') if reg else None


def action_line(rec: ActionRecord, sc, swipe_names: str = 'finger') -> str:
  """Text after 'Action k: ' for an executed (or refused) action."""
  return render_lib.describe_action(rec, h_region_kind=h_region_kind(sc), swipe_names=swipe_names)


# v9 (user, 2026-12-14): S0 typed amounts without the currency sign ("307.01"); typed "$307.01" reaches a numeric field
# as "4307.01" (the '$' key event without Shift). A type text that is only a currency amount loses its sign.
_CURRENCY_RE = re.compile(r'^\s*[$\u20ac\u00a3\u00a5\u20a9]\s*(-?\d[\d,]*(?:\.\d+)?)\s*$')


def normalize_type_text(text: str | None) -> str | None:
  if text is None:
    return None
  m = _CURRENCY_RE.match(text)
  return m.group(1) if m else text


def json_action_dict(rec: ActionRecord) -> dict | None:
  """Non-null fields of the JSONAction for `rec` (None if nothing is to be executed)."""
  if rec.invalid_reason is not None:
    return None
  q = rec.q1
  if q in TAP_TYPES:
    if rec.tap is None:
      return None
    x, y = _xy(rec.tap)
    return {'action_type': q, 'x': x, 'y': y}
  if q == 'type':
    d = {'action_type': 'input_text', 'text': rec.argument}
    if rec.tap is not None:
      x, y = _xy(rec.tap)
      d['x'], d['y'] = x, y
    return d
  if q.startswith('swipe_'):
    return {'action_type': 'swipe', 'direction': [int(v) for v in rec.swipe]}
  if q == 'back':
    return {'action_type': 'navigate_back'}
  if q == 'home':
    return {'action_type': 'navigate_home'}
  if q == 'wait':
    return {'action_type': 'wait'}
  if q == 'open_app':
    return {'action_type': 'open_app', 'app_name': rec.app_name}
  if q == 'answer':
    return {'action_type': 'answer', 'text': rec.argument}
  return None


def build_action(q1: str, *, sc, argument: str | None, target=None, via: str = 'B',
                 tap_override: tuple[int, int] | None = None, prev: dict | None = None,
                 type_mode: str = 'auto', invalid_reason: str | None = None,
                 next_text: str | None = None, swipe_rule: str = 'v8', type_fix: bool = False,
                 type_intent: str | None = None, retype_own_only: bool = False) -> ActionRecord:
  """The ActionRecord (not yet executed) for a decided action.

  q1            one of Q1_NAMES ('none' only with invalid_reason)
  sc            ScreenCandidates of the screen the decision was made on
  argument      A's normalised Argument (None = "none")
  target        Candidate (click / long_press / type target) or None
  via           'B' | 'fallback_operator' | 'answer_on_done'
  tap_override  pixel tap of the fallback operator (click / long_press)
  prev          {'q1','target_uid','target_bbox','executed'} of the previous step (type_plan)
  type_mode     'auto' (core.actions.type_plan) | 'always_tap' (v1 ablation)
  invalid_reason  set by the caller for 'fallback_unparseable' and 'q2_none' (v4: B's Q2 chose
                "none of the elements above matches"; nothing is executed); 'no_argument',
                'no_candidates' and 'unknown_app' are detected here
  next_text     A's Next (kept in the record for 'q2_none'; it is quoted in the action line)
  swipe_rule    'v8' (actions.swipe_path) | 'v9' (actions.swipe_path_v9: inside the scroll region; a swipe the
                screen cannot make is refused with 'no_scroll_region' / 'cannot_scroll')
  type_fix      v9: a type text that is only a currency amount loses its sign; typing again into the (non-empty)
                field the previous step typed into (a correction) clears the field first
  type_intent   v5 (checks.type_intent): 'replace' | 'prepend' | 'append' | None. Only for a non-empty editable
                target: replace clears the field first; prepend / append put the cursor at the start / end of the
                field's text before typing (no tap at the field afterwards). None keeps the v9 behaviour.
  swipe_rule 'v5': as 'v9', and a sideways swipe needs a sideways scroller (actions.swipe_path_v5).
  retype_own_only  v5 (section 3.5): type_fix clears the field before typing again only when the field shows the
                text the previous step typed (its own text), never the user's existing text.
  """
  screen_wh = tuple(sc.screen_wh)
  rec = ActionRecord(q1=q1, via=via, target_uid=None, target_ref=None, tap=None,
                     argument=argument, app_name=None, swipe=None, swipe_rule=None,
                     type_mode=None, json_action=None, executed=False, error=None,
                     invalid_reason=None)
  if invalid_reason is None:
    if q1 in actions_lib.ARG_TYPES and argument is None:
      invalid_reason = 'no_argument'
    elif q1 in TAP_TYPES and target is None and tap_override is None:
      invalid_reason = 'no_candidates'
  if invalid_reason is not None:
    rec.invalid_reason = invalid_reason
    if invalid_reason == 'q2_none':
      rec.next_text = next_text
    if target is not None:
      rec.target_uid = target.uid
      rec.target_ref = render_lib.candidate_ref(target, screen_wh)
    return rec

  if q1 in TAP_TYPES:
    tap = _xy(tap_override) if tap_override is not None else _xy(target.tap)
    rec.tap = tap
    if target is not None:
      rec.target_uid = target.uid
      rec.target_ref = render_lib.candidate_ref(target, screen_wh)
    else:
      rec.target_ref = _at_ref(tap, screen_wh)
  elif q1 == 'type':
    if type_mode == 'always_tap':
      mode, tap = ('tap', _xy(target.tap)) if target is not None else ('cursor_no_field', None)
    else:
      mode, tap = actions_lib.type_plan(target, sc, prev)
      tap = _xy(tap) if tap is not None else None
    rec.type_mode = mode
    rec.tap = tap
    if target is not None:
      rec.target_uid = target.uid
      rec.target_ref = render_lib.candidate_ref(target, screen_wh)
    if type_fix:
      text = normalize_type_text(argument)
      same_field = bool(prev and prev.get('executed') and prev.get('q1') == 'type' and target is not None and (
          (prev.get('target_uid') is not None and prev.get('target_uid') == target.uid)
          or actions_lib.bbox_iou(prev.get('target_bbox'), target.bbox) >= 0.5))
      # typing again into the field the previous step typed into is a correction: the field is cleared first
      # (the user's feedback: select all and retype), whatever the new text is
      retype = bool(same_field and target is not None and not target.empty_field)
      if retype and retype_own_only:
        from jev.ab.core.checks import text_shows  # pylint: disable=import-outside-toplevel
        retype = bool(prev.get('argument')) and target.label_source == 'text' \
            and text_shows(prev.get('argument'), target.label)
      if text != argument or retype:
        rec.type_fix = {'original': argument, 'text': text, 'clear': retype,
                        'clear_len': (len(target.label or '') + 4) if retype else 0,
                        'clear_tap': list(_xy(target.tap)) if retype else None}
        rec.argument = text
    if type_intent in ('replace', 'prepend', 'append') and target is not None and target.editable \
        and not target.empty_field:
      fix = dict(rec.type_fix or {'original': argument, 'text': rec.argument, 'clear': False, 'clear_len': 0,
                                  'clear_tap': None})
      fix['intent'] = type_intent
      if type_intent == 'replace':
        fix.update({'clear': True, 'clear_len': len(target.label or '') + 4, 'clear_tap': list(_xy(target.tap))})
      else:
        fix['cursor'] = 'start' if type_intent == 'prepend' else 'end'
        fix['cursor_tap'] = list(_xy(target.tap))
      rec.type_fix = fix
      rec.type_mode = f'{type_intent}'
      rec.tap = None             # the cursor is placed first; the text goes in at the cursor (no second tap)
  elif q1.startswith('swipe_'):
    if swipe_rule in ('v9', 'v5'):
      path, rule = (actions_lib.swipe_path_v5 if swipe_rule == 'v5' else actions_lib.swipe_path_v9)(q1, sc)
      if path is None:
        rec.invalid_reason = rule
        return rec
    else:
      path, rule = actions_lib.swipe_path(q1, sc)
    rec.swipe = [int(v) for v in path]
    rec.swipe_rule = rule
  elif q1 == 'open_app':
    app = actions_lib.resolve_app(argument)
    if app is None:
      rec.invalid_reason = 'unknown_app'
      return rec
    rec.app_name = app
  elif q1 == 'answer':
    rec.argument = actions_lib.normalize_answer(argument)
  elif q1 in ('back', 'home', 'wait'):
    pass
  else:
    raise ValueError(f'unknown action type {q1!r}')
  rec.json_action = json_action_dict(rec)
  return rec


def to_json_action(d: dict):
  """dict -> android_world.agents.new_json_action.JSONAction (lazy import)."""
  from android_world.agents import new_json_action  # pylint: disable=import-outside-toplevel

  return new_json_action.JSONAction(**d)


def execute(env, rec: ActionRecord) -> ActionRecord:
  """Executes `rec` on the env (contract 6.4); never raises for an action failure.

  Sets rec.executed / rec.error.  For `answer`, env.interaction_cache is set to the
  argument afterwards if the env call did not leave it there (the overlay broadcast can
  fail after the cache was set, verify_env-a11y); rec.error still records that failure.
  """
  d = rec.json_action
  if d is None:
    rec.executed = False
    return rec
  try:
    fix = rec.type_fix or {}
    if fix.get('cursor'):
      try:
        place_cursor(env, fix.get('cursor_tap'), fix['cursor'])
        fix['cursor_placed'] = True
      except Exception as e:  # pylint: disable=broad-except
        fix['cursor_placed'] = False
        fix['cursor_error'] = f'{type(e).__name__}: {e}'[:500]
    if fix.get('clear'):
      try:
        clear_field(env, fix.get('clear_tap'), int(fix.get('clear_len') or 0))
        fix['cleared'] = True
      except Exception as e:  # pylint: disable=broad-except
        # the text is still typed (appended, as before v9); the failure is recorded
        fix['cleared'] = False
        fix['clear_error'] = f'{type(e).__name__}: {e}'[:500]
    action = to_json_action(d)
    env.execute_action(action)
    rec.executed = True
  except Exception as e:  # pylint: disable=broad-except
    rec.executed = False
    rec.error = f'{type(e).__name__}: {e}'[:2000]
  if rec.q1 == 'answer':
    try:
      if env.interaction_cache != rec.argument:
        env.interaction_cache = rec.argument
    except Exception as e:  # pylint: disable=broad-except
      rec.error = (rec.error or '') + f' | interaction_cache: {type(e).__name__}: {e}'
  return rec


def _controller(env):
  return getattr(env, 'controller', None)


def clear_field(env, tap, n: int) -> None:
  """v9: tap the field, move the cursor to its end and delete n characters (one adb call per key list)."""
  from android_world.env import adb_utils  # pylint: disable=import-outside-toplevel

  ctl = _controller(env)
  if ctl is None:
    raise RuntimeError('env has no controller for clearing a field')
  if tap is not None:
    adb_utils.issue_generic_request(['shell', 'input', 'tap', str(int(tap[0])), str(int(tap[1]))], ctl)
    time.sleep(0.5)
  n = max(1, min(int(n), 200))
  adb_utils.issue_generic_request(['shell', 'input', 'keyevent', 'KEYCODE_MOVE_END'] + ['KEYCODE_DEL'] * n, ctl)
  time.sleep(0.3)


def place_cursor(env, tap, where: str) -> None:
  """v5: tap the field, then move the cursor to the start ('start': up to the first line, line start) or the end
  ('end': down to the last line, line end) of its text."""
  from android_world.env import adb_utils  # pylint: disable=import-outside-toplevel

  ctl = _controller(env)
  if ctl is None:
    raise RuntimeError('env has no controller for placing the cursor')
  if tap is not None:
    adb_utils.issue_generic_request(['shell', 'input', 'tap', str(int(tap[0])), str(int(tap[1]))], ctl)
    time.sleep(0.5)
  keys = (['KEYCODE_DPAD_UP'] * 60 + ['KEYCODE_MOVE_HOME'] if where == 'start'
          else ['KEYCODE_DPAD_DOWN'] * 60 + ['KEYCODE_MOVE_END'])
  adb_utils.issue_generic_request(['shell', 'input', 'keyevent'] + keys, ctl)
  time.sleep(0.3)


def press_back(env) -> None:
  """v9: Back after a swipe that opened the notification shade (same JSONAction path as a 'back' action)."""
  env.execute_action(to_json_action({'action_type': 'navigate_back'}))


def answer_is_set(env, text: str | None) -> bool:
  try:
    return text is not None and env.interaction_cache == text
  except Exception:  # pylint: disable=broad-except
    return False


def is_non_ascii(text: str | None) -> bool:
  return bool(text) and any(ord(ch) > 127 for ch in text)
