"""S1 ground truth (contract ab-contract-v4, section 7.3). Pure: stdlib only.

Q1: the action type of the S0 Operator's own output (`operator.action_json`), mapped onto the
12 Q1 names (core.actions.Q1_NAMES). Q2: the candidate that receives the S0 tap (core hit_test:
window layer -> paint order -> smallest area), or for `type` (no coordinate in S0) the editable
field that the previous click went to / the only editable / the nearest editable (lenient).

Indices returned here are candidate indices in the FULL sorted list of the screen
(`Candidate.idx`), also for type items whose Q2 options are the editable subset; run_s1 maps
the engine's option index back to a candidate index through `option_uids`.
"""
from __future__ import annotations

import math

# Rule names (EvalItem.gt_q2_rule).
RULE_HIT = 'hit_test'
RULE_TYPE_PREV = 'type_prev_click'
RULE_TYPE_SINGLE = 'type_single_editable'
RULE_TYPE_NEAREST = 'type_nearest'      # lenient only: strict accuracy is not scored on it

STRICT_RULES = (RULE_HIT, RULE_TYPE_PREV, RULE_TYPE_SINGLE)

_SAME = {'click': 'click', 'long_press': 'long_press', 'type': 'type', 'open_app': 'open_app',
         'answer': 'answer', 'wait': 'wait'}


def _q2_types():
  from jev.ab.core import actions  # pylint: disable=import-outside-toplevel
  return actions.Q2_TYPES


def _xy(v):
  """[x, y] (list/tuple of 2 numbers) -> (float, float) or None."""
  if isinstance(v, (list, tuple)) and len(v) >= 2:
    try:
      x, y = float(v[0]), float(v[1])
    except (TypeError, ValueError):
      return None
    if math.isfinite(x) and math.isfinite(y):
      return x, y
  return None


def swipe_name(c1, c2) -> str | None:
  """Q1 swipe name from the finger vector c2 - c1 (any common scale); None for a zero vector."""
  dx, dy = c2[0] - c1[0], c2[1] - c1[1]
  if dx == 0 and dy == 0:
    return None
  if abs(dy) >= abs(dx):
    return 'swipe_up' if dy < 0 else 'swipe_down'
  return 'swipe_left' if dx < 0 else 'swipe_right'


def s0_q1(operator: dict) -> tuple[str | None, str]:
  """(gt_q1, status) from an S0 step's `operator` record (jev.step.v1).

  status: 'ok' | 'unmapped:<x>' | 'excluded:<x>'. gt_q1 is None unless status == 'ok'.
  """
  op = operator or {}
  aj = op.get('action_json')
  if not isinstance(aj, dict):
    return None, 'excluded:invalid'
  a = aj.get('action')
  a = a.strip().lower() if isinstance(a, str) else a
  if a in _SAME:
    return _SAME[a], 'ok'
  if a == 'swipe':
    c1 = _xy(op.get('coordinate_1000') if op.get('coordinate_1000') is not None
             else aj.get('coordinate'))
    c2 = _xy(op.get('coordinate2_1000') if op.get('coordinate2_1000') is not None
             else aj.get('coordinate2'))
    if c1 is None or c2 is None:
      return None, 'excluded:invalid'
    name = swipe_name(c1, c2)
    if name is None:
      return None, 'unmapped:swipe_zero'
    return name, 'ok'
  if a == 'system_button':
    b = op.get('button') if op.get('button') is not None else aj.get('button')
    b = b.strip().lower() if isinstance(b, str) else ''
    if b == 'back':
      return 'back', 'ok'
    if b == 'home':
      return 'home', 'ok'
    if b == 'enter':
      return None, 'unmapped:enter'
    return None, 'excluded:invalid'
  if a in ('done', 'terminate'):
    return None, 'excluded:terminal'
  return None, 'excluded:invalid'


# ----------------------------------------------------------------------------- geometry
def _cands(screen):
  return list(screen.candidates)


def _contains(c, x, y) -> bool:
  l, t, r, b = c.bbox
  return l <= x < r and t <= y < b


def _area(c) -> int:
  l, t, r, b = c.bbox
  return max(0, r - l) * max(0, b - t)


def box_point_distance(bbox, x, y) -> float:
  """Euclidean distance from (x, y) to the half-open box (0 if inside)."""
  l, t, r, b = bbox
  dx = 0.0 if l <= x < r else (l - x if x < l else x - (r - 1))
  dy = 0.0 if t <= y < b else (t - y if y < t else y - (b - 1))
  return math.hypot(dx, dy)


def q2_ground_truth_ex(screen, gt_q1: str | None, point, prev_click_point
                       ) -> tuple[int | None, list[int], str, str | None]:
  """(gt_q2_index, gt_q2_lenient, gt_q2_status, gt_q2_rule). See module docstring."""
  from jev.ab.core import candidates as cand_mod  # pylint: disable=import-outside-toplevel
  if gt_q1 not in _q2_types():
    return None, [], 'not_applicable', None
  if screen is None:
    return None, [], 'no_tree', None
  cands = _cands(screen)
  if gt_q1 in ('click', 'long_press'):
    if point is None:
      return None, [], 'no_point', None
    x, y = int(point[0]), int(point[1])
    lenient = sorted(cand_mod.containing(screen, x, y))
    if not lenient:
      return None, [], 'no_candidate_contains', None
    strict = cand_mod.hit_test(screen, x, y)
    return strict, lenient, 'ok', RULE_HIT
  # type: Q2 options are the editable candidates (contract 6.2 step 6)
  eds = [c for c in cands if c.editable]
  if prev_click_point is not None and eds:
    px, py = int(prev_click_point[0]), int(prev_click_point[1])
    inside = [c for c in eds if _contains(c, px, py)]
    if inside:
      ht = cand_mod.hit_test(screen, px, py)
      if ht is not None and any(c.idx == ht for c in inside):
        pick = ht
      else:
        pick = min(inside, key=lambda c: (_area(c), c.idx)).idx
      return pick, [c.idx for c in inside], 'ok', RULE_TYPE_PREV
  if len(eds) == 1:
    return eds[0].idx, [eds[0].idx], 'ok', RULE_TYPE_SINGLE
  if prev_click_point is not None and eds:
    px, py = float(prev_click_point[0]), float(prev_click_point[1])
    near = min(eds, key=lambda c: (box_point_distance(c.bbox, px, py), c.idx))
    return near.idx, [near.idx], 'ok', RULE_TYPE_NEAREST
  return None, [], 'type_unresolved', None


def q2_ground_truth(screen, gt_q1: str | None, point, prev_click_point
                    ) -> tuple[int | None, list[int], str]:
  """Contract signature: (gt_q2_index, gt_q2_lenient, gt_q2_status). Rule: q2_ground_truth_ex."""
  idx, lenient, status, _ = q2_ground_truth_ex(screen, gt_q1, point, prev_click_point)
  return idx, lenient, status


def scored_strict(rule: str | None) -> bool:
  """Whether strict Q2 accuracy is scored for an item with this rule."""
  return rule in STRICT_RULES
