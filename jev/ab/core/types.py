"""Shared data types of the A->B loop (contract ab-contract-v4, section 2).

Field order and names are binding. Every class has ``to_dict()`` (JSON-ready: tuples become lists)
and ``from_dict(d)`` (lists become tuples where the field is a tuple).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Optional

SCREEN_WH_DEFAULT = (1080, 2400)


def _plain(v: Any) -> Any:
  if isinstance(v, tuple):
    return [_plain(x) for x in v]
  if isinstance(v, list):
    return [_plain(x) for x in v]
  if isinstance(v, dict):
    return {k: _plain(x) for k, x in v.items()}
  if dataclasses.is_dataclass(v) and not isinstance(v, type):
    return v.to_dict()
  return v


def _tup(v: Any) -> Any:
  return tuple(v) if isinstance(v, list) else v


class _DictMixin:

  def to_dict(self) -> dict:
    return {f.name: _plain(getattr(self, f.name)) for f in dataclasses.fields(self)}

  @classmethod
  def _known(cls, d: dict) -> dict:
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in d.items() if k in names}


@dataclass
class Candidate(_DictMixin):
  idx: int                       # position in the sorted list = option order (0-based)
  uid: str                       # f"{window_id}:{unique_id}"
  window_id: int
  window_kind: str               # 'app' | 'system_other' | 'ime'
  window_layer: int
  unique_id: int
  package: str
  class_name: str                # full Android class name
  etype: str                     # rendered element type word
  bbox: tuple                    # (l, t, r, b) clipped to the screen, pixels
  tap: tuple                     # (x, y) pixel tap point (first free probe point)
  tap_moved: bool                # tap != bbox centre
  z: tuple                       # paint order (window_layer, pre-order index in the window)
  label: str
  label_source: str              # 'text'|'cd'|'hint'|'desc'|'desc_nested'|'contained'|'tooltip'|'resource_id'|'none'
  context: str
  clickable: bool
  long_clickable: bool
  editable: bool
  checkable: bool
  checked: bool
  selected: bool
  empty_field: bool
  hint: str
  fixes: list = field(default_factory=list)

  @staticmethod
  def from_dict(d: dict) -> "Candidate":
    d = Candidate._known(d)
    for k in ("bbox", "tap", "z"):
      if k in d:
        d[k] = _tup(d[k])
    d.setdefault("fixes", [])
    return Candidate(**d)


@dataclass
class ScreenCandidates(_DictMixin):
  candidates: list               # list[Candidate], sorted (F4), idx == list position
  screen_wh: tuple
  keyboard_visible: bool
  popup_active: bool
  popup_modal: Optional[bool]
  popup_area_frac: Optional[float]
  app_content: bool
  top_package: str
  scroll: dict
  n_raw: int
  dropped: dict
  windows: list
  extractor_version: str

  @staticmethod
  def from_dict(d: dict) -> "ScreenCandidates":
    d = ScreenCandidates._known(d)
    d["candidates"] = [c if isinstance(c, Candidate) else Candidate.from_dict(c)
                       for c in d.get("candidates", [])]
    d["screen_wh"] = _tup(d["screen_wh"])
    return ScreenCandidates(**d)


@dataclass
class AFields(_DictMixin):
  observation: Optional[str]
  plan: Optional[str]
  next: Optional[str]
  argument: Optional[str]        # None means "none"
  status: str                    # 'continue' | 'done' | 'infeasible'
  status_raw: Optional[str]
  argument_raw: Optional[str]
  parse_errors: list
  well_formed: bool
  # v4 additions (A writes Status, Next, Argument, Observation, Plan in this order; Plan is optional):
  truncated: bool = False        # generation stopped at the token cap (finish_reason 'length')
  cut_fields: list = field(default_factory=list)   # truncated: the field cut mid-value + the fields lost
                                 #   after it, in field order (e.g. ['plan'])
  plan_state: str = "missing"    # 'written' | 'unchanged' | 'missing' (no Plan; = unchanged) | 'cut'
                                 #   (truncated inside the Plan) | 'empty'
  blank_lines: int = 0           # blank lines between the first and the last non-blank line
  field_order: list = field(default_factory=list)  # field names in the order their headers appear
  # v5: Then (actions expected after Next). then = raw value; then_steps = [{'text', 'argument'}]
  then: Optional[str] = None
  then_steps: list = field(default_factory=list)

  @staticmethod
  def from_dict(d: dict) -> "AFields":
    return AFields(**AFields._known(d))


@dataclass
class BDecision(_DictMixin):
  question: str                  # 'Q1' | 'Q2'
  n_options: int
  option_names: Optional[list]
  option_uids: Optional[list]
  probs: list
  choice_index: int
  confidence: float
  confidence_joint: float
  margin: float
  label_mass: float
  label_mass_min: float
  top_nonlabel: Optional[dict]
  grouped: bool
  groups: list
  playoff: Optional[dict]
  reversed: Optional[dict]
  call_ids: list
  alphabet: str
  skipped_reason: Optional[str]
  option_list: Optional[str]
  # v4: Q2 'none of these' option (offered after the candidates; grouped: in the play-off only)
  none_offered: bool = False
  none_prob: Optional[float] = None   # prob of the none option in the deciding call (single / play-off)
  chose_none: bool = False            # B picked none: choice_index == -1, confidence == none_prob
  best_index: Optional[int] = None    # best candidate ignoring none (== choice_index unless chose_none)

  @staticmethod
  def from_dict(d: dict) -> "BDecision":
    return BDecision(**BDecision._known(d))


@dataclass
class ActionRecord(_DictMixin):
  q1: str
  via: str                       # 'B' | 'fallback_operator' | 'answer_on_done' | 's0'
  target_uid: Optional[str]
  target_ref: Optional[str]
  tap: Optional[tuple]
  argument: Optional[str]
  app_name: Optional[str]
  swipe: Optional[list]
  swipe_rule: Optional[str]
  type_mode: Optional[str]
  json_action: Optional[dict]
  executed: bool
  error: Optional[str]
  invalid_reason: Optional[str]
  next_text: Optional[str] = None     # v4: A's Next, kept only for invalid_reason 'q2_none' (action line)
  post_action: Optional[str] = None   # v9: what the harness did after the action ('shade_closed')
  type_fix: Optional[dict] = None     # v9: type text normalisation / field clearing (execute.build_action)

  @staticmethod
  def from_dict(d: dict) -> "ActionRecord":
    d = ActionRecord._known(d)
    if d.get("tap") is not None:
      d["tap"] = _tup(d["tap"])
    return ActionRecord(**d)
