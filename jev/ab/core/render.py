"""Text rendering of candidates and executed actions (contract ab-contract-v4, section 3.4).

- element_type(): the element type word shown to the model.
- candidate_body(): `<LAB> (<etype>)<STATE><CTX> at (<x1000>, <y1000>)`.
- candidate_ref(): the body without the position when the label is strong (used in action lines).
- option_lines(): "A. body" lines.
- describe_action(): the text after "Action k: " (code-made trunk line, spec 3.5).
"""
from __future__ import annotations

from typing import Optional

from jev.ab.core.types import ActionRecord, Candidate, SCREEN_WH_DEFAULT

STRONG_SOURCES = ("text", "cd", "hint", "desc", "desc_nested", "contained", "tooltip")
WEAK_SOURCES = ("resource_id", "none")

_BUTTON = {"Button", "MaterialButton", "AppCompatButton", "ExtendedFloatingActionButton"}
_ICON_BUTTON = {"ImageButton", "FloatingActionButton", "AppCompatImageButton"}
_ICON = {"ImageView", "AppCompatImageView", "ShapeableImageView"}
_CHECKBOX = {"CheckBox", "AppCompatCheckBox", "MaterialCheckBox"}
_SWITCH = {"Switch", "SwitchCompat", "SwitchMaterial", "MaterialSwitch"}
_RADIO = {"RadioButton", "AppCompatRadioButton", "MaterialRadioButton"}
_SPINNER = {"Spinner", "AppCompatSpinner"}
_SLIDER = {"SeekBar", "AppCompatSeekBar", "Slider"}
_TEXT = {"TextView", "AppCompatTextView", "MaterialTextView"}
_ITEM = {"LinearLayout", "RelativeLayout", "FrameLayout", "ConstraintLayout", "ViewGroup", "CardView",
         "MaterialCardView", "View", "LinearLayoutCompat", "ListView", "RecyclerView", "GridView", "ScrollView",
         "CoordinatorLayout"}

INVALID_REASON_TEXT = {
    "no_argument": "Argument is none",
    "unknown_app": "unknown app name; use a name from the app list",
    "no_candidates": "no element to act on",
    "fallback_unparseable": "no position found",
    "invalid_output": "invalid output",
    "q2_none": "no listed element matches",
    # v9 swipe rule
    "no_scroll_region": "this screen has no scrollable area",
    "cannot_scroll": "the screen cannot scroll further that way",
    # v5 (user, 2026-12-14, "v5" sections 3.2 / 4.4)
    "blocked_by_progress": "the same action on this screen made no progress before",
    "held": "held by the check before a hard-to-undo action; the target may be wrong",
    "none_unresolved": "no listed element matches and no other way was found",
    "no_text_field": "this screen has no text field to type into; tap the keys on the screen instead",
    # v6 (user, 2026-12-17; orchestrator.agent_v6)
    "target_stale": "the screen changed before it could be made",
    "risky_resend": "it was already sent once for this item; check whether it took effect",
    "held_mismatch": "held: the action before it changed another item than intended",
}
# v5: how a type action placed its text in a field that already had text (execute.build_action type_intent)
TYPE_INTENT_TEXT = {"prepend": " (at the start of its text)", "append": " (at the end of its text)",
                    "replace": " (replacing its text)"}
# v9: suffixes for how the action came about / what the harness did after it
VIA_SUFFIX = {"fallback_operator": " [fallback]", "answer_on_done": " [done with answer]",
              "scroll_for_target": " [the target of the Next line is not on the screen]"}
POST_ACTION_TEXT = {"shade_closed": " [this opened the notification panel; it was closed with Back]"}

H_REGION_WORD = {"slider": "the slider", "scroller": "the scrolling row"}

ARG_MAX_CHARS = 120


def class_tail(class_name: str) -> str:
  """Text after the last '.' and after the last '$'."""
  return (class_name or "").split(".")[-1].split("$")[-1]


def element_type(class_name: str, editable: bool, has_text: bool, window_kind: str) -> str:
  tail = class_tail(class_name)
  if window_kind == "ime":
    return "Keyboard key"
  if editable:
    return "Text field"
  if tail in _BUTTON:
    return "Button"
  if tail in _ICON_BUTTON:
    return "Icon button"
  if tail in _ICON:
    return "Icon"
  if tail in _CHECKBOX:
    return "Checkbox"
  if tail in _SWITCH:
    return "Switch"
  if tail in _RADIO:
    return "Radio button"
  if tail == "ToggleButton":
    return "Toggle"
  if tail == "CheckedTextView":
    return "Check item"
  if tail in _SPINNER:
    return "Dropdown"
  if tail in _SLIDER:
    return "Slider"
  if tail in _TEXT:
    return "Text" if has_text else "Icon"
  if tail == "TabView" or "TabLayout$TabView" in (class_name or ""):
    return "Tab"
  if tail == "WebView":
    return "Web view"
  if tail in _ITEM:
    return "Item"
  return tail


def norm_pos(x: float, y: float, screen_wh=SCREEN_WH_DEFAULT) -> tuple:
  """Pixels -> 0-1000 scale, rounded, clipped to [0, 1000]."""
  w, h = screen_wh
  x1000 = min(1000, max(0, round(x * 1000 / w)))
  y1000 = min(1000, max(0, round(y * 1000 / h)))
  return int(x1000), int(y1000)


def from_1000(x1000: float, y1000: float, screen_wh=SCREEN_WH_DEFAULT) -> tuple:
  """0-1000 scale -> pixels with int(c / 1000 * W) (mobile_agent_v3.py:60), clipped to the screen."""
  w, h = screen_wh
  x = int(x1000 / 1000 * w)
  y = int(y1000 / 1000 * h)
  return min(w - 1, max(0, x)), min(h - 1, max(0, y))


def bbox_center(bbox) -> tuple:
  l, t, r, b = bbox
  return (l + r) / 2, (t + b) / 2


def _q(s: str) -> str:
  return (s or "").replace('"', "'")


def _label_text(c: Candidate) -> str:
  if c.label_source == "resource_id":
    return f"id:{c.label}"
  if c.label_source == "none" or (c.label_source not in STRONG_SOURCES):
    return "(no label)"
  return f'"{_q(c.label)}"'


def _state_text(c: Candidate) -> str:
  s = ""
  if c.checkable:
    s = " [on]" if c.checked else " [off]"
  elif c.selected:
    s = " [selected]"
  if c.empty_field:
    s += " [empty]"
  return s


def _ctx_text(c: Candidate) -> str:
  if c.label_source in WEAK_SOURCES and c.context:
    # '"' -> "'" so that the quoted context cannot break the line (not stated in the contract).
    return f' in "{_q(c.context[:40])}"'
  return ""


def _core(c: Candidate) -> str:
  return f"{_label_text(c)} ({c.etype}){_state_text(c)}{_ctx_text(c)}"


def candidate_body(c: Candidate, screen_wh=SCREEN_WH_DEFAULT) -> str:
  cx, cy = bbox_center(c.bbox)
  x1000, y1000 = norm_pos(cx, cy, screen_wh)
  return f"{_core(c)} at ({x1000}, {y1000})"


def candidate_ref(c: Candidate, screen_wh=SCREEN_WH_DEFAULT) -> str:
  if c.label_source in WEAK_SOURCES:
    return candidate_body(c, screen_wh)
  return _core(c)


def point_ref(x: float, y: float, screen_wh=SCREEN_WH_DEFAULT) -> str:
  """target_ref for a tap without a candidate: 'at (x1000, y1000)'."""
  x1000, y1000 = norm_pos(x, y, screen_wh)
  return f"at ({x1000}, {y1000})"


def option_lines(bodies: list, labels: list) -> str:
  if len(labels) < len(bodies):
    raise ValueError(f"{len(bodies)} bodies but {len(labels)} labels")
  return "\n".join(f"{l}. {b}" for l, b in zip(labels, bodies))


def clean_argument(arg: Optional[str]) -> str:
  """Argument text in prompts/action lines: newlines -> space, '"' -> "'", cut at 120 chars."""
  s = " ".join(str(arg if arg is not None else "").splitlines())
  s = s.replace("\r", " ").replace('"', "'")
  return s[:ARG_MAX_CHARS]


def describe_action(rec: ActionRecord, h_region_kind: Optional[str] = None, swipe_names: str = "finger") -> str:
  """Text after "Action k: " (no trailing newline).

  ``h_region_kind`` ('slider' | 'scroller') names the region of an ``h_region`` swipe; ActionRecord
  has no field for it (deviation: optional keyword, default 'scroller' wording).
  v9: ``swipe_names`` 'content' writes swipe_up / swipe_down as show_below / show_above.
  """
  from jev.ab.core.actions import swipe_display_name  # pylint: disable=import-outside-toplevel
  if rec.invalid_reason == "q2_none":
    # v4: B's Q2 chose "none of the elements above matches"; nothing was executed. The line quotes
    # A's Next so that A sees which planned action had no target and re-plans next step.
    nxt = clean_argument(rec.next_text) if rec.next_text else ""
    return f'none - no listed element matches "{nxt}"' if nxt else "none - no listed element matches the Next line"
  q1 = rec.q1
  ref = rec.target_ref
  if q1 in ("click", "long_press"):
    text = f"{q1} {ref}" if ref else q1
  elif q1 == "type":
    text = f'type "{clean_argument(rec.argument)}"'
    if ref:
      text += f" into {ref}"
    intent = (getattr(rec, "type_fix", None) or {}).get("intent")
    if intent:
      text += TYPE_INTENT_TEXT.get(intent, "")
  elif q1 in ("swipe_up", "swipe_down", "swipe_left", "swipe_right"):
    name = swipe_display_name(q1, swipe_names)
    if rec.swipe_rule == "top_edge":
      text = f"{name} from the top edge"
    elif rec.swipe_rule == "h_region":
      text = f"{name} on {H_REGION_WORD.get(h_region_kind or 'scroller', 'the scrolling row')}"
    elif rec.swipe_rule == "h_scroll":
      text = f"{name} on the scrolling row"
    else:
      text = name
  elif q1 == "open_app":
    name = rec.app_name if rec.app_name else clean_argument(rec.argument)
    text = f'open_app "{name}"'
  elif q1 == "answer":
    text = f'answer "{clean_argument(rec.argument)}"'
  elif q1 in ("back", "home", "wait", "enter", "none"):
    text = q1
  else:
    text = str(q1)
  text += VIA_SUFFIX.get(rec.via, "")
  if getattr(rec, "post_action", None):
    text += POST_ACTION_TEXT.get(rec.post_action, f" [{rec.post_action}]")
  if rec.invalid_reason:
    text += f" [not executed: {INVALID_REASON_TEXT.get(rec.invalid_reason, rec.invalid_reason)}]"
  if rec.error:
    cls = str(rec.error).split(":", 1)[0].strip() or "Exception"
    text += f" [failed: {cls}]"
  return text
