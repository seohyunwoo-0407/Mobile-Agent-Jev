"""Action types, app names, Q1 mask, swipe paths, type plan (contract ab-contract-v4, section 3.5).

APP_LINES are the 20 lines of mobile_agent_v3_agent.ALL_APPS (UP android_world/agents/
mobile_agent_v3_agent.py:56-77) verbatim; only canonical names ever reach launch_app.
"""
from __future__ import annotations

from typing import Optional

from jev.ab.core.types import Candidate, ScreenCandidates

Q1_NAMES = ["click", "long_press", "type", "swipe_up", "swipe_down", "swipe_left", "swipe_right",
            "back", "home", "open_app", "answer", "wait"]
Q2_TYPES = {"click", "long_press", "type"}
ARG_TYPES = {"type", "open_app", "answer"}
SWIPE_NAMES = ("swipe_up", "swipe_down", "swipe_left", "swipe_right")

APP_LINES = [
    "simple calendar pro: A calendar app.",
    "settings: The Android system settings app for managing device settings such as Bluetooth, Wi-Fi, and "
    "brightness.",
    "markor: A note-taking app for creating, editing, deleting, and managing notes and folders.",
    "broccoli: A recipe management app.",
    "pro expense: An expense tracking app.",
    "simple sms messenger: An SMS app for sending, replying to, and resending text messages.",
    "opentracks: A sport tracking app for recording and analyzing activities.",
    "tasks: A task management app for tracking tasks, due dates, and priorities.",
    "clock: An app with stopwatch and timer functionality.",
    "joplin: A note-taking app.",
    "retro music: A music player app.",
    "simple gallery pro: An app for viewing images.",
    "camera: An app for taking photos and videos.",
    "chrome: A web browser app.",
    "contacts: An app for managing contact information.",
    "osmand: A maps and navigation app with support for adding location markers, favorites, and saving tracks.",
    "vlc: A media player app for playing media files.",
    "audio recorder: An app for recording and saving audio clips.",
    "files: A file manager app for the Android filesystem, used for deleting and moving files.",
    "simple draw pro: A drawing app for creating and saving drawings.",
]
APP_NAMES = [line.split(":", 1)[0] for line in APP_LINES]

APP_ALIASES = {
    "simple calendar": "simple calendar pro", "calendar": "simple calendar pro",
    "expense": "pro expense", "expenses": "pro expense", "pro expense manager": "pro expense",
    "simple sms": "simple sms messenger", "sms": "simple sms messenger", "messages": "simple sms messenger",
    "messaging": "simple sms messenger", "sms messenger": "simple sms messenger",
    "open tracks": "opentracks",
    "task": "tasks", "tasks.org": "tasks",
    "retro": "retro music", "retro music player": "retro music",
    "simple gallery": "simple gallery pro", "gallery": "simple gallery pro",
    "google chrome": "chrome", "chrome browser": "chrome", "browser": "chrome",
    "osmand maps": "osmand", "osmand~": "osmand",
    "vlc player": "vlc", "vlc media player": "vlc",
    "recorder": "audio recorder", "voice recorder": "audio recorder",
    "file manager": "files", "files by google": "files",
    "simple draw": "simple draw pro", "draw": "simple draw pro",
    "markor notes": "markor",
    "joplin notes": "joplin",
    "clock app": "clock", "alarm clock": "clock",
    "system settings": "settings",
    "camera app": "camera",
    "contacts app": "contacts", "phone contacts": "contacts",
    "broccoli recipes": "broccoli", "recipes": "broccoli",
}

_QUOTE_PAIRS = [('"', '"'), ("'", "'"), ("`", "`"), ("“", "”"), ("‘", "’")]
_NONE_WORDS = {"", "none", "n/a", "null", "-"}

# Swipe paths in a 1080x2400 frame, scaled by W/1080, H/2400 (finger motion).
_CENTRAL = {"swipe_left": [900, 1200, 180, 1200], "swipe_right": [180, 1200, 900, 1200],
            "swipe_up": [540, 1500, 540, 700], "swipe_down": [540, 700, 540, 1500]}
_CENTRAL_KB = {"swipe_up": [540, 1300, 540, 500], "swipe_down": [540, 500, 540, 1300]}
_TOP_EDGE = [540, 5, 540, 1500]


def _unquote(s: str) -> str:
  """Strips one pair of matching outer quotes, unless the inside holds the same quote character
  again ('"Alice", "Bob"' is two quoted items, not one quoted string)."""
  if len(s) >= 2:
    for a, b in _QUOTE_PAIRS:
      if s.startswith(a) and s.endswith(b):
        inner = s[len(a):len(s) - len(b)]
        if a in inner or b in inner:
          return s
        return inner
  return s


def normalize_argument(raw: Optional[str]) -> Optional[str]:
  """strip; strip one pair of matching quotes/backticks; '', none, n/a, null, '-' (any case) -> None.

  Also treats 'none.' (trailing period) as none (tolerance; not in the contract list).
  """
  if raw is None:
    return None
  s = str(raw).strip()
  s = _unquote(s).strip()
  low = s.lower()
  if low in _NONE_WORDS or low.rstrip(".") in ("none", "null", "n/a"):
    return None
  return s


def normalize_answer(text: Optional[str]) -> Optional[str]:
  """Answer text for env.interaction_cache. The checker splits on ',' and strips whitespace only,
  so quotes around comma-separated items ('"Alice", "Bob"') would stay in each item: strip one pair
  of matching quotes per item. Text without a comma, or without quoted items, is returned unchanged."""
  if text is None:
    return None
  parts = str(text).split(",")
  if len(parts) < 2:
    return text
  stripped = [p.strip() for p in parts]
  items = [_unquote(p).strip() for p in stripped]
  if items == stripped:
    return text
  return ", ".join(items)


def resolve_app(arg: Optional[str]) -> Optional[str]:
  """Canonical app name or None. lower; strip; drop everything from the first ':' (a copied app-list
  line 'name: description'); strip quotes and trailing '.'; collapse spaces; drop a trailing ' app';
  exact match against APP_NAMES, then APP_ALIASES. Never prefix matching."""
  if arg is None:
    return None
  s = str(arg).lower().strip()
  s = _unquote(s).strip()
  s = s.split(":", 1)[0].strip()
  s = s.rstrip(".").strip()
  s = _unquote(s).strip()
  s = " ".join(s.split())
  if s.endswith(" app"):
    s = s[:-4].strip()
  if not s:
    return None
  if s in APP_NAMES:
    return s
  return APP_ALIASES.get(s)


def q1_allowed(argument: Optional[str], n_candidates: int, fallback_enabled: bool) -> dict:
  """name -> None (allowed) or reason code ('no_argument' | 'no_candidates')."""
  out = {name: None for name in Q1_NAMES}
  if argument is None:
    for name in ARG_TYPES:
      out[name] = "no_argument"
  if n_candidates <= 0 and not fallback_enabled:
    out["click"] = "no_candidates"
    out["long_press"] = "no_candidates"
  return out


def _argmax(v: list) -> int:
  best = 0
  for i, x in enumerate(v):
    if x > v[best]:
      best = i
  return best


def apply_q1_mask(probs: list, allowed: dict) -> tuple:
  """Zero the disallowed options, renormalise, argmax (ties -> lowest index).

  Returns (masked, choice, changed) with changed = (choice != raw argmax). If every allowed option has
  probability 0, the allowed options share the mass uniformly.
  """
  if len(probs) != len(Q1_NAMES):
    raise ValueError(f"expected {len(Q1_NAMES)} probabilities, got {len(probs)}")
  ok = [allowed.get(name) is None for name in Q1_NAMES]
  masked = [float(p) if a else 0.0 for p, a in zip(probs, ok)]
  total = sum(masked)
  if total > 0:
    masked = [p / total for p in masked]
  else:
    n_ok = sum(ok)
    masked = [(1.0 / n_ok if a else 0.0) for a in ok] if n_ok else [0.0] * len(ok)
  raw_choice = _argmax(list(probs))
  choice = _argmax(masked) if any(ok) else raw_choice
  return masked, choice, choice != raw_choice


def _clip_path(path, screen_wh) -> list:
  w, h = screen_wh
  x1, y1, x2, y2 = path
  return [min(w - 1, max(0, int(x1))), min(h - 1, max(0, int(y1))),
          min(w - 1, max(0, int(x2))), min(h - 1, max(0, int(y2)))]


def _scaled(path, screen_wh) -> list:
  w, h = screen_wh
  sx, sy = w / 1080.0, h / 2400.0
  x1, y1, x2, y2 = path
  return _clip_path([round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)], screen_wh)


def swipe_path(name: str, sc: ScreenCandidates) -> tuple:
  """(path [x1, y1, x2, y2] in pixels, swipe_rule) for a swipe Q1 name (finger direction)."""
  if name not in SWIPE_NAMES:
    raise ValueError(f"not a swipe: {name!r}")
  wh = tuple(sc.screen_wh)
  scroll = sc.scroll or {}
  if name in ("swipe_left", "swipe_right"):
    reg = scroll.get("h_region")
    if reg:
      l, t, r, b = reg["bbox"]
      w = r - l
      cy = (t + b) // 2
      if reg.get("kind") == "slider":
        path = ([l + 0.85 * w, cy, l + 1, cy] if name == "swipe_left" else [l + 0.15 * w, cy, r - 2, cy])
      else:
        path = ([l + 0.8 * w, cy, l + 0.2 * w, cy] if name == "swipe_left" else [l + 0.2 * w, cy, l + 0.8 * w, cy])
      return _clip_path(path, wh), "h_region"
    return _scaled(_CENTRAL[name], wh), "central"
  if (name == "swipe_down" and not sc.keyboard_visible and not scroll.get("v_can_scroll_up")
      and not scroll.get("webview")):
    return _scaled(_TOP_EDGE, wh), "top_edge"
  if sc.keyboard_visible:
    return _scaled(_CENTRAL_KB[name], wh), "central_kb"
  return _scaled(_CENTRAL[name], wh), "central"


# v9 (user, 2026-12-14, swipe rule): a swipe is made inside the scrollable region it is meant for and never from the
# top edge; a vertical swipe on a screen whose region cannot scroll that way (or has no scrollable region) is not
# made at all. Web pages and the launcher keep the v8 central swipe (no scroll actions in their a11y nodes).
LAUNCHER_PACKAGES = ("com.google.android.apps.nexuslauncher", "com.android.launcher3")
# v9 content names (session swipe_names 'content'): what the model reads and writes for the vertical swipes.
SWIPE_CONTENT_NAMES = {"swipe_up": "show_below", "swipe_down": "show_above"}
SWIPE_TOP_LIMIT_FRAC = 0.10      # never start a swipe in the top 10 % of the screen (status bar / shade)
SWIPE_TRAVEL_FRAC = 0.45         # finger travel as a share of the region's height (width) from its centre
SWIPE_KB_BOTTOM_FRAC = 0.55      # with the keyboard shown, only the part of the region above this line is used
SWIPE_MIN_REGION_PX = 60


def swipe_display_name(name: str, swipe_names: str = "finger") -> str:
  """Name of a Q1 action type as the model reads it (v9: content names for the vertical swipes)."""
  if swipe_names == "content":
    return SWIPE_CONTENT_NAMES.get(name, name)
  return name


def swipe_path_v9(name: str, sc: ScreenCandidates) -> tuple:
  """v9 swipe: (path, rule) or (None, invalid_reason) with invalid_reason 'no_scroll_region' | 'cannot_scroll'.

  vertical    the largest vertical scroll region (sc.scroll['v_region']): start at its centre (below the top 10 %
              of the screen, above the keyboard if shown) and move SWIPE_TRAVEL_FRAC of its height; refused if the
              region does not offer a scroll that way (swipe_up = content further down needs can_down).
              No region: web pages and the launcher keep the v8 central swipe; any other screen -> refused.
  horizontal  the largest sideways scroller (sc.scroll['h_scroll'], also a wide row of chips) unless the v8 h_region
              is a slider; refused if it cannot scroll that way. Otherwise the v8 path (slider / central).
  """
  if name not in SWIPE_NAMES:
    raise ValueError(f"not a swipe: {name!r}")
  wh = tuple(sc.screen_wh)
  W, H = wh
  scroll = sc.scroll or {}
  if name in ("swipe_left", "swipe_right"):
    reg = scroll.get("h_scroll")
    old = scroll.get("h_region")
    if reg and not (old and old.get("kind") == "slider"):
      need = reg.get("can_right") if name == "swipe_left" else reg.get("can_left")
      if not need:
        return None, "cannot_scroll"
      l, t, r, b = reg["bbox"]
      cx, cy, w = (l + r) // 2, (t + b) // 2, r - l
      d = SWIPE_TRAVEL_FRAC * w
      path = [cx + d / 2, cy, cx - d / 2, cy] if name == "swipe_left" else [cx - d / 2, cy, cx + d / 2, cy]
      return _clip_path(path, wh), "h_scroll"
    return swipe_path(name, sc)
  reg = scroll.get("v_region")
  if scroll.get("webview") or sc.top_package in LAUNCHER_PACKAGES:
    if sc.keyboard_visible:
      return _scaled(_CENTRAL_KB[name], wh), "central_kb"
    return _scaled(_CENTRAL[name], wh), "central"
  if not reg:
    return None, "no_scroll_region"
  need = reg.get("can_down") if name == "swipe_up" else reg.get("can_up")
  if not need:
    return None, "cannot_scroll"
  l, t, r, b = reg["bbox"]
  t = max(t, int(SWIPE_TOP_LIMIT_FRAC * H) + 1)
  if sc.keyboard_visible:
    b = min(b, int(SWIPE_KB_BOTTOM_FRAC * H))
  if b - t < SWIPE_MIN_REGION_PX:
    return None, "no_scroll_region"
  cx, cy, h = (l + r) // 2, (t + b) // 2, b - t
  d = SWIPE_TRAVEL_FRAC * h
  path = [cx, cy, cx, cy - d] if name == "swipe_up" else [cx, cy, cx, cy + d]
  return _clip_path(path, wh), "v_region"


def swipe_path_v5(name: str, sc: ScreenCandidates) -> tuple:
  """v5 (user, 2026-12-14, "v5" section 3.1; v4 NotesMeetingAttendeeCount: sideways swipes on a list with no sideways
  scroller): as swipe_path_v9, but a sideways swipe is made only on a sideways scroller, a slider, a web page or the
  launcher; on any other screen it is refused ('no_scroll_region'), as v9 already does for vertical swipes."""
  if name in ("swipe_left", "swipe_right"):
    scroll = sc.scroll or {}
    old = scroll.get("h_region")
    if not scroll.get("h_scroll") and not (old and old.get("kind") == "slider") \
        and not scroll.get("webview") and sc.top_package not in LAUNCHER_PACKAGES:
      return None, "no_scroll_region"
  return swipe_path_v9(name, sc)


def swipe_possible(name: str, sc: ScreenCandidates, swipe_rule: str) -> bool:
  """v5: whether the swipe `name` would be made on this screen under `swipe_rule` (v8 always makes it)."""
  if swipe_rule == "v5":
    return swipe_path_v5(name, sc)[0] is not None
  if swipe_rule == "v9":
    return swipe_path_v9(name, sc)[0] is not None
  return True


def bbox_iou(a, b) -> float:
  if a is None or b is None:
    return 0.0
  l, t = max(a[0], b[0]), max(a[1], b[1])
  r, bt = min(a[2], b[2]), min(a[3], b[3])
  inter = max(0, r - l) * max(0, bt - t)
  ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
  return inter / ua if ua > 0 else 0.0


def type_plan(target: Optional[Candidate], sc: ScreenCandidates, prev: Optional[dict]) -> tuple:
  """(type_mode, tap or None). prev = {'q1','target_uid','target_bbox','executed'} of the previous step.

  cursor_no_field: no target -> type at the cursor.
  cursor: keyboard shown and the previous executed click/long_press/type went to this field (same uid,
          bbox IoU >= 0.5, or this is the only editable candidate) -> type at the cursor.
  tap_end: editable, non-empty field -> tap the end of its middle line (or its tap point if moved).
  tap: otherwise tap the target's tap point.
  """
  if target is None:
    return "cursor_no_field", None
  if sc.keyboard_visible and prev and prev.get("executed") and prev.get("q1") in Q2_TYPES:
    n_ed = sum(1 for c in sc.candidates if c.editable)
    same = (prev.get("target_uid") is not None and prev.get("target_uid") == target.uid)
    if (same or bbox_iou(prev.get("target_bbox"), target.bbox) >= 0.5
        or (target.editable and n_ed == 1)):
      return "cursor", None
  if target.editable and not target.empty_field:
    if target.tap_moved:
      return "tap_end", tuple(target.tap)
    l, t, r, b = target.bbox
    return "tap_end", (max(l + 1, r - 12), (t + b) // 2)
  return "tap", tuple(target.tap)
