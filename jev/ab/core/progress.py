"""v9 (user, 2026-12-14): revisit detection and the code-written feedback to A (no model call).

Each executed (or refused) step adds one entry (screen signature before, action key). The next step's screen signature
closes it (sig_after). An entry made NO PROGRESS if the screen did not change (sig_after == sig_before) or the same
action was done on the same screen at least twice (a cycle: the screens it led to came back here).

Uses (agent flag --progress):
  note      one line for A about the previous action when it made no progress (or was refused / opened the shade).
  blocked   action keys that must not be chosen again on the current screen: tried here without any change, or tried
            here at least twice. B's Q1 masks a blocked action type without a target (swipe, back, home, wait); B's Q2
            skips a blocked element.
  repeat    the same action key three times in a row without reaching a screen not seen before -> that action type
            is masked in Q1 (a forced different type). Repeats that keep reaching new screens (scrolling a long list)
            are not masked.
  stuck     the number of no-progress entries at the end; the agent ends the episode at its limit.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional

from jev.ab.core import forest as fr

NO_TARGET_TYPES = ("swipe_up", "swipe_down", "swipe_left", "swipe_right", "back", "home", "wait")
TARGET_TYPES = ("click", "long_press", "type")
QUIET_TYPES = ("answer",)          # actions that are not expected to change the screen
REFUSED_TEXT = {"no_scroll_region": "this screen has no scrollable area",
                "cannot_scroll": "the screen cannot scroll further that way"}


PIX_BLOCK = 40          # px: block size of the screenshot thumbnail
PIX_TOP, PIX_BOTTOM = 100, 60   # px left out: status bar (clock, icons) and navigation bar
PIX_LEVELS = 16        # gray levels per quantization step


def pixel_thumbnail(pixels) -> Optional[bytes]:
  """Coarse screenshot fingerprint: block means (40 px) of the gray image without the status and navigation bars,
  quantized to steps of 16. Catches changes the tree does not show (a web page or canvas redrawn, a map moved: v9_44
  BrowserMaze, the X moved one cell with an identical tree); an identical frame gives the same bytes."""
  if pixels is None:
    return None
  import numpy as np  # pylint: disable=import-outside-toplevel
  a = np.asarray(pixels)
  if a.ndim != 3 or a.shape[0] <= PIX_TOP + PIX_BOTTOM + PIX_BLOCK:
    return None
  g = a[PIX_TOP:a.shape[0] - PIX_BOTTOM, :, :3].astype(np.float32).mean(axis=2)
  h = (g.shape[0] // PIX_BLOCK) * PIX_BLOCK
  w = (g.shape[1] // PIX_BLOCK) * PIX_BLOCK
  g = g[:h, :w].reshape(h // PIX_BLOCK, PIX_BLOCK, w // PIX_BLOCK, PIX_BLOCK).mean(axis=(1, 3))
  return (g // PIX_LEVELS).astype(np.uint8).tobytes()


def ui_signature(forest: Optional[dict], screen_wh=(1080, 2400), pixels=None) -> str:
  """Hash of what the app windows and dialogs show: every visible node's class, text, description, hint, box (8 px
  grid), checked / selected / enabled state, plus the keyboard and shade state. Unlike the candidate signature it also
  sees text that cannot be tapped (a timer display, a field's content). System bars (clock, battery) are left out.
  With `pixels` (the screenshot) a coarse thumbnail is added (pixel_thumbnail): a change that only the image shows
  counts as a change."""
  items = []
  ime = False
  for w in (forest or {}).get("windows", []) or []:
    kind = fr.window_kind(w, screen_wh)
    if kind == "ime":
      ime = ime or bool(fr.window_nodes(w))
      continue
    if kind not in ("app", "system_other"):
      continue
    for n in fr.window_nodes(w):
      if not n.get("is_visible_to_user"):
        continue
      l, t, r, b = fr.clip_box(fr.bbox_of(n.get("bounds_in_screen")), screen_wh)
      if r <= l or b <= t:
        continue
      cls = (n.get("class_name") or "").split(".")[-1]
      items.append((cls, n.get("text") or "", n.get("content_description") or "", n.get("hint_text") or "",
                    l // 8, t // 8, r // 8, b // 8, bool(n.get("is_checked")), bool(n.get("is_selected")),
                    bool(n.get("is_enabled", True))))
  items.sort()
  blob = json.dumps([items, ime], ensure_ascii=False, default=str).encode("utf-8")
  thumb = pixel_thumbnail(pixels)
  if thumb is not None:
    blob += b"|pix|" + thumb
  return hashlib.sha1(blob).hexdigest()[:16]


def _ordinal(n: int) -> str:
  return {1: "once", 2: "twice"}.get(n, f"{n} times")


def element_ident(target=None, tap=None) -> Optional[str]:
  """Identity of a tapped element across steps: type, label and box (8 px grid); or the tap point (40 px grid)."""
  if target is not None:
    l, t, r, b = [int(v) // 8 for v in target.bbox]
    return f"{target.etype}|{target.label}|{l},{t},{r},{b}"
  if tap is not None:
    return f"@{int(tap[0]) // 40},{int(tap[1]) // 40}"
  return None


def action_key(q1: str, ident: Optional[str] = None, argument: Optional[str] = None,
               app_name: Optional[str] = None) -> str:
  if q1 in TARGET_TYPES:
    key = f"{q1}:{ident}"
    if q1 == "type":
      key += f":{argument}"
    return key
  if q1 == "open_app":
    return f"open_app:{app_name or argument}"
  if q1 == "answer":
    return f"answer:{argument}"
  return q1


class ProgressTracker:
  """Per-episode record of (screen, action) pairs."""

  def __init__(self):
    self.entries: list[dict] = []
    self.seen: set = set()          # every screen signature seen so far

  # -------------------------------------------------------------- recording
  def observe(self, sig: str) -> Optional[dict]:
    """Start of a step: closes the last entry with the screen now shown. Returns that entry (or None)."""
    last = self.entries[-1] if self.entries else None
    new_screen = sig not in self.seen
    self.seen.add(sig)
    if last is None or last.get("sig_after") is not None:
      return None
    last["sig_after"] = sig
    last["unchanged"] = sig == last["sig_before"]
    last["new_screen"] = new_screen
    last["count"] = sum(1 for e in self.entries if e["sig_before"] == last["sig_before"] and e["key"] == last["key"])
    # an answer is not expected to change the screen: only its repetition counts
    still = last["unchanged"] and last.get("q1") not in QUIET_TYPES
    last["no_progress"] = bool(still or last["count"] >= 2 or last.get("refused"))
    return last

  def add(self, step: int, sig_before: str, key: str, q1: str, desc: str, executed: bool,
          refused: Optional[str] = None, post_action: Optional[str] = None) -> dict:
    self.seen.add(sig_before)
    e = {"step": step, "sig_before": sig_before, "key": key, "q1": q1, "desc": desc, "executed": bool(executed),
         "refused": refused, "post_action": post_action, "sig_after": None, "unchanged": None, "count": None,
         "new_screen": None, "no_progress": None}
    self.entries.append(e)
    return e

  # -------------------------------------------------------------- queries
  def last_closed(self) -> Optional[dict]:
    if self.entries and self.entries[-1].get("sig_after") is not None:
      return self.entries[-1]
    return None

  def note_lines(self) -> list:
    """Lines for A about the previous action (empty if it made progress)."""
    e = self.last_closed()
    if e is None:
      return []
    out = []
    if e.get("post_action") == "shade_closed":
      out.append(f"The previous action ({e['desc']}) did not scroll the screen: it does not scroll that way.")
    elif e.get("refused"):
      out.append(f"The previous action ({e['desc']}) was not made: {REFUSED_TEXT.get(e['refused'], e['refused'])}.")
    elif e["unchanged"] and e.get("q1") in QUIET_TYPES:
      if e["count"] >= 2:
        out.append(f"The previous action ({e['desc']}) has now been done {_ordinal(e['count'])} on this screen.")
    elif e["unchanged"]:
      line = f"The previous action ({e['desc']}) did not change the screen."
      if e["count"] >= 2:
        line += f" It has now been done {_ordinal(e['count'])} on this screen without any change."
      out.append(line)
    elif e["count"] >= 2:
      out.append(f"The previous action ({e['desc']}) has now been done {_ordinal(e['count'])} on that screen, and "
                 "it led back to screens seen before: no progress.")
    return out

  def blocked(self, sig: str) -> set:
    """Action keys not to choose again on screen `sig`."""
    out = set()
    for e in self.entries:
      if e["sig_before"] != sig or e.get("sig_after") is None:
        continue
      if (e["unchanged"] and e.get("q1") not in QUIET_TYPES) or e.get("refused") \
          or e.get("post_action") == "shade_closed":
        out.add(e["key"])
      elif sum(1 for x in self.entries if x["sig_before"] == sig and x["key"] == e["key"]) >= 2:
        out.add(e["key"])
    return out

  def repeated_type(self, n: int = 3) -> Optional[str]:
    """The action type to mask when the last n entries share one key and none of them reached a new screen."""
    last = [e for e in self.entries if e.get("sig_after") is not None][-n:]
    if len(last) < n or len({e["key"] for e in last}) != 1:
      return None
    if any(e.get("new_screen") for e in last):
      return None
    return last[-1]["q1"]

  def stuck_run(self) -> int:
    """No-progress entries at the end of the record."""
    k = 0
    for e in reversed(self.entries):
      if e.get("sig_after") is None:
        continue
      if not e.get("no_progress"):
        break
      k += 1
    return k
