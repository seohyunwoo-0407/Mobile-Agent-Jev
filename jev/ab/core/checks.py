"""v4 (user, 2026-12-14, Notion "v4" section 4.2): CPU checks around an action (no model call).

hard to undo     a tap whose target label names an action that is hard to undo (delete, send, ...): the
                 pre-action V question is asked before it (verify event 'pre_action').
transition       facts about what the executed action did, read from the screens before and after it:
                 the app in front changed (and whether it is the app the action meant to open), the text a type
                 action left in the field, a checkable element that changed its state. They go to A's note at the
                 next step (and to V as facts); they never decide anything by themselves.
"""
from __future__ import annotations

import re
from typing import Optional

# word boundaries also at '_' (resource ids such as btn_delete, imv_delete_icon)
HARD_TO_UNDO_RE = re.compile(r"(?:^|[^a-z])(delete|deleting|remove|discard|erase|trash|send|overwrite|replace|"
                             r"uninstall|reset|wipe)(?:$|[^a-z])", re.I)
QUESTION_WORDS = ("what", "how", "which", "who", "whom", "whose", "when", "where", "why", "is", "are", "was", "were",
                  "does", "do", "did", "can", "could", "has", "have")


def is_question(goal: Optional[str]) -> bool:
  """The request asks for information (AndroidWorld question tasks start with a question word)."""
  w = str(goal or "").strip().split()
  return bool(w) and w[0].lower().strip("\"'") in QUESTION_WORDS


# canonical app name (actions.APP_NAMES) -> packages (AndroidWorld env/adb_utils._PATTERN_TO_ACTIVITY)
APP_PACKAGES = {
    "simple calendar pro": ("com.simplemobiletools.calendar.pro",),
    "settings": ("com.android.settings",),
    "markor": ("net.gsantner.markor",),
    "broccoli": ("com.flauschcode.broccoli",),
    "pro expense": ("com.arduia.expense",),
    "simple sms messenger": ("com.simplemobiletools.smsmessenger",),
    "opentracks": ("de.dennisguse.opentracks",),
    "tasks": ("org.tasks",),
    "clock": ("com.google.android.deskclock",),
    "joplin": ("net.cozic.joplin",),
    "retro music": ("code.name.monkey.retromusic",),
    "simple gallery pro": ("com.simplemobiletools.gallery.pro",),
    "camera": ("com.android.camera2",),
    "chrome": ("com.android.chrome",),
    "contacts": ("com.google.android.contacts",),
    "osmand": ("net.osmand",),
    "vlc": ("org.videolan.vlc",),
    "audio recorder": ("com.dimowner.audiorecorder",),
    "files": ("com.google.android.documentsui",),
    "simple draw pro": ("com.simplemobiletools.draw.pro",),
}


def is_hard_to_undo(target_ref: Optional[str]) -> bool:
  """target_ref is the rendered target ('"Delete" (Button)', 'Delete expense (ImageButton) at (..)')."""
  if not target_ref or "(Keyboard key)" in str(target_ref):     # the keyboard's Delete key only edits text
    return False
  return bool(HARD_TO_UNDO_RE.search(str(target_ref)))


def _norm(s) -> str:
  return " ".join(str(s or "").lower().split())


# system packages that put a dialog in front of the app being opened (permission prompts, the system UI):
# not a wrong app
SYSTEM_PACKAGES = ("android", "com.android.systemui", "com.google.android.permissioncontroller",
                   "com.android.permissioncontroller", "com.google.android.packageinstaller",
                   "com.android.packageinstaller", "com.google.android.gms")


def app_matches(package: Optional[str], app_name: Optional[str]) -> Optional[bool]:
  """Whether `package` is the app called `app_name` (None: the name is not a known app, or a system dialog)."""
  if not package or not app_name or package in SYSTEM_PACKAGES:
    return None
  from jev.ab.core.actions import resolve_app  # pylint: disable=import-outside-toplevel
  name = resolve_app(app_name)
  pk = APP_PACKAGES.get(name) if name else None
  if pk is None:
    return None
  return any(package == p or package.startswith(p + ".") for p in pk)


def transition_facts(prev: dict, sc_before, sc_after, app_label=None) -> list:
  """Facts about the executed action `prev` (a step's action dict) from the screens before / after it.

  prev keys used: q1, executed, target_uid, argument (typed text), app_name (open_app).
  sc_before / sc_after: ScreenCandidates (top_package, candidates).
  """
  out = []
  if not prev or not prev.get("executed") or sc_after is None:
    return out
  q1 = prev.get("q1")
  pkg_b = getattr(sc_before, "top_package", None) if sc_before is not None else None
  pkg_a = getattr(sc_after, "top_package", None)
  want = prev.get("app_name") if q1 == "open_app" else app_label
  if pkg_a and pkg_a != pkg_b:
    m = app_matches(pkg_a, want) if want else None
    if m is False:
      out.append(f"After the previous action the app in front is {pkg_a}, which is not the app {want}.")
  elif q1 == "open_app" and want and pkg_a:
    m = app_matches(pkg_a, want)
    if m is False:
      out.append(f"The app {want} was to be opened, but the app in front is still {pkg_a}.")
  if q1 == "type" and prev.get("target_uid"):
    after = next((c for c in (getattr(sc_after, "candidates", None) or []) if c.uid == prev["target_uid"]), None)
    typed = prev.get("argument")
    if after is not None and after.editable and typed:
      shown = after.label if after.label_source == "text" else ""
      if shown and _norm(typed) not in _norm(shown):
        out.append(f"After typing \"{typed}\", the field shows \"{shown[:120]}\".")
  if q1 in ("click", "long_press") and prev.get("target_uid") and sc_before is not None:
    b = next((c for c in (sc_before.candidates or []) if c.uid == prev["target_uid"]), None)
    a = next((c for c in (getattr(sc_after, "candidates", None) or []) if c.uid == prev["target_uid"]), None)
    if b is not None and a is not None and b.checkable and a.checkable and b.label == a.label:
      if bool(b.checked) != bool(a.checked):
        out.append(f"\"{a.label[:60]}\" is now {'checked' if a.checked else 'not checked'}.")
  return out
