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


# ================================================================== v5 (user, 2026-12-14, Notion / brief "v5")
# Section 4.4: hard-to-undo taps in context; 4.1: execution verification (PASS / FAIL / UNKNOWN per executed action);
# 4.2: goal verification (stable conditions taken from the request text once; checked on the screens seen);
# 3.5: input checks (argument headers, phone formatting, where typed text goes). CPU only, no model call; no app- or
# task-specific rule: every rule reads the request text, the screen element list and the executed actions.
V5_CHECKS_VERSION = "ab-v5-checks-1"

_DIGIT_RE = re.compile(r"^\s*\d\s*$")
_EDIT_KEY_RE = re.compile(r"(?:^|[^a-z])(delete|backspace|clear|reset|del)(?:$|[^a-z])", re.I)


def keypad_digits(sc) -> int:
  """Number of single-digit keys (labels '0'..'9') among the screen's clickable elements."""
  return len({c.label.strip() for c in (getattr(sc, "candidates", None) or [])
              if c.clickable and c.label and _DIGIT_RE.match(c.label)})


def hard_to_undo_v5(target, sc, target_ref: Optional[str] = None) -> Optional[str]:
  """None if the tap is not hard to undo, else the matched word. v5: the keyboard's keys and the edit keys of an
  on-screen number pad (a screen with >= 8 digit keys: Delete / Backspace / Clear / Reset only edit the number being
  entered) are not hard to undo."""
  ref = target_ref if target_ref is not None else (getattr(target, "label", "") or "")
  if not ref or "(Keyboard key)" in str(ref) or getattr(target, "window_kind", None) == "ime":
    return None
  m = HARD_TO_UNDO_RE.search(str(ref))
  if not m:
    return None
  if keypad_digits(sc) >= 8 and _EDIT_KEY_RE.search(str(getattr(target, "label", "") or ref)):
    return None
  return m.group(1).lower()


# ------------------------------------------------------------------ input checks (3.5)
_ARG_HEADER_RE = re.compile(r"#{2,}\s*(?:observation|status|next|argument|plan|then|thought|action|recovery)\b|"
                            r"^\s*#{3}", re.I | re.M)


def sanitize_argument(arg: Optional[str]) -> tuple:
  """(argument, reason or None). A typed / answered text never contains a section header of the model's output
  ('### Observation ###', ...): the text is cut before the first header; nothing left -> None."""
  if arg is None:
    return None, None
  m = _ARG_HEADER_RE.search(str(arg))
  if not m:
    return arg, None
  cut = str(arg)[:m.start()].strip()
  return (cut or None), "header_in_argument"


_PHONE_RE = re.compile(r"^\s*\+?[\d\s().\-]{7,}\s*$")


def is_phone_like(text: Optional[str]) -> bool:
  t = str(text or "")
  return bool(_PHONE_RE.match(t)) and sum(ch.isdigit() for ch in t) >= 7


def digits(text: Optional[str]) -> str:
  return "".join(ch for ch in str(text or "") if ch.isdigit())


def text_shows(typed: Optional[str], shown: Optional[str]) -> bool:
  """Whether the field text `shown` contains the typed text (case / space-insensitive; phone numbers by their
  digits, so '+1 392-074-1751' shows '+13920741751'; a currency sign typed away by type_fix is ignored)."""
  if not typed:
    return True
  if is_phone_like(typed):
    d = digits(typed)
    sd = digits(shown)
    return bool(d) and (d in sd or (len(d) > 10 and d[-10:] in sd))
  t = _norm(typed).lstrip("$€£")
  return t in _norm(shown)


_START_CUE = re.compile(r"\b(?:at|to|on) the (?:very )?(?:top|beginning|start)\b|\bbefore the existing\b|"
                        r"\bprepend", re.I)
_END_CUE = re.compile(r"\b(?:at|to) the (?:very )?(?:end|bottom)\b|\bappend", re.I)
_REPLACE_CUE = re.compile(r"\b(?:rename|replace|overwrite|clear)\b|\b(?:change|update|set)\b[^.]{0,60}\bto\b", re.I)


def type_intent(next_text: Optional[str], goal: Optional[str], target, screen_h: int) -> tuple:
  """(intent, source) for typing into a NON-empty field: 'prepend' | 'append' | 'replace' | None.
  A's Next line decides when it says where the text goes; otherwise the request's start / end words count only for a
  large multi-line editor (>= 25 % of the screen height), never for a one-line field such as a name."""
  if target is None or not getattr(target, "editable", False) or getattr(target, "empty_field", True):
    return None, None
  nx = str(next_text or "")
  if _START_CUE.search(nx):
    return "prepend", "next"
  if _END_CUE.search(nx):
    return "append", "next"
  if _REPLACE_CUE.search(nx):
    return "replace", "next"
  l, t, r, b = target.bbox
  if screen_h and (b - t) >= 0.25 * screen_h:
    g = str(goal or "")
    if _START_CUE.search(g):
      return "prepend", "goal"
    if _END_CUE.search(g):
      return "append", "goal"
  return None, None


# ------------------------------------------------------------------ execution verification (4.1)
def _cand(sc, uid):
  return next((c for c in (getattr(sc, "candidates", None) or []) if c.uid == uid), None) if uid else None


def _labels(sc) -> set:
  return {(c.label or "").strip() for c in (getattr(sc, "candidates", None) or []) if (c.label or "").strip()}


def exec_verify(prev: dict, sc_before, sc_after, sig_before=None, sig_after=None, app_label=None) -> dict:
  """Execution verification of the previous step's action `prev` (keys q1, executed, target_uid, argument, app_name,
  type_intent, invalid_reason) from the screens before and after it.

  Returns {'check', 'expected', 'observed', 'status' PASS | FAIL | UNKNOWN, 'source', 'definite', 'fact'}: `fact` is
  the sentence for A's note / V's evidence (FAIL only), `definite` marks a FAIL that is certain from the element
  list (wrong app in front, field text without the typed text, toggle unchanged)."""
  q1 = (prev or {}).get("q1")
  out = {"check": q1, "expected": None, "observed": None, "status": "UNKNOWN", "source": "accessibility_tree",
         "definite": False, "fact": None}
  if not prev or sc_after is None:
    out["observed"] = "no screen after the action"
    return out
  if not prev.get("executed"):
    out.update(expected="the action is carried out", observed=f"not executed ({prev.get('invalid_reason')})",
               status="FAIL", source="harness")
    return out
  pkg_b = getattr(sc_before, "top_package", None) if sc_before is not None else None
  pkg_a = getattr(sc_after, "top_package", None)
  changed = (sig_before != sig_after) if (sig_before is not None and sig_after is not None) else None
  want = prev.get("app_name") if q1 == "open_app" else app_label
  if q1 == "open_app" or (want and pkg_a != pkg_b):
    out["check"] = "app"
    out["expected"] = f"the app {want} is in front"
    m = app_matches(pkg_a, want)
    out["observed"] = f"the app in front is {pkg_a}"
    if m is True:
      out["status"] = "PASS"
    elif m is False:
      out.update(status="FAIL", definite=True,
                 fact=f"After the previous action the app in front is {pkg_a}, which is not the app {want}.")
    return out
  if q1 == "type":
    typed = prev.get("argument")
    after = _cand(sc_after, prev.get("target_uid"))
    out["expected"] = f"the field shows \"{str(typed)[:80]}\""
    if after is None or not after.editable:
      out["observed"] = "the field is not on the screen after typing"
      return out
    shown = after.label if after.label_source == "text" else ""
    out["observed"] = f"the field shows \"{shown[:120]}\""
    if not shown:
      return out                                   # hint / password / empty: cannot tell
    if not text_shows(typed, shown):
      out.update(status="FAIL", definite=True,
                 fact=f"After typing \"{typed}\", the field shows \"{shown[:120]}\".")
      return out
    intent = prev.get("type_intent")
    t = _norm(typed)
    s = _norm(shown)
    if intent == "prepend" and not s.startswith(t[: max(1, min(len(t), 40))]):
      out.update(status="FAIL", definite=True, expected="the typed text starts the field",
                 fact=f"The typed text \"{typed}\" is in the field but not at its start.")
    elif intent == "append" and not s.rstrip(". ").endswith(t.rstrip(". ")[-40:]):
      out.update(status="FAIL", definite=True, expected="the typed text ends the field",
                 fact=f"The typed text \"{typed}\" is in the field but not at its end.")
    else:
      out["status"] = "PASS"
    return out
  if q1 in ("click", "long_press"):
    b = _cand(sc_before, prev.get("target_uid")) if sc_before is not None else None
    a = _cand(sc_after, prev.get("target_uid"))
    if b is not None and b.checkable:
      out["check"] = "toggle"
      out["expected"] = f"\"{b.label[:60]}\" changes its checked state"
      if a is None or a.label != b.label:
        out["observed"] = "the element is not on the screen after the tap"
        return out
      out["observed"] = f"\"{a.label[:60]}\" is {'checked' if a.checked else 'not checked'}"
      if bool(a.checked) != bool(b.checked):
        out["status"] = "PASS"
        out["fact"] = None
      elif changed is False:
        out.update(status="FAIL", definite=True,
                   fact=f"\"{a.label[:60]}\" is still {'checked' if a.checked else 'not checked'} after the tap.")
      return out
    out["check"] = "tap"
    out["expected"] = "the screen reacts to the tap"
    if changed is None:
      return out
    out["observed"] = "the screen changed" if changed else "the screen did not change"
    out["status"] = "PASS" if changed else "FAIL"
    return out
  if q1 and q1.startswith("swipe_"):
    out["check"] = "scroll"
    out["expected"] = "new elements come into view"
    if sc_before is None:
      return out
    new = _labels(sc_after) - _labels(sc_before)
    out["observed"] = f"{len(new)} new element labels"
    out["status"] = "PASS" if new else ("FAIL" if changed is False or not new else "UNKNOWN")
    return out
  if q1 == "home":
    from jev.ab.core.actions import LAUNCHER_PACKAGES  # pylint: disable=import-outside-toplevel
    out.update(check="home", expected="the home screen", observed=f"the app in front is {pkg_a}",
               status="PASS" if pkg_a in LAUNCHER_PACKAGES else "FAIL")
    return out
  if q1 == "back":
    out.update(check="back", expected="the previous screen",
               observed="the screen changed" if changed else "the screen did not change",
               status="UNKNOWN" if changed is None else ("PASS" if changed else "FAIL"))
    return out
  return out


# ------------------------------------------------------------------ goal verification (4.2)
# Apps named by a proper name are taken anywhere in the request; apps whose name is a common word only in the
# form "the <name> app" (so "Add the following tasks" or "take a photo with the camera" name no app).
_PROPER_APPS = {
    "markor": r"\bMarkor\b", "osmand": r"\bOsmAnd\b", "joplin": r"\bJoplin\b", "broccoli": r"\bBroccoli\b",
    "vlc": r"\bVLC\b", "chrome": r"\bChrome\b", "simple gallery pro": r"\bSimple Gallery\b",
    "simple sms messenger": r"\bSimple SMS\b", "simple calendar pro": r"\bSimple Calendar\b",
    "simple draw pro": r"\bSimple Draw\b", "retro music": r"\bRetro Music\b", "audio recorder": r"\bAudio Recorder\b",
    "opentracks": r"\bOpenTracks\b", "pro expense": r"(?i:\bpro expense\b)",
}
_COMMON_APP_RE = re.compile(r"\bthe (contacts|clock|camera|files|settings|tasks|calendar|gallery) app\b", re.I)
_FILE_RE = re.compile(r"\b[\w\-]+\.(?:md|txt|csv|jpe?g|png|mp3|mp4|m4a|html|pdf|json)\b", re.I)
_PHONE_IN_GOAL_RE = re.compile(r"(?<![\w.])\+?\d[\d\- ()]{6,}\d(?![\w.])")
_QUOTED_RE = re.compile(r"\"([^\"]{2,200})\"")
_NAMED_RE = re.compile(r"\b(?:named|called|titled|rename it to|name to)\s+[\"']?([^\s\"',]+)", re.I)
_TEXT_RE = re.compile(r"\bfollowing text:\s*(.+)$", re.I | re.S)


def _following_text(goal: str) -> Optional[str]:
  m = _TEXT_RE.search(goal)
  if not m:
    return None
  t = m.group(1).strip()
  b = re.search(r"\.\s+(?=[A-Z])", t)            # the next sentence of the request starts
  if b:
    t = t[: b.start() + 1]
  if t.endswith(".."):
    t = t[:-1]
  t = t.strip()
  if t.startswith("\"") and t.endswith("\""):
    t = t[1:-1]
  return t or None


_ASKS_RE = re.compile(r"\?|\banswer (?:with|in|as)\b|\btell me\b|\breport (?:the|how|what)\b", re.I)


def is_question_v5(goal: Optional[str]) -> bool:
  """v5: the request asks for information: it starts with a question word (v4 is_question), or it has a question
  mark or asks for an answer anywhere ("In Markor, how many notes ...?")."""
  return is_question(goal) or bool(_ASKS_RE.search(str(goal or "")))


def goal_constraints(goal: Optional[str]) -> list:
  """Stable conditions read from the request text once per episode (no model call). Each is
  {'id', 'kind' 'app' | 'literal' | 'position', ...}. A question (the request asks for information) gets only app
  conditions: its literals are names to look for, not values to enter."""
  g = str(goal or "")
  out = []
  seen = set()

  def add(d):
    key = (d["kind"], d.get("app"), d.get("value"), d.get("where"))
    if key not in seen:
      seen.add(key)
      d["id"] = f"c{len(out)}"
      out.append(d)

  for app, pat in _PROPER_APPS.items():
    if re.search(pat, g):
      add({"kind": "app", "app": app, "text": f"the app {app} is used"})
  for m in _COMMON_APP_RE.finditer(g):
    from jev.ab.core.actions import resolve_app  # pylint: disable=import-outside-toplevel
    app = resolve_app(m.group(1))
    if app:
      add({"kind": "app", "app": app, "text": f"the app {app} is used"})
  if is_question_v5(g):
    return out
  for m in _FILE_RE.finditer(g):
    add({"kind": "literal", "role": "file", "value": m.group(0)})
  for m in _NAMED_RE.finditer(g):
    v = m.group(1).rstrip(".")
    if v and not _FILE_RE.fullmatch(v):
      add({"kind": "literal", "role": "name", "value": v})
  for m in _PHONE_IN_GOAL_RE.finditer(g):
    if sum(ch.isdigit() for ch in m.group(0)) >= 7:
      add({"kind": "literal", "role": "phone", "value": m.group(0).strip()})
  for m in _QUOTED_RE.finditer(g):
    add({"kind": "literal", "role": "quoted", "value": m.group(1)})
  ft = _following_text(g)
  if ft and not _QUOTED_RE.fullmatch(f"\"{ft}\""[:0] + ft):
    add({"kind": "literal", "role": "text", "value": ft})
  if _START_CUE.search(g):
    add({"kind": "position", "where": "start", "text": "the new text is at the start of the existing text"})
  elif _END_CUE.search(g):
    add({"kind": "position", "where": "end", "text": "the new text is at the end of the existing text"})
  return out


def _norm_keep(s) -> str:
  return " ".join(str(s or "").split()).lower()


def literal_seen(value: str, role: str, typed: list, screen_texts: set) -> Optional[str]:
  """Where the literal was entered or shown: 'typed' | 'screen' | None. File names match by name with or without the
  extension (an app may add the extension itself); phone numbers by digits; other text exactly up to case / spaces."""
  vals = [value]
  if role == "file":
    vals.append(value.rsplit(".", 1)[0])
  typed = list(typed) + ([" ".join(typed), "".join(typed)] if len(typed) > 1 else [])   # text typed in pieces
  for t in typed:
    for v in vals:
      if role == "phone":
        if digits(v) and digits(v)[-10:] in digits(t):
          return "typed"
      elif _norm_keep(v) and _norm_keep(v) in _norm_keep(t):
        return "typed"
  for s in screen_texts:
    for v in vals[:1] if role != "file" else vals:
      if role == "phone":
        if digits(v)[-10:] and digits(v)[-10:] in digits(s):
          return "screen"
      elif _norm_keep(v) and _norm_keep(v) in _norm_keep(s):
        return "screen"
  return None


def goal_check(constraints: list, visited_packages: set, typed: list, screen_texts: set,
               last_type: Optional[dict] = None) -> list:
  """Checks the request's conditions at a completion claim. Returns one result per condition:
  {'id', 'kind', 'text', 'status' PASS | FAIL | UNKNOWN, 'evidence', 'definite'}.
  FAIL is definite only when the episode's own records contradict the condition: the named app was never in front;
  a value to enter was neither typed nor ever shown on a screen; the typed text is in the field but not at the
  requested position. Anything the records cannot show stays UNKNOWN."""
  res = []
  for c in constraints:
    r = {"id": c["id"], "kind": c["kind"], "status": "UNKNOWN", "evidence": None, "definite": False}
    if c["kind"] == "app":
      r["text"] = f"the app {c['app']} is used"
      hit = any(app_matches(p, c["app"]) for p in visited_packages)
      if hit:
        r.update(status="PASS", evidence=f"{c['app']} was in front during the task")
      else:
        r.update(status="FAIL", definite=True, evidence=f"{c['app']} was never in front during the task")
    elif c["kind"] == "literal":
      r["text"] = f"the {c['role']} \"{c['value']}\" is entered or shown"
      where = literal_seen(c["value"], c["role"], typed, screen_texts)
      if where == "typed":
        r.update(status="PASS", evidence=f"\"{c['value']}\" was typed")
      elif where == "screen":
        r.update(status="PASS", evidence=f"\"{c['value']}\" was shown on a screen")
      else:
        near = None
        for t in typed:
          if _norm_keep(t).rstrip(".!? ") and _norm_keep(t).rstrip(".!? ") == _norm_keep(c["value"]).rstrip(".!? "):
            near = t
        r.update(status="FAIL", definite=True,
                 evidence=(f"typed \"{near}\", which differs from \"{c['value']}\" in its punctuation" if near else
                           f"\"{c['value']}\" was never typed and never shown on a screen"))
    elif c["kind"] == "position":
      r["text"] = c["text"]
      lt = last_type or {}
      shown, typed_t = lt.get("shown"), lt.get("text")
      if not shown or not typed_t or not lt.get("non_empty_before"):
        r["evidence"] = "no typing into a field that already had text was checked"
      else:
        s, t = _norm(shown), _norm(typed_t)
        if t not in s:
          r["evidence"] = "the typed text is not visible in the field"
        elif (s.startswith(t[:40]) if c["where"] == "start" else s.rstrip(". ").endswith(t.rstrip(". ")[-40:])):
          r.update(status="PASS", evidence=f"the field text {'starts' if c['where'] == 'start' else 'ends'} "
                                           f"with the typed text")
        else:
          r.update(status="FAIL", definite=True,
                   evidence=f"the typed text is in the field but not at its {c['where']}")
    res.append(r)
  return res
