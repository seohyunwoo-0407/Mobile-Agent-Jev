"""v6 stage 1 (Notion "v6", 2026-12-17): what an executed action did, confirmed progress, and cycles.

No device and no model call here: the agent (orchestrator.agent_v6) gives the screens and the executed actions.

Three things are kept apart: whether the action was executed, what changed on the screen, and whether the request
progressed. The tracker replaces progress.ProgressTracker when --transition-policy is v6 (same query methods) and runs
next to it when it is shadow.

  snapshot   every observation gets a snapshot_id; a candidate is named by (snapshot_id, uid). An action is sent only
             for the newest snapshot, once per attempt_id. A hard-to-undo tap is checked on a fresh read first
             (recheck_target).
  outcome    TARGET_STALE | NOT_EXECUTED | EXECUTED_CONFIRMED | EXECUTED_NO_EFFECT | EXECUTED_AMBIGUOUS, with the
             evidence; effect_mismatch is a separate field (wrong app, other text in the field, another item removed).
  subject    the item a flow is about: the element tapped where the flow started (a list row), kept through the menus
             and dialogs after it. It is part of the action's identity (target_key), so CONFIRM for item Y is not the
             same action as CONFIRM for item X although the dialog looks the same.
  progress   a ledger of confirmed facts: an item gone from its list, a text entered, an entered text listed, an answer
             given. A new fact starts a new epoch; cycles and re-send checks look at the current epoch only.
  cycle      2 or 3 executed transitions, each starting where the last one ended, that come back to their first screen
             with no confirmed progress. What is not offered again (evidence: checks/ab/v6/replay, 7 recorded runs):
               A -x-> B -back / close-> A            x on A, after the first round
               A -x-> B -y-> C -back / close-> A     y on B after the first round (the menu B may hold other items:
                                                     opening it again is not a repeat); x on A after the second
               any other closing action (scroll up / down, OK, ...)   x on A after the second round
             A change in place (same elements, other text: a counter) is not a transition and never a cycle.
  no effect  the same action on the same target and screen is not offered after two certain no-effects; a swipe that
             cannot scroll, a refused type and a hard-to-undo action after one.
  re-send    a delete / send whose effect could not be confirmed is not sent again for the same subject and screen.
"""
from __future__ import annotations

import re
from typing import Optional

from jev.ab.core import progress as progress_lib

TRANSITIONS_VERSION = "ab-v6-transitions-1"
POLICIES = ("v5", "shadow", "v6")

TARGET_STALE = "TARGET_STALE"
NOT_EXECUTED = "NOT_EXECUTED"
CONFIRMED = "EXECUTED_CONFIRMED"
NO_EFFECT = "EXECUTED_NO_EFFECT"
AMBIGUOUS = "EXECUTED_AMBIGUOUS"

CYCLE_MAX = 3
NO_EFFECT_LIMIT = 2
SUBJECT_MAX_AGE = 6            # executed actions after which an open flow's subject is dropped
GEOM_TOL = 16                  # px: same column / same size of list rows
LISTED_MIN_CHARS = 3
ROW_MIN_WIDTH = 0.6            # of the screen: rows of a list are wider than the entries of a menu
SWIPES = ("swipe_up", "swipe_down", "swipe_left", "swipe_right")
TAPS = ("click", "long_press")
CLOSING = ("back", "home", "open_app")
# refusals that say something about the screen or the target (the same action stays refused there)
STANDING_REFUSALS = ("no_scroll_region", "cannot_scroll", "no_text_field", "held")
_NEG_WORDS = {"cancel", "close", "dismiss", "back"}
_NEG_PHRASES = {"no", "not now", "no thanks", "navigate up", "keep", "keep editing", "later"}

REFUSED_TEXT = dict(progress_lib.REFUSED_TEXT, **{
    "blocked_by_progress": "the same action on this screen made no progress before",
    "target_stale": "the screen changed before it could be made",
    "risky_resend": "it was already sent once for the same item; check whether it took effect first",
    "held": "the check before a hard-to-undo action found that the target may be wrong",
    "held_mismatch": "the action before it changed something else than intended; check the screen first",
    "no_text_field": "this screen has no text field to type into",
})


def is_negative(label: Optional[str]) -> bool:
  """A tap that leaves a dialog or a screen without doing its action (Cancel, Close, Navigate up)."""
  toks = re.findall(r"[a-z]+", str(label or "").lower())
  if not toks or len(toks) > 3:
    return False
  return bool(_NEG_WORDS & set(toks)) or " ".join(toks) in _NEG_PHRASES


# ------------------------------------------------------------------ screens
def _g(bbox) -> tuple:
  return tuple(int(v) // 8 for v in bbox)


def app_candidates(sc) -> list:
  return [c for c in (getattr(sc, "candidates", None) or []) if getattr(c, "window_kind", None) != "ime"]


def frame(sc) -> list:
  """The screen's elements without their state: equal frames = the same screen with other text / state on it."""
  return sorted((c.etype, "" if c.editable else c.label, _g(c.bbox)) for c in app_candidates(sc))


def _same_shape(a, b) -> bool:
  """Same column (left and right edge) or same size: rows of one list / cells of one grid."""
  t = GEOM_TOL
  col = abs(a[0] - b[0]) <= t and abs(a[2] - b[2]) <= t
  size = abs((a[2] - a[0]) - (b[2] - b[0])) <= t and abs((a[3] - a[1]) - (b[3] - b[1])) <= t
  return col or size


def siblings(sc, etype: str, bbox) -> list:
  """The rows of the list an element belongs to (same type and shape), in screen order."""
  return [c for c in app_candidates(sc) if c.etype == etype and _same_shape(c.bbox, bbox)]


def same_row(a: str, b: str) -> bool:
  """Equal labels, or one is the other plus more words (a file row that later also shows its date)."""
  if a == b:
    return True
  s, l = (a, b) if len(a) < len(b) else (b, a)
  return len(s) >= 4 and l.startswith(s) and l[len(s)] in " |,\n"


def align_rows(before: list, after: list) -> list:
  """`after` with each row written as the row of `before` it is (labels may have got more words)."""
  left, out = list(before), []
  for lab in after:
    m = lab if lab in left else next((b for b in left if same_row(b, lab)), None)
    if m is not None:
      left.remove(m)
    out.append(lab if m is None else m)
  return out


def _subsequence(a: list, b: list) -> bool:
  it = iter(b)
  return all(x in it for x in a)


def _run_in(a: list, b: list) -> bool:
  """a is a run of neighbours in b."""
  return any(b[k:k + len(a)] == a for k in range(len(b) - len(a) + 1))


def list_change(before: list, i: int, after: list) -> tuple:
  """What happened to row i of the list `before` (labels), given the rows now shown (nobody scrolled in between).
  ('unchanged' | 'removed' | 'other_removed' | 'present' | 'not_visible', other label or None). A row that is merely
  out of sight, or that has a twin with the same label, is not_visible: 'removed' needs the rows around it in their old
  order without it."""
  after = align_rows(before, after)
  if after == before:
    return "unchanged", None
  x = before[i]
  if i > 0 and after and before[0] not in after and after[0] not in before:
    before, i, after = before[1:], i - 1, after[1:]   # a toolbar row that shows another mode
  def gone(j):
    rest = before[:j] + before[j + 1:]
    if after.count(before[j]) >= before.count(before[j]):
      return False                                    # as many rows with this label as before
    if not rest:
      return not after
    if rest == after[:len(rest)]:
      return True
    last = len(before) - 1
    if j < last and len(rest) >= 3 and rest[:-1] == after[:len(rest) - 1]:
      return True                                     # the lowest row was cut off at the edge: its label may differ
    return j < last and len(rest) >= 2 and _run_in(rest, after)     # the list moved down to fill its end
  if gone(i):
    return "removed", None
  twin = before.count(x) > 1
  for j, lab in enumerate(before):
    if j != i and lab != x and lab not in after and x in after and gone(j):
      return "other_removed", lab
  if x in after:
    return ("not_visible" if twin else "present"), None
  if after and before and after[0] == before[0] and _subsequence(after, before):
    return "removed", None                            # several rows went, the subject among them
  prev = before[i - 1] if i > 0 else None
  nxt = before[i + 1] if i + 1 < len(before) else None
  if prev is not None and nxt is not None and prev in after and nxt in after \
      and after.index(nxt) == after.index(prev) + 1:
    return "removed", None
  return "not_visible", None


# ------------------------------------------------------------------ snapshots
class Snapshots:
  """Ids of the observations of an episode. Only the newest one may be acted on."""

  def __init__(self):
    self.n = 0
    self.current: Optional[str] = None
    self._uids: set = set()

  def observe(self, sc) -> str:
    self.n += 1
    self.current = f"o{self.n}"
    self._uids = {c.uid for c in (getattr(sc, "candidates", None) or [])}
    return self.current

  def check(self, snapshot_id: Optional[str], uid: Optional[str]) -> Optional[str]:
    """None if (snapshot_id, uid) names an element of the newest observation, else why not."""
    if snapshot_id != self.current:
      return "old_snapshot"
    if uid is not None and uid not in self._uids:
      return "unknown_candidate"
    return None


def recheck_target(target, sc_old, sc_new) -> dict:
  """A hard-to-undo target on a fresh read of the screen: {'status': 'same' | 'moved' | 'stale', 'target', 'reason'}.
  moved: exactly one element with the same type, label and context, and the screen around it is the same one."""
  out = {"status": "stale", "target": None, "reason": None}
  if sc_old.top_package != sc_new.top_package:
    out["reason"] = "other_app"
    return out
  if bool(getattr(sc_new, "popup_modal", False)) and not bool(getattr(sc_old, "popup_modal", False)):
    out["reason"] = "popup"
    return out
  old = {(c.etype, c.label) for c in app_candidates(sc_old) if c.label}
  new = {(c.etype, c.label) for c in app_candidates(sc_new) if c.label}
  if old and len(old & new) < 0.5 * len(old | new):
    out["reason"] = "other_screen"
    return out
  if target is None:                         # a place, not an element (operator): the same screen must be shown
    if frame(sc_old) != frame(sc_new):
      out["reason"] = "screen_changed"
      return out
    return {"status": "same", "target": None, "reason": None}
  ident = (target.etype, target.label, target.context)
  hits = [c for c in app_candidates(sc_new) if (c.etype, c.label, c.context) == ident]
  same = next((c for c in hits if _g(c.bbox) == _g(target.bbox)), None)
  if same is not None:
    return {"status": "same", "target": same, "reason": None}
  if len(hits) == 1:
    return {"status": "moved", "target": hits[0], "reason": "moved"}
  out["reason"] = "gone" if not hits else "ambiguous"
  return out


# ------------------------------------------------------------------ the tracker
class TransitionTracker:
  """Per-episode record of the executed actions (same query methods as progress.ProgressTracker)."""

  def __init__(self):
    self.entries: list[dict] = []
    self.seen: set = set()
    self.snapshots = Snapshots()
    self.facts: list[dict] = []         # the progress ledger
    self._fact_keys: set = set()
    self.epoch = 0
    self.subject: Optional[dict] = None
    self.cycles: list[dict] = []
    self.suppressed: list[dict] = []    # {'sig', 'key', 'subject', 'epoch', 'why', 'desc'}
    self._typed: list[str] = []
    self._shown: set = set()            # labels shown before the last typing (entered-text-listed check)
    self._sent: set = set()             # attempt ids already given to the device

  # -------------------------------------------------------------- attempts
  def begin_attempt(self, step: int, snapshot_id: Optional[str], key: str, target=None) -> dict:
    """Before the action is sent: the record of the attempt (one attempt is sent at most once)."""
    n = sum(1 for e in self.entries if e["step"] == step)
    return {"attempt_id": f"s{step}.{n}", "snapshot_id": snapshot_id,
            "candidate_id": getattr(target, "uid", None), "action_key": key, "target_key": self.target_key(key),
            "subject": self.subject_label(), "sent": False}

  def send_once(self, attempt: dict) -> bool:
    if attempt["attempt_id"] in self._sent:
      return False
    self._sent.add(attempt["attempt_id"])
    attempt["sent"] = True
    return True

  # -------------------------------------------------------------- identity
  def subject_label(self) -> Optional[str]:
    return self.subject["label"] if self.subject is not None else None

  def _subject_id(self) -> Optional[str]:
    return self.subject["id"] if self.subject is not None else None

  def target_key(self, key: str) -> str:
    s = self._subject_id()
    return f"{key}|for:{s}" if s else key

  def is_commit(self, q1: str, label: Optional[str]) -> bool:
    """A tap that would carry out the delete / send armed before it (the OK of its dialog)."""
    return bool(q1 in TAPS and self.subject is not None and self.subject.get("armed") and not is_negative(label))

  # -------------------------------------------------------------- recording
  def add(self, step: int, sig_before: str, key: str, q1: str, desc: str, executed: bool,
          refused: Optional[str] = None, post_action: Optional[str] = None, *, sc=None, target=None,
          argument: Optional[str] = None, risky: Optional[str] = None, error: Optional[str] = None,
          attempt: Optional[dict] = None) -> dict:
    """One decided action (executed or refused). risky: the matched word of a hard-to-undo target."""
    self.seen.add(sig_before)
    negative = q1 in TAPS and is_negative(getattr(target, "label", None))
    e = {"step": step, "sig_before": sig_before, "key": key, "q1": q1, "desc": desc, "executed": bool(executed),
         "refused": refused, "post_action": post_action, "sig_after": None, "unchanged": None, "count": None,
         "new_screen": None, "no_progress": None,
         "target_key": self.target_key(key), "subject": self._subject_id(), "subject_label": self.subject_label(),
         "attempt_id": (attempt or {}).get("attempt_id"), "error": error, "risky": risky, "negative": negative,
         "commit": bool((executed or error) and self.is_commit(q1, getattr(target, "label", None))),
         "checkable": bool(getattr(target, "checkable", False)), "argument": argument,
         "outcome": None, "evidence": None, "effect_mismatch": None, "in_place": None, "epoch": self.epoch,
         "progress_before": len(self.facts), "progress_after": None, "cycle": None, "_sc": sc, "_target": target}
    self.entries.append(e)
    return e

  def pending(self) -> Optional[dict]:
    e = self.entries[-1] if self.entries else None
    return e if e is not None and e.get("sig_after") is None else None

  def preview(self, sig: str, sc, ev: Optional[dict]) -> tuple:
    """The outcome the last action would get on this observation: (outcome, needs a second look). Changes nothing.
    A second look is worth its time only when a delete / send or a failed delivery cannot be confirmed."""
    e = self.pending()
    if e is None:
      return None, False
    out, _, _, _ = classify(e, ev, sig, sc)
    if e["commit"] or (e["risky"] and e["executed"] and out != NO_EFFECT):
      st = self._flow_state(e, sc)
      if st[0] in ("removed",) or (out == CONFIRMED and not e["commit"]):
        return CONFIRMED, False
      if self._listed_now(sc) is not None:
        return CONFIRMED, False
      return AMBIGUOUS, True
    return out, bool(out == AMBIGUOUS and e.get("error"))

  def observe(self, sig: str, sc=None, ev: Optional[dict] = None) -> Optional[dict]:
    """Start of a step: closes the last action with the screen now shown. Returns its entry (or None)."""
    new_screen = sig not in self.seen
    self.seen.add(sig)
    e = self.pending()
    if e is None:
      self._see(sc)
      return None
    e["sig_after"] = sig
    e["unchanged"] = sig == e["sig_before"]
    e["new_screen"] = new_screen
    e["outcome"], e["evidence"], e["effect_mismatch"], e["in_place"] = classify(e, ev, sig, sc)
    self._update_progress(e, sc)
    self._update_subject(e, sc)
    e["progress_after"] = len(self.facts)
    if e["progress_after"] > e["progress_before"]:
      self.epoch += 1
    quiet = e["q1"] in progress_lib.QUIET_TYPES
    if e["unchanged"] or quiet:
      e["count"] = sum(1 for x in self.entries if x["sig_before"] == e["sig_before"]
                       and x["target_key"] == e["target_key"] and x.get("sig_after") is not None
                       and (x["unchanged"] or quiet))
    else:
      e["count"] = 1 + self._rounds(e["sig_before"], e["target_key"], e["epoch"])
    if e["executed"] and not e["unchanged"]:
      self._find_cycle(e)
    e["no_progress"] = bool((e["unchanged"] and not quiet) or e["count"] >= 2 or e.get("refused"))
    e["_sc"] = e["_target"] = None
    self._see(sc)
    return e

  # -------------------------------------------------------------- progress facts
  def _fact(self, kind: str, key, text: str, step: int) -> bool:
    k = (kind, key)
    if k in self._fact_keys:
      return False
    self._fact_keys.add(k)
    self.facts.append({"kind": kind, "text": text, "step": step})
    return True

  def _listed_now(self, sc) -> Optional[str]:
    """An entered text that is now shown by an element that is not a text field and was not shown before."""
    for t in self._typed:
      n = " ".join(str(t).split()).lower()
      if len(n) < LISTED_MIN_CHARS or ("entered_text_listed", n) in self._fact_keys:
        continue
      for c in app_candidates(sc):
        if not c.editable and c.label and n in " ".join(c.label.split()).lower() and c.label not in self._shown:
          return t
    return None

  def _see(self, sc):
    if sc is None:
      return
    for c in app_candidates(sc):
      if c.label and not c.editable and len(self._shown) < 4000:
        self._shown.add(c.label)

  def _update_progress(self, e: dict, sc):
    if not e["executed"]:
      return
    s = e["step"]
    if e["q1"] == "type" and e["argument"]:
      if e["outcome"] == CONFIRMED:
        self._fact("text_entered", (e["key"],), f"entered \"{str(e['argument'])[:80]}\"", s)
      if e["argument"] not in self._typed:
        self._typed.append(e["argument"])
      return
    if e["q1"] == "answer" and e["argument"]:
      self._fact("answer_given", e["argument"], f"answered \"{str(e['argument'])[:80]}\"", s)
      return
    if sc is not None:
      t = self._listed_now(sc)
      if t is not None:
        self._fact("entered_text_listed", " ".join(str(t).split()).lower(), f"\"{str(t)[:80]}\" is now listed", s)
        e["evidence"] = "entered_text_listed"
        e["outcome"] = CONFIRMED

  # -------------------------------------------------------------- the subject of a flow
  def _flow_state(self, e: dict, sc) -> tuple:
    """The subject's list on the screen now shown: (list_change state, other label), or ('not_shown', None)."""
    sb = self.subject
    if sb is None and e.get("risky") and e.get("_target") is not None and e.get("_sc") is not None:
      sb = self._new_subject(e)              # a delete icon on the row itself: its own flow
    if sb is None or sc is None or sc.top_package != sb["pkg"]:
      return "not_shown", None
    rows = [c.label for c in siblings(sc, sb["etype"], sb["bbox"])]
    now = {(c.etype, c.label) for c in app_candidates(sc) if c.label}
    static = sb["static"]
    near = any(same_row(l, r) for k, l in enumerate(sb["rows"]) if k != sb["i"] and l for r in rows if r)
    if not near and not (static and len(static & now) >= 0.5 * len(static)):
      return "not_shown", None
    return list_change(sb["rows"], sb["i"], rows)

  @staticmethod
  def _is_row(e: dict, sb: dict) -> bool:
    """The tap picked an item of a list (and not an entry of a menu over it): the flow is now about that item."""
    t, sc = e["_target"], e["_sc"]
    if not t.label or t.etype != "Item":
      return False
    if t.etype == sb["etype"] and _same_shape(t.bbox, sb["bbox"]) and any(same_row(t.label, r) for r in sb["rows"]):
      return True
    if len(siblings(sc, t.etype, t.bbox)) < 2:
      return False
    wide = (t.bbox[2] - t.bbox[0]) >= ROW_MIN_WIDTH * max((c.bbox[2] for c in app_candidates(sc)), default=1)
    # a grid cell is narrow: it shows several texts (name | size | date), or it is the same item under a longer label
    return wide or " | " in t.label or same_row(t.label, sb["label"])

  def _new_subject(self, e: dict) -> Optional[dict]:
    t, sc = e["_target"], e["_sc"]
    if t is None or sc is None or not t.label:
      return None
    sibs = siblings(sc, t.etype, t.bbox)
    uids = [c.uid for c in sibs]
    if t.uid not in uids:
      return None
    i = uids.index(t.uid)
    inst = sum(1 for c in sibs[:i] if c.label == t.label)
    sib_set = set(uids)
    return {"id": f"{t.etype}|{t.label}|{inst}", "label": t.label, "etype": t.etype, "bbox": tuple(t.bbox),
            "rows": [c.label for c in sibs], "i": i, "pkg": sc.top_package, "sig": e["sig_before"],
            "static": {(c.etype, c.label) for c in app_candidates(sc) if c.label and c.uid not in sib_set},
            "armed": False, "risk": None, "age": 0}

  def _update_subject(self, e: dict, sc):
    """Opens, keeps or closes the flow's subject after action e, and judges a delete / send by its list."""
    if not e["executed"] and not (e["error"] and (e["commit"] or e["risky"])):
      return                                 # a delete / send whose delivery failed may still have been made
    sb = self.subject
    if e["q1"] in ("open_app", "home"):
      self.subject = None
      return
    tap = e["q1"] in TAPS
    t = e["_target"]
    opened = False
    if tap and t is not None and not e["unchanged"] and not e["negative"]:
      if sb is None or (not sb["armed"] and not e["risky"] and self._is_row(e, sb)):
        sb = self.subject = self._new_subject(e)
        opened = True
    if sb is None:
      if e["commit"]:
        self._unconfirmed(e)
      return
    if not opened and not e["unchanged"]:
      sb["age"] += 1
    if tap and e["risky"] and not e["unchanged"]:
      sb["armed"], sb["risk"] = True, e["risky"]
    elif e["q1"] == "back" or e["negative"]:
      sb["armed"] = False
    judge = (e["commit"] or (e["risky"] and not e["unchanged"])) and e["outcome"] != NO_EFFECT
    state, other = self._flow_state(e, sc) if (judge or not opened) else ("not_shown", None)
    if e["q1"] in SWIPES and state != "unchanged":
      state = "not_shown"                    # a scrolled list shows other rows: no evidence either way
    if judge and state == "removed":
      n = sum(1 for k in self._fact_keys if k[0] == "item_removed" and k[1][0] == sb["id"])
      self._fact("item_removed", (sb["id"], n), f"\"{sb['label'][:80]}\" is no longer in its list", e["step"])
      e["outcome"], e["evidence"] = CONFIRMED, "item_removed"
      self.subject = None
      return
    if judge and state == "other_removed":
      e["outcome"], e["effect_mismatch"] = AMBIGUOUS, "other_item"
      e["evidence"] = f"\"{str(other)[:80]}\" is no longer in the list and \"{sb['label'][:80]}\" still is"
      self.subject = None
      return
    if e["commit"] and state in ("unchanged", "present"):
      self._unconfirmed(e, "still_listed")
      self._close_resend(e)
      self.subject = None
      return
    if e["commit"]:
      self._unconfirmed(e)
      self._close_resend(e)
      self.subject = None
      return
    if e["risky"] and e["outcome"] == AMBIGUOUS:
      self._close_resend(e)                  # a delete tap whose effect cannot be told
    if not judge and state == "removed" and not e["negative"] and tap:
      self._fact("item_changed", (sb["id"], e["step"]), f"\"{sb['label'][:80]}\" is no longer listed as it was",
                 e["step"])
      self.subject = None
      return
    if e["sig_after"] == sb["sig"] and not opened or sb["age"] >= SUBJECT_MAX_AGE:
      self.subject = None

  @staticmethod
  def _unconfirmed(e: dict, why: str = "effect_not_seen"):
    if e["evidence"] != "entered_text_listed":
      e["outcome"], e["evidence"] = AMBIGUOUS, why

  def _close_resend(self, e: dict):
    if e["outcome"] != CONFIRMED:
      e["resend_blocked"] = True

  # -------------------------------------------------------------- cycles
  def _rounds(self, sig: str, tkey: str, epoch: int) -> int:
    """No-progress rounds charged to this action on this screen."""
    return sum(1 for c in self.cycles if c["charged"] == (sig, tkey) and c["epoch"] == epoch)

  def _find_cycle(self, last: dict):
    chain = []
    for e in reversed(self.entries):
      if e.get("sig_after") is None or not e["executed"] or e["unchanged"]:
        continue                                        # did not leave its screen
      if e["epoch"] != last["epoch"] or e["progress_after"] != e["progress_before"]:
        return                                          # confirmed progress in between
      if e["in_place"] and not e["checkable"]:
        return                                          # other text on the same screen: not a transition
      if chain and e["sig_after"] != chain[0]["sig_before"]:
        return                                          # not linked
      chain.insert(0, e)
      if e["sig_before"] == last["sig_after"]:
        break
      if len(chain) >= CYCLE_MAX:
        return
    if len(chain) < 2 or chain[0]["sig_before"] != last["sig_after"]:
      return
    first = chain[0]
    closing = first["q1"] not in SWIPES and (last["q1"] in CLOSING or last["negative"])
    start = (first["sig_before"], first["target_key"])
    n_start = 1 + sum(1 for c in self.cycles if c["start"] == start and c["epoch"] == last["epoch"])
    charged = chain[1] if (closing and len(chain) == 3) else first
    drop = [charged] if closing else []
    if n_start >= 2 and first not in drop:
      drop.append(first)
    cyc = {"step": last["step"], "steps": [e["step"] for e in chain], "length": len(chain), "start": start,
           "charged": (charged["sig_before"], charged["target_key"]), "epoch": last["epoch"], "closing": closing,
           "round": n_start, "suppressed": []}
    self.cycles.append(cyc)
    for d in drop:
      if d["q1"] in ("open_app", "answer", "back"):
        continue                                        # a way out, or not a screen element
      self.suppressed.append({"sig": d["sig_before"], "key": d["key"], "subject": d["subject"],
                              "epoch": last["epoch"], "why": "cycle", "desc": d["desc"], "step": last["step"]})
      cyc["suppressed"].append(d["desc"])
    last["cycle"] = cyc

  # -------------------------------------------------------------- queries (ProgressTracker interface)
  def last_closed(self) -> Optional[dict]:
    if self.entries and self.entries[-1].get("sig_after") is not None:
      return self.entries[-1]
    return None

  def blocked_why(self, sig: str) -> dict:
    """{action key: why} not to be chosen on screen `sig` for the current subject."""
    out = {}
    sid = self._subject_id()
    n = {}
    run = set()                                         # the screen has not changed since these
    for e in reversed(self.entries):
      if e.get("sig_after") is None:
        continue
      if e["sig_before"] != sig or not e["unchanged"]:
        break
      run.add(id(e))
    for e in self.entries:
      if e["sig_before"] != sig or e.get("sig_after") is None or (e["subject"] != sid and id(e) not in run):
        continue
      k = e["key"]
      if e.get("refused") in STANDING_REFUSALS:
        out[k] = "refused"
      elif e["executed"] and e.get("post_action") == "shade_closed":
        out[k] = "no_effect"
      elif e.get("resend_blocked") and e["epoch"] == self.epoch:
        out[k] = "risky_resend"
      elif e["executed"] and e["outcome"] == NO_EFFECT:
        n[k] = n.get(k, 0) + 1
        limit = 1 if (e["risky"] or e["commit"] or e["q1"] in SWIPES) else NO_EFFECT_LIMIT
        if n[k] >= limit:
          out[k] = "risky_resend" if (e["risky"] or e["commit"]) else "no_effect"
    for s in self.suppressed:
      if s["sig"] == sig and s["subject"] == sid and s["epoch"] == self.epoch:
        out.setdefault(s["key"], "cycle")
    return out

  def blocked(self, sig: str) -> set:
    return set(self.blocked_why(sig))

  def repeated_type(self, n: int = 3) -> Optional[str]:
    last = [e for e in self.entries if e.get("sig_after") is not None][-n:]
    if len(last) < n or len({e["target_key"] for e in last}) != 1:
      return None
    if any(e.get("new_screen") or e["progress_after"] != e["progress_before"] for e in last):
      return None
    if all(e["in_place"] for e in last):
      return None
    return last[-1]["q1"]

  def stuck_run(self) -> int:
    k = 0
    for e in reversed(self.entries):
      if e.get("sig_after") is None:
        continue
      if not e.get("no_progress"):
        break
      k += 1
    return k

  def note_lines(self) -> list:
    """Lines for A about the previous action (empty if there is nothing to report)."""
    e = self.last_closed()
    if e is None:
      return []
    d = e["desc"]
    out = []
    if e.get("post_action") == "shade_closed":
      out.append(f"The previous action ({d}) did not scroll the screen: it does not scroll that way.")
    elif e.get("refused"):
      out.append(f"The previous action ({d}) was not made: {REFUSED_TEXT.get(e['refused'], e['refused'])}.")
    elif e["q1"] in progress_lib.QUIET_TYPES:
      if e["count"] >= 2:
        out.append(f"The previous action ({d}) has now been done {_times(e['count'])} on this screen.")
    elif e["unchanged"]:
      line = f"The previous action ({d}) did not change the screen."
      if e["count"] >= 2:
        line += f" It has now been done {_times(e['count'])} on this screen without any change."
      out.append(line)
    elif e.get("resend_blocked") and e["evidence"] == "still_listed":
      out.append(f"The previous action ({d}) was sent for \"{str(e['subject_label'])[:80]}\", but the list still shows "
                 "it. The list may not be up to date: check it before trying again.")
    else:
      if e["count"] >= 2:
        out.append(f"The previous action ({d}) has now been done {_times(e['count'])} on that screen, and it led back "
                   "to screens seen before: no progress.")
      cyc = e.get("cycle")
      if cyc and cyc["suppressed"]:
        out.append(f"The last {cyc['length']} actions led back to this same screen without progress. "
                   f"Do not repeat {' or '.join(cyc['suppressed'])}.")
    return out

  # -------------------------------------------------------------- record
  def closed_record(self, e: Optional[dict]) -> Optional[dict]:
    if e is None:
      return None
    return {k: e.get(k) for k in ("step", "attempt_id", "sig_before", "key", "target_key", "subject_label", "sig_after",
                                  "executed", "refused", "outcome", "evidence", "effect_mismatch", "in_place", "commit",
                                  "risky", "count", "no_progress", "progress_before", "progress_after", "cycle",
                                  "resend_blocked")}


def _times(n: int) -> str:
  return {1: "once", 2: "twice"}.get(n, f"{n} times")


# ------------------------------------------------------------------ outcome of one action
def classify(e: dict, ev: Optional[dict], sig_after: str, sc_after) -> tuple:
  """(outcome, evidence, effect_mismatch, in_place) of entry e, from F1's execution check `ev` (checks.exec_verify)
  and the two screens. A change that cannot be linked to the action is AMBIGUOUS, never a success."""
  if e.get("refused") == "target_stale":
    return TARGET_STALE, "target_stale", None, False
  if not e["executed"]:
    if e.get("error"):
      return AMBIGUOUS, "delivery_error", None, False
    return NOT_EXECUTED, e.get("refused") or "not_sent", None, False
  ev = ev or {}
  q1 = e["q1"]
  fail = ev.get("status") == "FAIL" and ev.get("definite")
  mismatch = None
  if fail and ev.get("check") == "app":
    mismatch = "wrong_app"
  elif fail and ev.get("check") == "type":
    mismatch = "field_text"
  if q1 in progress_lib.QUIET_TYPES:
    return CONFIRMED, "answer_set", None, False
  if e.get("post_action") == "shade_closed":
    return NO_EFFECT, "shade_closed", None, False
  if sig_after == e["sig_before"]:
    return NO_EFFECT, "screen_unchanged", mismatch, False
  if mismatch:
    return AMBIGUOUS, "effect_mismatch", mismatch, False
  in_place = False
  if e.get("_sc") is not None and sc_after is not None:
    in_place = e["_sc"].top_package == sc_after.top_package and frame(e["_sc"]) == frame(sc_after)
  if q1 in ("type", "open_app", "home"):
    ok = ev.get("status") == "PASS"
    return (CONFIRMED if ok else AMBIGUOUS), f"{ev.get('check') or q1}_{'seen' if ok else 'not_seen'}", None, False
  if q1 in TAPS and ev.get("check") == "toggle" and ev.get("status") == "PASS":
    return CONFIRMED, "target_state", None, in_place
  if in_place:
    return AMBIGUOUS, "in_place_change", None, True
  return CONFIRMED, "screen_changed", None, False
