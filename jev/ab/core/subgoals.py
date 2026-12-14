"""v4 Feature 3 (user, 2026-12-14, Notion "v4" section 6): sub-goal status kept by the orchestrator (no model call).

The sub-goals are the numbered items of A's Plan (the full plan A writes at step 0 and whenever it rewrites the plan;
"unchanged" keeps the list). A rewritten plan is matched item by item to the old one (text similarity), so the status
of an item survives a rewording. Each item has
  goal_id, condition (the item text), status pending | attempted | verified, evidence (step and source), step.
Transitions (the orchestrator calls these):
  set_current(i, step)    B's sub-goal question: the step's Next works on item i (reopens a verified item).
  mark_attempted(step)    the step's action was executed: the current item becomes attempted.
  check_result(i, label, step)   V's sub-goal question at the next step: A -> verified, B -> a verified item is
                          reopened (a correction record), C -> unchanged.
status_lines() is the block A sees at the end of its input; the trunk is never changed.
"""
from __future__ import annotations

import difflib
import re
from typing import Optional

from jev.ab.core import prompts as P

MAX_ITEMS = 12
MATCH_RATIO = 0.75
_ITEM_RE = re.compile(r"^\s*(?:[-*]\s*)?(?:step\s*)?(\d{1,2})\s*[.):]\s+(.+?)\s*$", re.I)
_INLINE_RE = re.compile(r"(?:^|\s)(\d{1,2})[.)]\s+")


def parse_plan(text: Optional[str]) -> list:
  """Numbered items of a plan ('1. ...' per line, or '1. a 2. b' on one line). [] if none / 'unchanged'."""
  if not text:
    return []
  t = str(text).strip()
  if t.lower().rstrip(".") in ("unchanged", "none", ""):
    return []
  items = []
  for line in t.splitlines():
    m = _ITEM_RE.match(line)
    if m:
      items.append(m.group(2))
    elif items and line.strip() and not line.strip().startswith("#"):
      items[-1] += " " + line.strip()      # continuation of the previous item
  if len(items) < 2:
    parts = _INLINE_RE.split(" ".join(t.split()))
    # parts: [pre, num, text, num, text, ...]
    cand = [parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)]
    if len(cand) >= 2:
      items = cand
  out = []
  for it in items[:MAX_ITEMS]:
    s = " ".join(str(it).split()).strip()
    if s:
      out.append(s[:P.SUBGOAL_MAX_CHARS])
  return out


def _ratio(a: str, b: str) -> float:
  return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


class SubgoalTracker:
  def __init__(self):
    self.items: list[dict] = []
    self.current: Optional[int] = None
    self.corrections: list[dict] = []
    self.plan_version = 0
    self._next_id = 1

  # ---------------------------------------------------------------- plan
  def update_plan(self, plan_text: Optional[str], step: int) -> dict:
    """Re-reads A's Plan. Returns {'changed', 'n', 'kept'} (kept = items whose status carried over)."""
    new = parse_plan(plan_text)
    if not new:
      return {"changed": False, "n": len(self.items), "kept": None}
    if [x["condition"] for x in self.items] == new:
      return {"changed": False, "n": len(self.items), "kept": len(new)}
    used = set()
    out = []
    kept = 0
    for text in new:
      best, best_r = None, 0.0
      for j, old in enumerate(self.items):
        if j in used:
          continue
        r = _ratio(text, old["condition"])
        if r > best_r:
          best, best_r = j, r
      if best is not None and best_r >= MATCH_RATIO:
        used.add(best)
        o = dict(self.items[best], condition=text)
        out.append(o)
        kept += 1
      else:
        out.append({"goal_id": self._next_id, "condition": text, "status": "pending", "evidence": None,
                    "step": None, "since_plan": self.plan_version + 1})
        self._next_id += 1
    cur_id = self.items[self.current]["goal_id"] if self.current is not None and self.current < len(self.items) \
        else None
    self.items = out
    self.current = next((i for i, x in enumerate(out) if x["goal_id"] == cur_id), None)
    self.plan_version += 1
    return {"changed": True, "n": len(out), "kept": kept, "step": step}

  # ---------------------------------------------------------------- transitions
  def set_current(self, i: Optional[int], step: int) -> None:
    if i is None or not (0 <= i < len(self.items)):
      self.current = None
      return
    self.current = i
    it = self.items[i]
    if it["status"] == "verified":
      self.corrections.append({"goal_id": it["goal_id"], "step": step, "from": "verified", "to": "attempted",
                               "why": "worked on again"})

  def mark_attempted(self, step: int) -> Optional[int]:
    if self.current is None or not (0 <= self.current < len(self.items)):
      return None
    it = self.items[self.current]
    it["status"] = "attempted"
    it["step"] = step
    it["evidence"] = {"step": step, "source": "executed"}
    return it["goal_id"]

  def to_check(self) -> Optional[int]:
    """Index of the item to check at the start of a step: the most recent attempted one."""
    best, best_step = None, -1
    for i, it in enumerate(self.items):
      if it["status"] == "attempted" and (it["step"] or 0) > best_step:
        best, best_step = i, it["step"] or 0
    return best

  def check_result(self, i: int, label: str, step: int, probs=None) -> str:
    it = self.items[i]
    before = it["status"]
    if label == "A":
      it["status"] = "verified"
      it["step"] = step
      it["evidence"] = {"step": step, "source": "V", "probs": probs}
    elif label == "B" and before == "verified":
      it["status"] = "attempted"
      self.corrections.append({"goal_id": it["goal_id"], "step": step, "from": "verified", "to": "attempted",
                               "why": "V: not achieved"})
    return it["status"]

  # ---------------------------------------------------------------- views
  def status_lines(self) -> list:
    out = []
    for n, it in enumerate(self.items, 1):
      st = P.SUBGOAL_STATUS_TEXT[it["status"]].format(step=(it["step"] or 0) + 1)
      out.append(f"{n}. {it['condition']}: {st}")
    return out

  def bodies(self) -> list:
    return [it["condition"] for it in self.items]

  def to_dict(self) -> dict:
    return {"items": [dict(x) for x in self.items], "current": self.current, "plan_version": self.plan_version,
            "corrections": list(self.corrections)}
