"""v5 (user, 2026-12-14, brief "v5" section 5.3/5.4): parsers of the recovery call's output.

mode 'reasoning': '### Recovery Analysis ###' (kept in the call record only) then the planner's five sections in the
long order (Observation, Status, Next, Argument, Plan), parsed with parse_a.
mode 'manager': the S0 Manager's sections '### Thought ###', '### Historical Operations ###', '### Plan ###'. Status
is done when the plan says Finished (as S0's agent loop does), Next is the plan's first item, Observation is the
thought; Argument: a quoted text in Next for a type / answer item, else none (the agent asks for it, as for A).
"""
from __future__ import annotations

import re

from jev.ab.core.parse_a import parse_a
from jev.ab.core.prompts import A_FIELD_ORDER_LONG

RECOVERY_PARSER_VERSION = "ab-v5-recovery-parse-1"

_RA_RE = re.compile(r"^\s*(?:#{1,6}\s*|\*\*\s*)?recovery\s+analysis\s*:?\s*(?:#+|\*\*)?\s*:?\s*(.*)$", re.IGNORECASE)
_FIELD_RE = re.compile(r"^\s*(?:#{1,6}\s*|\*\*\s*)?(observation|status|next|argument|plan|then)\s*:?\s*(?:#+|\*\*)?\s*"
                       r":?\s*(.*)$", re.IGNORECASE)
_MGR_RE = re.compile(r"^\s*(?:#{1,6}\s*|\*\*\s*)?(thought|historical operations|plan|important notes)\s*:?\s*"
                     r"(?:#+|\*\*)?\s*:?\s*(.*)$", re.IGNORECASE)
_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*(.+)$")
_QUOTED_RE = re.compile(r"[\"“'‘]([^\"”'’]{1,200})[\"”'’]")
_TEXT_ACT_RE = re.compile(r"^\s*(?:type|input|enter|write|answer|reply|respond)\b", re.IGNORECASE)


def _empty(mode: str, text: str, error: str) -> dict:
  return {"ok": False, "mode": mode, "error": error, "analysis": None, "thought": None, "history": None,
          "observation": None, "status": "continue", "next": None, "argument": None, "plan": None,
          "finished": False, "parse_errors": [error], "raw_len": len(text or "")}


def parse_reasoning(text: str) -> dict:
  lines = (text or "").splitlines()
  start = None
  analysis = []
  for i, ln in enumerate(lines):
    m = _RA_RE.match(ln)
    if m:
      start = i
      if m.group(1).strip():
        analysis.append(m.group(1).strip())
      break
  rest_from = 0
  errors = []
  if start is None:
    errors.append("missing:recovery_analysis")
  else:
    j = start + 1
    while j < len(lines) and not _FIELD_RE.match(lines[j]):
      if lines[j].strip():
        analysis.append(lines[j].strip())
      j += 1
    rest_from = j
  rest = "\n".join(lines[rest_from:])
  if not rest.strip():
    out = _empty("reasoning", text, "no_fields")
    out["analysis"] = " ".join(analysis) or None
    return out
  f = parse_a(rest, truncated=False, order_fields=A_FIELD_ORDER_LONG)
  errors += list(f.parse_errors)
  ok = bool(f.next and f.next.strip()) or f.status in ("done", "infeasible")
  return {"ok": ok, "mode": "reasoning", "error": None if ok else "no_next", "analysis": " ".join(analysis) or None,
          "thought": None, "history": None, "observation": f.observation, "status": f.status,
          "next": f.next, "argument": f.argument, "plan": f.plan, "finished": f.status == "done",
          "parse_errors": errors, "raw_len": len(text or "")}


def _sections(text: str) -> dict:
  out: dict = {}
  cur = None
  for ln in (text or "").splitlines():
    m = _MGR_RE.match(ln)
    if m:
      cur = m.group(1).lower()
      out.setdefault(cur, [])
      if m.group(2).strip():
        out[cur].append(m.group(2).strip())
      continue
    if cur is not None and ln.strip():
      out[cur].append(ln.rstrip())
  return {k: "\n".join(v).strip() for k, v in out.items()}


def parse_manager(text: str) -> dict:
  sec = _sections(text)
  plan = sec.get("plan")
  if not plan:
    out = _empty("manager", text, "missing:plan")
    out["thought"] = sec.get("thought")
    return out
  finished = "finished" in plan.lower()
  items = []
  for ln in plan.splitlines():
    m = _ITEM_RE.match(ln)
    if m:
      items.append(m.group(1).strip())
    elif ln.strip() and not items:
      items.append(ln.strip())
  first = items[0] if items else None
  if finished and first and first.lower().strip(" .") == "finished":
    first = None
  arg = None
  if first and _TEXT_ACT_RE.match(first):
    m = _QUOTED_RE.search(first)
    if m:
      arg = m.group(1).strip() or None
  thought = sec.get("thought")
  ok = bool(first) or finished
  return {"ok": ok, "mode": "manager", "error": None if ok else "no_next", "analysis": None, "thought": thought,
          "history": sec.get("historical operations"), "observation": thought, "status": "done" if finished
          and not first else "continue", "next": first, "argument": arg, "plan": plan, "finished": finished,
          "parse_errors": [] if ok else ["no_next"], "raw_len": len(text or "")}


def parse_recovery(text: str, mode: str) -> dict:
  if mode == "reasoning":
    return parse_reasoning(text)
  if mode == "manager":
    return parse_manager(text)
  raise ValueError(f"unknown recovery mode {mode!r}")
