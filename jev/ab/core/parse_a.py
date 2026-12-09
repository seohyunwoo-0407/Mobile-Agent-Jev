"""Tolerant parser of agent A's update (contract ab-contract-v4, section 3.7).

Expected format (spec 3.3 fields; v4 order, Plan last so that a cut at the token cap only loses Plan):
  ### Status ###
  continue | done | infeasible
  ### Next ###
  ...
  ### Argument ###
  ...
  ### Then ###            (v5, optional: up to THEN_MAX lines "action sentence | argument", or "none")
  ...
  ### Observation ###
  ...
  ### Plan ###
  unchanged | the full new plan

v4: Plan is optional. A missing Plan (no header) or a Plan cut by truncation means "unchanged"
and is not a parse error (`plan_state` 'missing' / 'cut'). A truncated output records the field
cut mid-value and the fields lost after it in `cut_fields`; the code `truncated` is a parse error
only when a required field (Status, Next, Argument, Observation) was cut or lost. Fields out of
the v4 order give the code `field_order`. Blank lines are counted (`blank_lines`), not errors.

Headers are recognised case-insensitively at line start in these styles: ``### Name ###`` /
``###Name###`` (canonical), ``## Name`` / ``### Name:`` (markdown), ``**Name**`` / ``**Name:**`` (bold),
``Name:`` (colon). In every style, text after the header on the same line is the first line of the
value. When a field has a canonical header, other-style lines naming the same field are value text.
A value runs until the next recognised header; it is stripped; internal newlines are kept.

parse_errors codes: empty, prefix_text, thought_present, header_style:<colon|markdown|bold>,
duplicate:<field> (first occurrence wins), missing:<field> (required fields only), field_order,
status_unknown:<raw>, trailing_text (the Status value has more than one non-blank line),
truncated (a required field was cut or lost).
"""
from __future__ import annotations

import re

from jev.ab.core.actions import normalize_argument
from jev.ab.core.prompts import THEN_MAX
from jev.ab.core.types import AFields

# v5 output order; REQUIRED = every field except the optional Then and the optional, last Plan.
FIELDS = ("status", "next", "argument", "then", "observation", "plan")
REQUIRED = ("status", "next", "argument", "observation")
_NAMES = "observation|plan|next|argument|then|status|thought"

_RE_CANON = re.compile(rf"^\s*###\s*({_NAMES})\s*:?\s*###(?!#)\s*(.*)$", re.IGNORECASE)
_RE_BOLD = re.compile(rf"^\s*\*\*\s*({_NAMES})\s*:?\s*\*\*\s*:?\s*(.*)$", re.IGNORECASE)
_RE_MD = re.compile(rf"^\s*#{{1,6}}\s*({_NAMES})\s*(?:#+\s*|:\s*|$)(.*)$", re.IGNORECASE)
_RE_COLON = re.compile(rf"^\s*({_NAMES})\s*:\s*(.*)$", re.IGNORECASE)

_STATUS_MAP = {}
for _w in ("continue", "in_progress", "ongoing", "progress", "pending"):
  _STATUS_MAP[_w] = "continue"
for _w in ("done", "finished", "complete", "completed", "success"):
  _STATUS_MAP[_w] = "done"
for _w in ("infeasible", "impossible", "cannot", "failed", "fail"):
  _STATUS_MAP[_w] = "infeasible"

_PUNCT = ".,;:!?*`'\"()[]{}<>-_ \t"
RAW_CODE_MAX = 40


def _header(line: str):
  """(name, style, rest) or None."""
  for rx, style in ((_RE_CANON, "canonical"), (_RE_BOLD, "bold"), (_RE_MD, "markdown"), (_RE_COLON, "colon")):
    m = rx.match(line)
    if m:
      return m.group(1).lower(), style, m.group(2)
  return None


def header_of(line: str):
  """(name, style, rest) if `line` is a field header in any recognised style, else None."""
  return _header(line)


def normalize_status(raw):
  """(status, known). First word, lower, punctuation stripped; unknown or missing -> 'continue'.

  A first word meaning done / infeasible counts only if the word 'continue' does not appear later in
  the value ('failed to find it, continue' is ambiguous -> 'continue', not known), so prose after the
  Status header cannot end an episode by accident."""
  if raw is None:
    return "continue", False
  words = raw.strip().split()
  if not words:
    return "continue", False
  w0 = words[0].lower().strip(_PUNCT)
  if w0 in _STATUS_MAP:
    st = _STATUS_MAP[w0]
    if st != "continue" and any(w.lower().strip(_PUNCT) == "continue" for w in words[1:]):
      return "continue", False
    return st, True
  if len(words) > 1:   # "in progress"
    w01 = (w0 + "_" + words[1].lower().strip(_PUNCT))
    if w01 in _STATUS_MAP:
      return _STATUS_MAP[w01], True
  return "continue", False


_RE_ITEM = re.compile(r"^\s*(?:\d+\s*[.):]|[-*\u2022])\s*")
# v6: a Then line starts with an action type; a few spellings are accepted.
_THEN_ACTIONS = {"click": "click", "tap": "click", "press": "click", "long_press": "long_press",
                 "long press": "long_press", "long-press": "long_press", "type": "type", "enter": "type",
                 "swipe_up": "swipe_up", "swipe up": "swipe_up", "swipe_down": "swipe_down",
                 "swipe down": "swipe_down", "swipe_left": "swipe_left", "swipe left": "swipe_left",
                 "swipe_right": "swipe_right", "swipe right": "swipe_right", "back": "back",
                 "go back": "back", "home": "home", "open_app": "open_app", "open app": "open_app",
                 "answer": "answer", "wait": "wait"}


def then_action(text: str):
  """v6: the action type a Then line starts with (Q1 name), or None."""
  words = [w.lower().strip(_PUNCT) for w in str(text or "").split()[:2]]
  if len(words) >= 2 and f"{words[0]} {words[1]}" in _THEN_ACTIONS:
    return _THEN_ACTIONS[f"{words[0]} {words[1]}"]
  return _THEN_ACTIONS.get(words[0]) if words else None


def parse_then(value, cut: bool = False, max_n: int = THEN_MAX) -> list:
  """v5: the Then value -> [{'text', 'argument'}] (at most max_n). One action per non-blank line,
  "action sentence | argument" (split at the LAST '|'; no '|' = no argument); list markers ("1.", "-")
  are dropped; a line that is only "none" is skipped. `cut` (generation stopped inside Then): the last
  line may be partial and is dropped."""
  if value is None:
    return []
  lines = [l for l in value.splitlines() if l.strip()]
  if cut and lines:
    lines = lines[:-1]
  out = []
  for line in lines:
    t = _RE_ITEM.sub("", line, count=1).strip()
    if " ".join(t.split()).lower().strip(_PUNCT) in ("none", "n/a", ""):
      continue
    if "|" in t:
      text, arg = t.rsplit("|", 1)
    else:
      text, arg = t, None
    text = " ".join(text.split()).strip()
    if not text:
      continue
    out.append({"text": text, "argument": normalize_argument(arg), "action": then_action(text)})
    if len(out) >= max_n:
      break
  return out


def _plan_word(v: str) -> str:
  return " ".join(v.split()).lower().strip(_PUNCT)


def parse_a(text: str, truncated: bool = False, order_fields: tuple = FIELDS) -> AFields:
  """order_fields: the expected section order (v8 a_format 'long': prompts.A_FIELD_ORDER_LONG)."""
  errors = []
  text = text or ""
  if not text.strip():
    errors.append("empty")
  values = {}
  styles = []
  prefix = []
  cur = None          # [name, lines]
  dup = []
  thought = False
  order = []          # field names in header order (first occurrence)
  last_header = [None]  # name of the last field header seen (the field being written at a cut)

  def close():
    if cur is None:
      return
    name, lines = cur
    if name == "thought":
      return
    if name in values:
      if name not in dup:
        dup.append(name)
      return
    values[name] = "\n".join(lines).strip()

  lines = text.splitlines()
  # A non-canonical header line ("Status: ...") inside a value is text, not a header, when the same
  # field also has a canonical "### Status ###" header in this output (the canonical one wins).
  canon_names = set()
  for line in lines:
    h = _header(line)
    if h is not None and h[1] == "canonical":
      canon_names.add(h[0])
  for line in lines:
    h = _header(line)
    if h is not None and h[1] != "canonical" and h[0] in canon_names:
      h = None
    if h is not None:
      close()
      name, style, rest = h
      if name == "thought":
        thought = True
      else:
        last_header[0] = name
        if name not in order:
          order.append(name)
      if style != "canonical" and style not in styles:
        styles.append(style)
      cur = [name, [rest] if rest.strip() else []]
      continue
    if cur is None:
      if line.strip():
        prefix.append(line)
    else:
      cur[1].append(line)
  close()

  if prefix:            # non-blank text before the first header (all of it if there is no header)
    errors.append("prefix_text")
  if thought:
    errors.append("thought_present")
  for s in styles:
    errors.append(f"header_style:{s}")
  for name in dup:
    errors.append(f"duplicate:{name}")
  for name in REQUIRED:
    if name not in values:
      errors.append(f"missing:{name}")
  if [f for f in order_fields if f in order] != order:
    errors.append("field_order")

  status_raw = values.get("status")
  status, known = normalize_status(status_raw)
  if status_raw is not None:
    if not known:
      first = status_raw.strip().splitlines()[0] if status_raw.strip() else ""
      errors.append(f"status_unknown:{first[:RAW_CODE_MAX]}")
    if sum(1 for l in status_raw.splitlines() if l.strip()) > 1:
      errors.append("trailing_text")

  # Truncation: the field whose header came last was being written when the cap hit; every field
  # of the v4 order after it that is absent was lost. With nothing parsed, all fields are lost.
  cut = []
  if truncated:
    last = last_header[0]
    if last is not None:
      cut.append(last)
      after = order_fields[order_fields.index(last) + 1:]
    else:
      after = order_fields
    cut += [f for f in after if f not in values and f not in cut]
    if any(f in REQUIRED for f in cut):
      errors.append("truncated")

  plan = values.get("plan")
  if "plan" in cut and plan is not None:
    plan_state = "cut"
  elif plan is None:
    plan_state = "missing"
  elif not plan.strip():
    plan_state = "empty"
  elif _plan_word(plan) == "unchanged":
    plan_state = "unchanged"
  else:
    plan_state = "written"

  nonblank = [i for i, l in enumerate(lines) if l.strip()]
  blank = 0
  if nonblank:
    blank = sum(1 for l in lines[nonblank[0]:nonblank[-1] + 1] if not l.strip())

  arg_raw = values.get("argument")
  return AFields(
      observation=values.get("observation"), plan=plan, next=values.get("next"),
      argument=normalize_argument(arg_raw), status=status, status_raw=status_raw, argument_raw=arg_raw,
      parse_errors=errors, well_formed=not errors, truncated=bool(truncated), cut_fields=cut,
      plan_state=plan_state, blank_lines=blank, field_order=list(order),
      then=values.get("then"), then_steps=parse_then(values.get("then"), cut="then" in cut))


def missing_fields(fields: AFields) -> list:
  """Field names reported missing (helper for the engine's truncated_missing)."""
  return [e.split(":", 1)[1] for e in fields.parse_errors if e.startswith("missing:")]
