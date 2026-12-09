"""All prompt texts and segment text builders of the A->B loop (contract ab-contract-v4, section 4;
v5: the Then section and code-written plan updates, see plan_update_text).

Segments are tokenised SEPARATELY (tokenizer.encode(text, add_special_tokens=False)) and concatenated
as token ids; generated ids are appended as ids. Layout (binding):

  trunk     = system, task, {update_head k, delta k, update_tail, action k} for each committed step
  A  branch = trunk, image, a_instr(k), tail                                   -> generate delta k
  B  branch = trunk, update_head k, delta k, update_tail, cands, b_instr, tail -> logits at last position
  OP branch = trunk, update_head k, delta k, update_tail, image, op_instr, tail -> generate JSON (fallback)
  commit k  : trunk += update_head k, delta k, update_tail, action k

k = step + 1 (text shown to the model is 1-based). One system turn (closed), then ONE user turn that
stays open through the trunk and every branch; only the branch tail closes it, so the trunk ids are an
exact prefix of every branch.

Carried over from the old roles (UP android_world/agents/mobile_agent_v3_agent.py): the app list
(ALL_APPS), the pop-up / no-login / already-done / duplicates / search / swipe / clear-text / copy-paste
tips, and the task-specific notes (task_notes). Any text change must bump PROMPT_VERSION.
"""
from __future__ import annotations

from typing import Optional

from jev.ab.core.actions import APP_LINES, Q1_NAMES

# v7 (user, 2026-12-09: skipping A is dropped; every_step stays): v5 without the Then section and without
# the two system sentences on it. Kept from v5: the Observation wording and the A cap 200 (engine config).
# v8 (user, 2026-12-09, S2 failure analysis): B can be asked right after A's own turn and then sees the
# screen (engine b_context 'after_a': other system sentence on the executor, B_TURN_TEXT, one sentence in the
# Q1 / Q2 question); Q2 can ask for the app of an open_app whose Argument A left out (apps_segment_text).
# With b_context 'trunk' and no app question every text is exactly v7's.
PROMPT_VERSION = "ab-prompts-v8"

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"

TAIL_TEXT = "<|im_end|>\n<|im_start|>assistant\n"
# v8, b_context 'after_a': closes A's turn (its generated ids end without <|im_end|>) and opens the user turn
# that holds B's candidates and question.
B_TURN_TEXT = "<|im_end|>\n<|im_start|>user\n"
TAIL_IDS = [151645, 198, 151644, 77091, 198]
UPDATE_TAIL_TEXT = "\n"
IMAGE_PRE_TEXT = "### Current screen ###\n"
IMAGE_POST_TEXT = "\n"

SYSTEM_TEXT = (
    "You are part of an agent that operates an Android phone to carry out a user's request. "
    "Two roles take turns. The planner looks at the current screen and writes a short Update. "
    "The executor never sees the screen; it reads the Updates and a list of screen elements and picks the "
    "action. After each action, the executed action is added as one line, so the record below only grows. "
    "If no listed element matches the planner's Next line, nothing is done and that line says so.\n"
    "\n"
    "Positions are written as (x, y) on a 0-1000 scale, measured from the top-left corner of the screen.\n"
    "\n"
    "Action types:\n"
    "- click: tap one element on the screen.\n"
    "- long_press: press and hold one element.\n"
    "- type: type the Argument text into a text field, then press Enter. The text goes at the cursor if the "
    "keyboard is already open for that field, otherwise at the end of the field. Text already in the field is "
    "kept.\n"
    "- swipe_up, swipe_down, swipe_left, swipe_right: move the finger across the screen in that direction. "
    "swipe_up shows what is further down, swipe_down shows what is further up, "
    "swipe_left shows what is further right, swipe_right shows what is further left. "
    "A horizontal swipe is made on the row of tabs or chips, or on the slider, if the screen has one. "
    "swipe_down on a screen that cannot scroll up pulls down the notification panel from the top edge.\n"
    "- back: press the system Back button.\n"
    "- home: press the system Home button.\n"
    "- open_app: open the app named in the Argument. Use this instead of the app drawer.\n"
    "- answer: give the Argument text to the user as the answer.\n"
    "- wait: do nothing for a moment, for example while something loads.\n"
    "\n"
    "Apps for open_app (write the name before the colon):\n"
    + "".join(f"- {a}\n" for a in APP_LINES)
    + "\n"
    "Guidelines:\n"
    "- Open an app only with open_app, never through the app drawer or a home screen icon.\n"
    "- Close pop-ups such as permission requests (for example with \"Don't Allow\" or \"Accept & continue\") "
    "before going on. Never add an account or log in.\n"
    "- If something is unclear or the plan cannot go on as intended, make reasonable assumptions and act as the "
    "user would; never ask the user.\n"
    "- If the request is a question, the planner gives the answer by writing it in Argument and setting Status "
    "to done. Write only the value or values, separated by commas, with no sentence around them.\n"
    "- If the requested state is already reached (for example Wi-Fi is already on), the task is done.\n"
    "- Two files or notes are duplicates only if their names, creation times and full contents are all the "
    "same.\n"
    "- Use the app's search to find a specific file or entry quickly, if the app has one.\n"
    "- To see more content, swipe. If swiping the same way no longer changes the screen, the end is reached; "
    "try something else. Horizontal rows of tags may need swipe_left or swipe_right.\n"
    "- To clear the text in a field, long press the Delete key of the keyboard.\n"
    "- To copy text, long press it and click \"Copy\". To paste, long press the text field and click \"Paste\"."
)

# Task-specific notes, carried over from UP mobile_agent_v3_agent.py:86-90, 250-253, 369-372.
_TASK_NOTES = [
    (lambda g: ".html" in g,
     "The .html file may contain additional interactable elements, such as a drawing canvas or a game. "
     "Do not open other apps without completing the task in the .html file."),
    (lambda g: "Audio Recorder" in g,
     "The stop recording icon is a white square, located fourth from the left at the bottom. "
     "Do not click the circular pause icon in the middle."),
    (lambda g: "exact duplicates" in g,
     "Only two items with the same name, date, and details can be considered duplicates."),
    (lambda g: "transactions" in g and "Simple Gallery" in g,
     "Only the transaction information in DCIM is relevant to the task."),
    (lambda g: "enter their product" in g,
     "Write down the number that appears each time so that you can calculate their product at the end."),
]

Q1_OPTION_TEXT = {
    "swipe_up": "swipe_up (show content further down)",
    "swipe_down": "swipe_down (show content further up, or open the notification panel)",
    "swipe_left": "swipe_left (show content further right)",
    "swipe_right": "swipe_right (show content further left)",
}

ARG_MAX_CHARS = 120


def escape_specials(text) -> str:
  """Content text (goal, element bodies, action lines, arguments, stand-in updates) must never
  contain a chat special token: the tokenizer would encode e.g. '<|im_end|>' in it as the real
  special id and break the turn layout. '<|' becomes '< |' (no special token starts otherwise)."""
  return str(text).replace("<|", "< |")


# ------------------------------------------------------------------ trunk segments


_EXECUTOR_TRUNK = ("The executor never sees the screen; it reads the Updates and a list of screen elements and "
                   "picks the action.")
_EXECUTOR_AFTER_A = ("The executor sees the same screen and the planner's Update, and picks the action from a list "
                     "of screen elements.")


def system_text(b_context: str = "trunk") -> str:
  if b_context == "trunk":
    return SYSTEM_TEXT
  if b_context == "after_a":
    out = SYSTEM_TEXT.replace(_EXECUTOR_TRUNK, _EXECUTOR_AFTER_A)
    if out == SYSTEM_TEXT:
      raise AssertionError("executor sentence not found in SYSTEM_TEXT")
    return out
  raise ValueError(f"unknown b_context {b_context!r}")


def system_segment_text(b_context: str = "trunk") -> str:
  return f"{IM_START}system\n{system_text(b_context)}{IM_END}\n"


def task_notes(goal: str) -> list:
  return [text for cond, text in _TASK_NOTES if cond(goal or "")]


def task_segment_text(goal: str) -> str:
  notes = "".join(f"Note: {n}\n" for n in task_notes(goal))
  return f"{IM_START}user\n### User request ###\n{escape_specials(goal)}\n{notes}\n### Steps so far ###\n"


def update_head_text(k: int) -> str:
  return f"Update {k}:\n"


def action_segment_text(k: int, desc: str) -> str:
  return f"Action {k}: {escape_specials(desc)}\n\n"


# ------------------------------------------------------------------ branch segments


def image_segment_text(n_pad: int) -> str:
  """Text form of the image segment (the engine builds it from ids: pre ids + vision_start +
  n_pad x image_pad + vision_end + post ids)."""
  return IMAGE_PRE_TEXT + VISION_START + IMAGE_PAD * n_pad + VISION_END + IMAGE_POST_TEXT


# v4: A writes its fields in this order (Status first, Plan last), so that a generation cut at the
# token cap can only lose (part of) the Plan. v5: Then (the actions expected after Next, one per line
# "action | argument") comes right after Argument; it feeds the replan policy (orchestrator).
A_FIELD_ORDER = ("status", "next", "argument", "then", "observation", "plan")
A_FIELD_HEADERS = {"status": "### Status ###", "next": "### Next ###", "argument": "### Argument ###",
                   "then": "### Then ###", "observation": "### Observation ###", "plan": "### Plan ###"}
# v8 session option a_format (user, 2026-12-10: "A의 분량 제한 없애자, Plan도 안잃도록"): 'short' = the v8 text
# above (word / sentence limits, Status first); 'long' = no length limits and Observation first, so A
# describes the screen before it decides Status. The engine raises A's token cap for this run, so the
# Plan (still last) is not cut.
A_FORMATS = ("short", "long")
A_FIELD_ORDER_LONG = ("observation", "status", "next", "argument", "then", "plan")


def a_field_order(a_format: str = "short") -> tuple:
  return A_FIELD_ORDER_LONG if a_format == "long" else A_FIELD_ORDER


THEN_MAX = 3
NOT_CHECKED_TEXT = "not checked: the planner did not look at this screen."


def a_instruction_text(k: int, a_format: str = "short") -> str:
  if a_format == "long":
    return a_instruction_text_long(k)
  first = k == 1
  obs = ("What the starting screen shows, in at most 2 sentences." if first else
         "Whether the actions after your previous Update worked and what changed on the screen, in at most "
         "2 sentences. "
         "Also write down any value that will be needed later, because past screens are not kept. "
         "If an earlier Update was wrong, correct it here.")
  plan = ("The full plan as short numbered sub-goals." if first else
          "Write exactly: unchanged. Only if the plan must change, write the full new plan instead.")
  length = ("at most about 40 words plus the plan" if first else
            "at most about 40 words; the Plan is the single word unchanged unless the plan changes")
  return (
      "### Your turn: planner ###\n"
      "You are the planner. The image above is the current screen. Read the request and the steps so far, "
      f"look at the screen, and write Update {k} in exactly this format, with the five sections in this order "
      "and no blank lines:\n"
      "### Status ###\n"
      "continue, done (the request is fully completed) or infeasible (the request cannot be completed).\n"
      "### Next ###\n"
      "One sentence: the single action to do now. Name the element exactly as it is written on the screen. "
      "If it has no text, describe its icon and give its position as (x, y).\n"
      "### Argument ###\n"
      "Only when Next is a type, open_app or answer action: the text to type, the app name, or the answer. "
      "For any other action write exactly: none\n"
      "### Observation ###\n"
      f"{obs}\n"
      "### Plan ###\n"
      f"{plan}\n"
      f"Write nothing else and never leave a blank line between sections. Keep the update short: {length}. "
      "If the last two actions did not work, do something different instead of repeating them. "
      "If the request is a question, as soon as you know the answer, put it in Argument and set Status to done."
  )


def a_instruction_text_long(k: int) -> str:
  """a_format 'long': the v8 sections without word / sentence limits, Observation first."""
  first = k == 1
  obs = ("Describe what the starting screen shows that matters for the request." if first else
         "Check the current screen carefully: did the actions after your previous Update work, and what "
         "changed on the screen? Say what you actually see; do not assume an action worked. "
         "Also write down any value that will be needed later, because past screens are not kept. "
         "If an earlier Update was wrong, correct it here.")
  plan = ("The full plan as numbered sub-goals." if first else
          "Write exactly: unchanged. Only if the plan must change, write the full new plan instead.")
  return (
      "### Your turn: planner ###\n"
      "You are the planner. The image above is the current screen. Read the request and the steps so far, "
      f"look at the screen, and write Update {k} in exactly this format, with the five sections in this order "
      "and no blank lines:\n"
      "### Observation ###\n"
      f"{obs}\n"
      "### Status ###\n"
      "Based on the Observation: continue, done (the request is fully completed, as the screen shows) or "
      "infeasible (the request cannot be completed).\n"
      "### Next ###\n"
      "One sentence: the single action to do now. Name the element exactly as it is written on the screen. "
      "If it has no text, describe its icon and give its position as (x, y).\n"
      "### Argument ###\n"
      "Only when Next is a type, open_app or answer action: the text to type, the app name, or the answer. "
      "For any other action write exactly: none\n"
      "### Plan ###\n"
      f"{plan}\n"
      "Write nothing else and never leave a blank line between sections. "
      "If the last two actions did not work, do something different instead of repeating them. "
      "If the request is a question, as soon as you know the answer, put it in Argument and set Status to done."
  )


def cands_segment_text(bodies: list, keyboard_visible: bool, labels: Optional[list] = None,
                       part: Optional[str] = None) -> str:
  """'### Screen elements ###' block; labelled ("A. body") or bulleted ("- body"); ends with "\\n\\n"."""
  head = "### Screen elements ###\n" if part is None else f"### Screen elements ({part}) ###\n"
  lines = [f"Keyboard: {'shown' if keyboard_visible else 'hidden'}"]
  bodies = [escape_specials(b) for b in (bodies or [])]
  if not bodies:
    lines.append("(no elements found)")
  elif labels is not None:
    if len(labels) < len(bodies):
      raise ValueError(f"{len(bodies)} bodies but {len(labels)} labels")
    lines.extend(f"{l}. {b}" for l, b in zip(labels, bodies))
  else:
    lines.extend(f"- {b}" for b in bodies)
  return head + "\n".join(lines) + "\n\n"


def group_part_text(g: int, n_groups: int) -> str:
  """part string of group g (1-based)."""
  return f"part {g} of {n_groups}"


PLAYOFF_PART_TEXT = "best of each part"


SCREEN_SENTENCE = "The screen is the image above. "   # v8, b_context 'after_a'


def q1_instruction_text(k: int, letters: str = "ABCDEFGHIJKL", screen: bool = False) -> str:
  if len(letters) < len(Q1_NAMES):
    raise ValueError("need 12 letters")
  opts = "\n".join(f"{letters[i]}. {Q1_OPTION_TEXT.get(n, n)}" for i, n in enumerate(Q1_NAMES))
  scr = SCREEN_SENTENCE if screen else ""
  return ("### Your turn: executor ###\n"
          f"You are the executor. {scr}Which action type carries out the Next line of Update {k}?\n"
          f"{opts}\n"
          "Reply with only the letter.")


def _clean_arg(arg: Optional[str]) -> str:
  s = " ".join(str(arg if arg is not None else "none").splitlines()).replace("\r", " ").replace('"', "'")
  return escape_specials(s[:ARG_MAX_CHARS])


Q2_NONE_OPTION_TEXT = "none of the elements above matches"


def apps_segment_text(labels: list) -> str:
  """v8: the option block of the app question (open_app without an Argument): the 20 app lines."""
  if len(labels) < len(APP_LINES):
    raise ValueError(f"{len(APP_LINES)} apps but {len(labels)} labels")
  return "### Apps ###\n" + "\n".join(f"{l}. {a}" for l, a in zip(labels, APP_LINES)) + "\n\n"


def q2_instruction_text(k: int, action_type: str, argument: Optional[str] = None,
                        none_label: Optional[str] = None, screen: bool = False) -> str:
  """Q2 question. With `none_label` (v4) the question also offers the option line
  "<none_label>. none of the elements above matches" (after the element list, in this segment, so
  the `cands` segment stays identical to the labeled Q1 list)."""
  if action_type == "click":
    body = ("The action type is click. Which element above should be clicked to carry out the Next line of "
            f"Update {k}?")
  elif action_type == "long_press":
    body = ("The action type is long_press. Which element above should be long-pressed to carry out the Next "
            f"line of Update {k}?")
  elif action_type == "open_app":
    body = ("The action type is open_app. Which app above should be opened to carry out the Next line of "
            f"Update {k}?")
  elif action_type == "type":
    body = (f"The action type is type. The text to type is \"{_clean_arg(argument)}\". Which text field above "
            f"should receive it, to carry out the Next line of Update {k}?")
  else:
    raise ValueError(f"Q2 is only asked for click, long_press, type, open_app; got {action_type!r}")
  if screen:
    body = SCREEN_SENTENCE + body
  none = ""
  if none_label is not None:
    body += f" If none of them matches the Next line, choose {none_label}."
    none = f"{none_label}. {Q2_NONE_OPTION_TEXT}\n"
  return ("### Your turn: executor ###\n"
          f"You are the executor. {body}\n"
          f"{none}"
          "Reply with only its letter.")


def op_instruction_text(k: int, action_type: str) -> str:
  action = "click" if action_type == "type" else action_type
  return ("### Your turn: operator ###\n"
          f"The image above is the current screen. Carry out the Next line of Update {k} as a {action} on the "
          f"screen. Output only one JSON object: {{\"action\": \"{action}\", \"coordinate\": [x, y]}}, with x "
          "and y on the 0-1000 scale.")


def then_lines_text(steps) -> str:
  """Then value from [{'text', 'argument'}] (or 'none' for an empty list)."""
  lines = [f"{' '.join(str(d.get('text') or '').split())} | {d.get('argument') or 'none'}" for d in (steps or [])]
  return "\n".join(lines) if lines else "none"


def delta_standin_text(observation: str, plan: str, next_: str, argument: Optional[str],
                       status: str = "continue", then=None) -> str:
  """A-format update written by code (S1 stand-in, tests): Status, Next, Argument, [Then,] Observation,
  Plan. v7: A writes no Then, so the stand-in has none unless `then` (a list of {'text', 'argument'},
  written 'none' when empty) is given. No trailing newline."""
  then_part = "" if then is None else f"### Then ###\n{then_lines_text(then)}\n"
  return escape_specials(
      f"### Status ###\n{status}\n### Next ###\n{next_}\n### Argument ###\n{argument or 'none'}\n"
      f"{then_part}### Observation ###\n{observation}\n### Plan ###\n{plan}")


def plan_update_text(next_: str, argument: Optional[str], then=None) -> str:
  """v5: the Update that CODE writes for a step the planner skipped (replan policy 'rules'): the next
  action of the planner's Then list becomes Next / Argument, the rest stays in Then, and the Observation
  says the screen was not checked. There is no Plan section (the planner's plan is unchanged)."""
  return escape_specials(
      f"### Status ###\ncontinue\n### Next ###\n{' '.join(str(next_ or '').split())}\n"
      f"### Argument ###\n{argument or 'none'}\n### Then ###\n{then_lines_text(then)}\n"
      f"### Observation ###\n{NOT_CHECKED_TEXT}")
