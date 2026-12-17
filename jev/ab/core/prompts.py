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
# v9 (user, 2026-12-14, 44-task failure analysis): optional texts only (session swipe_names 'content', a_note; the
# argument question, the scroll-direction question and the note segment); with the v8 settings every text is v8's.
PROMPT_VERSION = "ab-prompts-v9"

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
Q1_OPTION_TEXT_CONTENT = dict(Q1_OPTION_TEXT, **{
    "swipe_up": "show_below (scroll to see what is further down)",
    "swipe_down": "show_above (scroll to see what is further up)",
})
# v5 swipe_names 'finger_v5' (user, 2026-12-14, "v5" section 3.1): the v8 finger names again, with the finger / content
# directions spelled out; the swipe is made inside the scroll region (swipe rule v9), so it never opens the panel.
Q1_OPTION_TEXT_FINGER_V5 = {
    "swipe_up": "swipe_up (finger moves up: the list moves up and shows what is further down)",
    "swipe_down": "swipe_down (finger moves down: the list moves down and shows what is further up)",
    "swipe_left": "swipe_left (finger moves left on a sideways row: shows what is further right)",
    "swipe_right": "swipe_right (finger moves right on a sideways row: shows what is further left)",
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


# v9 swipe_names 'content' (user, 2026-12-14: A wrote swipe_down for "scroll down to find it" on 17 of 18 steps):
# the vertical swipes are named by what comes into view; there is no notification-panel swipe.
_SWIPE_FINGER_TEXT = (
    "- swipe_up, swipe_down, swipe_left, swipe_right: move the finger across the screen in that direction. "
    "swipe_up shows what is further down, swipe_down shows what is further up, "
    "swipe_left shows what is further right, swipe_right shows what is further left. "
    "A horizontal swipe is made on the row of tabs or chips, or on the slider, if the screen has one. "
    "swipe_down on a screen that cannot scroll up pulls down the notification panel from the top edge.\n")
_SWIPE_CONTENT_TEXT = (
    "- show_below, show_above: scroll the list or page so that what is further down (show_below) or further up "
    "(show_above) comes into view. If the screen cannot scroll that way, nothing is done.\n"
    "- swipe_left, swipe_right: move the finger across the screen in that direction. swipe_left shows what is "
    "further right, swipe_right shows what is further left. A horizontal swipe is made on the row of tabs or chips, "
    "or on the slider, if the screen has one.\n")
_SWIPE_TIP_FINGER = ("- To see more content, swipe. If swiping the same way no longer changes the screen, the end is "
                     "reached; try something else. Horizontal rows of tags may need swipe_left or swipe_right.\n")
_SWIPE_TIP_CONTENT = ("- To see more content, use show_below or show_above. If that no longer changes the screen, the "
                      "end is reached; try something else. Horizontal rows of tags may need swipe_left or "
                      "swipe_right.\n")
_SWIPE_FINGER_V5_TEXT = (
    "- swipe_up, swipe_down, swipe_left, swipe_right: the direction the FINGER moves; the content moves with the "
    "finger. To scroll a list or page down (see what is further down) use swipe_up; to scroll it up (see what is "
    "further up) use swipe_down. swipe_left shows what is further right and swipe_right shows what is further left; "
    "use them only on a row that scrolls sideways (tabs, chips, a carousel) or on a slider, never to scroll a "
    "vertical list.\n")
_SWIPE_TIP_FINGER_V5 = ("- To see more content further down a list, use swipe_up. If swiping the same way no longer "
                        "changes the screen, the end is reached; try something else. Horizontal rows of tags may "
                        "need swipe_left or swipe_right.\n")


def system_text(b_context: str = "trunk", swipe_names: str = "finger") -> str:
  if b_context == "trunk":
    out = SYSTEM_TEXT
  elif b_context == "after_a":
    out = SYSTEM_TEXT.replace(_EXECUTOR_TRUNK, _EXECUTOR_AFTER_A)
    if out == SYSTEM_TEXT:
      raise AssertionError("executor sentence not found in SYSTEM_TEXT")
  else:
    raise ValueError(f"unknown b_context {b_context!r}")
  if swipe_names in ("content", "finger_v5"):
    pairs = (((_SWIPE_FINGER_TEXT, _SWIPE_CONTENT_TEXT), (_SWIPE_TIP_FINGER, _SWIPE_TIP_CONTENT))
             if swipe_names == "content" else
             ((_SWIPE_FINGER_TEXT, _SWIPE_FINGER_V5_TEXT), (_SWIPE_TIP_FINGER, _SWIPE_TIP_FINGER_V5)))
    for a, b in pairs:
      if a not in out:
        raise AssertionError("swipe text not found in SYSTEM_TEXT")
      out = out.replace(a, b)
  elif swipe_names != "finger":
    raise ValueError(f"unknown swipe_names {swipe_names!r}")
  return out


def system_segment_text(b_context: str = "trunk", swipe_names: str = "finger") -> str:
  return f"{IM_START}system\n{system_text(b_context, swipe_names)}{IM_END}\n"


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


def a_instruction_text(k: int, a_format: str = "short", cands: bool = False, guard: bool = False,
                       note: bool = False) -> str:
  if a_format == "long":
    return a_instruction_text_long(k, cands, guard, note)
  if note:
    raise ValueError("a_note needs a_format 'long'")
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


# v8 a_cands. First wording (devcheck11 try 1, stopped after task 1) made A write only the action word in Next
# ("click") and the element name in Argument on all 20 steps; this wording names both in Next with an example.
A_CANDS_NEXT_TEXT = ("One sentence: the single action to do now, with its action type and its target, for example: "
                     "click \"Save\". If the target is in the screen element list above, name it exactly as it is "
                     "written there (the quoted text or id, without its position); otherwise describe it and give its "
                     "position as (x, y). The target goes in this sentence, not in Argument.")


# v8 infeasible_guard (user, 2026-12-10: an app missing from the screen is no reason to stop): added to the Status
# line; the orchestrator also does not end the episode on such an infeasible (agent.infeasible_guard).
INFEASIBLE_GUARD_TEXT = (" Use infeasible only if the request cannot be done even after trying. An app or element "
                         "that is not on the screen is never a reason: open the app with open_app, or look for the "
                         "element (for example by swiping).")


# v9 a_note (user, 2026-12-14): the code-written note about the previous action follows A's instruction (end of A's
# input, so the trunk stays the same); this sentence in the instruction says how to use it.
A_NOTE_RULE_TEXT = (" A note from the system may follow these instructions; it states facts about your previous "
                    "action. If it says that an action did not work, do not plan that same action again.")
NOTE_HEAD = "### Note from the system ###"


def a_note_segment_text(lines) -> str:
  """v9: the note segment after A's instruction (one fact per line)."""
  body = "\n".join(escape_specials(" ".join(str(x).split())) for x in lines if str(x).strip())
  return f"\n\n{NOTE_HEAD}\n{body}"


# v9 (user, 2026-12-14): orchestrator note when A's infeasible is not accepted in the first steps.
INFEASIBLE_EARLY_NOTE = ("Infeasible is not accepted at this step: the request has only just been started. Find a way "
                         "to carry it out (for example open the app with open_app, or scroll to find what is missing) "
                         "and write that action in Next.")


def a_instruction_text_long(k: int, cands: bool = False, guard: bool = False, note: bool = False) -> str:
  """a_format 'long': the v8 sections without word / sentence limits, Observation first. `cands` (a_cands): the
  screen-element list stands between the image and this text, and Next names a listed element."""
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
      "You are the planner. The image above is the current screen"
      + (", and the screen element list above names the elements on it" if cands else "")
      + ". Read the request and the steps so far, "
      f"look at the screen, and write Update {k} in exactly this format, with the five sections in this order "
      "and no blank lines:\n"
      "### Observation ###\n"
      f"{obs}\n"
      "### Status ###\n"
      "Based on the Observation: continue, done (the request is fully completed, as the screen shows) or "
      "infeasible (the request cannot be completed)." + (INFEASIBLE_GUARD_TEXT if guard else "") + "\n"
      "### Next ###\n"
      + (A_CANDS_NEXT_TEXT + "\n" if cands else
         "One sentence: the single action to do now. Name the element exactly as it is written on the screen. "
         "If it has no text, describe its icon and give its position as (x, y).\n") +
      "### Argument ###\n"
      "Only when Next is a type, open_app or answer action: the text to type, the app name, or the answer. "
      "For any other action write exactly: none\n"
      "### Plan ###\n"
      f"{plan}\n"
      "Write nothing else and never leave a blank line between sections. "
      "If the last two actions did not work, do something different instead of repeating them. "
      "If the request is a question, as soon as you know the answer, put it in Argument and set Status to done."
      + (A_NOTE_RULE_TEXT if note else "")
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


def q1_instruction_text(k: int, letters: str = "ABCDEFGHIJKL", screen: bool = False,
                        swipe_names: str = "finger") -> str:
  if len(letters) < len(Q1_NAMES):
    raise ValueError("need 12 letters")
  table = (Q1_OPTION_TEXT_CONTENT if swipe_names == "content" else
           Q1_OPTION_TEXT_FINGER_V5 if swipe_names == "finger_v5" else Q1_OPTION_TEXT)
  opts = "\n".join(f"{letters[i]}. {table.get(n, n)}" for i, n in enumerate(Q1_NAMES))
  scr = SCREEN_SENTENCE if screen else ""
  return ("### Your turn: executor ###\n"
          f"You are the executor. {scr}Which action type carries out the Next line of Update {k}?\n"
          f"{opts}\n"
          "Reply with only the letter.")


def _clean_arg(arg: Optional[str]) -> str:
  s = " ".join(str(arg if arg is not None else "none").splitlines()).replace("\r", " ").replace('"', "'")
  return escape_specials(s[:ARG_MAX_CHARS])


Q2_NONE_OPTION_TEXT = "none of the elements above matches"


# v9 (user, 2026-12-14): B's none ("the element is not on the screen") leads to a scroll; B picks the direction
# among the ones the screen can scroll (the orchestrator sends them as options, swipe name -> SCROLL_DIR_TEXT).
SCROLL_DIR_TEXT = {"swipe_up": "show what is further down", "swipe_down": "show what is further up",
                   "swipe_left": "show what is further right on the scrolling row",
                   "swipe_right": "show what is further left on the scrolling row"}


def scroll_dirs_segment_text(labels: list, bodies: list) -> str:
  if len(labels) < len(bodies):
    raise ValueError(f"{len(bodies)} directions but {len(labels)} labels")
  return ("### Scroll directions ###\n" + "\n".join(f"{l}. {escape_specials(b)}" for l, b in zip(labels, bodies))
          + "\n\n")


# v5 (user, 2026-12-14, "v5" section 3.4): why B's Q2 chose none. Asked once, right after A's turn (on A's KV, like
# the scroll-direction question); the orchestrator sends these four options in this order (labels A-D).
NONE_CAUSES = ("on_screen", "off_screen", "other_name", "wrong_plan")
NONE_CAUSE_TEXT = {
    "on_screen": "the target is visible on the screen image but is missing from the element list",
    "off_screen": "the target is not on the screen now; scrolling would bring it into view",
    "other_name": "the target is in the element list under a different name",
    "wrong_plan": "the Next line itself does not fit this screen (wrong screen, or the target does not exist here)",
}


def none_causes_segment_text(labels: list, bodies: list) -> str:
  if len(labels) < len(bodies):
    raise ValueError(f"{len(bodies)} reasons but {len(labels)} labels")
  return ("### Possible reasons ###\n" + "\n".join(f"{l}. {escape_specials(b)}" for l, b in zip(labels, bodies))
          + "\n\n")


def arg_instruction_text(k: int) -> str:
  """v9 (user, 2026-12-14): asked right after A's turn when its Next is a type action but its Argument is none."""
  return ("### Your turn: planner ###\n"
          f"The Next line of your Update {k} is a type action, but its Argument is none. Write only the exact text "
          "to type, on one line, with nothing else.")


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
  elif action_type == "scroll":
    body = (f"The element for the Next line of Update {k} is not on the screen. Which way should the screen be "
            "scrolled to find it?")
  elif action_type == "subgoal":     # v4 sub-goal tracking
    body = f"Which sub-goal of the plan above does the Next line of Update {k} work on?"
  elif action_type == "none_cause":  # v5 section 3.4
    body = (f"No listed screen element was chosen for the Next line of Update {k}. Which of the reasons above "
            "is it?")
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


# ================================================================== v4 (user, 2026-12-14, Notion "v4")
# Verification (V), re-planning (repair) and sub-goal texts. They are used only with the v4 options (verify mode,
# reasoning policy, sub-goal tracking); with those off every text above is unchanged (PROMPT_VERSION stays v9).
# Their own version string goes into every v4 record.
V4_PROMPT_VERSION = "ab-v4-prompts-1"
V_LETTERS = "ABC"

# V branch = trunk, image, [screen elements], v_instr, tail: the same prefix P as A's branch up to (not including)
# A's instruction, so the current A's conclusion is not in V's input. Option meanings are fixed per question.
_V_HEAD = ("### Your turn: checker ###\n"
           "You are the checker. The image above is the current screen")
_V_HEAD_CANDS = ", and the screen element list above names the elements on it"
_V_HEAD_END = (". Use the user request, the current screen and the steps so far (the executed actions are the "
               "Action lines).\n")

V_QUESTIONS = {
    # task end: is every condition of the request met?
    "completion": (
        "Is the request completed? Check every requested condition, including any instruction to leave something "
        "unchanged.\n"
        "A. The available evidence supports completion of all required conditions.\n"
        "B. At least one required condition is visibly unmet.\n"
        "C. The available evidence is insufficient to decide."),
    # task end, the request asks for information (the answer is given separately)
    "completion_answer": (
        "The request asks for information. Have the screen and the steps so far shown everything needed to answer "
        "it completely?\n"
        "A. Yes: all the information the answer needs has been seen.\n"
        "B. No: some information the answer needs has visibly not been seen yet.\n"
        "C. The available evidence is insufficient to decide."),
    # A wants to give up
    "infeasible": (
        "Can the request still be carried out?\n"
        "A. No: the screen or the steps so far show a real obstacle that makes it impossible (for example an error "
        "message, or the item is shown not to exist after looking for it).\n"
        "B. Yes: there is still a way to try (an app to open, a screen or menu to visit, a search, a scroll).\n"
        "C. The available evidence is insufficient to decide."),
    # before an action that is hard to undo (delete, send, ...)
    "pre_action": (
        "The next action will be: {action}. It is hard to undo. Does it act on the right target for the request?\n"
        "A. Yes: the action and its target match what the request asks.\n"
        "B. No: the action or its target does not match the request (for example a wrong item, or something the "
        "request says to keep).\n"
        "C. The available evidence is insufficient to decide."),
    # sub-goal check (sub-goal tracking)
    "subgoal": (
        "One sub-goal of the plan is: \"{subgoal}\". Do the current screen and the steps so far show that this "
        "sub-goal has been achieved?\n"
        "A. Yes, it has been achieved.\n"
        "B. No, it has visibly not been achieved.\n"
        "C. The screen does not show enough to tell."),
}
V_TAIL_TEXT = "Reply with only the letter."
V_FACTS_HEAD = "Facts checked by the system:"


def v_instruction_text(question: str, cands: bool = False, facts=None, **kw) -> str:
  """v4 V question (labels A, B, C). `facts`: lines of CPU-checked facts (never the planner's conclusion)."""
  if question not in V_QUESTIONS:
    raise ValueError(f"unknown V question {question!r}")
  body = V_QUESTIONS[question]
  if kw:
    body = body.format(**{k: escape_specials(" ".join(str(v).split()))[:300] for k, v in kw.items()})
  out = _V_HEAD + (_V_HEAD_CANDS if cands else "") + _V_HEAD_END
  lines = [escape_specials(" ".join(str(x).split())) for x in (facts or []) if str(x).strip()]
  if lines:
    out += V_FACTS_HEAD + "\n" + "\n".join(f"- {x}" for x in lines) + "\n"
  return out + body + "\n" + V_TAIL_TEXT


# Repair (re-planning): A is called again on the same screen with one of these notes after its instruction (the note
# segment); its new Update replaces the rejected one, which is never committed.
REPAIR_NOTES = {
    "completion": ("Re-check before ending: the system compared the request with the current screen and found that "
                   "at least one requested condition is not met yet. Check every condition of the request again, "
                   "and write the action that completes what is still missing."),
    "completion_unclear": ("Re-check before ending: the system could not confirm on the current screen that every "
                           "condition of the request is met. Look for the evidence (for example open the item, or "
                           "check the field) or complete what is still missing."),
    "infeasible": ("Re-check before giving up: the system found no evidence that the request is impossible. Find "
                   "another way to carry it out (another screen, menu, search or scroll) and write that action in "
                   "Next."),
    "pre_action": ("The planned action ({action}) was held and not done: the system judged that its target does not "
                   "match the request. Check which item the request asks for before deleting or sending anything, "
                   "and write the right action."),
    "stuck": ("The last actions made no progress: {actions}. Review the plan: is the request already completed, or "
              "is there a different way? Do not repeat those actions."),
}


def repair_note_text(reason: str, **kw) -> str:
  if reason not in REPAIR_NOTES:
    raise ValueError(f"unknown repair reason {reason!r}")
  t = REPAIR_NOTES[reason]
  if kw:
    t = t.format(**{k: " ".join(str(v).split())[:300] for k, v in kw.items()})
  return t


# Sub-goal tracking: the sub-goal question asked right after A's turn (like Q2, on A's KV), and the status block A
# sees at the end of its input (after the note).
GOALS_HEAD = "### Sub-goal status (checked by the system) ###"
SUBGOAL_STATUS_TEXT = {"pending": "not started", "attempted": "tried at step {step}, not confirmed yet",
                       "verified": "done (confirmed on the screen at step {step})"}
SUBGOAL_MAX_CHARS = 120


def subgoals_segment_text(labels: list, bodies: list) -> str:
  if len(labels) < len(bodies):
    raise ValueError(f"{len(bodies)} sub-goals but {len(labels)} labels")
  return ("### Sub-goals of the plan ###\n"
          + "\n".join(f"{l}. {escape_specials(b)}" for l, b in zip(labels, bodies)) + "\n\n")


def a_goals_segment_text(lines) -> str:
  body = "\n".join(escape_specials(" ".join(str(x).split())) for x in lines if str(x).strip())
  return f"\n\n{GOALS_HEAD}\n{body}"


# ================================================================== v5 (user, 2026-12-14, brief "v5" sections 4-5)
# Evidence-based completion check (4.3) and the recovery calls (5.3 reasoning, 5.4 the S0 Manager's way). Used only
# with the v5 options (verify policy v5, recovery mode reasoning / manager); every text above is unchanged.
V5_PROMPT_VERSION = "ab-v5-prompts-1"

_V5_HEAD = ("### Your turn: verifier ###\n"
            "You are an independent task completion verifier. The image above is the current screen")
_V5_HEAD_END = (". The executed actions are the Action lines above; the Updates above were written by the planner "
                "and may be wrong.\n")
V5_EVIDENCE_HEAD = "Facts checked by the system:"
V5_CONDITIONS_HEAD = "Conditions taken from the request, as checked by the system (PASS / FAIL / UNKNOWN):"

V5_QUESTIONS = {
    "completion_v5": (
        "Evaluate whether the ORIGINAL user request has actually been satisfied. Use the observable evidence from "
        "the current screen, the screen elements, the executed actions, and the facts checked by the system.\n"
        "A performed action is not sufficient evidence that its intended effect occurred. A changed screen is not "
        "sufficient evidence that the correct state was reached.\n"
        "Check all requested conditions, including:\n"
        "- the correct application and target object,\n"
        "- the exact requested content or value,\n"
        "- the required location or ordering,\n"
        "- any requested state that must remain unchanged.\n"
        "Do not assume that a missing or invisible condition has been satisfied.\n"
        "A. All required conditions are supported by sufficient evidence.\n"
        "B. At least one required condition is contradicted by observable evidence.\n"
        "C. The available evidence is insufficient to establish completion."),
    "completion_answer_v5": (
        "The request asks for information. Evaluate whether everything the answer needs has actually been seen on "
        "the screens of this task (the right app, the right item, every value the answer is built from). A value "
        "that was not seen cannot be assumed.\n"
        "A. Everything the answer needs has been seen.\n"
        "B. The screens contradict the needed information, or the wrong item was looked at.\n"
        "C. Some of the needed information has not been seen."),
}
V5_QUESTION_NAMES = tuple(V5_QUESTIONS)
V_QUESTIONS.update(V5_QUESTIONS)


def v5_instruction_text(question: str, cands: bool = False, facts=None, conditions=None) -> str:
  """v5 verifier text: head, the CPU facts, the request conditions with their status, the question."""
  if question not in V5_QUESTIONS:
    raise ValueError(f"unknown v5 V question {question!r}")
  out = _V5_HEAD + (_V_HEAD_CANDS if cands else "") + _V5_HEAD_END
  fl = [escape_specials(" ".join(str(x).split())) for x in (facts or []) if str(x).strip()]
  if fl:
    out += V5_EVIDENCE_HEAD + "\n" + "\n".join(f"- {x}" for x in fl) + "\n"
  cl = [escape_specials(" ".join(str(x).split())) for x in (conditions or []) if str(x).strip()]
  if cl:
    out += V5_CONDITIONS_HEAD + "\n" + "\n".join(f"- {x}" for x in cl) + "\n"
  return out + V5_QUESTIONS[question] + "\n" + V_TAIL_TEXT


# Recovery (5.3): a separate call on the step prefix P (trunk, screen, screen elements), never after the planner's
# rejected output. Its output starts with a Recovery Analysis (kept in the call record only); the five planner
# sections after it become the step's Update (staged, read by B, committed after the action).
RECOVERY_ANALYSIS_HEAD = "### Recovery Analysis ###"
RECOVERY_REASON_TEXT = {
    "goal_mismatch": "The planner said the request is done, but the system found a requested condition that is not met.",
    "completion": "The planner said the request is done, but the verifier found a requested condition contradicted.",
    "completion_unclear": "The planner said the request is done, but the evidence does not establish completion.",
    "infeasible": "The planner gave up, but the verifier found no evidence that the request is impossible.",
    "pre_action": "The planner's next action acts on a hard-to-undo target that may not match the request; it was held.",
    "wrong_app": "The previous action brought the wrong app to the front.",
    "no_progress": "The last actions made no progress on the screen.",
    "none_plan": "The executor found that the planned action does not fit the current screen.",
    "stuck": "The last actions made no progress on the screen.",
    # v6 (agent transition_policy)
    "effect_mismatch": "The previous delete or send changed another item than the intended one.",
}


def _lines_block(head: str, lines) -> str:
  ls = [escape_specials(" ".join(str(x).split()))[:300] for x in (lines or []) if str(x).strip()]
  return (head + "\n" + "\n".join(f"- {x}" for x in ls) + "\n") if ls else ""


def recovery_instruction_text(k: int, reason: str, cands: bool = False, evidence=None, rejected=None,
                              failed=None) -> str:
  """v5 recovery mode 'reasoning' (brief section 5.3). `rejected`: the planner's rejected proposal (a line), `failed`:
  actions that already failed in this state, `evidence`: CPU facts / condition checks / the verifier's finding."""
  why = RECOVERY_REASON_TEXT.get(reason, reason)
  return (
      "### Your turn: recovery ###\n"
      "You are responsible for recovering a mobile GUI task after an unreliable or unsuccessful decision. "
      "The image above is the current screen"
      + (", and the screen element list above names the elements on it" if cands else "") + ".\n"
      f"Problem: {escape_specials(why)}\n"
      + _lines_block("Evidence checked by the system:", evidence)
      + _lines_block("The previous proposal (it may be wrong):", [rejected] if rejected else [])
      + _lines_block("Actions that already failed in this state (do not repeat them):", failed)
      + "Reconsider the original user request using the current screen and the observed execution evidence. "
      "The previous proposal may be wrong. Do not assume that its interpretation of the screen or task is correct.\n"
      "Determine: 1. what the user actually wants; 2. which required conditions are already satisfied; 3. which "
      "condition is still missing or incorrect; 4. why the previous approach failed or was rejected; 5. which "
      "alternative action can make progress.\n"
      "Avoid repeating an action that has already failed in the same UI state. Prefer a different valid route when "
      "the previous route is ineffective. Do not declare completion without sufficient evidence.\n"
      f"Write Update {k} in exactly this format, sections in this order, no blank lines:\n"
      f"{RECOVERY_ANALYSIS_HEAD}\n"
      "A concise explanation of the observed problem and the corrective strategy.\n"
      "### Observation ###\n"
      "The current state supported by evidence.\n"
      "### Status ###\n"
      "continue, done or infeasible.\n"
      "### Next ###\n"
      + (A_CANDS_NEXT_TEXT if cands else "One sentence: the single action to do now, naming its target exactly.")
      + "\n### Argument ###\n"
      "Only when Next is a type, open_app or answer action: the text to type, the app name, or the answer. "
      "For any other action write exactly: none\n"
      "### Plan ###\n"
      "The revised remaining plan as numbered steps.\n"
      "Write nothing else.")


# Recovery mode 'manager' (5.4): the S0 Manager's re-planning text (Mobile-Agent-v3.5, mobile_agent_v3_agent.Manager,
# the branch with a plan: Historical Operations / Plan / Last Action / Important Notes / Potentially Stuck!), adapted
# to the shared prefix: the user request, the actions and the screen are already above, so they are not repeated.
# Its Plan's first item is the current sub-goal; B picks the action for it (the Next line).
MANAGER_HEADS = ("### Thought ###", "### Historical Operations ###", "### Plan ###")


def manager_instruction_text(k: int, reason: str, cands: bool = False, evidence=None, rejected=None,
                             failed=None, plan: Optional[str] = None, last_action: Optional[str] = None) -> str:
  why = RECOVERY_REASON_TEXT.get(reason, reason)
  stuck = ""
  if failed or evidence:
    lines = [f"Attempt: {a} | Outcome: Failed" for a in (failed or [])] + list(evidence or [])
    stuck = _lines_block("### Potentially Stuck! ###\nYou have encountered several failed attempts. Here are some "
                         "logs:", lines)
  return (
      "### Your turn: manager ###\n"
      "You are an agent who can operate an Android phone on behalf of a user. Your goal is to track progress and "
      "devise high-level plans to achieve the user's requests. The image above is the current screen"
      + (", and the screen element list above names the elements on it" if cands else "") + ".\n"
      f"Problem found by the system: {escape_specials(why)}\n"
      + ("### Plan ###\n" + escape_specials(" ".join(str(plan).split()))[:600] + "\n" if plan else "")
      + ("### Last Action ###\n" + escape_specials(str(last_action))[:200] + "\n" if last_action else "")
      + ("### Rejected proposal ###\n" + escape_specials(str(rejected))[:300] + "\n" if rejected else "")
      + stuck
      + "### Guidelines ###\n"
      "1. Use the `open_app` action whenever you want to open an app, do not use the app drawer to open an app.\n"
      "2. Use search to quickly find a file or entry with a specific name, if search function is applicable.\n"
      "---\n"
      "Carefully assess the current status and the provided screenshot. Check if the current plan needs to be "
      "revised.\n Determine if the user request has been fully completed. If you are confident that no further "
      "actions are required, mark the plan as \"Finished\" in your output. If the user request is not finished, "
      "update the plan. If you are stuck with errors, think step by step about whether the overall plan needs to be "
      "revised to address the error.\n"
      "NOTE: 1. If the current situation prevents proceeding with the original plan or requires clarification from "
      "the user, make reasonable assumptions and revise the plan accordingly. Act as though you are the user in such "
      "cases. 2. If the first subgoal in plan has been completed, please update the plan in time according to the "
      "screenshot and progress to ensure that the next subgoal is always the first item in the plan. 3. If the first "
      "subgoal is not completed, please copy the previous round's plan or update the plan based on the completion "
      "of the subgoal.\n"
      "IMPORTANT: If the next steps require an `answer` action, make sure that there is a plan to perform the "
      "`answer` action. In this case, you should not mark the plan as \"Finished\" unless the last action is "
      "`answer`.\n"
      "Provide your output in the following format, which contains three parts:\n\n"
      "### Thought ###\n"
      "An explanation of your rationale for the updated plan and current subgoal.\n\n"
      "### Historical Operations ###\n"
      "The subgoals completed so far.\n\n"
      "### Plan ###\n"
      "Please update or copy the existing plan according to the current page and progress. The first item is the "
      "subgoal to do now; write it as one concrete action on the current screen (for example: click \"Save\").")


def update_text_long(observation: str, status: str, next_: str, argument: Optional[str], plan: Optional[str]) -> str:
  """A long-format Update (Observation, Status, Next, Argument, Plan) as A writes it; the staged text of a recovery
  call (its Recovery Analysis / Manager thought is not part of it)."""
  def one(x):
    return " ".join(str(x or "").split())
  return escape_specials(
      f"### Observation ###\n{one(observation)}\n### Status ###\n{status}\n### Next ###\n{one(next_) or 'none'}\n"
      f"### Argument ###\n{one(argument) if argument is not None else 'none'}\n"
      f"### Plan ###\n{str(plan or 'unchanged').strip()}")


# v5 recovery mode 'retry' (the v4 re-planning A call) for the v5 triggers: notes for the new reasons. The v4 notes
# above are unchanged; 'evidence' lists what the system checked.
REPAIR_NOTES.update({
    "goal_mismatch": ("Re-check before ending: the system checked the request against what was done and found a "
                      "condition that is not met: {evidence}. Write the action that fixes it."),
    "wrong_app": ("The previous action did not reach the intended app: {evidence}. Write the action that opens the "
                  "right app or screen."),
    "no_progress": ("The last actions made no progress: {actions}. Do not repeat them; write a different action."),
    "none_plan": ("The executor found that the planned action ({action}) does not fit the current screen. Write an "
                  "action that fits this screen."),
    # v6 (agent transition_policy)
    "effect_mismatch": ("The last delete or send changed something else than intended: {evidence}. Look at what the "
                        "screen shows now before deleting or sending anything again."),
})
RECOVERY_REASON_TEXT["completion_unclear"] = (
    "The planner said the request is done, but the evidence does not establish completion. Look for the missing "
    "evidence without undoing or changing what is already done, or complete what is still missing.")
