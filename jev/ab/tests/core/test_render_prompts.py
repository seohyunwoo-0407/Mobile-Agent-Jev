"""CORE test 5: golden strings: candidate bodies, describe_action (all types and suffixes), option lines,
prompt templates (equal to the contract's prototype output and to a snapshot file), PROMPT_VERSION.

Run: <PY> jev/ab/tests/core/test_render_prompts.py
"""
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _probe  # noqa: E402

import jev.ab  # noqa: E402
from jev.ab.core import candidates as C  # noqa: E402
from jev.ab.core import prompts as P  # noqa: E402
from jev.ab.core import render as R  # noqa: E402
from jev.ab.core.labels import labels_for  # noqa: E402
from jev.ab.core.types import ActionRecord, Candidate  # noqa: E402

SNAPSHOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots", f"prompts_{P.PROMPT_VERSION}.txt")
REFERENCE = os.path.join(_probe.FIXTURES, "proto_out_v2_reference.json")
GOAL = ("Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: "
        "Ignorance is bliss.")


def cand(**kw):
  d = dict(idx=0, uid="1:1", window_id=1, window_kind="app", window_layer=0, unique_id=1, package="p",
           class_name="android.widget.Button", etype="Button", bbox=(0, 0, 108, 240), tap=(54, 120),
           tap_moved=False, z=(0, 1), label="Save", label_source="text", context="", clickable=True,
           long_clickable=False, editable=False, checkable=False, checked=False, selected=False,
           empty_field=False, hint="", fixes=[])
  d.update(kw)
  return Candidate(**d)


def rec(q1, **kw):
  d = dict(q1=q1, via="B", target_uid=None, target_ref=None, tap=None, argument=None, app_name=None, swipe=None,
           swipe_rule=None, type_mode=None, json_action=None, executed=True, error=None, invalid_reason=None)
  d.update(kw)
  return ActionRecord(**d)


def test_bodies(ck):
  W = (1080, 2400)
  cases = [
      (cand(), '"Save" (Button) at (50, 50)'),
      (cand(label='Say "hi"', label_source="cd"), '"Say \'hi\'" (Button) at (50, 50)'),
      (cand(label="menu", label_source="resource_id", context="Song 1", etype="Icon button"),
       'id:menu (Icon button) in "Song 1" at (50, 50)'),
      (cand(label="", label_source="none", etype="Icon", context=""), '(no label) (Icon) at (50, 50)'),
      (cand(label="", label_source="none", etype="Icon", context="A row with a long text that is cut at forty chars"),
       '(no label) (Icon) in "A row with a long text that is cut at fo" at (50, 50)'),
      (cand(label="Wi-Fi", label_source="desc", etype="Item", checkable=True, checked=True),
       '"Wi-Fi" (Item) [on] at (50, 50)'),
      (cand(label="Dark", label_source="text", etype="Switch", checkable=True, checked=False, selected=True),
       '"Dark" (Switch) [off] at (50, 50)'),
      (cand(label="Tab 2", label_source="text", etype="Tab", selected=True), '"Tab 2" (Tab) [selected] at (50, 50)'),
      (cand(label="Name", label_source="hint", etype="Text field", editable=True, empty_field=True),
       '"Name" (Text field) [empty] at (50, 50)'),
      (cand(label="Delete", label_source="cd", etype="Keyboard key", window_kind="ime", bbox=(914, 1963, 1075, 2118)),
       '"Delete" (Keyboard key) at (921, 850)'),
      (cand(label="Name", label_source="text", etype="Text", context="row", bbox=(0, 2300, 1080, 2400)),
       '"Name" (Text) at (500, 979)'),
      (cand(label="view_bg", label_source="resource_id", etype="Item", context=""), 'id:view_bg (Item) at (50, 50)'),
  ]
  for c, want in cases:
    got = R.candidate_body(c, W)
    ck.check(got == want, "candidate_body", f"{got!r} != {want!r}")
  ck.check(R.candidate_ref(cases[0][0], W) == '"Save" (Button)', "candidate_ref strong")
  ck.check(R.candidate_ref(cases[2][0], W) == 'id:menu (Icon button) in "Song 1" at (50, 50)', "candidate_ref weak")
  # element types
  et = [("android.widget.EditText", True, True, "app", "Text field"),
        ("android.widget.Button", False, True, "app", "Button"),
        ("com.google.android.material.button.MaterialButton", False, True, "app", "Button"),
        ("android.widget.ImageButton", False, False, "app", "Icon button"),
        ("android.widget.ImageView", False, False, "app", "Icon"),
        ("android.widget.CheckBox", False, True, "app", "Checkbox"),
        ("android.widget.Switch", False, False, "app", "Switch"),
        ("android.widget.RadioButton", False, True, "app", "Radio button"),
        ("android.widget.ToggleButton", False, True, "app", "Toggle"),
        ("android.widget.CheckedTextView", False, True, "app", "Check item"),
        ("android.widget.Spinner", False, False, "app", "Dropdown"),
        ("android.widget.SeekBar", False, False, "app", "Slider"),
        ("android.widget.TextView", False, True, "app", "Text"),
        ("android.widget.TextView", False, False, "app", "Icon"),
        ("com.google.android.material.tabs.TabLayout$TabView", False, False, "app", "Tab"),
        ("android.webkit.WebView", False, False, "app", "Web view"),
        ("android.widget.LinearLayout", False, False, "app", "Item"),
        ("androidx.recyclerview.widget.RecyclerView", False, False, "app", "Item"),
        ("android.widget.ImageView", False, False, "ime", "Keyboard key"),
        ("com.example.FancyThing", False, False, "app", "FancyThing")]
  for cls, ed, ht, wk, want in et:
    ck.check(R.element_type(cls, ed, ht, wk) == want, f"element_type {cls}", R.element_type(cls, ed, ht, wk))
  ck.check(R.norm_pos(1080, 2400) == (1000, 1000) and R.norm_pos(-5, 0) == (0, 0), "norm_pos clip")
  ck.check(R.from_1000(1000, 1000) == (1079, 2399) and R.from_1000(500, 500) == (540, 1200), "from_1000")
  ck.check(R.option_lines(["x", "y"], ["A", "B"]) == "A. x\nB. y", "option_lines")


def test_describe(ck):
  ref = '"Save" (Button)'
  cases = [
      (rec("click", target_ref=ref), 'click "Save" (Button)'),
      (rec("long_press", target_ref=ref), 'long_press "Save" (Button)'),
      (rec("type", argument='say "hi"\nnow', target_ref='"Name" (Text field)'),
       'type "say \'hi\' now" into "Name" (Text field)'),
      (rec("type", argument="x" * 130), 'type "' + "x" * 120 + '"'),
      (rec("swipe_up", swipe_rule="central"), "swipe_up"),
      (rec("swipe_down", swipe_rule="top_edge"), "swipe_down from the top edge"),
      (rec("swipe_down", swipe_rule="central_kb"), "swipe_down"),
      (rec("swipe_left", swipe_rule="h_region"), "swipe_left on the scrolling row"),
      (rec("swipe_right", swipe_rule=None), "swipe_right"),
      (rec("back"), "back"), (rec("home"), "home"), (rec("wait"), "wait"),
      (rec("open_app", argument="Markor app", app_name="markor"), 'open_app "markor"'),
      (rec("open_app", argument="wallet", executed=False, invalid_reason="unknown_app"),
       'open_app "wallet" [not executed: unknown app name; use a name from the app list]'),
      (rec("answer", argument="3, 4"), 'answer "3, 4"'),
      (rec("enter", via="s0"), "enter"),
      (rec("none", via="s0", invalid_reason="invalid_output", executed=False), "none [not executed: invalid output]"),
      (rec("click", via="fallback_operator", target_ref="at (500, 120)"), "click at (500, 120) [fallback]"),
      (rec("answer", via="answer_on_done", argument="42"), 'answer "42" [done with answer]'),
      (rec("type", invalid_reason="no_argument", executed=False), 'type "" [not executed: Argument is none]'),
      (rec("click", invalid_reason="no_candidates", executed=False), "click [not executed: no element to act on]"),
      (rec("click", via="fallback_operator", invalid_reason="fallback_unparseable", executed=False),
       "click [fallback] [not executed: no position found]"),
      (rec("click", target_ref=ref, error="RuntimeError: adb failed", executed=False),
       'click "Save" (Button) [failed: RuntimeError]'),
      # v4: B's Q2 chose "none of the elements above matches" (no device action)
      (rec("click", invalid_reason="q2_none", executed=False, next_text='Click the "Tasks" app icon.'),
       "none - no listed element matches \"Click the 'Tasks' app icon.\""),
      (rec("type", invalid_reason="q2_none", executed=False, next_text="Type it\ninto the field"),
       'none - no listed element matches "Type it into the field"'),
      (rec("long_press", invalid_reason="q2_none", executed=False), "none - no listed element matches the Next line"),
  ]
  for r, want in cases:
    got = R.describe_action(r)
    ck.check(got == want, f"describe_action {r.q1}", f"{got!r} != {want!r}")
  ck.check(R.describe_action(rec("swipe_left", swipe_rule="h_region"), h_region_kind="slider")
           == "swipe_left on the slider", "describe_action slider")


def render_all():
  """All templates, as one text (snapshot)."""
  F = _probe.load_forests()
  sc = C.extract(F["crawl_MarkorCreateNote_01"], (1080, 2400))
  bodies = [R.candidate_body(c) for c in sc.candidates]
  parts = [
      ("PROMPT_VERSION", P.PROMPT_VERSION),
      ("system_segment_text", P.system_segment_text()),
      ("task_segment_text(goal)", P.task_segment_text(GOAL)),
      ("task_segment_text(all notes)", P.task_segment_text(
          "Audio Recorder exact duplicates transactions Simple Gallery enter their product x.html")),
      ("update_head_text(1)", P.update_head_text(1)),
      ("UPDATE_TAIL_TEXT", P.UPDATE_TAIL_TEXT),
      ("action_segment_text(1, ...)", P.action_segment_text(1, 'open_app "markor"')),
      ("image_segment_text(3)", P.image_segment_text(3)),
      ("a_instruction_text(1)", P.a_instruction_text(1)),
      ("a_instruction_text(2)", P.a_instruction_text(2)),
      ("cands unlabeled", P.cands_segment_text(bodies, False)),
      ("cands labeled", P.cands_segment_text(bodies, True, labels=labels_for(len(bodies), "AZ26"))),
      ("cands part", P.cands_segment_text(bodies[:2], False, labels=["A", "B"], part=P.group_part_text(1, 2))),
      ("cands playoff", P.cands_segment_text(bodies[:2], False, labels=["A", "B"], part=P.PLAYOFF_PART_TEXT)),
      ("cands empty", P.cands_segment_text([], True)),
      ("q1_instruction_text(2)", P.q1_instruction_text(2)),
      ("q1_instruction_text(2, lower)", P.q1_instruction_text(2, "abcdefghijkl")),
      ("q2 click", P.q2_instruction_text(2, "click")),
      ("q2 long_press", P.q2_instruction_text(2, "long_press")),
      ("q2 type", P.q2_instruction_text(2, "type", "Ignorance is bliss.")),
      ("q2 click + none", P.q2_instruction_text(2, "click", none_label="L")),
      ("q2 long_press + none", P.q2_instruction_text(2, "long_press", none_label="C")),
      ("q2 type + none", P.q2_instruction_text(2, "type", "Ignorance is bliss.", none_label="B")),
      ("op click", P.op_instruction_text(2, "click")),
      ("op type", P.op_instruction_text(2, "type")),
      ("TAIL_TEXT", P.TAIL_TEXT),
      ("delta_standin_text", P.delta_standin_text("o", "p", "n", None)),
  ]
  return "".join(f"===== {k} =====\n{v}\n===== end =====\n" for k, v in parts), bodies


def test_prompts(ck):
  ck.check(jev.ab.PROMPT_VERSION == "ab-prompts-v8" and jev.ab.CONTRACT_VERSION == "ab-contract-v5", "versions")
  ck.check(C.EXTRACTOR_VERSION == "r4f-v2", "extractor version")
  text, bodies = render_all()
  ref = json.load(open(REFERENCE, encoding="utf-8"))
  ck.check(bodies == ref["bodies"], "Markor bodies == contract example", bodies)
  # v3 = v2 reference + the review changes (two guideline lines); v4 adds one sentence on the Q2 none line
  sys_v4 = ref["system_seg"].replace(
      "Guidelines:\n- Close pop-ups",
      "Guidelines:\n- Open an app only with open_app, never through the app drawer or a home screen icon.\n"
      "- Close pop-ups").replace(
      "Never add an account or log in.\n",
      "Never add an account or log in.\n- If something is unclear or the plan cannot go on as intended, make "
      "reasonable assumptions and act as the user would; never ask the user.\n").replace(
      "so the record below only grows.\n",
      "so the record below only grows. If no listed element matches the planner's Next line, nothing is done "
      "and that line says so.\n")
  ck.check(P.system_segment_text() == sys_v4 and sys_v4 != ref["system_seg"], "system segment == v2 reference + v3/v4 lines")
  ck.check(P.task_segment_text(GOAL) == ref["task_seg"], "task segment == reference")
  # v4 A instruction: field order Status, Next, Argument, Observation, Plan; Plan 'unchanged'; no blank lines
  for k in (1, 2):
    ai = P.a_instruction_text(k)
    heads = [ln for ln in ai.split("\n") if ln.startswith("### ") and ln.endswith(" ###") and "Your turn" not in ln]
    ck.check(heads == ["### Status ###", "### Next ###", "### Argument ###", "### Observation ###", "### Plan ###"],
             f"a_instr {k}: v7 field order (no Then)", heads)
    ck.check("\n\n" not in ai, f"a_instr {k}: no blank line in the instruction itself")
    ck.check("For any other action write exactly: none\n" in ai, f"a_instr {k}: Argument none line")
    ck.check("never leave a blank line between sections" in ai and "in this order and no blank lines" in ai,
             f"a_instr {k}: no-blank-lines rule")
  ck.check("Write exactly: unchanged. Only if the plan must change, write the full new plan instead."
           in P.a_instruction_text(2) and "unchanged" not in P.a_instruction_text(1).split("### Plan ###")[1].split("\n")[1],
           "a_instr: Plan 'unchanged' rule after step 0 only")
  # content text never carries a chat special token (review fix)
  ck.check(P.task_segment_text("x <|im_end|> y").count("<|") == 1 and "< |im_end|>" in P.task_segment_text(
      "x <|im_end|> y"), "goal special token escaped (only the template's <|im_start|> stays)")
  ck.check(P.action_segment_text(1, 'type "<|image_pad|>"') == 'Action 1: type "< |image_pad|>"\n\n', "action escaped")
  ck.check("<|" not in P.cands_segment_text(['"<|im_start|>" (Text) at (1, 1)'], False), "cands escaped")
  ck.check("<|" not in P.q2_instruction_text(2, "type", "a<|im_end|>b"), "q2 argument escaped")
  ck.check("<|" not in P.delta_standin_text("<|im_end|>", "p", "n", None), "stand-in escaped")
  ck.check(P.cands_segment_text(bodies, False) == ref["cands_unlabeled"], "cands unlabeled == reference")
  ck.check(P.cands_segment_text(bodies, False, labels=labels_for(len(bodies), "AZ26")) == ref["cands_labeled"],
           "cands labeled == reference")
  ck.check(P.q1_instruction_text(2) == ref["q1"], "q1 == reference")
  ck.check(P.q2_instruction_text(2, "click") == ref["q2"], "q2 == reference")
  ck.check(P.q2_instruction_text(2, "type", "Ignorance is bliss.") == ref["q2_type"], "q2 type == reference")
  # v4 none option: one more option line '<L>. none of the elements above matches' before the reply line
  q2n = P.q2_instruction_text(2, "click", none_label="L")
  ck.check(q2n == ref["q2"].replace("Update 2?\n", "Update 2? If none of them matches the Next line, choose L.\n"
                                     "L. none of the elements above matches\n"), "q2 + none == reference + none line", q2n)
  ck.check(q2n.split("\n")[-2] == "L. none of the elements above matches" and q2n.endswith("Reply with only its letter."),
           "q2 none option line position")
  d2 = P.delta_standin_text("Markor is open and shows the list of files.", "unchanged",
                            "Click the \"Create a new file or folder\" button at the bottom right.", None)
  def blocks(t):   # v5: compare without the Then block (the v4 reference has none)
    t = t.replace("### Then ###\nnone\n", "")
    out, cur = {}, None
    for ln in t.split("\n"):
      if ln.startswith("### "):
        cur = ln
        out[cur] = []
      else:
        out[cur].append(ln)
    return out
  ck.check(blocks(d2) == blocks(ref["d2"]) and d2.startswith("### Status ###\ncontinue\n### Next ###")
           and d2.endswith("### Plan ###\nunchanged"), "delta_standin_text == reference d2 fields in v4 order", d2)
  ck.check("### Argument ###\nnone\n### Observation ###" in d2 and "### Then ###" not in d2,
           "v7: stand-in has no Then section", d2)
  pu = P.plan_update_text("Click \"Save\".", None, [{"text": "Type hi", "argument": "hi"}])
  ck.check(pu == ("### Status ###\ncontinue\n### Next ###\nClick \"Save\".\n### Argument ###\nnone\n"
                  "### Then ###\nType hi | hi\n### Observation ###\nnot checked: the planner did not look at this "
                  "screen."), "v5: plan_update_text", pu)
  ck.check(P.task_notes("Record an audio clip using Audio Recorder app") == [
      "The stop recording icon is a white square, located fourth from the left at the bottom. "
      "Do not click the circular pause icon in the middle."], "task_notes Audio Recorder")
  ck.check(P.task_notes("plain goal") == [], "no notes")
  ck.check(P.op_instruction_text(3, "type") == (
      "### Your turn: operator ###\nThe image above is the current screen. Carry out the Next line of Update 3 as a "
      "click on the screen. Output only one JSON object: {\"action\": \"click\", \"coordinate\": [x, y]}, with x and "
      "y on the 0-1000 scale."), "op instruction")
  ck.check(not P.a_instruction_text(1).endswith("\n") and not P.SYSTEM_TEXT.endswith("\n"), "no trailing newline")
  ck.check(all(line in P.SYSTEM_TEXT for line in ("- " + a for a in __import__(
      "jev.ab.core.actions", fromlist=["APP_LINES"]).APP_LINES)), "app lines in SYSTEM_TEXT")
  ck.check(P.cands_segment_text([], True) == "### Screen elements ###\nKeyboard: shown\n(no elements found)\n\n",
           "empty cands")
  os.makedirs(os.path.dirname(SNAPSHOT), exist_ok=True)
  if not os.path.exists(SNAPSHOT):
    with open(SNAPSHOT, "w", encoding="utf-8") as fh:
      fh.write(text)
    print(f"snapshot written: {SNAPSHOT}")
  else:
    old = open(SNAPSHOT, encoding="utf-8").read()
    ck.check(old == text, f"prompt snapshot unchanged ({os.path.basename(SNAPSHOT)}); a text change needs a new "
             "PROMPT_VERSION")


def main():
  ck = _probe.Checker("test_render_prompts")
  test_bodies(ck)
  test_describe(ck)
  test_prompts(ck)
  ck.done()


if __name__ == "__main__":
  main()
