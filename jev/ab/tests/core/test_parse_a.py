"""CORE test 6 (part): parse_a golden cases (v4 field order Status, Next, Argument, Observation, Plan;
well-formed, header styles, missing / duplicate fields, optional Plan, truncation and cut fields, blank
lines, field order, quoted Argument, multi-line Plan, extra prose, Thought, status synonyms, malformed).

Run: <PY> jev/ab/tests/core/test_parse_a.py
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _probe  # noqa: E402

from jev.ab.core.parse_a import missing_fields, parse_a  # noqa: E402
from jev.ab.core.prompts import delta_standin_text  # noqa: E402

# v4 field order: Status, Next, Argument, Observation, Plan (Plan optional / may be cut)
WF = ("### Status ###\ncontinue\n### Next ###\nClick the \"Create a new file or folder\" button at the bottom right.\n"
      "### Argument ###\nnone\n### Observation ###\nMarkor is open and shows the list of files.\n### Plan ###\n"
      "unchanged")
OLD_ORDER = ("### Observation ###\no\n### Plan ###\np\n### Next ###\nn\n### Argument ###\nnone\n### Status ###\n"
             "done")
REQ = ["missing:status", "missing:next", "missing:argument", "missing:observation"]


def F(obs="o", plan="p", nxt="n", arg="none", status="continue"):
  return delta_standin_text(obs, plan, nxt, arg, status)


# (name, text, truncated, expected {field: value, 'errors': [...]} subset)
CASES = [
    ("well_formed", WF, False, dict(observation="Markor is open and shows the list of files.", plan="unchanged",
                                    next='Click the "Create a new file or folder" button at the bottom right.',
                                    argument=None, argument_raw="none", status="continue", status_raw="continue",
                                    plan_state="unchanged", cut_fields=[], truncated=False, blank_lines=0,
                                    field_order=["status", "next", "argument", "observation", "plan"],
                                    errors=[])),
    ("well_formed_first_step", F(plan="1. Open Markor.\n2. Create the note.\n3. Save.", arg="markor"), False,
     dict(plan="1. Open Markor.\n2. Create the note.\n3. Save.", argument="markor", plan_state="written",
          errors=[])),
    ("old_order_v3", OLD_ORDER, False, dict(status="done", plan="p", errors=["field_order"])),
    ("no_space_headers", "###Status###\ndone\n###Next###\nn\n###Argument###\nnone\n###Observation###\no\n###Plan###\np",
     False, dict(status="done", errors=[])),
    ("lowercase_headers", WF.replace("### Observation ###", "### observation ###").replace("### Status ###",
                                                                                           "### STATUS ###"),
     False, dict(errors=[], status="continue")),
    ("colon_style", "Status: continue\nNext: click Save\nArgument: none\nObservation: o\nPlan: unchanged", False,
     dict(observation="o", plan="unchanged", next="click Save", argument=None, errors=["header_style:colon"])),
    ("markdown_style", "## Status\ndone\n## Next\nn\n## Argument\nnone\n## Observation\no\n## Plan\np", False,
     dict(status="done", errors=["header_style:markdown"])),
    ("markdown_colon", "### Status:\ndone\n### Next:\nn\n### Argument:\nnone\n### Observation:\no\n### Plan:\np",
     False, dict(status="done", errors=["header_style:markdown"])),
    ("bold_style", "**Status**\ncontinue\n**Next**\nn\n**Argument**\nnone\n**Observation**\no\n**Plan**\np", False,
     dict(observation="o", errors=["header_style:bold"])),
    ("bold_colon_inline", "**Status:** done\n**Next:** n\n**Argument:** x\n**Observation:** o\n**Plan:** p", False,
     dict(observation="o", argument="x", status="done", errors=["header_style:bold"])),
    ("mixed_styles", "### Status ###\ncontinue\nNext: n\n**Argument**\nnone\n### Observation ###\no\n### Plan ###\np",
     False, dict(next="n", errors=["header_style:colon", "header_style:bold"])),
    ("missing_status", WF.split("### Next ###", 1)[1].join(["### Next ###", ""]), False,
     dict(status="continue", status_raw=None, errors=["missing:status"])),
    ("missing_argument", F().replace("### Argument ###\nnone\n", ""), False,
     dict(argument=None, argument_raw=None, errors=["missing:argument"])),
    ("missing_plan_ok", F().rsplit("\n### Plan ###", 1)[0], False,
     dict(plan=None, plan_state="missing", errors=[])),
    ("missing_several", "### Next ###\nClick OK", False,
     dict(next="Click OK", errors=["missing:status", "missing:argument", "missing:observation"])),
    ("truncated_mid_plan", F(plan="1. Open the app.\n2. Find the"), True,
     dict(plan="1. Open the app.\n2. Find the", status="continue", plan_state="cut", cut_fields=["plan"],
          truncated=True, errors=[])),
    ("truncated_at_plan_header", F().rsplit("\n", 1)[0], True,
     dict(plan="", plan_state="cut", cut_fields=["plan"], errors=[])),
    ("truncated_mid_observation", "### Status ###\ncontinue\n### Next ###\nn\n### Argument ###\nnone\n"
                                  "### Observation ###\nThe list shows", True,
     dict(observation="The list shows", plan=None, plan_state="missing", cut_fields=["observation", "plan"],
          errors=["truncated"])),
    ("truncated_mid_next", "### Status ###\ncontinue\n### Next ###\nClick the", True,
     dict(next="Click the", cut_fields=["next", "argument", "then", "observation", "plan"],
          errors=["missing:argument", "missing:observation", "truncated"])),
    ("truncated_complete", WF, True, dict(plan_state="cut", cut_fields=["plan"], errors=[])),
    ("then_three", "### Status ###\ncontinue\n### Next ###\nClick A.\n### Argument ###\nnone\n### Then ###\n"
     "1. Click B | none\n- Type \"hi there\" into Title | \"hi there\"\nOpen Contacts | Contacts\nClick D | none\n"
     "### Observation ###\nok\n### Plan ###\nunchanged", False,
     dict(then_steps=[{"text": "Click B", "argument": None, "action": "click"},
                      {"text": "Type \"hi there\" into Title", "argument": "hi there", "action": "type"},
                      {"text": "Open Contacts", "argument": "Contacts", "action": None}], errors=[])),
    ("then_actions", "### Status ###\ncontinue\n### Next ###\nClick A.\n### Argument ###\nnone\n### Then ###\n"
     "swipe up on the list | none\nlong press \"Note 1\" | none\nopen_app Contacts | Contacts\n"
     "### Observation ###\nok\n### Plan ###\nunchanged", False,
     dict(then_steps=[{"text": "swipe up on the list", "argument": None, "action": "swipe_up"},
                      {"text": "long press \"Note 1\"", "argument": None, "action": "long_press"},
                      {"text": "open_app Contacts", "argument": "Contacts", "action": "open_app"}], errors=[])),
    ("then_none", "### Status ###\ncontinue\n### Next ###\nClick A.\n### Argument ###\nnone\n### Then ###\nnone\n"
     "### Observation ###\nok\n### Plan ###\nunchanged", False, dict(then_steps=[], then="none", errors=[])),
    ("then_cut", "### Status ###\ncontinue\n### Next ###\nClick A.\n### Argument ###\nnone\n### Then ###\n"
     "Click B | none\nType hel", True,
     dict(then_steps=[{"text": "Click B", "argument": None, "action": "click"}],
          cut_fields=["then", "observation", "plan"],
          errors=["missing:observation", "truncated"])),
    ("quoted_argument", F(arg='"Ignorance is bliss."'), False,
     dict(argument="Ignorance is bliss.", argument_raw='"Ignorance is bliss."', errors=[])),
    ("single_quoted_argument", F(arg="'2023_01_26_wise_yacht.md'"), False,
     dict(argument="2023_01_26_wise_yacht.md", errors=[])),
    ("backtick_argument", F(arg="`pro expense`"), False, dict(argument="pro expense", errors=[])),
    ("argument_none_variants", F(arg="None."), False, dict(argument=None, errors=[])),
    ("argument_na", F(arg="N/A"), False, dict(argument=None, errors=[])),
    ("argument_multiline", F(arg="line one\nline two"), False, dict(argument="line one\nline two", errors=[])),
    ("argument_answer_list", F(arg="3, 7, 12", status="done"), False,
     dict(argument="3, 7, 12", status="done", errors=[])),
    ("multi_line_plan_blank_lines", F(plan="1. a\n\n2. b\n"), False,
     dict(plan="1. a\n\n2. b", blank_lines=1, errors=[])),
    ("blank_lines_between_sections", WF.replace("\n###", "\n\n###"), False, dict(blank_lines=4, errors=[])),
    ("plan_unchanged_variants", F(plan="Unchanged."), False, dict(plan_state="unchanged", errors=[])),
    ("plan_empty", F(plan=""), False, dict(plan_state="empty", errors=[])),
    ("prefix_prose", "Sure, here is the update.\n" + WF, False, dict(errors=["prefix_text"])),
    ("blank_prefix_ok", "\n\n" + WF, False, dict(errors=[], blank_lines=0)),
    ("trailing_prose_in_plan", WF + "\nI will now click the button.", False,
     dict(plan="unchanged\nI will now click the button.", plan_state="written", errors=[])),
    ("status_trailing_text", F(status="continue\nI will click"), False, dict(errors=["trailing_text"])),
    ("thought_present", "### Thought ###\nI think...\n" + WF, False, dict(errors=["thought_present"])),
    ("thought_between", WF.replace("### Next ###", "### Thought ###\nhmm\n### Next ###"), False,
     dict(plan="unchanged", errors=["thought_present"])),
    ("duplicate_field", WF.replace("### Argument ###", "### Next ###\nsecond next\n### Argument ###"), False,
     dict(next='Click the "Create a new file or folder" button at the bottom right.',
          errors=["duplicate:next"])),
    ("status_done", F(status="done"), False, dict(status="done", errors=[])),
    ("status_completed", F(status="Completed."), False, dict(status="done", status_raw="Completed.", errors=[])),
    ("status_finished", F(status="finished"), False, dict(status="done", errors=[])),
    ("status_success", F(status="SUCCESS"), False, dict(status="done", errors=[])),
    ("status_infeasible", F(status="infeasible"), False, dict(status="infeasible", errors=[])),
    ("status_impossible", F(status="Impossible - the app is missing"), False, dict(status="infeasible", errors=[])),
    ("status_failed", F(status="failed"), False, dict(status="infeasible", errors=[])),
    ("status_in_progress", F(status="in_progress"), False, dict(status="continue", errors=[])),
    ("status_in_progress_space", F(status="In progress"), False, dict(status="continue", errors=[])),
    ("status_ongoing", F(status="ongoing"), False, dict(status="continue", errors=[])),
    ("status_with_copied_hint", F(status="done (the request is fully completed)"), False,
     dict(status="done", errors=[])),
    ("status_bold", F(status="**done**"), False, dict(status="done", errors=[])),
    ("status_unknown", F(status="maybe"), False, dict(status="continue", errors=["status_unknown:maybe"])),
    ("status_empty", F(status=""), False, dict(status="continue", errors=["status_unknown:"])),
    ("empty", "", False, dict(status="continue", errors=["empty"] + REQ)),
    ("whitespace_only", "  \n \n", False, dict(errors=["empty"] + REQ)),
    ("no_headers_prose", "Click the Save button.", False, dict(next=None, errors=["prefix_text"] + REQ)),
    ("header_inline_value", "### Status ### done\n### Next ### n\n### Argument ### none\n### Observation ### o\n"
                            "### Plan ### p", False, dict(observation="o", status="done", errors=[])),
    ("four_hashes", WF.replace("### Plan ###", "#### Plan ####"), False,
     dict(plan="unchanged", errors=["header_style:markdown"])),
    ("not_a_header", F(obs="### Planning ahead is good"), False, dict(observation="### Planning ahead is good",
                                                                      errors=[])),
    ("plan_word_in_value", F(nxt="Next, open the Plan tab."), False, dict(next="Next, open the Plan tab.", errors=[])),
    ("crlf", WF.replace("\n", "\r\n"), False, dict(status="continue", errors=[])),
    ("json_garbage", '{"action": "click", "coordinate": [1, 2]}', True,
     dict(cut_fields=["status", "next", "argument", "then", "observation", "plan"],
          errors=["prefix_text"] + REQ + ["truncated"])),
]


def main():
  ck = _probe.Checker("test_parse_a")
  for name, text, trunc, exp in CASES:
    f = parse_a(text, truncated=trunc)
    errs = exp.get("errors")
    if errs is not None:
      ck.check(f.parse_errors == errs, f"{name}: errors", f"{f.parse_errors} != {errs}")
      ck.check(f.well_formed == (errs == []), f"{name}: well_formed")
    for k, v in exp.items():
      if k == "errors":
        continue
      ck.check(getattr(f, k) == v, f"{name}: {k}", f"{getattr(f, k)!r} != {v!r}")
    ck.check(f.status in ("continue", "done", "infeasible"), f"{name}: status normalised")
    d = f.to_dict()
    ck.check(list(d) == ["observation", "plan", "next", "argument", "status", "status_raw", "argument_raw",
                         "parse_errors", "well_formed", "truncated", "cut_fields", "plan_state", "blank_lines",
                         "field_order", "then", "then_steps"], f"{name}: to_dict keys")
  ck.check(missing_fields(parse_a("### Next ###\nx")) == ["status", "argument", "observation"],
           "missing_fields helper (v4: Plan is optional)")
  print(f"{len(CASES)} golden cases")
  ck.check(len(CASES) >= 30, ">= 30 cases")
  ck.done()


if __name__ == "__main__":
  main()
