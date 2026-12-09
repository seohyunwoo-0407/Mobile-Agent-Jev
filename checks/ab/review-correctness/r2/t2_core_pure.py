"""Review (correctness): pure CORE checks (parser, args, apps, swipes, masks, labels). stdlib only.

Run: cd J && PYTHONDONTWRITEBYTECODE=1 APY checks/ab/review-correctness/t2_core_pure.py
"""
import json
import os
import sys

sys.dont_write_bytecode = True
J = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, J)

from jev.ab.core import actions as A  # noqa: E402
from jev.ab.core import labels as L  # noqa: E402
from jev.ab.core import render as R  # noqa: E402
from jev.ab.core.parse_a import parse_a  # noqa: E402
from jev.ab.core.types import ScreenCandidates  # noqa: E402

res = {}

# ---- parser on adversarial outputs
CASES = {
    "status_word_in_obs_line": "### Observation ###\nStatus: Wi-Fi is now on.\n### Plan ###\nunchanged\n### Next ###\n"
                               "Go back.\n### Argument ###\nnone\n### Status ###\ndone",
    "next_colon_in_plan": "### Observation ###\nok\n### Plan ###\n1. Open app\nNext: tap Save\n### Next ###\nClick Save.\n"
                          "### Argument ###\nnone\n### Status ###\ncontinue",
    "argument_colon_line_in_next": "### Observation ###\nok\n### Plan ###\nunchanged\n### Next ###\nType the name.\n"
                                   "Argument: John\n### Argument ###\nJohn Smith\n### Status ###\ncontinue",
    "status_done_with_period": "### Observation ###\no\n### Plan ###\np\n### Next ###\nn\n### Argument ###\n42\n"
                               "### Status ###\nDone.",
    "status_not_done": "### Observation ###\no\n### Plan ###\np\n### Next ###\nn\n### Argument ###\nnone\n"
                       "### Status ###\nnot done yet",
    "status_completed_negated": "### Observation ###\no\n### Plan ###\np\n### Next ###\nn\n### Argument ###\nnone\n"
                                "### Status ###\ncannot tell, continue",
    "argument_quoted_none": "### Observation ###\no\n### Plan ###\np\n### Next ###\nn\n### Argument ###\n\"none\"\n"
                            "### Status ###\ncontinue",
    "argument_None_dot": "### Observation ###\no\n### Plan ###\np\n### Next ###\nn\n### Argument ###\nNone.\n"
                         "### Status ###\ncontinue",
    "argument_answer_none_legit": "### Observation ###\no\n### Plan ###\np\n### Next ###\nanswer\n### Argument ###\n"
                                  "None\n### Status ###\ndone",
    "argument_multiline": "### Observation ###\no\n### Plan ###\np\n### Next ###\nn\n### Argument ###\nline1\nline2\n"
                          "### Status ###\ncontinue",
    "thought_first": "### Thought ###\nlet me think\n### Observation ###\no\n### Plan ###\np\n### Next ###\nn\n"
                     "### Argument ###\nnone\n### Status ###\ncontinue",
    "plan_list_with_status_item": "### Observation ###\no\n### Plan ###\n1. Open\nStatus: pending until saved\n"
                                  "### Next ###\nn\n### Argument ###\nnone\n### Status ###\ndone",
    "empty": "",
}
pr = {}
for k, t in CASES.items():
    f = parse_a(t)
    pr[k] = {"status": f.status, "status_raw": f.status_raw, "argument": f.argument, "next": f.next,
             "errors": f.parse_errors}
res["parse_a"] = pr

# ---- app resolution
apps = {}
for s in ["Tasks", "tasks app", "Simple Calendar Pro", "Calendar.", "'markor'", "Markor app.", "Files", "Phone",
          "Google Maps", "osmand", "OsmAnd~", "Retro Music Player", "Pro Expense", "Expense Manager", "contacts",
          "Simple SMS Messenger", "SMS", "Messages app", "Joplin", "VLC", "Audio Recorder", "camera", "Chrome",
          "settings", "Settings app", "Clock", "broccoli - recipe app", "Simple Gallery Pro", "Simple Draw Pro",
          "OpenTracks", "Open Tracks", "markor, then create a note"]:
    apps[s] = A.resolve_app(s)
res["resolve_app"] = apps

# ---- labels / plan_groups
res["plan_groups"] = {n: L.plan_groups(n, 26) for n in (27, 52, 53, 120, 676, 677)}

# ---- swipe paths on 1080x2400
def sc(**kw):
    base = dict(screen_wh=[1080, 2400], candidates=[], keyboard_visible=False, scroll={})
    base.update(kw)
    try:
        return ScreenCandidates(**base)
    except TypeError:
        o = type("SC", (), {})()
        for k2, v in base.items():
            setattr(o, k2, v)
        return o

sw = {}
for name in A.SWIPE_NAMES:
    for label, s in {"plain_top": sc(), "can_scroll_up": sc(scroll={"v_can_scroll_up": True}),
                     "kb": sc(keyboard_visible=True),
                     "h_scroller": sc(scroll={"h_region": {"kind": "scroller", "bbox": [0, 300, 1080, 420]}}),
                     "h_slider": sc(scroll={"h_region": {"kind": "slider", "bbox": [100, 1000, 980, 1060]}})}.items():
        path, rule = A.swipe_path(name, s)
        dx, dy = path[2] - path[0], path[3] - path[1]
        finger = ("up" if dy < 0 else "down") if abs(dy) >= abs(dx) else ("left" if dx < 0 else "right")
        sw[f"{name}/{label}"] = {"path": path, "rule": rule, "finger": finger,
                                 "dir_ok": finger == name.split("_")[1]}
res["swipe"] = sw

# ---- q1 mask
probs = [0.0] * 12
probs[A.Q1_NAMES.index("type")] = 0.9
probs[A.Q1_NAMES.index("click")] = 0.1
m = A.apply_q1_mask(probs, A.q1_allowed(None, 5, False))
res["q1_mask_type_without_arg"] = {"choice": A.Q1_NAMES[m[1]], "changed": m[2]}
m = A.apply_q1_mask(probs, A.q1_allowed("a description of the button", 5, False))
res["q1_mask_type_with_description_arg"] = {"choice": A.Q1_NAMES[m[1]], "changed": m[2]}

# ---- from_1000 / norm_pos round trip on 1080x2400
bad = []
for x in range(0, 1001, 7):
    for y in range(0, 1001, 13):
        px, py = R.from_1000(x, y, (1080, 2400))
        if not (0 <= px < 1080 and 0 <= py < 2400):
            bad.append((x, y, px, py))
res["from_1000_out_of_screen"] = len(bad)

# ---- clean_argument for answers with quotes / semicolons
res["clean_argument"] = R.clean_argument('3/4 cup; "x"\nnext')

print(json.dumps(res, indent=1, ensure_ascii=False))
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"), exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "t2_core_pure.json"), "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False, default=str)
