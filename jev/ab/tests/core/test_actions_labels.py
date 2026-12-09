"""CORE test 6 (part): labels / plan_groups, resolve_app, normalize_argument, q1_allowed / apply_q1_mask,
swipe_path golden paths, type_plan table, smart_resize vs qwen_vl_utils.

Run: <PY> jev/ab/tests/core/test_actions_labels.py
"""
import math
import os
import random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _probe  # noqa: E402

from jev.ab.core import actions as A  # noqa: E402
from jev.ab.core import candidates as C  # noqa: E402
from jev.ab.core import labels as L  # noqa: E402
from jev.ab.core.image import MA3_CLIENT_RESIZE, smart_resize  # noqa: E402
from jev.ab.core.types import Candidate, ScreenCandidates  # noqa: E402

UP = os.path.join(_probe.J, "upstream", "MobileAgent", "Mobile-Agent-v3.5", "android_world_v3.5")


def test_labels(ck):
  ck.check(L.labels_for(3, "AZ26") == ["A", "B", "C"] and len(L.labels_for(62, "AZaz09_62")) == 62, "labels_for")
  ck.check(L.labels_for(0, "AZ26") == [], "labels_for 0")
  for bad in ((27, "AZ26"), (63, "AZaz09_62"), (1, "nope")):
    try:
      L.labels_for(*bad)
      ck.check(False, f"labels_for {bad} raises")
    except ValueError:
      ck.check(True, "raises")
  ck.check(len(L.EXPECTED_IDS["AZ26"]) == 26 and len(L.EXPECTED_IDS["AZaz09_62"]) == 62, "expected ids")
  for size in (26, 62):
    for n in range(0, 201):
      g = L.plan_groups(n, size)
      if n == 0:
        ck.check(g == [], "plan_groups 0")
        continue
      G = math.ceil(n / size)
      lens = [x[1] for x in g]
      offs = [x[0] for x in g]
      ok = (len(g) == G and sum(lens) == n and max(lens) <= size and max(lens) - min(lens) <= 1
            and lens == sorted(lens, reverse=True) and offs == [sum(lens[:i]) for i in range(G)])
      ck.check(ok, f"plan_groups({n},{size})", g)
  ck.check(L.plan_groups(30, 26) == [(0, 15), (15, 15)] and L.plan_groups(53, 26) == [(0, 18), (18, 18), (36, 17)],
           "plan_groups examples")


def test_apps(ck):
  ck.check(len(A.APP_NAMES) == 20 and len(set(A.APP_NAMES)) == 20, "20 app names")
  # APP_LINES verbatim from upstream ALL_APPS (parsed from the source text, no android_world import)
  src = open(os.path.join(UP, "android_world", "agents", "mobile_agent_v3_agent.py"), encoding="utf-8").read()
  block = src[src.index("ALL_APPS = ["):]
  block = block[:block.index("]") + 1]
  up_lines = [l.strip().rstrip(",").strip('"') for l in block.splitlines()[1:-1] if l.strip()]
  ck.check(up_lines == A.APP_LINES, "APP_LINES == upstream ALL_APPS", up_lines[:2])
  for n in A.APP_NAMES:
    ck.check(A.resolve_app(n) == n, f"canonical {n}")
    ck.check(A.resolve_app(f'"{n.title()} App."') == n, f"decorated {n}", A.resolve_app(f'"{n.title()} App."'))
  for k, v in A.APP_ALIASES.items():
    ck.check(A.resolve_app(k) == v and v in A.APP_NAMES, f"alias {k}")
  for neg in ("wallet", "watch", "scanner", "notes", "music", "", None, "  ", "simple", "chrom", "markor2"):
    ck.check(A.resolve_app(neg) is None, f"negative {neg!r}", A.resolve_app(neg))
  ck.check(A.resolve_app("  Simple   Calendar  Pro ") == "simple calendar pro", "collapse spaces")
  ck.check(A.resolve_app("`clock app`") == "clock", "backticks + app")
  # normalize_argument
  cases = [(None, None), ("", None), ("  none ", None), ("None", None), ("N/A", None), ("null", None), ("-", None),
           ('"none"', None), ("none.", None), ('"Ignorance is bliss."', "Ignorance is bliss."),
           ("'x'", "x"), ("`markor`", "markor"), ("“quoted”", "quoted"), ("  text  ", "text"),
           ('"unbalanced', '"unbalanced'), ("3, 4", "3, 4"), ("0", "0")]
  for raw, want in cases:
    ck.check(A.normalize_argument(raw) == want, f"normalize_argument {raw!r}", A.normalize_argument(raw))


def test_q1_mask(ck):
  names = A.Q1_NAMES
  ck.check(len(names) == 12 and names[0] == "click" and names[-1] == "wait", "Q1_NAMES")
  for arg in (None, "x"):
    for n in (0, 3):
      for fb in (False, True):
        al = A.q1_allowed(arg, n, fb)
        for nm in names:
          want = None
          if nm in A.ARG_TYPES and arg is None:
            want = "no_argument"
          if nm in ("click", "long_press") and n == 0 and not fb:
            want = "no_candidates"
          ck.check(al[nm] == want, f"q1_allowed {arg} {n} {fb} {nm}", al[nm])
  probs = [0.05] * 12
  probs[2] = 0.45     # type
  probs[0] = 0.20     # click
  al = A.q1_allowed(None, 5, False)
  masked, choice, changed = A.apply_q1_mask(probs, al)
  ck.check(choice == 0 and changed and abs(sum(masked) - 1) < 1e-9 and masked[2] == 0.0, "mask type -> click",
           (choice, masked))
  masked, choice, changed = A.apply_q1_mask(probs, A.q1_allowed("x", 5, False))
  ck.check(choice == 2 and not changed, "no mask")
  tie = [0.0] * 12
  tie[3] = tie[4] = 0.5
  ck.check(A.apply_q1_mask(tie, A.q1_allowed("x", 5, False))[1] == 3, "tie -> lowest index")
  zero = [0.0] * 12
  zero[2] = 1.0
  m, ch, chg = A.apply_q1_mask(zero, A.q1_allowed(None, 0, False))
  ck.check(ch == 3 and chg and abs(sum(m) - 1) < 1e-9, "all allowed zero -> uniform over allowed", (ch, m))


def sc_with(scroll=None, kb=False, cands=(), wh=(1080, 2400)):
  return ScreenCandidates(candidates=list(cands), screen_wh=wh, keyboard_visible=kb, popup_active=False,
                          popup_modal=None, popup_area_frac=None, app_content=True, top_package="p",
                          scroll=scroll or {"h_region": None, "n_h_regions": 0, "v_can_scroll_up": True,
                                            "webview": False},
                          n_raw=len(cands), dropped={}, windows=[], extractor_version=C.EXTRACTOR_VERSION)


def test_swipe(ck):
  s = sc_with()
  ck.check(A.swipe_path("swipe_up", s) == ([540, 1500, 540, 700], "central"), "central up")
  ck.check(A.swipe_path("swipe_down", s) == ([540, 700, 540, 1500], "central"), "central down (can scroll up)")
  ck.check(A.swipe_path("swipe_left", s) == ([900, 1200, 180, 1200], "central"), "central left")
  ck.check(A.swipe_path("swipe_right", s) == ([180, 1200, 900, 1200], "central"), "central right")
  top = sc_with({"h_region": None, "n_h_regions": 0, "v_can_scroll_up": False, "webview": False})
  ck.check(A.swipe_path("swipe_down", top) == ([540, 5, 540, 1500], "top_edge"), "top edge")
  ck.check(A.swipe_path("swipe_up", top) == ([540, 1500, 540, 700], "central"), "up stays central")
  web = sc_with({"h_region": None, "n_h_regions": 0, "v_can_scroll_up": False, "webview": True})
  ck.check(A.swipe_path("swipe_down", web) == ([540, 700, 540, 1500], "central"), "webview -> central")
  kb = sc_with({"h_region": None, "n_h_regions": 0, "v_can_scroll_up": False, "webview": False}, kb=True)
  ck.check(A.swipe_path("swipe_down", kb) == ([540, 500, 540, 1300], "central_kb"), "kb down")
  ck.check(A.swipe_path("swipe_up", kb) == ([540, 1300, 540, 500], "central_kb"), "kb up")
  scr = sc_with({"h_region": {"kind": "scroller", "class": "android.widget.HorizontalScrollView",
                              "bbox": [0, 300, 1000, 400]}, "n_h_regions": 1, "v_can_scroll_up": True,
                 "webview": False})
  ck.check(A.swipe_path("swipe_left", scr) == ([800, 350, 200, 350], "h_region"), "scroller left",
           A.swipe_path("swipe_left", scr))
  ck.check(A.swipe_path("swipe_right", scr) == ([200, 350, 800, 350], "h_region"), "scroller right")
  sl = sc_with({"h_region": {"kind": "slider", "class": "android.widget.SeekBar", "bbox": [100, 500, 900, 560]},
                "n_h_regions": 1, "v_can_scroll_up": True, "webview": False})
  ck.check(A.swipe_path("swipe_left", sl) == ([780, 530, 101, 530], "h_region"), "slider left",
           A.swipe_path("swipe_left", sl))
  ck.check(A.swipe_path("swipe_right", sl) == ([220, 530, 898, 530], "h_region"), "slider right",
           A.swipe_path("swipe_right", sl))
  half = sc_with(wh=(540, 1200))
  ck.check(A.swipe_path("swipe_up", half) == ([270, 750, 270, 350], "central"), "scaled to screen")
  try:
    A.swipe_path("click", s)
    ck.check(False, "swipe_path rejects non-swipe")
  except ValueError:
    ck.check(True, "rejects")
  # probe states: every path inside the screen; SeekBar state
  F = _probe.load_forests()
  for sid, f in F.items():
    sc = C.extract(f, (1080, 2400))
    for nm in A.SWIPE_NAMES:
      p, rule = A.swipe_path(nm, sc)
      ck.check(all(0 <= v < 2400 for v in p) and 0 <= p[0] < 1080 and 0 <= p[2] < 1080, f"path in screen {sid}")


def ed(uid, bbox, text_empty, tap=None, moved=False, editable=True):
  l, t, r, b = bbox
  return Candidate(idx=0, uid=uid, window_id=1, window_kind="app", window_layer=0, unique_id=int(uid.split(":")[1]),
                   package="p", class_name="android.widget.EditText", etype="Text field", bbox=bbox,
                   tap=tap or ((l + r) // 2, (t + b) // 2), tap_moved=moved, z=(0, 1), label="x",
                   label_source="text", context="", clickable=True, long_clickable=False, editable=editable,
                   checkable=False, checked=False, selected=False, empty_field=editable and text_empty, hint="",
                   fixes=[])


def test_type_plan(ck):
  a = ed("1:1", (0, 300, 1000, 400), True)
  b = ed("1:2", (0, 500, 1000, 600), False)
  btn = ed("1:3", (0, 700, 200, 800), False, editable=False)
  kb2 = sc_with(kb=True, cands=[a, b, btn])
  nokb = sc_with(kb=False, cands=[a, b, btn])
  ck.check(A.type_plan(None, kb2, None) == ("cursor_no_field", None), "no target")
  prev_same = {"q1": "click", "target_uid": "1:2", "target_bbox": (0, 500, 1000, 600), "executed": True}
  ck.check(A.type_plan(b, kb2, prev_same) == ("cursor", None), "cursor: same uid")
  prev_iou = {"q1": "click", "target_uid": "9:9", "target_bbox": (0, 505, 1000, 600), "executed": True}
  ck.check(A.type_plan(b, kb2, prev_iou) == ("cursor", None), "cursor: IoU >= 0.5")
  prev_other = {"q1": "click", "target_uid": "1:1", "target_bbox": (0, 300, 1000, 400), "executed": True}
  ck.check(A.type_plan(b, kb2, prev_other) == ("tap_end", (988, 550)), "tap_end when previous went elsewhere",
           A.type_plan(b, kb2, prev_other))
  ck.check(A.type_plan(a, kb2, prev_iou) == ("tap", a.tap), "tap empty field")
  ck.check(A.type_plan(b, nokb, prev_same) == ("tap_end", (988, 550)), "keyboard hidden -> tap_end")
  not_exec = dict(prev_same, executed=False)
  ck.check(A.type_plan(b, kb2, not_exec)[0] == "tap_end", "prev not executed")
  swipe_prev = dict(prev_same, q1="swipe_up")
  ck.check(A.type_plan(b, kb2, swipe_prev)[0] == "tap_end", "prev swipe")
  only = sc_with(kb=True, cands=[b, btn])
  ck.check(A.type_plan(b, only, {"q1": "type", "target_uid": None, "target_bbox": None, "executed": True})
           == ("cursor", None), "cursor: only editable")
  mv = ed("1:4", (0, 900, 1000, 1000), False, tap=(100, 950), moved=True)
  ck.check(A.type_plan(mv, nokb, None) == ("tap_end", (100, 950)), "tap_end uses tap when moved")
  tiny = ed("1:5", (0, 900, 10, 1000), False)
  ck.check(A.type_plan(tiny, nokb, None) == ("tap_end", (1, 950)), "tap_end clamps to l+1")
  ck.check(A.type_plan(btn, nokb, None) == ("tap", btn.tap), "non-editable -> tap")
  ck.check(abs(A.bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9, "iou")


def test_smart_resize(ck):
  ck.check(smart_resize(2400, 1080, **MA3_CLIENT_RESIZE) == (2408, 1092), "2400x1080 -> 2408x1092")
  try:
    from qwen_vl_utils import smart_resize as ref  # imports torch / torchvision
  except Exception as e:  # pylint: disable=broad-except
    ck.skip("smart_resize vs qwen_vl_utils", f"qwen_vl_utils not importable ({type(e).__name__}: {e})"[:200])
    return
  rng = random.Random(0)
  sizes = [(rng.randint(28, 5000), rng.randint(28, 5000)) for _ in range(190)]
  sizes += [(2400, 1080), (1080, 2400), (28, 28), (10, 10), (50000, 300), (3000, 3000), (1, 100), (100, 1),
            (4000, 4000), (2408, 1092)]
  n = 0
  for h, w in sizes:
    for kw in (MA3_CLIENT_RESIZE, dict(factor=32, min_pixels=None, max_pixels=None)):
      try:
        want = ref(h, w, **kw)
      except Exception as e:  # pylint: disable=broad-except
        want = type(e).__name__
      try:
        got = smart_resize(h, w, **kw)
      except Exception as e:  # pylint: disable=broad-except
        got = type(e).__name__
      ck.check(got == want, f"smart_resize {h}x{w} {kw}", (got, want))
      n += 1
  print(f"smart_resize: {n} (size, setting) pairs compared with qwen_vl_utils")


def main():
  ck = _probe.Checker("test_actions_labels")
  test_labels(ck)
  test_apps(ck)
  test_q1_mask(ck)
  test_swipe(ck)
  test_type_plan(ck)
  test_smart_resize(ck)
  ck.done()


if __name__ == "__main__":
  main()
