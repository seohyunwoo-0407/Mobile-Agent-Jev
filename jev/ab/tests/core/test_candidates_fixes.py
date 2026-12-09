"""CORE tests 2 and 2b: fix acceptance states, keyboard, sorting, hit test, synthetic overlaps, scroll regions.

Run: <PY> jev/ab/tests/core/test_candidates_fixes.py
"""
import collections
import gzip
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _probe  # noqa: E402

from jev.ab.core import candidates as C  # noqa: E402
from jev.ab.core import forest as fr  # noqa: E402
from jev.ab.core.render import candidate_body  # noqa: E402

WH = _probe.WH


def labels(sc):
  return [c.label for c in sc.candidates]


def without(fx):
  return tuple(x for x in C.ALL_FIXES if x != fx)


def node(uid, box, cls="android.view.View", children=None, order=1, **flags):
  n = {"unique_id": uid, "class_name": cls, "package_name": "test.app", "is_visible_to_user": True,
       "is_enabled": True, "drawing_order": order,
       "bounds_in_screen": {"left": box[0], "top": box[1], "right": box[2], "bottom": box[3]}}
  if children:
    n["child_ids"] = children
  n.update(flags)
  if n.get("unique_id") == 0:
    del n["unique_id"]
  return n


def window(wid, layer, nodes, bounds=(0, 0, 1080, 2400), wtype="TYPE_APPLICATION"):
  w = {"id": wid, "window_type": wtype, "tree": {"nodes": nodes},
       "bounds_in_screen": {"left": bounds[0], "top": bounds[1], "right": bounds[2], "bottom": bounds[3]}}
  if layer:
    w["layer"] = layer
  return w


def test_acceptance(ck, F):
  # F1 (a)
  sc = C.extract(F["crawl_ContactsNewContactDraft_05"], WH)
  dev = [c for c in sc.candidates if c.label.startswith("Device")]
  ck.check(len(dev) == 1 and dev[0].bbox == (0, 318, 912, 444) and dev[0].checkable and dev[0].checked
           and "F1" in dev[0].fixes, "F1 ContactsNewContactDraft_05 keeps the 'Device' row", labels(sc))
  sc0 = C.extract(F["crawl_ContactsNewContactDraft_05"], WH, fixes=without("F1"))
  ck.check(not any(c.bbox == (0, 318, 912, 444) for c in sc0.candidates), "without F1 the row is lost (R4p)")
  # F1 (b): smoke fixture
  if os.path.exists(_probe.SMOKE_TREE) and not os.path.exists(_probe.SMOKE_FIXTURE):
    os.makedirs(_probe.FIXTURES, exist_ok=True)
    shutil.copyfile(_probe.SMOKE_TREE, _probe.SMOKE_FIXTURE)
  if os.path.exists(_probe.SMOKE_FIXTURE):
    from jev.ab.core.forest import load_tree_file
    tr = load_tree_file(_probe.SMOKE_FIXTURE)
    sc = C.extract(tr["forest"], WH)
    sc0 = C.extract(tr["forest"], WH, fixes=without("F1"))
    want = ["Home", "Expense Logs", "Statistics", "Backup", "Feedback", "About", "Settings"]
    ck.check([c.label for c in sc.candidates if c.label in want] == want and len(sc.candidates) == 8,
             "F1 smoke ExpenseDeleteDuplicates step 2: 7 drawer rows + btn_close", labels(sc))
    ck.check(labels(sc0) == ["btn_close"], "without F1 only btn_close", labels(sc0))
    hit = C.hit_test(sc, 276, 760)
    ck.check(hit is not None and sc.candidates[hit].label == "Expense Logs"
             and sc.candidates[hit].bbox == (0, 693, 735, 819), "smoke S0 click (276, 760) hits 'Expense Logs'")
  else:
    ck.skip("F1 smoke fixture", "neither the S0 smoke tree nor the fixture copy exists")
  # F2
  sc = C.extract(F["crawl_TasksDueOnDate_01"], WH)
  sc0 = C.extract(F["crawl_TasksDueOnDate_01"], WH, fixes=without("F2"))
  ck.check(not any(c.label.startswith("Organize Closet") for c in sc.candidates)
           and any(c.label.startswith("Organize Closet") and c.bbox == (0, 2198, 1080, 2337) for c in sc0.candidates),
           "F2 TasksDueOnDate_01 drops 'Organize Closet'")
  sub = [c for c in sc.candidates if c.label == "Submit Expense Report"]
  ck.check(len(sub) == 1, "F2 keeps 'Submit Expense Report'")
  ck.check(sc.dropped["bar_covered"] == 1, "F2 bar_covered count", sc.dropped)
  for sid, n_drop, n_move in (("crawl_RetroCreatePlaylist_01", 1, 1), ("crawl_RetroCreatePlaylist_05", 1, 1),
                              ("crawl_RetroCreatePlaylist_06", 2, 0), ("crawl_RetroCreatePlaylist_08", 2, 0)):
    sc = C.extract(F[sid], WH)
    moved = [c for c in sc.candidates if "F2" in c.fixes]
    ck.check(sc.dropped["bar_covered"] == n_drop and len(moved) == n_move, f"F2 {sid}",
             (sc.dropped["bar_covered"], [(c.label, c.tap) for c in moved]))
    for c in moved:
      ck.check(c.tap_moved and c.bbox[1] <= c.tap[1] < c.bbox[3], f"F2 moved tap inside box {sid}")
  # F3
  sc = C.extract(F["crawl_ExpenseDeleteMultiple_02"], WH)
  want = ["Taxi Fare | 2023 Oct 7 | 237.89 | $", "Ride-Sharing | 2023 Oct 6 | 290.41 | $",
          "Flight Tickets | 2023 Oct 6 | 97.91 | $"]
  got = [c.label for c in sc.candidates if c.label_source == "contained"]
  ck.check(got == want, "F3 ExpenseDeleteMultiple_02 exact labels", got)
  # F5
  for sid in ("crawl_SportsTrackerActivitiesOnDate_04", "crawl_SportsTrackerActivitiesOnDate_06"):
    sc = C.extract(F[sid], WH)
    top_ids = {c.window_id for c in sc.candidates}
    ck.check(sc.popup_active and sc.popup_modal and abs(sc.popup_area_frac - 0.5214) < 1e-3
             and len(sc.candidates) == 10 and len(top_ids) == 1 and sc.dropped["under_popup"] == 9,
             f"F5 modal dropdown {sid}", (sc.popup_active, sc.popup_modal, sc.popup_area_frac,
                                          len(sc.candidates), sc.dropped))
  for sid in ("crawl_ClockTimerEntry_01", "crawl_ClockStopWatchRunning_01"):
    sc = C.extract(F[sid], WH)
    want = {"You can find the privacy policy here", "More options", "Add city", "Alarm", "Timer", "Stopwatch",
            "Bedtime"}
    ck.check(sc.popup_active and sc.popup_modal is False and set(labels(sc)) == want and len(sc.candidates) == 7,
             f"F5 tooltip {sid}", (sc.popup_modal, sc.popup_area_frac, labels(sc)))
  sid = "crawl_SimpleDrawProCreateDrawing_07"
  sc = C.extract(F[sid], WH)
  sc0 = C.extract(F[sid], WH, fixes=without("F5"))
  box = (685, 1250, 790, 1355)
  keep0 = [c.uid for c in sc0.candidates if not (box[0] <= c.tap[0] < box[2] and box[1] <= c.tap[1] < box[3])]
  ck.check(sc.popup_active and sc.popup_modal is False and [c.uid for c in sc.candidates] == keep0,
           f"F5 small layer-2 window {sid}", (sc.popup_area_frac, len(sc.candidates), len(keep0)))
  # no other probe state has popup_active
  n_pop = sum(C.extract(f, WH).popup_active for f in F.values())
  ck.check(n_pop == 5, "exactly 5 probe states with >= 2 app-like windows", n_pop)


def test_keyboard_sort(ck, states, F):
  n_kb = 0
  for s in states:
    sid = s["state_id"]
    wins = F[sid].get("windows", [])
    has_ime = any(w.get("window_type") == "TYPE_INPUT_METHOD" for w in wins)
    sc = C.extract(F[sid], WH)
    ck.check(sc.keyboard_visible == has_ime, f"keyboard_visible {sid}")
    imes = [c for c in sc.candidates if c.window_kind == "ime"]
    if has_ime:
      n_kb += 1
      ck.check(len(imes) == 1 and imes[0].label == "Delete" and imes[0].etype == "Keyboard key",
               f"IME keeps only 'Delete' {sid}", [(c.label, c.etype) for c in imes])
      sc0 = C.extract(F[sid], WH, keep_ime_labels=())
      ck.check(not any(c.window_kind == "ime" for c in sc0.candidates), f"keep_ime_labels=() {sid}")
    else:
      ck.check(not imes, f"no IME candidates {sid}")
    keys = [(round(((c.bbox[1] + c.bbox[3]) / 2) * 100 / 2400), (c.bbox[0] + c.bbox[2]) / 2, c.uid)
            for c in sc.candidates]
    ck.check(keys == sorted(keys) and [c.idx for c in sc.candidates] == list(range(len(sc.candidates))),
             f"F4 sorted {sid}")
    for c in sc.candidates:
      l, t, r, b = c.bbox
      ck.check(l <= c.tap[0] < r and t <= c.tap[1] < b, f"tap inside bbox {sid} {c.uid}")
      ck.check(c.tap_moved == (tuple(c.tap) != ((l + r) // 2, (t + b) // 2)), f"tap_moved {sid} {c.uid}")
      if not c.editable:
        ck.check(not c.empty_field, f"empty_field only for editable {sid}")
  ck.check(n_kb == 15, "15 keyboard states", n_kb)
  sc = C.extract(F["crawl_SimpleSmsReply_05"], WH)
  body = [candidate_body(c, WH) for c in sc.candidates if c.label == "Type a message…"]
  ck.check(body == ['"Type a message…" (Text field) [empty] at (500, 606)'], "empty field body", body)


def test_hit_test(ck, states, F):
  agree = dis = multi = none = 0
  agree_full = n_full = 0
  for st in states:
    a = st.get("action") or {}
    if a.get("type") != "click" or a.get("x") is None:
      continue
    task, k = st["state_id"].rsplit("_", 1)
    psid = f"{task}_{int(k) - 1:02d}"
    if psid not in F:
      continue
    sc = C.extract(F[psid], WH, fixes=(), keep_ime_labels=())
    idxs = C.containing(sc, a["x"], a["y"])
    if not idxs:
      none += 1
    else:
      if len(idxs) > 1:
        multi += 1
      if C.hit_test(sc, a["x"], a["y"]) == C.innermost(sc, idxs):
        agree += 1
      else:
        dis += 1
    scf = C.extract(F[psid], WH)
    idf = C.containing(scf, a["x"], a["y"])
    if idf:
      n_full += 1
      agree_full += C.hit_test(scf, a["x"], a["y"]) == C.innermost(scf, idf)
  print(f"hit_test (R4p settings): contained {agree + dis}, multi {multi}, hit==innermost {agree}, differ {dis}, "
        f"none {none}; r4f-v2: contained {n_full}, hit==innermost {agree_full}")
  ck.check(agree + dis == 166 and multi == 18 and dis == 0, "hit_test == innermost on 166 probe clicks",
           (agree, dis, multi))

  # synthetic overlaps
  # (a) popup window (layer 2) over the base: the popup button receives the tap although the base row is
  #     smaller in area at that point? -> z (layer) wins.
  base = window(1, 0, [node(0, (0, 0, 1080, 2400), children=[1]),
                       node(1, (0, 1000, 1080, 1100), is_clickable=True, text="Row")])
  pop = window(2, 2, [node(0, (100, 900, 1000, 1300), children=[1]),
                      node(1, (100, 900, 1000, 1300), is_clickable=True, text="Popup")],
               bounds=(100, 900, 1000, 1300))
  sc = C.extract({"windows": [base, pop]}, WH, fixes=("F1", "F2", "F3", "F4"))
  h = C.hit_test(sc, 540, 1050)
  ck.check(h is not None and sc.candidates[h].label == "Popup", "hit_test: popup window over base row",
           [(c.label, c.z) for c in sc.candidates])
  ck.check(C.innermost(sc, C.containing(sc, 540, 1050)) is not None
           and sc.candidates[C.innermost(sc, C.containing(sc, 540, 1050))].label == "Row",
           "innermost would pick the (smaller) base row")
  # (b) transparent row view drawn above its text/icon siblings (Expense pattern) -> row wins
  w = window(1, 0, [node(0, (0, 0, 1080, 2400), children=[1]),
                    node(1, (0, 200, 1080, 400), children=[2, 3], order=1),
                    node(2, (900, 220, 1000, 320), cls="android.widget.ImageView", is_clickable=True, order=1),
                    node(3, (0, 200, 1080, 400), is_clickable=True, order=7,
                         view_id_resource_name="app:id/view_bg")])
  sc = C.extract({"windows": [w]}, WH)
  idxs = C.containing(sc, 950, 270)
  ck.check(len(sc.candidates) == 1 and sc.candidates[0].unique_id == 3,
           "covered icon (all probe points taken by the row drawn above) dropped", [c.label for c in sc.candidates])
  sc_all = C.extract({"windows": [w]}, WH, fixes=())
  ck.check(len(idxs) == 1 and sc_all.dropped["no_tap_point"] == 1, "no_tap_point counted")
  # (c) nested button in a row: the nested button (descendant, higher z) receives the tap
  w = window(1, 0, [node(0, (0, 0, 1080, 2400), children=[1]),
                    node(1, (0, 200, 1080, 400), children=[2, 3], is_clickable=True),
                    node(2, (20, 220, 700, 380), text="Song 1"),
                    node(3, (900, 220, 1000, 320), cls="android.widget.ImageButton", is_clickable=True,
                         view_id_resource_name="app:id/menu")])
  sc = C.extract({"windows": [w]}, WH)
  h = C.hit_test(sc, 950, 270)
  ck.check(h is not None and sc.candidates[h].unique_id == 3, "hit_test: nested button over its row")
  menu = [c for c in sc.candidates if c.unique_id == 3][0]
  ck.check(candidate_body(menu, WH) == 'id:menu (Icon button) in "Song 1" at (880, 112)', "nested body",
           candidate_body(menu, WH))
  # (d) bar over scrolling row (F2): bottom bar buttons drawn above list content
  w = window(1, 0, [node(0, (0, 0, 1080, 2400), children=[1, 4]),
                    node(1, (0, 128, 1080, 2400), children=[2, 3], is_scrollable=True, order=1),
                    node(2, (0, 2000, 1080, 2200), is_clickable=True, text="Row A", order=1),
                    node(3, (0, 2200, 1080, 2340), is_clickable=True, text="Row B", order=2),
                    node(4, (0, 2190, 1080, 2340), children=[5, 6], order=2),
                    node(5, (0, 2200, 150, 2330), cls="android.widget.ImageButton", is_clickable=True,
                         content_description="Menu"),
                    node(6, (950, 2200, 1080, 2330), cls="android.widget.ImageButton", is_clickable=True,
                         content_description="More", order=2)])
  sc = C.extract({"windows": [w]}, WH)
  sc0 = C.extract({"windows": [w]}, WH, fixes=without("F2"))
  ck.check("Row B" in labels(sc0) and "Row B" not in labels(sc) and "Row A" in labels(sc),
           "F2 synthetic: row under an edge-anchored bar dropped", (labels(sc0), labels(sc)))
  h = C.hit_test(sc, 1000, 2250)
  ck.check(h is not None and sc.candidates[h].label == "More", "hit_test: bar button over row")


def test_scroll(ck, F):
  cls = collections.Counter()
  n_h = n_noup = 0
  for sid, f in F.items():
    sc = C.extract(f, WH)
    s = sc.scroll
    if s["h_region"]:
      n_h += 1
      cls[s["h_region"]["class"].split(".")[-1]] += 1
      ck.check(s["h_region"]["kind"] in ("slider", "scroller") and s["n_h_regions"] >= 1, f"h_region kind {sid}")
    if not s["v_can_scroll_up"] and fr.top_app_like_window(f, WH) is not None:
      n_noup += 1   # the prototype (ab_proto/swipe_rule_check.py) skipped states without an app-like window
  print(f"scroll: h_region in {n_h} states {dict(cls)}; v_can_scroll_up false in {n_noup}")
  ck.check(n_h == 26 and cls["HorizontalScrollView"] == 18 and cls["ViewPager"] == 6 and cls["SeekBar"] == 2,
           "26 h_region states (HSV 18, ViewPager 6, SeekBar 2)", (n_h, dict(cls)))
  ck.check(n_noup == 226, "v_can_scroll_up false in 226 states that have an app-like window", n_noup)


def test_misc(ck, F):
  sc = C.extract(None, WH)
  ck.check(sc.candidates == [] and not sc.app_content and sc.top_package == "", "None forest")
  d = C.extract(F["crawl_MarkorCreateNote_01"], WH).to_dict()
  from jev.ab.core.types import ScreenCandidates
  rt = ScreenCandidates.from_dict(json.loads(json.dumps(d)))
  ck.check(rt.to_dict() == d, "ScreenCandidates to_dict/from_dict round trip")
  ck.check(isinstance(rt.candidates[0].bbox, tuple) and isinstance(rt.screen_wh, tuple), "from_dict tuples")
  no_app = [sid for sid, f in F.items() if not C.extract(f, WH).app_content]
  print("states without app content:", no_app)
  ck.check(sorted(no_app) == ["crawl_BrowserMultiply_03", "crawl_SaveCopyOfReceiptTaskEval_06",
                              "crawl_VlcCreatePlaylist_04"], "app_content false states", no_app)


def main():
  ck = _probe.Checker("test_candidates_fixes")
  states = _probe.load_states()
  F = _probe.load_forests()
  test_acceptance(ck, F)
  test_keyboard_sort(ck, states, F)
  test_hit_test(ck, states, F)
  test_scroll(ck, F)
  test_misc(ck, F)
  ck.done()


if __name__ == "__main__":
  main()
