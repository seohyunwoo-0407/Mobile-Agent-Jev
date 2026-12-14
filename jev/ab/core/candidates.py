"""Action candidates for agent B from the raw accessibility forest: rule R4 plus fixes F1-F5.

derived from checks/a11y_probe/candidates_from_forest.py (rule R4 = ``extract_candidates`` with
drop_ime=True, drop_system_bars=True, drop_occluded=False, dedup=True, followed by ``refine`` = R4p).
With ``fixes=()`` and ``keep_ime_labels=()`` the output equals that pipeline on (window_id, unique_id,
bbox, tap point, label), except that labels are never suffixed with " (in: ...)" (context lives in
``Candidate.context``) and that the order is the base tree order.

Fixes (contract ab-contract-v4, section 3.2; each can be switched off by omitting its code):
  F1  nested checkable-only nodes (a radio/checkbox inside a clickable row) are removed BEFORE the
      tap-point test, so they never take the probe points of their row; their checked state moves
      to the row.
  F2  edge-anchored bars over scrolling content: probe points under a full-width strip formed by two
      small candidates drawn above a scrolled candidate (left one at the left edge, right one at the
      right edge, overlapping vertically) are taken; the candidate moves its tap or is dropped.
  F3  contained-text label: text of visible non-actionable nodes inside the candidate box that are not
      under any actionable node (row text in sibling nodes); icon-class nodes only when nothing else.
  F4  sort top-to-bottom, left-to-right: (round(cy * 100 / H), cx, uid).
  F5  popup windows: with >= 2 app-like windows, a top window covering >= 20 % of the screen hides
      the base windows; a smaller one hides only the base candidates whose tap lies inside it.
IME: the keyboard window is dropped except keys whose label is in ``keep_ime_labels``.

Pure python (stdlib); a proto forest is converted with google.protobuf (lazy import).
"""
from __future__ import annotations

from typing import Optional

from jev.ab.core import forest as fr
from jev.ab.core.render import element_type
from jev.ab.core.types import Candidate, ScreenCandidates, SCREEN_WH_DEFAULT

EXTRACTOR_VERSION = "r4f-v2"
ALL_FIXES = ("F1", "F2", "F3", "F4", "F5")
DROP_REASONS = ("checkable_nested", "no_tap_point", "bar_covered", "under_popup", "ime", "exact_duplicate")

ACTION_FLAGS = ("is_clickable", "is_long_clickable", "is_editable", "is_checkable")
MAX_LABEL_CHARS = 80
ICON_TAILS = {"ImageView", "AppCompatImageView", "ShapeableImageView", "ImageButton", "AppCompatImageButton",
              "FloatingActionButton"}

# F2 geometry
F2_EDGE_FRAC = 0.05
F2_MAX_H_FRAC = 0.10
F2_MIN_OVERLAP = 0.5
# F5
F5_MODAL_AREA_FRAC = 0.20

# Scroll action ids (AccessibilityNodeInfo.AccessibilityAction)
SCROLL_FORWARD, SCROLL_BACKWARD = 4096, 8192
SCROLL_UP, SCROLL_LEFT, SCROLL_DOWN, SCROLL_RIGHT = 16908344, 16908345, 16908346, 16908347
SLIDER_TAILS = {"SeekBar", "AppCompatSeekBar", "Slider"}


def _is_actionable(n: dict) -> bool:
  return bool(n.get("is_visible_to_user") and n.get("is_enabled") and any(n.get(f) for f in ACTION_FLAGS))


def _join(parts) -> str:
  out = []
  for p in parts:
    p = " ".join(str(p).split())
    if p and (not out or out[-1] != p):
      out.append(p)
  return " | ".join(out)


def _res_tail(res: str) -> str:
  if not res:
    return ""
  return res.split("/")[-1].split(":")[-1]


def _cut(label: str) -> str:
  label = " ".join(str(label).split())
  if len(label) > MAX_LABEL_CHARS:
    label = label[:MAX_LABEL_CHARS - 1] + "…"
  return label


def _own_text(n: dict) -> str:
  return n.get("text") or n.get("content_description") or ""


def _probe_points(box) -> list:
  l, t, r, b = box
  w_, h_ = r - l, b - t
  return [((l + r) // 2, (t + b) // 2),
          (l + w_ // 4, t + h_ // 2), (l + (3 * w_) // 4, t + h_ // 2),
          (l + w_ // 2, t + h_ // 4), (l + w_ // 2, t + (3 * h_) // 4),
          (l + w_ // 8, t + h_ // 2), (l + (7 * w_) // 8, t + h_ // 2)]


def _inside(pt, box) -> bool:
  x, y = pt
  l, t, r, b = box
  return l <= x < r and t <= y < b


class _Raw:
  """Internal R4 candidate (one actionable node)."""
  __slots__ = ("wt", "node", "uid", "window_id", "window_kind", "window_layer", "box", "label", "src",
               "desc_text", "text", "hint", "anc", "context", "cnested", "pts", "pt_free",
               "tap", "checkable", "checked", "fixes", "dropped")

  def __init__(self, **kw):
    for k in self.__slots__:
      setattr(self, k, kw.get(k))


CAPTION_GAP_PX = 8          # F3: a text node directly above or below an icon control (vertical gap
CAPTION_MIN_HOVERLAP = 0.5  # 0..8 px, horizontal overlap >= 50 % of the narrower box) is its caption


def _tail(n: dict) -> str:
  return (n.get("class_name") or "").split(".")[-1].split("$")[-1]


def _nested_checkables(wt: fr.WindowTree, screen_wh) -> dict:
  """F1: uid -> nearest actionable ancestor uid, for checkable-only actionable nodes inside an
  actionable ancestor that is itself a candidate (non-empty clipped box)."""
  out = {}
  for n in wt.nodes:
    if not (_is_actionable(n) and n.get("is_checkable") and not n.get("is_clickable")
            and not n.get("is_long_clickable") and not n.get("is_editable")):
      continue
    u = n.get("unique_id", 0)
    a = wt.parent.get(u)
    guard = 0
    while a is not None and guard < 200 and not (a in wt.by_id and _is_actionable(wt.by_id[a])):
      a = wt.parent.get(a)
      guard += 1
    if a is None or a not in wt.by_id:
      continue
    box = fr.clip_box(fr.bbox_of(wt.by_id[a].get("bounds_in_screen")), screen_wh)
    if box[0] < box[2] and box[1] < box[3]:
      out[u] = a
  return out


def _f3_text_nodes(wt: fr.WindowTree, act) -> list:
  """Visible, non-actionable nodes with own text/cd and no actionable ancestor, document order.

  Each entry is (box, text, icon_like). icon_like: icon-class node, or the caption of an actionable
  icon-class node (text directly under/over the icon, e.g. 'Delete' under a trash icon).
  """
  icons = []
  for n in wt.nodes:
    if act(n) and _tail(n) in ICON_TAILS:
      icons.append(fr.bbox_of(n.get("bounds_in_screen")))

  def caption(b):
    for ib in icons:
      hov = min(b[2], ib[2]) - max(b[0], ib[0])
      narrow = min(b[2] - b[0], ib[2] - ib[0])
      gap = max(b[1] - ib[3], ib[1] - b[3])
      if narrow > 0 and hov >= CAPTION_MIN_HOVERLAP * narrow and 0 <= gap <= CAPTION_GAP_PX:
        return True
    return False

  out = []
  for n in wt.nodes:
    if not n.get("is_visible_to_user") or act(n):
      continue
    t = _own_text(n)
    if not t:
      continue
    u = n.get("unique_id", 0)
    if any(a in wt.by_id and act(wt.by_id[a]) for a in wt.path(u)[:-1]):
      continue
    b = fr.bbox_of(n.get("bounds_in_screen"))
    out.append((b, t, _tail(n) in ICON_TAILS or caption(b)))
  return out


def _contained_label(box, text_nodes) -> str:
  L, T, R, B = box
  plain, icon = [], []
  for (l, t, r, b), txt, is_icon in text_nodes:
    if L <= l and t >= T and r <= R and b <= B:
      (icon if is_icon else plain).append(txt)
  return _join(plain) if plain else _join(icon)


def _window_raw(win: dict, wt: fr.WindowTree, wkind: str, screen_wh, use_f3: bool, fold=None) -> list:
  """R4 candidates of one window, labels and context (no tap test yet).

  fold: {uid: ancestor uid} of nested checkable-only nodes treated as non-actionable (F1): their text
  folds into the row's label and their checkable/checked state moves to the row.
  """
  by_id = wt.by_id
  fold = fold or {}
  text_nodes = None

  def act(n):
    return _is_actionable(n) and (not fold or n.get("unique_id", 0) not in fold)

  def folded(n, seen):
    parts = []
    for c in n.get("child_ids", []) or []:
      ch = by_id.get(c)
      if ch is None or c in seen:
        continue
      seen.add(c)
      if act(ch):
        continue
      if ch.get("is_visible_to_user") and _own_text(ch):
        parts.append(_own_text(ch))
      parts.extend(folded(ch, seen))
    return parts

  def all_desc(n, seen):
    parts = []
    for c in n.get("child_ids", []) or []:
      ch = by_id.get(c)
      if ch is None or c in seen:
        continue
      seen.add(c)
      if ch.get("is_visible_to_user") and _own_text(ch):
        parts.append(_own_text(ch))
      parts.extend(all_desc(ch, seen))
    return parts

  out = []
  for n in wt.nodes:
    if not act(n):
      continue
    raw_box = fr.bbox_of(n.get("bounds_in_screen"))
    box = fr.clip_box(raw_box, screen_wh)
    if box[0] >= box[2] or box[1] >= box[3]:
      continue
    uid = n.get("unique_id", 0)
    desc = _join(folded(n, {uid}))
    text = n.get("text", "") or ""
    cd = n.get("content_description", "") or ""
    hint = n.get("hint_text", "") or ""
    tooltip = n.get("tooltip_text", "") or ""
    res = _res_tail(n.get("view_id_resource_name", "") or "")
    if text:
      label, src = text, "text"
    elif cd:
      label, src = cd, "cd"
    elif hint:
      label, src = hint, "hint"
    elif desc:
      label, src = desc, "desc"
    else:
      nested = _join(all_desc(n, {uid}))
      contained = ""
      if not nested and use_f3:
        if text_nodes is None:
          text_nodes = _f3_text_nodes(wt, act)
        contained = _contained_label(box, text_nodes)
      if nested:
        label, src = nested, "desc_nested"
      elif contained:
        label, src = contained, "contained"
      elif tooltip:
        label, src = tooltip, "tooltip"
      elif res:
        label, src = res, "resource_id"
      else:
        label, src = "", "none"
    anc = wt.parent.get(uid)
    guard = 0
    while anc is not None and guard < 200:
      if anc in by_id and act(by_id[anc]):
        break
      anc = wt.parent.get(anc)
      guard += 1
    out.append(_Raw(wt=wt, node=n, uid=uid, window_id=win.get("id", 0), window_kind=wkind,
                    window_layer=win.get("layer", 0), box=box, label=_cut(label), src=src, desc_text=desc,
                    text=text, hint=hint, anc=anc, fixes=[], dropped=None,
                    checkable=bool(n.get("is_checkable")), checked=bool(n.get("is_checked"))))
  by_uid = {c.uid: c for c in out}
  for u, a_uid in fold.items():          # F1: checked state of a folded child moves to its row
    a = by_uid.get(a_uid)
    if a is not None:
      a.checkable = True
      a.checked = a.checked or bool(by_id.get(u, {}).get("is_checked"))
  for c in out:
    a = by_uid.get(c.anc)
    c.context = ""
    if a is not None and a.src not in ("none", "resource_id", "desc_nested"):
      c.context = a.label
    elif a is not None and a.desc_text:
      c.context = a.desc_text[:MAX_LABEL_CHARS]
    n = c.node
    c.cnested = bool(n.get("is_checkable") and not n.get("is_clickable") and not n.get("is_long_clickable")
                     and not n.get("is_editable") and a is not None)
  return out


def _tap_test(cands: list, coverers: list) -> list:
  """For each candidate: which of its 7 probe points are free of a covering candidate.

  A point is taken when it lies in the box of another candidate that is nested inside c
  ('descendant') or drawn above c ('above'), as in the probe extractor.
  """
  res = []
  for c in cands:
    wt = c.wt
    pts = _probe_points(c.box)
    free = []
    for pt in pts:
      taken = False
      for o in coverers:
        if o is c or not _inside(pt, o.box):
          continue
        if wt.is_ancestor(c.uid, o.uid) or wt.above(o.uid, c.uid):
          taken = True
          break
      free.append(not taken)
    res.append((pts, free))
  return res


def _first_free(pts, free):
  for p, f in zip(pts, free):
    if f:
      return p
  return None


def _f2_strips(c: _Raw, same_window: list, screen_wh) -> list:
  sw, sh = screen_wh
  wt = c.wt
  S = []
  for o in same_window:
    if o is c or not wt.above(o.uid, c.uid):
      continue
    if any(wt.by_id.get(u, {}).get("is_scrollable") for u in wt.below_lca_path(c.uid, o.uid)):
      S.append(o)
  strips = []
  for L in S:
    lh = L.box[3] - L.box[1]
    if not (L.box[0] <= F2_EDGE_FRAC * sw and lh <= F2_MAX_H_FRAC * sh):
      continue
    for R in S:
      rh = R.box[3] - R.box[1]
      if not (R.box[2] >= (1 - F2_EDGE_FRAC) * sw and rh <= F2_MAX_H_FRAC * sh):
        continue
      ov = min(L.box[3], R.box[3]) - max(L.box[1], R.box[1])
      if ov >= F2_MIN_OVERLAP * min(lh, rh):
        strips.append((min(L.box[1], R.box[1]), max(L.box[3], R.box[3])))
  return strips


def scroll_regions(forest: Optional[dict], screen_wh=SCREEN_WH_DEFAULT) -> dict:
  """Scroll regions of the top app-like window (forest only).

  v9 (additive; the candidate list and EXTRACTOR_VERSION are unchanged): 'v_region' = the largest vertically
  scrollable node {bbox, class, can_up, can_down} (can_up: it offers scroll backward / up, i.e. content above;
  can_down: scroll forward / down), 'n_v_regions', 'h_scroll' = the largest sideways scroller {bbox, class,
  can_left, can_right} (as h_region's scrollers, plus a wide short scrollable without left/right actions, e.g. a
  RecyclerView row of chips; sliders excluded), 'top_window_package' and 'shade_open' (the top app-like window is a
  full-size System UI window: the notification shade / quick settings). 'h_region' is unchanged."""
  out = {"h_region": None, "n_h_regions": 0, "v_can_scroll_up": False, "webview": False,
         "v_region": None, "n_v_regions": 0, "h_scroll": None, "top_window_package": "", "shade_open": False}
  top = fr.top_app_like_window(forest, screen_wh)
  if top is None:
    return out
  out["top_window_package"] = fr.window_package(top)
  out["shade_open"] = fr.window_kind(top, screen_wh) == "system_other" and out["top_window_package"] == fr.SYSUI_PKG
  hs, v_up, web = [], False, False
  vs, hs9 = [], []
  for n in fr.window_nodes(top):
    if not n.get("is_visible_to_user"):
      continue
    l, t, r, b = fr.clip_box(fr.bbox_of(n.get("bounds_in_screen")), screen_wh)
    if r <= l or b <= t:
      continue
    cls = n.get("class_name") or ""
    tail = cls.split(".")[-1].split("$")[-1]
    if tail == "WebView":
      web = True
    ids = {a.get("id") for a in (n.get("actions") or [])}
    scrollable = bool(n.get("is_scrollable"))
    if tail in SLIDER_TAILS:
      hs.append(((r - l) * (b - t), t, "slider", cls, [l, t, r, b]))
    elif scrollable and tail != "Spinner" and (tail == "HorizontalScrollView" or ids & {SCROLL_LEFT, SCROLL_RIGHT}):
      hs.append(((r - l) * (b - t), t, "scroller", cls, [l, t, r, b]))
    elif scrollable and tail != "Spinner":
      if ids & {SCROLL_BACKWARD, SCROLL_UP}:
        v_up = True
      w, h = r - l, b - t
      if w >= 3 * h and h <= 0.2 * screen_wh[1]:
        # v9: a wide, short scroller without left/right actions (e.g. a RecyclerView row of chips) scrolls sideways
        hs9.append((w * h, t, "scroller", cls, [l, t, r, b], bool(ids & {SCROLL_BACKWARD}), bool(ids & {SCROLL_FORWARD})))
      else:
        vs.append((w * h, t, cls, [l, t, r, b], bool(ids & {SCROLL_BACKWARD, SCROLL_UP}),
                   bool(ids & {SCROLL_FORWARD, SCROLL_DOWN})))
    if scrollable and tail != "Spinner" and tail not in SLIDER_TAILS and (
        tail == "HorizontalScrollView" or ids & {SCROLL_LEFT, SCROLL_RIGHT}):
      hs9.append(((r - l) * (b - t), t, "scroller", cls, [l, t, r, b], bool(ids & {SCROLL_BACKWARD, SCROLL_LEFT}),
                  bool(ids & {SCROLL_FORWARD, SCROLL_RIGHT})))
  if hs9:
    best = max(hs9, key=lambda x: (x[0], -x[1]))
    out["h_scroll"] = {"class": best[3], "bbox": best[4], "can_left": best[5], "can_right": best[6]}
  if hs:
    best = max(hs, key=lambda x: (x[0], -x[1]))
    out["h_region"] = {"kind": best[2], "class": best[3], "bbox": best[4]}
  if vs:
    best = max(vs, key=lambda x: (x[0], -x[1]))
    out["v_region"] = {"class": best[2], "bbox": best[3], "can_up": best[4], "can_down": best[5]}
  out["n_v_regions"] = len(vs)
  out["n_h_regions"] = len(hs)
  out["v_can_scroll_up"] = v_up
  out["webview"] = web
  return out


def extract(forest, screen_wh=SCREEN_WH_DEFAULT, *, fixes=ALL_FIXES, keep_ime_labels=("Delete",),
            drop_system_bars=True) -> ScreenCandidates:
  """Candidate list of one screen (see module docstring)."""
  fixes = tuple(fixes)
  bad = [f for f in fixes if f not in ALL_FIXES]
  if bad:
    raise ValueError(f"unknown fixes {bad}")
  screen_wh = tuple(int(v) for v in screen_wh)
  sw, sh = screen_wh
  forest = fr.to_forest_dict(forest)
  dropped = {k: 0 for k in DROP_REASONS}
  windows = fr.windows_info(forest, screen_wh)
  keep_ime = {s.lower() for s in (keep_ime_labels or ())}
  f1, f2, f3, f4, f5 = (f in fixes for f in ALL_FIXES)

  # 1. per-window R4 candidates + tap test
  all_c = []
  wins = (forest or {}).get("windows", []) or []
  trees = {}
  for w in wins:
    kind = fr.window_kind(w, screen_wh)
    if kind == "system_bar" and drop_system_bars:
      continue
    wt = fr.WindowTree(w)
    trees[w.get("id", 0)] = wt
    fold = _nested_checkables(wt, screen_wh) if f1 else {}
    cands = _window_raw(w, wt, kind, screen_wh, f3, fold)
    for c, (pts, free) in zip(cands, _tap_test(cands, cands)):
      c.pts, c.pt_free = pts, free
      c.tap = _first_free(pts, free)
    if fold:
      # F1 removed these nodes before the tap test; tag the rows whose tap point or label changed.
      dropped["checkable_nested"] += len(fold)
      base = _window_raw(w, wt, kind, screen_wh, f3)
      base_tap = {b.uid: _first_free(pts, free) for b, (pts, free) in zip(base, _tap_test(base, base))}
      base_label = {b.uid: b.label for b in base}
      rows = set(fold.values())
      for c in cands:
        if c.uid in rows and (base_tap.get(c.uid) != c.tap or base_label.get(c.uid) != c.label):
          c.fixes.append("F1")
    if kind == "ime":
      kept = [c for c in cands if c.label.lower() in keep_ime]
      dropped["ime"] += len(cands) - len(kept)
      cands = kept
    all_c.extend(cands)

  # 2. exact duplicates (same clipped box, label and action flags), first kept
  seen, kept = set(), []
  for c in all_c:
    n = c.node
    key = (c.box, c.label, bool(n.get("is_clickable")), bool(n.get("is_long_clickable")),
           bool(n.get("is_editable")), bool(n.get("is_checkable")))
    if key in seen:
      dropped["exact_duplicate"] += 1
      continue
    seen.add(key)
    kept.append(c)
  all_c = kept
  n_raw = sum(1 for c in all_c if c.window_kind != "ime")

  # 3. refine: fold nested checkable-only nodes into their row, drop candidates without a tap point
  by_key = {(c.window_id, c.uid): c for c in all_c}
  out = []
  for c in all_c:
    if c.cnested:
      a = by_key.get((c.window_id, c.anc))
      if a is not None:
        a.checkable = True
        a.checked = a.checked or c.checked
        dropped["checkable_nested"] += 1
        continue
    if c.tap is None:
      dropped["no_tap_point"] += 1
      continue
    out.append(c)

  # 4. F2: edge-anchored bars over scrolling content
  if f2:
    by_win = {}
    for c in out:
      by_win.setdefault(c.window_id, []).append(c)
    kept = []
    for c in out:
      strips = _f2_strips(c, by_win[c.window_id], screen_wh)
      if strips and any(s0 <= c.tap[1] < s1 for s0, s1 in strips):
        free = [f and not any(s0 <= p[1] < s1 for s0, s1 in strips) for p, f in zip(c.pts, c.pt_free)]
        tap = _first_free(c.pts, free)
        if tap is None:
          dropped["bar_covered"] += 1
          continue
        c.tap = tap
        c.fixes.append("F2")
      kept.append(c)
    out = kept

  # 5. F5: popup windows
  popup_active, popup_modal, popup_frac = False, None, None
  if f5:
    applike = fr.app_like_windows(forest, screen_wh)
    if len(applike) >= 2:
      top = max(applike, key=lambda w: w.get("layer", 0))
      tid = top.get("id", 0)
      tb = fr.clip_box(fr.bbox_of(top.get("bounds_in_screen")), screen_wh)
      area = max(0, tb[2] - tb[0]) * max(0, tb[3] - tb[1])
      popup_active = True
      popup_frac = area / float(sw * sh)
      popup_modal = popup_frac >= F5_MODAL_AREA_FRAC
      n_top = sum(1 for c in out if c.window_id == tid)
      kept = []
      for c in out:
        if c.window_id == tid or c.window_kind == "ime":
          kept.append(c)
        elif popup_modal and n_top >= 1:
          dropped["under_popup"] += 1
        elif _inside(c.tap, tb):
          dropped["under_popup"] += 1
        else:
          kept.append(c)
      out = kept

  # 6. Candidate objects, paint order, sorting
  cands = []
  for c in out:
    n = c.node
    wt = trees[c.window_id]
    l, t, r, b = c.box
    centre = ((l + r) // 2, (t + b) // 2)
    editable = bool(n.get("is_editable"))
    hint = c.hint or ""
    cands.append(Candidate(
        idx=-1, uid=f"{c.window_id}:{c.uid}", window_id=c.window_id, window_kind=c.window_kind,
        window_layer=c.window_layer, unique_id=c.uid, package=n.get("package_name", "") or "",
        class_name=n.get("class_name", "") or "",
        etype=element_type(n.get("class_name", "") or "", editable, bool(c.text), c.window_kind),
        bbox=tuple(c.box), tap=tuple(c.tap), tap_moved=tuple(c.tap) != centre,
        z=(c.window_layer, wt.paint_index().get(c.uid, -1)), label=c.label, label_source=c.src,
        context=c.context or "", clickable=bool(n.get("is_clickable")),
        long_clickable=bool(n.get("is_long_clickable")), editable=editable, checkable=bool(c.checkable),
        checked=bool(c.checked), selected=bool(n.get("is_selected")),
        empty_field=editable and (c.text == "" or c.text == hint), hint=hint,
        fixes=([] if not c.fixes else sorted(set(c.fixes))) + (["F3"] if c.src == "contained" else [])))
  if f4:
    cands.sort(key=lambda k: (round(((k.bbox[1] + k.bbox[3]) / 2) * 100 / sh), (k.bbox[0] + k.bbox[2]) / 2,
                              k.uid))
  for i, k in enumerate(cands):
    k.idx = i

  return ScreenCandidates(
      candidates=cands, screen_wh=screen_wh,
      keyboard_visible=any(w["kind"] == "ime" for w in windows),
      popup_active=popup_active, popup_modal=popup_modal,
      popup_area_frac=(round(popup_frac, 6) if popup_frac is not None else None),
      app_content=fr.has_app_content(forest, screen_wh), top_package=fr.top_app_package(forest, screen_wh),
      scroll=scroll_regions(forest, screen_wh), n_raw=n_raw, dropped=dropped, windows=windows,
      extractor_version=EXTRACTOR_VERSION)


# ------------------------------------------------------------------ lookups


def _area(b) -> int:
  return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def containing(sc: ScreenCandidates, x: int, y: int) -> list:
  """idx of candidates whose bbox contains (x, y) (half-open boxes)."""
  return [c.idx for c in sc.candidates if _inside((x, y), c.bbox)]


def hit_test(sc: ScreenCandidates, x: int, y: int) -> Optional[int]:
  """The candidate that receives a tap at (x, y): max z (window layer, then paint order);
  tie -> smallest bbox area; tie -> lowest idx. None if no candidate contains the point."""
  idxs = containing(sc, x, y)
  if not idxs:
    return None
  cs = sc.candidates
  return max(idxs, key=lambda i: (tuple(cs[i].z), -_area(cs[i].bbox), -i))


def innermost(sc: ScreenCandidates, idxs: list) -> Optional[int]:
  """Smallest bbox area; tie -> lowest idx (kept for metrics; not the GT rule)."""
  if not idxs:
    return None
  cs = sc.candidates
  return min(idxs, key=lambda i: (_area(cs[i].bbox), i))


def editable_candidates(sc: ScreenCandidates) -> list:
  return [c for c in sc.candidates if c.editable]


def by_uid(sc: ScreenCandidates, uid: str) -> Optional[Candidate]:
  for c in sc.candidates:
    if c.uid == uid:
      return c
  return None
