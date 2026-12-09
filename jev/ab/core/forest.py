"""Accessibility-forest helpers (pure; google.protobuf imported lazily).

The forest is handled as the dict ``json_format.MessageToDict(forest, preserving_proto_field_name=True)``
(the form S0's recorder and the a11y probe store). MessageToDict drops default values, so a missing
key means 0 / False / ''.

``window_kind`` is identical to ``classify_window`` of checks/a11y_probe/candidates_from_forest.py.
"""
from __future__ import annotations

import gzip
import json
from typing import Any, Optional

SYSUI_PKG = "com.android.systemui"
TREE_FORMAT = "jev.tree.v1"

_WTYPE_NAMES = {0: "UNKNOWN_TYPE", 1: "TYPE_APPLICATION", 2: "TYPE_INPUT_METHOD", 3: "TYPE_SYSTEM",
                4: "TYPE_ACCESSIBILITY_OVERLAY", 5: "TYPE_SPLIT_SCREEN_DIVIDER"}


def to_forest_dict(forest: Any) -> Optional[dict]:
  """dict passes through; an AndroidAccessibilityForest proto -> MessageToDict (lazy import)."""
  if forest is None or isinstance(forest, dict):
    return forest
  from google.protobuf import json_format  # pylint: disable=import-outside-toplevel
  return json_format.MessageToDict(forest, preserving_proto_field_name=True)


def bbox_of(b: Optional[dict]) -> tuple:
  b = b or {}
  return (b.get("left", 0), b.get("top", 0), b.get("right", 0), b.get("bottom", 0))


def clip_box(box: tuple, screen_wh) -> tuple:
  sw, sh = screen_wh
  l, t, r, b = box
  return (max(l, 0), max(t, 0), min(r, sw), min(b, sh))


def window_type(win: dict) -> str:
  t = win.get("window_type", "UNKNOWN_TYPE")
  if isinstance(t, int):
    return _WTYPE_NAMES.get(t, str(t))
  return t


def window_nodes(win: dict) -> list:
  return win.get("tree", {}).get("nodes", []) or []


def window_package(win: dict) -> str:
  for n in window_nodes(win):
    if n.get("package_name"):
      return n["package_name"]
  return ""


def window_kind(win: dict, screen_wh) -> str:
  """'ime' | 'system_bar' | 'system_other' | 'app' (same rule as classify_window of the probe)."""
  sw, sh = screen_wh
  t = window_type(win)
  if t == "TYPE_INPUT_METHOD":
    return "ime"
  if t == "TYPE_SYSTEM":
    l, tp, r, b = bbox_of(win.get("bounds_in_screen"))
    thin = (b - tp) <= 0.10 * sh or (r - l) <= 0.10 * sw
    if window_package(win) == SYSUI_PKG and thin:
      return "system_bar"
    return "system_other"
  return "app"


def windows_info(forest: dict, screen_wh) -> list:
  """[{id, type, kind, layer, package, bounds, n_nodes}] in forest order."""
  out = []
  for w in (forest or {}).get("windows", []) or []:
    out.append(dict(id=w.get("id", 0), type=window_type(w), kind=window_kind(w, screen_wh),
                    layer=w.get("layer", 0), package=window_package(w),
                    bounds=list(bbox_of(w.get("bounds_in_screen"))), n_nodes=len(window_nodes(w))))
  return out


def app_like_windows(forest: dict, screen_wh) -> list:
  """Windows of kind 'app' or 'system_other' with >= 1 node (forest order)."""
  return [w for w in (forest or {}).get("windows", []) or []
          if window_kind(w, screen_wh) in ("app", "system_other") and window_nodes(w)]


def top_app_like_window(forest: dict, screen_wh) -> Optional[dict]:
  wins = app_like_windows(forest, screen_wh)
  if not wins:
    return None
  return max(wins, key=lambda w: w.get("layer", 0))   # first of equal layers (stable)


def has_app_content(forest: dict, screen_wh=(1080, 2400)) -> bool:
  """True iff >= 1 window of kind 'app' has >= 1 node."""
  for w in (forest or {}).get("windows", []) or []:
    if window_kind(w, screen_wh) == "app" and window_nodes(w):
      return True
  return False


def top_app_package(forest: dict, screen_wh=(1080, 2400)) -> str:
  """Package of the highest-layer 'app' window that has nodes ('' if none)."""
  best = None
  for w in (forest or {}).get("windows", []) or []:
    if window_kind(w, screen_wh) != "app" or not window_nodes(w):
      continue
    if best is None or w.get("layer", 0) > best.get("layer", 0):
      best = w
  return window_package(best) if best is not None else ""


def load_tree_file(path: str) -> dict:
  """Loads a gz JSON tree file of format 'jev.tree.v1' (S0 recorder and ORCH recorder)."""
  opener = gzip.open if path.endswith(".gz") else open
  with opener(path, "rt", encoding="utf-8") as f:
    d = json.load(f)
  fmt = d.get("format")
  if fmt != TREE_FORMAT:
    raise ValueError(f"{path}: format {fmt!r}, expected {TREE_FORMAT!r}")
  return d


class WindowTree:
  """Index of one window's nodes: parent, child order, paths, drawing relations, paint order.

  The root node has no unique_id in MessageToDict output, so it maps to 0 (as the probe extractor).
  """

  def __init__(self, win: dict):
    self.win = win
    self.window_id = win.get("id", 0)
    self.layer = win.get("layer", 0)
    self.nodes = window_nodes(win)
    self.by_id = {}
    for n in self.nodes:
      self.by_id.setdefault(n.get("unique_id", 0), n)
    self.parent = {}
    self.order = {}
    for n in self.nodes:
      for k, c in enumerate(n.get("child_ids", []) or []):
        self.parent.setdefault(c, n.get("unique_id", 0))
        self.order.setdefault(c, k)
    self._paths = {}
    self._z = None

  def path(self, uid: int) -> list:
    """Root ... uid (same as the probe extractor's path(): guard of 200 levels)."""
    p = self._paths.get(uid)
    if p is None:
      p = [uid]
      guard = 0
      while p[-1] in self.parent and guard < 200:
        p.append(self.parent[p[-1]])
        guard += 1
      p = p[::-1]
      self._paths[uid] = p
    return p

  def is_ancestor(self, anc: int, uid: int) -> bool:
    return anc in self.path(uid)[:-1]

  def above(self, a: int, b: int) -> Optional[bool]:
    """True/False if node a is drawn above node b; None if nested or under different roots."""
    pa, pb = self.path(a), self.path(b)
    i = 0
    while i < len(pa) and i < len(pb) and pa[i] == pb[i]:
      i += 1
    if i == 0 or i >= len(pa) or i >= len(pb):
      return None
    ca, cb = pa[i], pb[i]
    da = self.by_id.get(ca, {}).get("drawing_order", 0)
    db = self.by_id.get(cb, {}).get("drawing_order", 0)
    if da != db:
      return da > db
    return self.order.get(ca, 0) > self.order.get(cb, 0)

  def below_lca_path(self, c: int, o: int) -> list:
    """Nodes on the path from LCA(c, o) down to c, both ends excluded."""
    pc, po = self.path(c), self.path(o)
    i = 0
    while i < len(pc) and i < len(po) and pc[i] == po[i]:
      i += 1
    return pc[i:-1]

  def paint_index(self) -> dict:
    """uid -> pre-order visit index; roots in document order, children by (drawing_order, child index)."""
    if self._z is None:
      z = {}
      child_set = set(self.parent)
      roots = []
      seen_roots = set()
      for n in self.nodes:
        u = n.get("unique_id", 0)
        if u not in child_set and u not in seen_roots:
          roots.append(u)
          seen_roots.add(u)
      stack = list(reversed(roots))
      i = 0
      while stack:
        u = stack.pop()
        if u in z:
          continue
        z[u] = i
        i += 1
        node = self.by_id.get(u, {})
        ch = [(self.by_id.get(c, {}).get("drawing_order", 0), k, c)
              for k, c in enumerate(node.get("child_ids", []) or [])]
        for _, _, c in sorted(ch, reverse=True):
          if c not in z:
            stack.append(c)
      self._z = z
    return self._z
