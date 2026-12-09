#!/usr/bin/env python
"""Rule R4: action candidates for agent B built from the RAW accessibility forest.

Input is the forest in the form probe.py saved it
(json_format.MessageToDict(forest, preserving_proto_field_name=True)); a live
AndroidAccessibilityForest proto is converted with the same call.  NOTE that
MessageToDict drops default values: a missing key means 0 / False / ''.

Rule (per window)
  1. Build the node tree from child_ids (the root node has no unique_id -> 0).
  2. A node is ACTIONABLE when it is visible to the user, enabled and
     clickable / long-clickable / editable / checkable.  (Scrollable-only nodes
     are NOT candidates: scrolling is a separate action type without a Q2
     target in this design.)
  3. Every non-actionable descendant is folded into its NEAREST actionable
     ancestor: it is never a candidate itself and its text feeds only that
     ancestor's label.  A clickable list row therefore appears once, labelled
     with the text of its leaves.  An actionable node nested in another
     actionable node (a switch or an overflow button inside a row) stays a
     candidate of its own.
  4. Label fallback chain (label_source in brackets):
       own text [text] -> own content description [cd] -> own hint text [hint]
       -> text/cd of the folded descendants, document order [desc]
       -> text/cd of ALL descendants, i.e. also through nested actionable
          nodes [desc_nested]
       -> tooltip_text [tooltip]   (extension, not in the task's chain)
       -> tail of view_id_resource_name [resource_id]
       -> '' [none]   = truly unlabeled
  5. Windows dropped by default:
       soft keyboard : window_type == TYPE_INPUT_METHOD (proto enum value 2)
       system bars   : window_type == TYPE_SYSTEM (3) whose first node's
                       package is com.android.systemui and whose window is a
                       thin strip (height <= 10 % of the screen or width <= 10 %)
                       -> status bar / navigation bar.  A full-screen
                       TYPE_SYSTEM window (notification shade, volume panel,
                       system dialog) is KEPT because it is a real target.
  6. Boxes are clipped to the screen, zero-area boxes dropped, exact duplicates
     (same clipped box, same label, same action flags) removed.
  7. Optional (off by default, reported separately): drop_occluded removes a
     candidate whose box centre lies inside the bounds of another window with a
     higher layer (e.g. an app node underneath the soft keyboard).

Extra fields that do NOT change the R4 list (used by the optional "R4p"
post-processing, see refine()):
  context               label of the nearest actionable ancestor (a row), so a
                        nested 'menu' / 'completeBox' button can be told apart
  checkable_only_nested checkable but not clickable/long-clickable/editable and
                        inside an actionable ancestor (a radio/checkbox drawn in
                        a clickable row: tapping the row is the real action)
  covered_by            unique_id of another candidate of the same window that
                        is drawn ABOVE this one (lowest common ancestor, then
                        drawing_order of the two branches, document order as tie
                        break) and whose box contains this candidate's centre:
                        a tap on the centre would hit that other element
  center_hits           None, or 'above' / 'descendant' when a tap on the box
                        centre would be taken by a candidate drawn above it or
                        by an actionable node nested inside it
  tap_point             first of 7 probe points (centre, quarter points, edge
                        points) that no such candidate takes; None if all taken
refine(cands) = drop checkable_only_nested (their checked state is moved to
the row), drop candidates without a free tap_point, set center = tap_point,
append ' (in: <context>)' to labels whose source is resource_id / none.

Pure python, no android_world import needed.
CLI:  python candidates_from_forest.py STATE_ID [--dir DIR] [--keep-ime]
      [--keep-system] [--drop-occluded]     prints the labelled list.
"""
import argparse
import json
import os
import string

LABELS_62 = string.ascii_uppercase + string.ascii_lowercase + string.digits
SYSUI_PKG = 'com.android.systemui'
ACTION_FLAGS = ('is_clickable', 'is_long_clickable', 'is_editable',
                'is_checkable')
MAX_LABEL_CHARS = 80


def _to_dict(forest):
  if forest is None or isinstance(forest, dict):
    return forest
  from google.protobuf import json_format  # pylint: disable=g-import-not-at-top
  return json_format.MessageToDict(forest, preserving_proto_field_name=True)


def _bbox(b):
  b = b or {}
  return (b.get('left', 0), b.get('top', 0), b.get('right', 0),
          b.get('bottom', 0))


def _wtype(w):
  t = w.get('window_type', 'UNKNOWN_TYPE')
  if isinstance(t, int):
    return {0: 'UNKNOWN_TYPE', 1: 'TYPE_APPLICATION', 2: 'TYPE_INPUT_METHOD',
            3: 'TYPE_SYSTEM', 4: 'TYPE_ACCESSIBILITY_OVERLAY',
            5: 'TYPE_SPLIT_SCREEN_DIVIDER'}.get(t, str(t))
  return t


def window_package(w):
  for n in w.get('tree', {}).get('nodes', []):
    if n.get('package_name'):
      return n['package_name']
  return ''


def classify_window(w, screen_wh):
  """Returns 'ime', 'system_bar', 'system_other' or 'app'."""
  sw, sh = screen_wh
  t = _wtype(w)
  if t == 'TYPE_INPUT_METHOD':
    return 'ime'
  if t == 'TYPE_SYSTEM':
    l, tp, r, b = _bbox(w.get('bounds_in_screen'))
    thin = (b - tp) <= 0.10 * sh or (r - l) <= 0.10 * sw
    if window_package(w) == SYSUI_PKG and thin:
      return 'system_bar'
    return 'system_other'
  return 'app'


def _is_actionable(n):
  return bool(n.get('is_visible_to_user') and n.get('is_enabled') and
              any(n.get(f) for f in ACTION_FLAGS))


def _clip(b, screen_wh):
  sw, sh = screen_wh
  l, t, r, bt = b
  return (max(l, 0), max(t, 0), min(r, sw), min(bt, sh))


def _join(parts):
  out = []
  for p in parts:
    p = ' '.join(str(p).split())
    if p and (not out or out[-1] != p):
      out.append(p)
  return ' | '.join(out)


def _res_tail(res):
  if not res:
    return ''
  return res.split('/')[-1].split(':')[-1]


def window_candidates(w, screen_wh):
  """Candidates of one window (no window filtering, no dedup)."""
  nodes = w.get('tree', {}).get('nodes', [])
  by_id = {n.get('unique_id', 0): n for n in nodes}
  wkind = classify_window(w, screen_wh)
  wtype = _wtype(w)
  out = []
  parent = {}
  order = {}
  for n in nodes:
    for k, c in enumerate(n.get('child_ids', [])):
      parent.setdefault(c, n.get('unique_id', 0))
      order.setdefault(c, k)

  def path(uid):
    p = [uid]
    guard = 0
    while p[-1] in parent and guard < 200:
      p.append(parent[p[-1]])
      guard += 1
    return p[::-1]

  def above(a, b):
    """True/False if node a is drawn above node b, None if nested/unknown."""
    pa, pb = path(a), path(b)
    i = 0
    while i < len(pa) and i < len(pb) and pa[i] == pb[i]:
      i += 1
    if i == 0 or i >= len(pa) or i >= len(pb):
      return None  # different roots, or one is the ancestor of the other
    ca, cb = pa[i], pb[i]
    da = by_id.get(ca, {}).get('drawing_order', 0)
    db = by_id.get(cb, {}).get('drawing_order', 0)
    if da != db:
      return da > db
    return order.get(ca, 0) > order.get(cb, 0)

  def own_text(n):
    return n.get('text') or n.get('content_description') or ''

  def folded(n, seen):
    """text of descendants whose nearest actionable ancestor is n."""
    parts, cnt = [], 0
    for c in n.get('child_ids', []):
      ch = by_id.get(c)
      if ch is None or c in seen:
        continue
      seen.add(c)
      if _is_actionable(ch):
        continue
      cnt += 1
      if ch.get('is_visible_to_user') and own_text(ch):
        parts.append(own_text(ch))
      p, k = folded(ch, seen)
      parts.extend(p)
      cnt += k
    return parts, cnt

  def all_desc(n, seen):
    parts = []
    for c in n.get('child_ids', []):
      ch = by_id.get(c)
      if ch is None or c in seen:
        continue
      seen.add(c)
      if ch.get('is_visible_to_user') and own_text(ch):
        parts.append(own_text(ch))
      parts.extend(all_desc(ch, seen))
    return parts

  for n in nodes:
    if not _is_actionable(n):
      continue
    raw = _bbox(n.get('bounds_in_screen'))
    box = _clip(raw, screen_wh)
    if box[0] >= box[2] or box[1] >= box[3]:
      continue
    uid = n.get('unique_id', 0)
    fparts, n_folded = folded(n, {uid})
    desc = _join(fparts)
    text = n.get('text', '')
    cd = n.get('content_description', '')
    hint = n.get('hint_text', '')
    tooltip = n.get('tooltip_text', '')
    res = _res_tail(n.get('view_id_resource_name', ''))
    if text:
      label, src = text, 'text'
    elif cd:
      label, src = cd, 'cd'
    elif hint:
      label, src = hint, 'hint'
    elif desc:
      label, src = desc, 'desc'
    else:
      nested = _join(all_desc(n, {uid}))
      if nested:
        label, src = nested, 'desc_nested'
      elif tooltip:
        label, src = tooltip, 'tooltip'
      elif res:
        label, src = res, 'resource_id'
      else:
        label, src = '', 'none'
    label = ' '.join(str(label).split())
    if len(label) > MAX_LABEL_CHARS:
      label = label[:MAX_LABEL_CHARS - 1] + '…'
    anc = parent.get(uid)
    guard = 0
    while anc is not None and guard < 200:
      if anc in by_id and _is_actionable(by_id[anc]):
        break
      anc = parent.get(anc)
      guard += 1
    out.append(dict(
        actionable_ancestor=anc,
        window_id=w.get('id', 0), window_type=wtype, window_kind=wkind,
        window_layer=w.get('layer', 0), package=n.get('package_name', ''),
        unique_id=uid, class_name=n.get('class_name', ''),
        bbox=list(box), bbox_raw=list(raw),
        center=[(box[0] + box[2]) // 2, (box[1] + box[3]) // 2],
        label=label, label_source=src,
        text=text, content_description=cd, hint_text=hint,
        tooltip_text=tooltip, resource_tail=res, desc_text=desc,
        is_clickable=bool(n.get('is_clickable')),
        is_long_clickable=bool(n.get('is_long_clickable')),
        is_editable=bool(n.get('is_editable')),
        is_checkable=bool(n.get('is_checkable')),
        is_checked=bool(n.get('is_checked')),
        is_selected=bool(n.get('is_selected')),
        is_focused=bool(n.get('is_focused')),
        is_scrollable=bool(n.get('is_scrollable')),
        n_children=len(n.get('child_ids', [])), n_folded=n_folded,
        in_upstream_ui_elements=bool(
            (not n.get('child_ids')) or cd or n.get('is_scrollable'))))
  by_uid = {c['unique_id']: c for c in out}
  for c in out:
    a = by_uid.get(c['actionable_ancestor'])
    c['context'] = ''
    if a is not None and a['label_source'] not in ('none', 'resource_id',
                                                   'desc_nested'):
      c['context'] = a['label']
    elif a is not None and a['desc_text']:
      c['context'] = a['desc_text'][:MAX_LABEL_CHARS]
    c['checkable_only_nested'] = bool(
        c['is_checkable'] and not c['is_clickable'] and
        not c['is_long_clickable'] and not c['is_editable'] and a is not None)
    # Which other candidate would a tap at (x, y) hit instead of c?
    #   'above'      : a candidate drawn above c (not related to c)
    #   'descendant' : an actionable node nested inside c (it gets the tap)
    cpath = None

    def hit(x, y, c=c):
      for o in out:
        if o is c:
          continue
        l, t, r, b = o['bbox']
        if not (l <= x < r and t <= y < b):
          continue
        if c['unique_id'] in path(o['unique_id'])[:-1]:
          return 'descendant', o['unique_id']
        if above(o['unique_id'], c['unique_id']):
          return 'above', o['unique_id']
      return None, None

    l, t, r, b = c['bbox']
    w_, h_ = r - l, b - t
    pts = [c['center'],
           [l + w_ // 4, t + h_ // 2], [l + (3 * w_) // 4, t + h_ // 2],
           [l + w_ // 2, t + h_ // 4], [l + w_ // 2, t + (3 * h_) // 4],
           [l + w_ // 8, t + h_ // 2], [l + (7 * w_) // 8, t + h_ // 2]]
    kind, who = hit(*pts[0])
    c['center_hits'] = kind          # None = the centre is a safe tap point
    c['covered_by'] = who if kind == 'above' else None
    c['tap_point'] = None
    for pt in pts:
      if hit(*pt)[0] is None:
        c['tap_point'] = list(pt)
        break
  return out


def refine(cands):
  """Optional R4p post-processing (see module docstring)."""
  by_key = {(c['window_id'], c['unique_id']): c for c in cands}
  out = []
  for c in cands:
    if c['checkable_only_nested']:
      a = by_key.get((c['window_id'], c['actionable_ancestor']))
      if a is not None:
        a['is_checkable'] = True
        a['is_checked'] = a['is_checked'] or c['is_checked']
        continue
    if c['tap_point'] is None:
      continue
    c = dict(c)
    c['center'] = list(c['tap_point'])
    if c['label_source'] in ('resource_id', 'none') and c['context']:
      c['label'] = (f"{c['label'] or 'unlabeled'} (in: {c['context']})")[
          :MAX_LABEL_CHARS + 40]
      c['label_source'] += '+context'
    out.append(c)
  # rows were updated in place above (checked state of a folded child)
  for c in out:
    a = by_key[(c['window_id'], c['unique_id'])]
    c['is_checkable'], c['is_checked'] = a['is_checkable'], a['is_checked']
  return out


def extract_candidates(forest, screen_wh, drop_ime=True, drop_system_bars=True,
                       drop_occluded=False, dedup=True, info=None):
  """Returns the R4 candidate list for one screen.

  info (optional dict) receives counters: n_exact_duplicates_removed,
  n_occluded, windows (kind per window).
  """
  forest = _to_dict(forest)
  if info is None:
    info = {}
  info.update(n_exact_duplicates_removed=0, n_occluded=0, windows=[])
  if not forest:
    return []
  wins = forest.get('windows', [])
  cands = []
  for w in wins:
    kind = classify_window(w, screen_wh)
    info['windows'].append(dict(
        id=w.get('id', 0), type=_wtype(w), kind=kind, layer=w.get('layer', 0),
        package=window_package(w), bounds=list(_bbox(w.get('bounds_in_screen'))),
        n_nodes=len(w.get('tree', {}).get('nodes', []))))
    if kind == 'ime' and drop_ime:
      continue
    if kind == 'system_bar' and drop_system_bars:
      continue
    cands.extend(window_candidates(w, screen_wh))
  # occlusion by a window with a higher layer
  for c in cands:
    cx, cy = c['center']
    occ = False
    for w in wins:
      if w.get('id', 0) == c['window_id']:
        continue
      if w.get('layer', 0) <= c['window_layer']:
        continue
      l, t, r, b = _bbox(w.get('bounds_in_screen'))
      if l <= cx < r and t <= cy < b:
        occ = True
        break
    c['occluded_by_higher_window'] = occ
  info['n_occluded'] = sum(c['occluded_by_higher_window'] for c in cands)
  if drop_occluded:
    cands = [c for c in cands if not c['occluded_by_higher_window']]
  if dedup:
    seen = set()
    kept = []
    for c in cands:
      key = (tuple(c['bbox']), c['label'], c['is_clickable'],
             c['is_long_clickable'], c['is_editable'], c['is_checkable'])
      if key in seen:
        info['n_exact_duplicates_removed'] += 1
        continue
      seen.add(key)
      kept.append(c)
    cands = kept
  return cands


def format_candidate(c, tag):
  flags = ''.join(ch for ch, f in (('C', 'is_clickable'),
                                   ('L', 'is_long_clickable'),
                                   ('E', 'is_editable'),
                                   ('K', 'is_checkable')) if c[f])
  state = ''
  if c['is_checkable']:
    state = ' [on]' if c['is_checked'] else ' [off]'
  elif c['is_selected']:
    state = ' [selected]'
  cls = c['class_name'].split('.')[-1]
  occ = ' (occluded)' if c.get('occluded_by_higher_window') else ''
  return (f"{tag}. {c['label'] or '<unlabeled>'}{state}  <{cls}> {flags} "
          f"src={c['label_source']} box={c['bbox']}{occ}")


def tag_for(i):
  return LABELS_62[i] if i < len(LABELS_62) else f'#{i}'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('state_id')
  ap.add_argument('--dir', default=os.path.dirname(os.path.abspath(__file__)))
  ap.add_argument('--keep-ime', action='store_true')
  ap.add_argument('--keep-system', action='store_true')
  ap.add_argument('--drop-occluded', action='store_true')
  ap.add_argument('--refine', action='store_true', help='apply R4p refine()')
  a = ap.parse_args()
  wh = None
  for name in ('states.jsonl', 'probe_states.jsonl'):
    p = os.path.join(a.dir, name)
    if not os.path.exists(p):
      continue
    for l in open(p):
      if f'"state_id": "{a.state_id}"' in l[:200]:
        wh = tuple(json.loads(l)['logical_screen_size'])
  forest = None
  for name in ('forests.jsonl', 'probe_forests.jsonl'):
    p = os.path.join(a.dir, name)
    if not os.path.exists(p):
      continue
    for l in open(p):
      if f'"state_id": "{a.state_id}"' in l[:200]:
        forest = json.loads(l)['forest']
  if wh is None or forest is None:
    raise SystemExit(f'state {a.state_id} not found')
  info = {}
  cands = extract_candidates(forest, wh, drop_ime=not a.keep_ime,
                             drop_system_bars=not a.keep_system,
                             drop_occluded=a.drop_occluded, info=info)
  if a.refine:
    cands = refine(cands)
  print(f'{a.state_id}  screen={wh}  candidates={len(cands)}  '
        f'dups_removed={info["n_exact_duplicates_removed"]}  '
        f'occluded={info["n_occluded"]}')
  for w in info['windows']:
    print('  window', w)
  for i, c in enumerate(cands):
    print('  ' + format_candidate(c, tag_for(i)))


if __name__ == '__main__':
  main()
