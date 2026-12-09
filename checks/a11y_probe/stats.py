#!/usr/bin/env python
"""Recompute candidate statistics from states.jsonl (+ forests.jsonl).

NOTE (a11y-finish): reviewed and re-run on the full 258-state crawl; the only
change is the added share_screens_gt62.  The rule comparison R1-R4 asked for in
the task lives in stats_full.py -> stats_full.json (this file keeps the older
"any5 / clickable" x "ui / forest" tables without descendant folding).

Pure python (json + statistics only); run with any python >= 3.8:
  python stats.py [--dir DIR]

Element sources
  ui      : state.ui_elements exactly as upstream returns them
            (representation_utils.forest_to_ui_elements: only leaf nodes, nodes
            with a content description, or scrollable nodes; invisible dropped)
  forest  : every node of the raw accessibility forest (forests.jsonl)

Candidate rules
  any5      : is_visible and bbox on screen with positive area and
              (is_clickable or is_long_clickable or is_editable or
               is_checkable or is_scrollable)
  clickable : same visibility/bbox test and is_clickable

Package filters
  all          : everything
  no_sysui     : drop package com.android.systemui (status bar / nav bar)
  no_sysui_ime : additionally drop the soft keyboard package

Scopes
  all_states     : every recorded state
  unique_screens : states de-duplicated by the signature of their non-systemui
                   ui_elements (the home screen is recorded once per task)
  in_target_app  : unique screens whose foreground package is the task's app
"""
import argparse
import collections
import hashlib
import json
import os
import statistics

SYSUI = 'com.android.systemui'
IME_PKGS = ('com.google.android.inputmethod.latin',)
FLAGS = ('is_clickable', 'is_long_clickable', 'is_editable', 'is_checkable',
         'is_scrollable')


def pct(sorted_vals, q):
  if not sorted_vals:
    return None
  if len(sorted_vals) == 1:
    return sorted_vals[0]
  pos = q * (len(sorted_vals) - 1)
  lo = int(pos)
  hi = min(lo + 1, len(sorted_vals) - 1)
  return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def dist(vals):
  v = sorted(vals)
  if not v:
    return dict(n=0)
  return dict(n=len(v), min=v[0], q1=pct(v, .25), median=pct(v, .5),
              q3=pct(v, .75), mean=round(statistics.fmean(v), 3),
              p90=pct(v, .9), max=v[-1])


def share(num, den):
  return None if not den else round(num / den, 4)


# ---------------------------------------------------------------- elements


def elems_from_ui(rec):
  out = []
  for e in rec['ui_elements']:
    b = e.get('bbox_pixels')
    out.append(dict(
        text=e.get('text') or '', cd=e.get('content_description') or '',
        hint=e.get('hint_text') or '', cls=e.get('class_name') or '',
        pkg=e.get('package_name') or '',
        res=(e.get('resource_name') or e.get('resource_id') or ''),
        bbox=((b['x_min'], b['y_min'], b['x_max'], b['y_max']) if b else None),
        is_visible=bool(e.get('is_visible')),
        is_enabled=bool(e.get('is_enabled')),
        is_clickable=bool(e.get('is_clickable')),
        is_long_clickable=bool(e.get('is_long_clickable')),
        is_editable=bool(e.get('is_editable')),
        is_checkable=bool(e.get('is_checkable')),
        is_scrollable=bool(e.get('is_scrollable')),
        desc_label='', in_ui=True, win_type=None, n_children=None))
  return out


def elems_from_forest(forest):
  out = []
  if not forest:
    return out
  for w in forest.get('windows', []):
    wtype = w.get('window_type', 'UNKNOWN_TYPE')
    nodes = w.get('tree', {}).get('nodes', [])
    by_id = {n.get('unique_id', 0): n for n in nodes}

    def desc(n, depth=0):
      parts = []
      for c in n.get('child_ids', []):
        ch = by_id.get(c)
        if ch is None:
          continue
        if ch.get('text'):
          parts.append(ch['text'])
        elif ch.get('content_description'):
          parts.append(ch['content_description'])
        if depth < 8:
          parts.extend(desc(ch, depth + 1))
      return parts

    for n in nodes:
      b = n.get('bounds_in_screen', {})
      children = n.get('child_ids', [])
      cd = n.get('content_description', '')
      scroll = bool(n.get('is_scrollable'))
      out.append(dict(
          text=n.get('text', ''), cd=cd, hint=n.get('hint_text', ''),
          cls=n.get('class_name', ''), pkg=n.get('package_name', ''),
          res=n.get('view_id_resource_name', ''),
          bbox=(b.get('left', 0), b.get('top', 0), b.get('right', 0),
                b.get('bottom', 0)),
          is_visible=bool(n.get('is_visible_to_user')),
          is_enabled=bool(n.get('is_enabled')),
          is_clickable=bool(n.get('is_clickable')),
          is_long_clickable=bool(n.get('is_long_clickable')),
          is_editable=bool(n.get('is_editable')),
          is_checkable=bool(n.get('is_checkable')),
          is_scrollable=scroll,
          desc_label=' | '.join(desc(n))[:300],
          # the upstream filter in forest_to_ui_elements
          in_ui=bool((not children) or cd or scroll),
          win_type=wtype, n_children=len(children)))
  return out


def on_screen(e, wh):
  b = e['bbox']
  if not e['is_visible'] or b is None:
    return False
  w, h = wh
  x0, y0, x1, y1 = b
  return not (x0 >= x1 or y0 >= y1 or x0 >= w or x1 <= 0 or y0 >= h or
              y1 <= 0)


def is_cand(e, rule, wh):
  if not on_screen(e, wh):
    return False
  if rule == 'clickable':
    return e['is_clickable']
  return any(e[f] for f in FLAGS)


def pkg_ok(e, filt):
  if filt == 'all':
    return True
  if e['pkg'] == SYSUI:
    return False
  if filt == 'no_sysui_ime' and e['pkg'] in IME_PKGS:
    return False
  return True


def contains(a, b):
  return (a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and a[3] >= b[3] and
          a != b)


def short_cls(c):
  return c.split('.')[-1] if c else '(none)'


def metrics(screens):
  """screens: list of candidate lists."""
  counts = [len(s) for s in screens]
  n_c = sum(counts)
  unl = unl_nores = unl_hint = unl_desc_recover = 0
  by_cls = collections.Counter()
  by_cls_unl = collections.Counter()
  dup_screens = 0
  dup_cands = 0
  labeled = 0
  nest_parents = 0
  nest_screens = 0
  same_bbox = 0
  flag_counts = collections.Counter()
  for s in screens:
    labels = collections.Counter()
    for e in s:
      c = short_cls(e['cls'])
      by_cls[c] += 1
      for f in FLAGS:
        if e[f]:
          flag_counts[f] += 1
      if not e['text'] and not e['cd']:
        unl += 1
        by_cls_unl[c] += 1
        if not e['res']:
          unl_nores += 1
        if not e['hint']:
          unl_hint += 1
        if e['desc_label']:
          unl_desc_recover += 1
      else:
        labeled += 1
        labels[(e['text'] or e['cd']).strip().lower()] += 1
    d = sum(v for v in labels.values() if v > 1)
    dup_cands += d
    if d:
      dup_screens += 1
    boxes = [e['bbox'] for e in s]
    parents = 0
    for i, a in enumerate(boxes):
      if any(contains(a, b) for j, b in enumerate(boxes) if i != j):
        parents += 1
    nest_parents += parents
    if parents:
      nest_screens += 1
    bc = collections.Counter(boxes)
    same_bbox += sum(v for v in bc.values() if v > 1)
  n_s = len(screens)
  cls_tab = {
      c: dict(n=by_cls[c], unlabeled=by_cls_unl[c],
              share_unlabeled=share(by_cls_unl[c], by_cls[c]))
      for c, _ in by_cls.most_common(25)}
  return dict(
      n_screens=n_s, n_candidates=n_c, per_screen=dist(counts),
      share_screens_gt26=share(sum(c > 26 for c in counts), n_s),
      share_screens_gt52=share(sum(c > 52 for c in counts), n_s),
      share_screens_gt62=share(sum(c > 62 for c in counts), n_s),
      share_screens_zero=share(sum(c == 0 for c in counts), n_s),
      flag_share={f: share(flag_counts[f], n_c) for f in FLAGS},
      n_unlabeled=unl,
      share_unlabeled=share(unl, n_c),
      share_unlabeled_and_no_resource=share(unl_nores, n_c),
      share_unlabeled_and_no_hint=share(unl_hint, n_c),
      share_unlabeled_but_descendant_text=share(unl_desc_recover, n_c),
      share_unlabeled_after_descendant_text=share(unl - unl_desc_recover, n_c),
      share_screens_with_duplicate_label=share(dup_screens, n_s),
      share_labeled_candidates_in_duplicate_group=share(dup_cands, labeled),
      share_screens_with_nesting=share(nest_screens, n_s),
      share_candidates_containing_another=share(nest_parents, n_c),
      share_candidates_sharing_identical_bbox=share(same_bbox, n_c),
      by_class=cls_tab)


def signature(rec):
  h = hashlib.sha1()
  for e in rec['ui_elements']:
    if e.get('package_name') == SYSUI:
      continue
    b = e.get('bbox_pixels') or {}
    h.update(repr((e.get('class_name'), e.get('text'),
                   e.get('content_description'), b.get('x_min'),
                   b.get('y_min'), b.get('x_max'), b.get('y_max'),
                   e.get('is_clickable'), e.get('is_checked'))).encode())
  return h.hexdigest()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--dir', default=os.path.dirname(os.path.abspath(__file__)))
  args = ap.parse_args()
  d = args.dir
  states = [json.loads(l) for l in open(os.path.join(d, 'states.jsonl'))]
  forests = {}
  fp = os.path.join(d, 'forests.jsonl')
  if os.path.exists(fp):
    for l in open(fp):
      r = json.loads(l)
      forests[r['state_id']] = r['forest']

  seen = set()
  for s in states:
    s['fg_pkg'] = (s.get('foreground_activity') or '').split('/')[0]
    sig = signature(s)
    s['is_first_of_signature'] = sig not in seen
    seen.add(sig)
    s['in_target'] = bool(s.get('target_pkg')) and (
        s['fg_pkg'] == s['target_pkg'])
    s['wh'] = tuple(s['logical_screen_size'])
    s['el'] = dict(ui=elems_from_ui(s),
                   forest=elems_from_forest(forests.get(s['state_id'])))

  scopes = dict(
      all_states=states,
      unique_screens=[s for s in states if s['is_first_of_signature']],
      in_target_app=[s for s in states
                     if s['is_first_of_signature'] and s['in_target']])

  out = dict(
      n_states=len(states),
      n_unique_screens=len(scopes['unique_screens']),
      n_unique_in_target_app=len(scopes['in_target_app']),
      n_tasks=len({s['task'] for s in states}),
      note=('Random crawl (reset->home, open_app, <=6 random clicks). NOT the '
            'distribution of real task trajectories.'))

  # ---- availability / latency
  rd = [s['read_seconds'] for s in states]
  rr = [s['reread_seconds'] for s in states if 'reread_seconds' in s]
  sr = [s['stable_read_seconds'] for s in states if 'stable_read_seconds' in s]
  win_pk_mismatch = 0
  no_app_window = 0
  ime_states = 0
  for s in states:
    pk = {w['package'] for w in s['windows']}
    if s['fg_pkg'] and s['fg_pkg'] not in pk:
      win_pk_mismatch += 1
    if not any(w['window_type'] == 1 for w in s['windows']):
      no_app_window += 1
    if any(w['window_type'] == 2 for w in s['windows']):
      ime_states += 1
  out['availability'] = dict(
      states=len(states),
      forest_is_none=sum(bool(s['forest_is_none']) for s in states),
      zero_ui_elements=sum(s['n_ui_elements'] == 0 for s in states),
      zero_forest_nodes=sum(s['n_forest_nodes'] == 0 for s in states),
      no_application_window=no_app_window,
      foreground_pkg_not_in_any_window=win_pk_mismatch,
      states_with_ime_window=ime_states,
      reread_ui_equal_share=share(
          sum(bool(s.get('reread_ui_equal')) for s in states
              if 'reread_ui_equal' in s),
          sum('reread_ui_equal' in s for s in states)),
      reread_pixels_equal_share=share(
          sum(bool(s.get('reread_pixels_equal')) for s in states
              if 'reread_pixels_equal' in s),
          sum('reread_pixels_equal' in s for s in states)),
      stable_ui_equal_first_share=share(
          sum(bool(s.get('stable_ui_equal_first')) for s in states
              if 'stable_ui_equal_first' in s),
          sum('stable_ui_equal_first' in s for s in states)),
      screen_sizes=sorted({(tuple(s['logical_screen_size']),
                            tuple(s['physical_screen_size']),
                            tuple(s['pixels_shape'])) for s in states}),
      n_forest_nodes=dist([s['n_forest_nodes'] for s in states]),
      n_ui_elements=dist([s['n_ui_elements'] for s in states]))
  out['latency_seconds'] = dict(
      get_state_no_stabilize=dist(rd),
      get_state_no_stabilize_reread=dist(rr),
      get_state_stabilize=dist(sr),
      logical_screen_size=dist([s['t_logical_size'] for s in states]),
      foreground_activity=dist([s['t_foreground'] for s in states]))

  # ---- how many raw clickable nodes does forest_to_ui_elements drop?
  drop = {}
  for scope, ss in scopes.items():
    tot = dropped = dropped_with_desc = 0
    per_screen_drop = []
    for s in ss:
      c = [e for e in s['el']['forest']
           if is_cand(e, 'clickable', s['wh']) and pkg_ok(e, 'no_sysui_ime')]
      dr = [e for e in c if not e['in_ui']]
      tot += len(c)
      dropped += len(dr)
      dropped_with_desc += sum(bool(e['desc_label']) for e in dr)
      per_screen_drop.append(len(dr))
    drop[scope] = dict(
        visible_clickable_forest_nodes=tot,
        not_in_upstream_ui_elements=dropped,
        share_not_in_ui_elements=share(dropped, tot),
        of_dropped_share_with_descendant_text=share(dropped_with_desc,
                                                    dropped),
        dropped_per_screen=dist(per_screen_drop),
        share_screens_with_dropped=share(
            sum(x > 0 for x in per_screen_drop), len(ss)))
  out['clickable_nodes_dropped_by_forest_to_ui_elements__no_sysui_ime'] = drop

  # ---- main tables
  tables = {}
  for src in ('ui', 'forest'):
    for rule in ('any5', 'clickable'):
      for filt in ('all', 'no_sysui', 'no_sysui_ime'):
        for scope, ss in scopes.items():
          screens = [[e for e in s['el'][src]
                      if is_cand(e, rule, s['wh']) and pkg_ok(e, filt)]
                     for s in ss]
          tables[f'{src}|{rule}|{filt}|{scope}'] = metrics(screens)
  out['tables'] = tables

  # ---- per app (foreground package), unique screens, no_sysui_ime
  per_app = {}
  groups = collections.defaultdict(list)
  for s in scopes['unique_screens']:
    groups[s['fg_pkg'] or '(unknown)'].append(s)
  for pk, ss in sorted(groups.items()):
    row = dict(n_unique_screens=len(ss),
               tasks=sorted({s['task'] for s in ss}))
    for src in ('ui', 'forest'):
      for rule in ('any5', 'clickable'):
        screens = [[e for e in s['el'][src]
                    if is_cand(e, rule, s['wh']) and
                    pkg_ok(e, 'no_sysui_ime')] for s in ss]
        m = metrics(screens)
        m.pop('by_class')
        row[f'{src}|{rule}'] = m
    per_app[pk] = row
  out['per_app__unique_screens__no_sysui_ime'] = per_app

  # ---- IME contribution (forest source, any5, all packages)
  ime = []
  for s in states:
    n = sum(1 for e in s['el']['forest']
            if is_cand(e, 'any5', s['wh']) and e['pkg'] in IME_PKGS)
    if n:
      ime.append(n)
  out['ime_candidates_per_state_when_present'] = dist(ime)

  with open(os.path.join(d, 'stats.json'), 'w') as f:
    json.dump(out, f, indent=1)

  # ---- console summary
  print(f"states={out['n_states']} unique={out['n_unique_screens']} "
        f"in_target_app={out['n_unique_in_target_app']} "
        f"tasks={out['n_tasks']}")
  print('availability', json.dumps(out['availability']))
  print('latency', json.dumps(out['latency_seconds']))
  print('dropped', json.dumps(drop))
  hdr = ('table', 'scr', 'cand', 'min', 'q1', 'med', 'q3', 'mean', 'p90',
         'max', '>26', '>52', 'unl', 'unl+nores', 'unl_after_desc', 'dupScr',
         'dupCand', 'nestScr', 'nestCand')
  print(' | '.join(hdr))
  for k, m in tables.items():
    p = m['per_screen']
    if not p.get('n'):
      continue
    print(' | '.join(str(x) for x in (
        k, m['n_screens'], m['n_candidates'], p['min'], p['q1'], p['median'],
        p['q3'], p['mean'], p['p90'], p['max'], m['share_screens_gt26'],
        m['share_screens_gt52'], m['share_unlabeled'],
        m['share_unlabeled_and_no_resource'],
        m['share_unlabeled_after_descendant_text'],
        m['share_screens_with_duplicate_label'],
        m['share_labeled_candidates_in_duplicate_group'],
        m['share_screens_with_nesting'],
        m['share_candidates_containing_another'])))
  print('\nper app (unique screens, no systemui / keyboard)')
  for pk, row in per_app.items():
    for key in ('ui|any5', 'ui|clickable', 'forest|any5', 'forest|clickable'):
      m = row[key]
      p = m['per_screen']
      print(' | '.join(str(x) for x in (
          pk, key, row['n_unique_screens'], m['n_candidates'], p.get('min'),
          p.get('median'), p.get('mean'), p.get('max'), m['share_unlabeled'],
          m['share_unlabeled_and_no_resource'],
          m['share_unlabeled_after_descendant_text'])))


if __name__ == '__main__':
  main()
