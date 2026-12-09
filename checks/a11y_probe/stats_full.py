#!/usr/bin/env python
"""Candidate statistics on the full crawl (258 states) under rules R1-R4.

Pure python; run with any python >= 3.8 (no android_world import):
  python stats_full.py [--dir DIR]          -> DIR/stats_full.json + console

Rules
  R1  ui_elements, visible + bbox on screen + is_clickable
  R2  ui_elements, visible + bbox on screen +
      (clickable or long_clickable or editable or checkable or scrollable)
  R3  ui_elements, every element that passes upstream
      m3a_utils.validate_ui_element (re-implemented below, same conditions)
  R4  raw forest, candidates_from_forest.extract_candidates
  R4o R4 + drop candidates whose centre is under a higher-layer window
  R4p R4 + candidates_from_forest.refine(): fold checkable-only children into
      their row, drop candidates with no free tap point, add the row label as
      context to resource-id / unlabeled nested buttons (labels then read
      'menu (in: <row>)'; such candidates count as label source
      'resource_id+context' / 'none+context', i.e. NOT as weak/unlabeled)

Label chain used to decide "truly unlabeled"
  R1-R3: text -> content_description -> hint_text -> tail of resource_name
         (UIElement has no tree, so no descendant text is available;
         UIElement.tooltip / resource_id / metadata are never filled upstream)
  R4   : see candidates_from_forest.py

Window variants
  all            every window (status bar and soft keyboard included)
  no_sysbar      drop system-bar windows  (R1-R3: package com.android.systemui)
  no_sysbar_ime  additionally drop the soft keyboard
                 (R1-R3: package com.google.android.inputmethod.latin,
                  R4: window_type TYPE_INPUT_METHOD)       <- default

Scopes
  all_states     all recorded states (home screen is in there once per task)
  unique_screens states de-duplicated by the signature of their non-systemui
                 ui_elements                                <- default
  in_target_app  unique screens whose foreground package is the task's app
"""
import argparse
import collections
import hashlib
import json
import os
import statistics
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import candidates_from_forest as cff  # noqa: E402

SYSUI = 'com.android.systemui'
IME_PKG = 'com.google.android.inputmethod.latin'
VARIANTS = ('all', 'no_sysbar', 'no_sysbar_ime')
RULES = ('R1', 'R2', 'R3', 'R4', 'R4o', 'R4p')
THRESH = (26, 52, 62)


def pct(v, q):
  if not v:
    return None
  if len(v) == 1:
    return v[0]
  pos = q * (len(v) - 1)
  lo = int(pos)
  hi = min(lo + 1, len(v) - 1)
  return round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 3)


def dist(vals):
  v = sorted(vals)
  if not v:
    return dict(n=0)
  return dict(n=len(v), min=v[0], p25=pct(v, .25), median=pct(v, .5),
              mean=round(statistics.fmean(v), 3), p75=pct(v, .75),
              p90=pct(v, .9), max=v[-1])


def share(a, b):
  return None if not b else round(a / b, 4)


def short_cls(c):
  return c.split('.')[-1] if c else '(none)'


# ------------------------------------------------------------------ R1-R3


def validate_ui_element(e, wh):
  """Same conditions as upstream m3a_utils.validate_ui_element."""
  if not e.get('is_visible'):
    return False
  b = e.get('bbox_pixels')
  if b:
    w, h = wh
    if (b['x_min'] >= b['x_max'] or b['x_min'] >= w or b['x_max'] <= 0 or
        b['y_min'] >= b['y_max'] or b['y_min'] >= h or b['y_max'] <= 0):
      return False
  return True


def ui_candidates(rec, rule):
  wh = tuple(rec['logical_screen_size'])
  out = []
  for e in rec['ui_elements']:
    if not validate_ui_element(e, wh):
      continue
    if rule == 'R1' and not e.get('is_clickable'):
      continue
    if rule == 'R2' and not (e.get('is_clickable') or
                             e.get('is_long_clickable') or
                             e.get('is_editable') or e.get('is_checkable') or
                             e.get('is_scrollable')):
      continue
    text = e.get('text') or ''
    cd = e.get('content_description') or ''
    hint = e.get('hint_text') or ''
    res = cff._res_tail(e.get('resource_name') or '')  # pylint: disable=protected-access
    if text:
      label, src = text, 'text'
    elif cd:
      label, src = cd, 'cd'
    elif hint:
      label, src = hint, 'hint'
    elif res:
      label, src = res, 'resource_id'
    else:
      label, src = '', 'none'
    pkg = e.get('package_name') or ''
    b = e.get('bbox_pixels') or {}
    out.append(dict(
        text=text, cd=cd, label=' '.join(label.split()), src=src,
        cls=short_cls(e.get('class_name') or ''), pkg=pkg,
        bbox=(b.get('x_min'), b.get('y_min'), b.get('x_max'), b.get('y_max')),
        group=('sysbar' if pkg == SYSUI else 'ime' if pkg == IME_PKG
               else 'app')))
  return out


# --------------------------------------------------------------------- R4


def forest_candidates(forest, wh, drop_occluded, refine=False):
  info = {}
  cands = cff.extract_candidates(forest, wh, drop_ime=False,
                                 drop_system_bars=False,
                                 drop_occluded=drop_occluded, info=info)
  if refine:
    cands = cff.refine(cands)
  out = []
  for c in cands:
    kind = c['window_kind']
    out.append(dict(
        text=c['text'], cd=c['content_description'], label=c['label'],
        src=c['label_source'], cls=short_cls(c['class_name']),
        pkg=c['package'], bbox=tuple(c['bbox']),
        group=('sysbar' if kind == 'system_bar' else 'ime' if kind == 'ime'
               else 'app'),
        in_ui=c['in_upstream_ui_elements'], occluded=c[
            'occluded_by_higher_window'],
        center_hits=c['center_hits'], no_tap_point=c['tap_point'] is None,
        checkable_only_nested=c['checkable_only_nested'],
        has_context=bool(c['context']),
        editable=c['is_editable'], checkable=c['is_checkable'],
        clickable=c['is_clickable'], long_clickable=c['is_long_clickable'],
        uid=(c['window_id'], c['unique_id'])))
  return out, info


def variant_filter(cands, variant):
  if variant == 'all':
    return cands
  if variant == 'no_sysbar':
    return [c for c in cands if c['group'] != 'sysbar']
  return [c for c in cands if c['group'] == 'app']


# ---------------------------------------------------------------- metrics


def contains(a, b):
  return (a != b and a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and
          a[3] >= b[3])


def metrics(screens, with_class=True):
  counts = [len(s) for s in screens]
  n_s, n_c = len(screens), sum(counts)
  no_tc = 0
  src = collections.Counter()
  cls_n = collections.Counter()
  cls_notc = collections.Counter()
  cls_none = collections.Counter()
  cls_res = collections.Counter()
  res_labels = collections.Counter()
  dup_screens = dup_cands = 0
  multi_unl_screens = 0
  ambiguous_screens = ambiguous_cands = 0
  nest_screens = nest_cands = same_box = 0
  dup_examples = collections.Counter()
  for s in screens:
    lab = collections.Counter()
    n_unl = 0
    for c in s:
      cls_n[c['cls']] += 1
      src[c['src']] += 1
      if not c['text'] and not c['cd']:
        no_tc += 1
        cls_notc[c['cls']] += 1
      if c['src'] == 'resource_id':
        cls_res[c['cls']] += 1
        res_labels[f"{c['pkg'].split('.')[-1]}:{c['label']}"] += 1
      if c['src'] == 'none':
        n_unl += 1
        cls_none[c['cls']] += 1
      else:
        lab[c['label'].strip().lower()] += 1
    d = sum(v for v in lab.values() if v > 1)
    for k, v in lab.items():
      if v > 1:
        dup_examples[k] += 1
    dup_cands += d
    dup_screens += bool(d)
    multi_unl_screens += n_unl > 1
    amb = d + (n_unl if n_unl > 1 else 0)
    ambiguous_cands += amb
    ambiguous_screens += bool(amb)
    boxes = [c['bbox'] for c in s]
    par = sum(1 for i, a in enumerate(boxes)
              if any(contains(a, b) for j, b in enumerate(boxes) if i != j))
    nest_cands += par
    nest_screens += bool(par)
    bc = collections.Counter(boxes)
    same_box += sum(v for v in bc.values() if v > 1)
  out = dict(
      n_screens=n_s, n_candidates=n_c, per_screen=dist(counts),
      share_screens_zero=share(sum(c == 0 for c in counts), n_s),
      n_no_text_no_cd=no_tc,
      share_no_text_no_cd=share(no_tc, n_c),
      n_truly_unlabeled=src['none'],
      share_truly_unlabeled=share(src['none'], n_c),
      label_source_share={k: share(v, n_c) for k, v in src.most_common()},
      n_resource_id_only=src['resource_id'],
      share_resource_id_only=share(src['resource_id'], n_c),
      share_weak_label_resource_id_or_none=share(
          src['resource_id'] + src['none'], n_c),
      share_screens_with_weak_label=share(
          sum(any(c['src'] in ('resource_id', 'none') for c in s)
              for s in screens), n_s),
      most_common_resource_id_only_labels=[
          [k, v] for k, v in res_labels.most_common(15)],
      share_screens_with_identical_label_group=share(dup_screens, n_s),
      share_candidates_in_identical_label_group=share(dup_cands, n_c),
      share_screens_with_2plus_truly_unlabeled=share(multi_unl_screens, n_s),
      share_screens_ambiguous_dup_or_2plus_unlabeled=share(
          ambiguous_screens, n_s),
      share_candidates_ambiguous_dup_or_2plus_unlabeled=share(
          ambiguous_cands, n_c),
      most_common_duplicated_labels=[
          [k, v] for k, v in dup_examples.most_common(12)],
      share_screens_with_nested_candidates=share(nest_screens, n_s),
      share_candidates_containing_another=share(nest_cands, n_c),
      share_candidates_sharing_identical_bbox=share(same_box, n_c))
  for t in THRESH:
    out[f'share_screens_gt{t}'] = share(sum(c > t for c in counts), n_s)
    out[f'n_screens_gt{t}'] = sum(c > t for c in counts)
  if with_class:
    out['by_class'] = {
        c: dict(n=n, no_text_no_cd=cls_notc[c],
                share_no_text_no_cd=share(cls_notc[c], n),
                truly_unlabeled=cls_none[c],
                share_truly_unlabeled=share(cls_none[c], n),
                resource_id_only=cls_res[c],
                share_of_all_no_text_no_cd=share(cls_notc[c], no_tc),
                share_of_all_truly_unlabeled=share(cls_none[c], src['none']))
        for c, n in cls_n.most_common(30)}
  return out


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


# ------------------------------------------------------------------- main


def load(d, states_name, forests_name):
  states = [json.loads(l) for l in open(os.path.join(d, states_name))]
  forests = {}
  for l in open(os.path.join(d, forests_name)):
    r = json.loads(l)
    forests[r['state_id']] = r['forest']
  return states, forests


def recompute_ui_elements(forest):
  """forest_to_ui_elements(exclude_invisible_elements=True) on the saved dict."""
  out = []
  for w in (forest or {}).get('windows', []):
    for n in w.get('tree', {}).get('nodes', []):
      if (not n.get('child_ids') or n.get('content_description') or
          n.get('is_scrollable')):
        if not n.get('is_visible_to_user'):
          continue
        b = n.get('bounds_in_screen', {})
        out.append((n.get('text') or None,
                    n.get('content_description') or None,
                    n.get('class_name') or None,
                    b.get('left', 0), b.get('right', 0), b.get('top', 0),
                    b.get('bottom', 0), bool(n.get('is_clickable'))))
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--dir', default=os.path.dirname(os.path.abspath(__file__)))
  ap.add_argument('--out', default='stats_full.json')
  a = ap.parse_args()
  d = a.dir
  states, forests = load(d, 'states.jsonl', 'forests.jsonl')
  tasks = [json.loads(l) for l in open(os.path.join(d, 'tasks.jsonl'))]
  n_err = sum(1 for _ in open(os.path.join(d, 'errors.jsonl')))

  out = dict(
      note=('Random-click crawl with the pristine upstream android_world_v3.5 '
            'code: per task reset->home, open the first app, <=6 random clicks '
            'on visible clickable forest nodes. 30 tasks, 21 apps. NOT the '
            'distribution of real task trajectories.'),
      n_states=len(states), n_tasks=len(tasks))

  # ---------------------------------------------------------- per state
  seen = set()
  for s in states:
    s['wh'] = tuple(s['logical_screen_size'])
    s['fg_pkg'] = (s.get('foreground_activity') or '').split('/')[0]
    sig = signature(s)
    s['unique'] = sig not in seen
    seen.add(sig)
    s['in_target'] = bool(s.get('target_pkg')) and (
        s['fg_pkg'] == s['target_pkg'])
    f = forests.get(s['state_id'])
    s['forest'] = f
    wins = (f or {}).get('windows', [])
    s['win_kinds'] = [cff.classify_window(w, s['wh']) for w in wins]
    s['has_ime'] = 'ime' in s['win_kinds']
    s['cand'] = {}
    for r in ('R1', 'R2', 'R3'):
      s['cand'][r] = ui_candidates(s, r)
    s['cand']['R4'], s['r4_info'] = forest_candidates(f, s['wh'], False)
    s['cand']['R4o'], _ = forest_candidates(f, s['wh'], True)
    s['cand']['R4p'], _ = forest_candidates(f, s['wh'], False, refine=True)

  scopes = dict(
      all_states=states,
      unique_screens=[s for s in states if s['unique']],
      in_target_app=[s for s in states if s['unique'] and s['in_target']])
  out['n_unique_screens'] = len(scopes['unique_screens'])
  out['n_unique_in_target_app'] = len(scopes['in_target_app'])

  # ------------------------------------------- 6.1 availability / fields
  win_kind_count = collections.Counter()
  win_type_pkg = collections.Counter()
  sysbar_bounds = collections.Counter()
  ime_bounds = collections.Counter()
  no_app_window = []
  empty_app_window = []
  for s in states:
    wins = (s['forest'] or {}).get('windows', [])
    app_nodes = 0
    n_app = 0
    for w, k in zip(wins, s['win_kinds']):
      win_kind_count[k] += 1
      win_type_pkg[f"{cff._wtype(w)}|{cff.window_package(w)}"] += 1  # pylint: disable=protected-access
      b = cff._bbox(w.get('bounds_in_screen'))  # pylint: disable=protected-access
      if k == 'system_bar':
        sysbar_bounds[str(list(b))] += 1
      if k == 'ime':
        ime_bounds[str(list(b))] += 1
      if k == 'app':
        n_app += 1
        app_nodes += len(w.get('tree', {}).get('nodes', []))
    if n_app == 0:
      no_app_window.append(s['state_id'])
    elif app_nodes == 0:
      empty_app_window.append(s['state_id'])

  fields = collections.OrderedDict()
  n_el = 0
  for s in states:
    for e in s['ui_elements']:
      n_el += 1
      for k, v in e.items():
        fd = fields.setdefault(k, dict(not_none=0, truthy=0))
        if v is not None:
          fd['not_none'] += 1
        if v:
          fd['truthy'] += 1
  field_tab = {k: dict(share_not_none=share(v['not_none'], n_el),
                       share_non_empty_or_true=share(v['truthy'], n_el))
               for k, v in fields.items()}
  node_fields = collections.Counter()
  n_nodes = n_nodes_vis = 0
  for s in states:
    for w in (s['forest'] or {}).get('windows', []):
      for n in w.get('tree', {}).get('nodes', []):
        n_nodes += 1
        n_nodes_vis += bool(n.get('is_visible_to_user'))
        for k, v in n.items():
          if v:
            node_fields[k] += 1

  # verify: recorded ui_elements == filter(leaf | cd | scrollable) & visible
  ui_match = 0
  ui_mismatch = []
  for s in states:
    rec = [(e.get('text'), e.get('content_description'), e.get('class_name'),
            e['bbox_pixels']['x_min'], e['bbox_pixels']['x_max'],
            e['bbox_pixels']['y_min'], e['bbox_pixels']['y_max'],
            bool(e.get('is_clickable'))) for e in s['ui_elements']]
    if rec == recompute_ui_elements(s['forest']):
      ui_match += 1
    else:
      ui_mismatch.append(s['state_id'])

  out['q6_1_availability'] = dict(
      states=len(states),
      forest_is_none=sum(bool(s['forest_is_none']) for s in states),
      zero_forest_nodes=sum(s['n_forest_nodes'] == 0 for s in states),
      zero_ui_elements=sum(s['n_ui_elements'] == 0 for s in states),
      states_without_any_app_window=no_app_window,
      states_with_app_window_but_zero_nodes=empty_app_window,
      windows_per_state=dict(collections.Counter(
          str(len((s['forest'] or {}).get('windows', []))) for s in states)),
      window_kind_count=dict(win_kind_count),
      window_type_and_package=dict(win_type_pkg.most_common()),
      system_bar_window_bounds=dict(sysbar_bounds),
      ime_window_bounds=dict(ime_bounds),
      states_with_ime_window=sum(s['has_ime'] for s in states),
      n_forest_nodes=dist([s['n_forest_nodes'] for s in states]),
      n_ui_elements=dist([s['n_ui_elements'] for s in states]),
      screen_sizes_logical_physical_pixels=sorted({
          (tuple(s['logical_screen_size']), tuple(s['physical_screen_size']),
           tuple(s['pixels_shape'])) for s in states}),
      orientation=dict(collections.Counter(
          str(s.get('orientation')) for s in states)),
      reread_ui_equal_share=share(
          sum(bool(s.get('reread_ui_equal')) for s in states), len(states)),
      reread_ui_not_equal_states=[
          s['state_id'] for s in states if not s.get('reread_ui_equal')],
      reread_pixels_equal_share=share(
          sum(bool(s.get('reread_pixels_equal')) for s in states),
          len(states)),
      stable_ui_equal_first_share=share(
          sum(bool(s.get('stable_ui_equal_first')) for s in states
              if 'stable_ui_equal_first' in s),
          sum('stable_ui_equal_first' in s for s in states)),
      n_stable_reads=sum('stable_ui_equal_first' in s for s in states),
      errors_jsonl_lines=n_err,
      tasks_ok_init=sum(bool(t.get('ok_init')) for t in tasks),
      tasks_ok_teardown=sum(bool(t.get('ok_teardown')) for t in tasks),
      tasks_fatal=sum('fatal' in t for t in tasks),
      tasks_skipped=sum('skipped' in t for t in tasks),
      states_per_task=dist([t.get('n_states', 0) for t in tasks]),
      states_foreground_not_target_app=sum(not s['in_target'] and
                                           s['step'] > 0 for s in states),
      recorded_ui_elements_equal_leaf_or_cd_or_scrollable_filter=dict(
          states_equal=ui_match, states_different=ui_mismatch))
  out['q6_1_ui_element_fields'] = dict(n_ui_elements=n_el, fields=field_tab)
  out['q6_1_forest_node_fields'] = dict(
      n_nodes=n_nodes, n_nodes_visible=n_nodes_vis,
      share_non_default={k: share(v, n_nodes)
                         for k, v in node_fields.most_common()})
  out['q6_1_latency_seconds'] = dict(
      crawl_get_state_no_stabilize=dist([s['read_seconds'] for s in states]),
      crawl_get_state_no_stabilize_reread=dist(
          [s['reread_seconds'] for s in states]),
      crawl_get_state_stabilize=dist(
          [s['stable_read_seconds'] for s in states
           if 'stable_read_seconds' in s]),
      crawl_logical_screen_size=dist([s['t_logical_size'] for s in states]),
      crawl_foreground_activity=dist([s['t_foreground'] for s in states]))
  tp = os.path.join(d, 'timing.json')
  if os.path.exists(tp):
    tj = json.load(open(tp))
    tt = {}
    for scr, r in tj.get('screens', {}).items():
      tt[scr] = {k: dist(v) for k, v in r.items()
                 if isinstance(v, list) and v and isinstance(v[0], float)}
      tt[scr]['n_ui_elements'] = r.get('n_ui_elements')
    out['q6_1_latency_seconds']['timing_json'] = dict(
        env_create_seconds=tj.get('env_create_seconds'), screens=tt)

  # ------------------- verify: clickable containers missing in ui_elements
  ver = {}
  for scope, ss in scopes.items():
    tot = miss = leaf_tot = leaf_nonclick = screens_miss = 0
    for s in ss:
      c4 = variant_filter(s['cand']['R4'], 'no_sysbar_ime')
      click = [c for c in c4 if c['clickable']]
      m = [c for c in click if not c['in_ui']]
      tot += len(click)
      miss += len(m)
      screens_miss += bool(m)
      # text leaves under the missing containers: is_clickable?
      wins = {w.get('id', 0): w for w in (s['forest'] or {}).get('windows', [])}
      for c in m:
        w = wins[c['uid'][0]]
        by_id = {n.get('unique_id', 0): n for n in w['tree']['nodes']}
        stack = list(by_id[c['uid'][1]].get('child_ids', []))
        seen_ids = set()
        while stack:
          i = stack.pop()
          if i in seen_ids or i not in by_id:
            continue
          seen_ids.add(i)
          n = by_id[i]
          stack.extend(n.get('child_ids', []))
          if (n.get('text') or n.get('content_description')) and n.get(
              'is_visible_to_user'):
            leaf_tot += 1
            leaf_nonclick += not n.get('is_clickable')
    ver[scope] = dict(
        r4_clickable_candidates=tot,
        of_which_node_absent_from_ui_elements=miss,
        share_absent=share(miss, tot),
        share_screens_with_absent_clickable=share(screens_miss, len(ss)),
        labelled_descendants_of_absent_nodes=leaf_tot,
        of_which_is_clickable_false=leaf_nonclick,
        share_is_clickable_false=share(leaf_nonclick, leaf_tot))
  out['verify_clickable_containers_absent_from_ui_elements'] = ver

  # ------------------------------------------------------- main tables
  tables = {}
  for r in RULES:
    for v in VARIANTS:
      for scope, ss in scopes.items():
        tables[f'{r}|{v}|{scope}'] = metrics(
            [variant_filter(s['cand'][r], v) for s in ss])
  out['tables'] = tables

  # ------------------------------------------------- R4 extra counters
  r4x = {}
  for scope, ss in scopes.items():
    c4 = [variant_filter(s['cand']['R4'], 'no_sysbar_ime') for s in ss]
    n = sum(len(x) for x in c4)
    flat = [c for x in c4 for c in x]
    occ_scr = sum(any(c['occluded'] for c in x) for x in c4)
    r4x[scope] = dict(
        n_candidates=n,
        exact_duplicates_removed_all_windows=sum(
            s['r4_info']['n_exact_duplicates_removed'] for s in ss),
        share_editable=share(sum(c['editable'] for c in flat), n),
        share_checkable=share(sum(c['checkable'] for c in flat), n),
        share_clickable=share(sum(c['clickable'] for c in flat), n),
        share_long_clickable=share(sum(c['long_clickable'] for c in flat), n),
        share_long_clickable_only=share(
            sum(c['long_clickable'] and not c['clickable'] and
                not c['editable'] and not c['checkable'] for c in flat), n),
        share_not_in_upstream_ui_elements=share(
            sum(not c['in_ui'] for c in flat), n),
        n_occluded_by_higher_window=sum(c['occluded'] for c in flat),
        share_occluded_by_higher_window=share(
            sum(c['occluded'] for c in flat), n),
        screens_with_occluded=occ_scr,
        n_center_taken_by_candidate_above=sum(
            c['center_hits'] == 'above' for c in flat),
        share_center_taken_by_candidate_above=share(
            sum(c['center_hits'] == 'above' for c in flat), n),
        screens_with_center_taken_by_candidate_above=sum(
            any(c['center_hits'] == 'above' for c in x) for x in c4),
        n_center_taken_by_nested_candidate=sum(
            c['center_hits'] == 'descendant' for c in flat),
        share_center_taken_by_nested_candidate=share(
            sum(c['center_hits'] == 'descendant' for c in flat), n),
        screens_with_center_taken_by_nested_candidate=sum(
            any(c['center_hits'] == 'descendant' for c in x) for x in c4),
        n_no_free_tap_point=sum(c['no_tap_point'] for c in flat),
        n_checkable_only_nested=sum(c['checkable_only_nested'] for c in flat),
        share_weak_label_with_row_context=share(
            sum(c['has_context'] for c in flat
                if c['src'] in ('resource_id', 'none')),
            sum(c['src'] in ('resource_id', 'none') for c in flat)))
  out['R4_extra__no_sysbar_ime'] = r4x

  # ------------------------------------------------------- keyboard
  kb = {}
  for scope, ss in scopes.items():
    ks = [s for s in ss if s['has_ime']]
    row = dict(n_screens=len(ss), n_keyboard_screens=len(ks),
               share_keyboard_screens=share(len(ks), len(ss)),
               keyboard_state_ids=[s['state_id'] for s in ks])
    for r in RULES:
      w_ime = [len(variant_filter(s['cand'][r], 'no_sysbar')) for s in ks]
      wo_ime = [len(variant_filter(s['cand'][r], 'no_sysbar_ime')) for s in ks]
      ime_only = [a_ - b_ for a_, b_ in zip(w_ime, wo_ime)]
      nk = [len(variant_filter(s['cand'][r], 'no_sysbar_ime'))
            for s in ss if not s['has_ime']]
      row[r] = dict(
          keyboard_screens_with_ime=dist(w_ime),
          keyboard_screens_without_ime=dist(wo_ime),
          ime_candidates_per_keyboard_screen=dist(ime_only),
          non_keyboard_screens=dist(nk),
          keyboard_screens_gt26_with_ime=sum(x > 26 for x in w_ime),
          keyboard_screens_gt52_with_ime=sum(x > 52 for x in w_ime),
          keyboard_screens_gt62_with_ime=sum(x > 62 for x in w_ime),
          keyboard_screens_gt26_without_ime=sum(x > 26 for x in wo_ime))
    kb[scope] = row
  out['keyboard'] = kb

  # ------------------------------------------------------- per app
  per_app = {}
  groups = collections.defaultdict(list)
  for s in scopes['unique_screens']:
    groups[s['fg_pkg'] or '(unknown)'].append(s)
  for pk, ss in sorted(groups.items()):
    row = dict(n_unique_screens=len(ss), tasks=sorted({s['task'] for s in ss}))
    for r in RULES:
      m = metrics([variant_filter(s['cand'][r], 'no_sysbar_ime') for s in ss],
                  with_class=False)
      row[r] = dict(
          n_candidates=m['n_candidates'], per_screen=m['per_screen'],
          share_screens_gt26=m['share_screens_gt26'],
          share_no_text_no_cd=m['share_no_text_no_cd'],
          share_truly_unlabeled=m['share_truly_unlabeled'],
          share_resource_id_only=m['share_resource_id_only'],
          share_screens_with_identical_label_group=m[
              'share_screens_with_identical_label_group'])
    per_app[pk] = row
  out['per_app__unique_screens__no_sysbar_ime'] = per_app

  # ----------------------------------------- per screen table (for review)
  per_screen = []
  for s in states:
    c4 = variant_filter(s['cand']['R4'], 'no_sysbar_ime')
    per_screen.append(dict(
        state_id=s['state_id'], unique=s['unique'], fg_pkg=s['fg_pkg'],
        has_ime=s['has_ime'],
        R1=len(variant_filter(s['cand']['R1'], 'no_sysbar_ime')),
        R2=len(variant_filter(s['cand']['R2'], 'no_sysbar_ime')),
        R3=len(variant_filter(s['cand']['R3'], 'no_sysbar_ime')),
        R4=len(c4),
        R4p=len(variant_filter(s['cand']['R4p'], 'no_sysbar_ime')),
        R4_all_windows=len(s['cand']['R4']),
        R4_no_text_no_cd=sum(not c['text'] and not c['cd'] for c in c4),
        R4_truly_unlabeled=sum(c['src'] == 'none' for c in c4),
        R4_resource_id_only=sum(c['src'] == 'resource_id' for c in c4),
        R4_occluded=sum(c['occluded'] for c in c4)))
  out['per_screen'] = per_screen

  with open(os.path.join(d, a.out), 'w') as f:
    json.dump(out, f, indent=1)

  # ------------------------------------------------------- console
  print(f"states={out['n_states']} unique={out['n_unique_screens']} "
        f"in_target={out['n_unique_in_target_app']} tasks={out['n_tasks']}")
  av = dict(out['q6_1_availability'])
  print('availability', json.dumps(av))
  print('fields', json.dumps(field_tab))
  print('latency', json.dumps({k: v for k, v in
                               out['q6_1_latency_seconds'].items()
                               if k != 'timing_json'}))
  print('verify', json.dumps(ver))
  hdr = ('table', 'scr', 'cand', 'min', 'p25', 'med', 'mean', 'p75', 'p90',
         'max', '>26', '>52', '>62', 'noTxtCd', 'trulyUnl', 'resIdOnly',
         'dupScr',
         'dupCand', 'ambScr', 'nestCand')
  print(' | '.join(hdr))
  for k, m in tables.items():
    p = m['per_screen']
    print(' | '.join(str(x) for x in (
        k, m['n_screens'], m['n_candidates'], p['min'], p['p25'], p['median'],
        p['mean'], p['p75'], p['p90'], p['max'], m['share_screens_gt26'],
        m['share_screens_gt52'], m['share_screens_gt62'],
        m['share_no_text_no_cd'], m['share_truly_unlabeled'],
        m['share_resource_id_only'],
        m['share_screens_with_identical_label_group'],
        m['share_candidates_in_identical_label_group'],
        m['share_screens_ambiguous_dup_or_2plus_unlabeled'],
        m['share_candidates_containing_another'])))
  print('R4 extra', json.dumps(r4x))
  for scope, row in kb.items():
    print('keyboard', scope, row['n_keyboard_screens'], '/', row['n_screens'])
    for r in RULES:
      x = row[r]
      print('   ', r, 'with_ime', x['keyboard_screens_with_ime'].get('median'),
            x['keyboard_screens_with_ime'].get('max'),
            'without', x['keyboard_screens_without_ime'].get('median'),
            x['keyboard_screens_without_ime'].get('max'),
            'ime_only', x['ime_candidates_per_keyboard_screen'].get('median'),
            x['ime_candidates_per_keyboard_screen'].get('max'),
            '>26/52/62 with ime', x['keyboard_screens_gt26_with_ime'],
            x['keyboard_screens_gt52_with_ime'],
            x['keyboard_screens_gt62_with_ime'])
  print('per app (unique screens, no sysbar/ime): pkg | n | '
        'each rule: median/max/noTxtCd/trulyUnl/resIdOnly (R1 R2 R3 R4 R4p)')
  for pk, row in per_app.items():
    cells = [pk, str(row['n_unique_screens'])]
    for r in ('R1', 'R2', 'R3', 'R4', 'R4p'):
      m = row[r]
      cells.append(f"{m['per_screen'].get('median')}/"
                   f"{m['per_screen'].get('max')}/"
                   f"{m['share_no_text_no_cd']}/{m['share_truly_unlabeled']}/"
                   f"{m['share_resource_id_only']}")
    print(' | '.join(cells))


if __name__ == '__main__':
  main()
