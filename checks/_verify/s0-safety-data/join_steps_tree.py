#!/usr/bin/env python
"""Reviewer's end-to-end join: steps.jsonl -> tree of the same screen -> element under the
Operator's coordinate -> server calls.jsonl.  Independent of jev/ code (reads files only).

  python join_steps_tree.py RUN_DIR [--server-calls FILE] [--probe-check]
"""
import argparse, base64, collections, gzip, hashlib, io, json, os, sys
import numpy as np
from PIL import Image
from qwen_vl_utils import smart_resize

J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, os.path.join(J, 'checks', 'a11y_probe'))
import candidates_from_forest as cff  # noqa: E402


def jl(p):
  return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def sent_sha(png_path):
  """sha256 of the PNG bytes upstream infer_ma3.image_to_base64 produces for a file."""
  img = Image.open(png_path)
  h, w = smart_resize(img.height, img.width, factor=28, min_pixels=3136, max_pixels=10035200)
  img = img.resize((w, h))
  buf = io.BytesIO(); img.save(buf, format='PNG')
  return hashlib.sha256(buf.getvalue()).hexdigest()


def smallest_node_at(forest, x, y):
  """Smallest visible node of any window whose bounds contain (x, y) (half-open box)."""
  best = None
  for w in forest.get('windows', []):
    for n in w.get('tree', {}).get('nodes', []):
      if not n.get('is_visible_to_user'):
        continue
      b = n.get('bounds_in_screen') or {}
      l, t, r, bt = b.get('left', 0), b.get('top', 0), b.get('right', 0), b.get('bottom', 0)
      if l <= x < r and t <= y < bt:
        area = (r - l) * (bt - t)
        if best is None or area < best[0]:
          best = (area, n, w.get('window_type'))
  return best


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('run_dir')
  ap.add_argument('--server-calls', default='')
  ap.add_argument('--probe-check', action='store_true',
                  help='ground truth: match each saved screenshot to a checks/a11y_probe screen '
                       'and require the saved forest to equal the probe forest of THAT screen')
  a = ap.parse_args()
  runner = os.path.join(a.run_dir, 'runner')
  steps = jl(os.path.join(runner, 'steps.jsonl'))
  srv_path = a.server_calls or os.path.join(a.run_dir, 'server', 'calls.jsonl')
  srv = jl(srv_path) if os.path.exists(srv_path) else []
  # NOTE: a call_id may repeat in the FAKE server log after a resume (fresh fake backend);
  # keep all and disambiguate by task/step/role.
  srv_by_id = collections.defaultdict(list)
  for c in srv:
    srv_by_id[c.get('call_id')].append(c)

  probe = {}
  if a.probe_check:
    pd = os.path.join(J, 'checks', 'a11y_probe')
    forests = {}
    for l in open(os.path.join(pd, 'forests.jsonl'), encoding='utf-8'):
      r = json.loads(l); forests[r['state_id']] = r['forest']
    for fn in os.listdir(os.path.join(pd, 'screens')):
      sid = fn[:-4]
      if sid in forests:
        px = np.array(Image.open(os.path.join(pd, 'screens', fn)).convert('RGB'))
        probe.setdefault(hashlib.sha256(px.tobytes()).hexdigest(), []).append((sid, forests[sid]))
    print(f'probe ground truth: {len(probe)} distinct screens')

  latest = {}
  for s in steps:
    k = (s['task'], s['instance']); latest[k] = max(latest.get(k, 0), s['attempt'])
  stats = collections.Counter()
  problems = []
  rows = []
  for s in steps:
    if s['attempt'] != latest[(s['task'], s['instance'])]:
      stats['steps_of_older_attempts_skipped'] += 1
      continue
    stats['steps'] += 1
    tag = f"{s['task']}#{s['step']}"
    op = s.get('operator') or {}
    ex = s.get('executed')
    dev = s.get('device_action')
    # ---- every state: tree file <-> screen file <-> steps.jsonl consistent
    for kind, st in s['states'].items():
      stats['states'] += 1
      tree = json.load(gzip.open(os.path.join(runner, st['tree']), 'rt', encoding='utf-8'))
      if (tree['task'], tree['step'], tree['kind']) != (s['task'], s['step'], kind):
        problems.append(f'{tag}/{kind}: tree header mismatch')
      if st.get('screen'):
        px = np.array(Image.open(os.path.join(runner, st['screen'])).convert('RGB'))
        sha = hashlib.sha256(px.tobytes()).hexdigest()
        if not (sha == tree['pixels_sha256'] == st['pixels_sha256']):
          problems.append(f'{tag}/{kind}: pixels sha mismatch between png / tree / steps')
        if px.shape != (2400, 1080, 3):
          problems.append(f'{tag}/{kind}: shape {px.shape}')
        if probe:
          if sha not in probe:
            problems.append(f'{tag}/{kind}: screenshot is not one of the probe screens')
          elif not any(f == tree['forest'] for _, f in probe[sha]):
            problems.append(f'{tag}/{kind}: forest is NOT the one of screen {[x[0] for x in probe[sha]]}')
          else:
            stats['state_forest_matches_ground_truth_of_its_screenshot'] += 1
    # ---- calls: each ok call joins to exactly one server line with same task/step/role
    for c in s['calls']:
      stats['calls'] += 1
      if not c.get('ok'):
        stats['calls_failed'] += 1
        continue
      cand = [x for x in srv_by_id.get(c.get('call_id'), [])
              if (x.get('task'), x.get('step'), x.get('role'), x.get('call_index')) ==
              (s['task'], s['step'], c['role'], c['call_index'])]
      if len(cand) != 1:
        problems.append(f"{tag}: call {c.get('call_id')} joins {len(cand)} server lines")
        continue
      stats['calls_joined_to_server'] += 1
      x = cand[0]
      if x.get('image_sha256') != c.get('image_sha256'):
        problems.append(f"{tag}: image sha differs runner/server for {c['call_id']}")
      if x.get('output_text') != c.get('output'):
        problems.append(f"{tag}: output text differs runner/server for {c['call_id']}")
      for f in ('vision_tokens', 'text_tokens', 'completion_tokens', 'prefill_s', 'decode_s'):
        if x.get(f) is None:
          problems.append(f"{tag}: server line lacks {f}")
      # image the role saw == resize of the recorded before/after screenshot
      want = None
      if c['role'] in ('manager', 'operator'):
        want = [sent_sha(os.path.join(runner, s['states']['before']['screen']))]
      elif c['role'] == 'reflector':
        want = [sent_sha(os.path.join(runner, s['states']['before']['screen'])),
                sent_sha(os.path.join(runner, s['states']['after']['screen']))]
      elif c['role'] == 'notetaker':
        want = [sent_sha(os.path.join(runner, s['states']['after']['screen']))]
      if want is not None:
        if want == c.get('image_sha256'):
          stats['call_images_equal_recorded_screens'] += 1
        else:
          problems.append(f"{tag}: {c['role']} image is not the recorded before/after screenshot")
    # ---- operator step
    if not op.get('called'):
      stats['steps_without_operator'] += 1
      rows.append((tag, 'no-operator', 'finished_by_planner=%s result=%s' % (s.get('finished_by_planner'), s['result'])))
      continue
    raw = op.get('raw')
    # verbatim: raw equals server output_text of the operator call (checked above); the parsed
    # description must be a whitespace-normalised substring of raw
    if op.get('description') and ' '.join(op['description'].split()) not in ' '.join(raw.split()):
      problems.append(f'{tag}: description not found in raw output')
    at = op.get('action_type')
    stats[f'operator_action:{at}'] += 1
    if ex is None:
      rows.append((tag, at, f"NOT EXECUTED (well_formed={op.get('well_formed')} convert_error={op.get('convert_error')}) result={s['result']}"))
      stats['operator_not_executed'] += 1
      continue
    if at in ('click', 'long_press'):
      cx, cy = op['coordinate_1000']
      px_, py_ = int(cx / 1000 * 1080), int(cy / 1000 * 2400)
      if (px_, py_) != (dev['x'], dev['y']) or (px_, py_) != (ex['action']['x'], ex['action']['y']):
        problems.append(f'{tag}: pixel coordinate mismatch {(px_, py_)} vs device {dev}')
      tree = json.load(gzip.open(os.path.join(runner, s['states']['before']['tree']), 'rt', encoding='utf-8'))
      forest = tree['forest']
      cands = cff.extract_candidates(forest, (1080, 2400), drop_ime=False, drop_system_bars=False)
      inside = [c for c in cands if c['bbox'][0] <= px_ < c['bbox'][2] and c['bbox'][1] <= py_ < c['bbox'][3]]
      inside.sort(key=lambda c: (c['bbox'][2] - c['bbox'][0]) * (c['bbox'][3] - c['bbox'][1]))
      node = smallest_node_at(forest, px_, py_)
      stats['click_steps'] += 1
      if inside:
        stats['click_steps_with_candidate_under_point'] += 1
      if node:
        stats['click_steps_with_any_node_under_point'] += 1
      in_screen = 0 <= px_ < 1080 and 0 <= py_ < 2400
      if not in_screen:
        stats['click_points_outside_screen'] += 1
      rows.append((tag, at, f"coord1000={op['coordinate_1000']} -> px=({px_},{py_}) in_screen={in_screen} | "
                   f"candidate={inside[0]['label']!r} {inside[0]['bbox']}" if inside else
                   f"coord1000={op['coordinate_1000']} -> px=({px_},{py_}) in_screen={in_screen} | no candidate; "
                   f"smallest node={(node[1].get('class_name'), node[1].get('text') or node[1].get('content_description'), node[1].get('bounds_in_screen')) if node else None}"
                   ) + (f" | desc={op.get('description')!r}",))
    elif at == 'type':
      tree = json.load(gzip.open(os.path.join(runner, s['states']['before']['tree']), 'rt', encoding='utf-8'))
      foc = [n for w in tree['forest'].get('windows', []) for n in w.get('tree', {}).get('nodes', []) if n.get('is_focused')]
      stats['type_steps'] += 1
      stats['type_steps_with_focused_node_in_before_tree'] += bool(foc)
      rows.append((tag, at, f"text={op.get('text')!r} (no coordinate in the action) focused nodes in before tree: {len(foc)} | desc={op.get('description')!r}"))
    else:
      rows.append((tag, at, f"device_action={ {k: v for k, v in dev.items() if v is not None} } states={list(s['states'])} done={s['result'].get('done')}"))
  for r in rows:
    print(' ', *r)
  print('\nSTATS'); [print(f'  {k}: {v}') for k, v in sorted(stats.items())]
  print(f'\nPROBLEMS: {len(problems)}'); [print('  ', p) for p in problems]
  return 1 if problems else 0


if __name__ == '__main__':
  sys.exit(main())
