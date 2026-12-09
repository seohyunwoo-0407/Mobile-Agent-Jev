#!/usr/bin/env python
"""S0 device smoke test: offline checks of one run dir (runner records + server log).

Runs in the android_world env (needs numpy, PIL, qwen_vl_utils).  Reads only; writes one JSON
report (--out).  Checks:
  A  task results (episodes.jsonl end lines)
  B  per-role call counts and token counts; comparison with the 2026-10-10 baseline log for the
     same task / step / role (user-text tokens, image tokens, prompt text, output text)
  C  Operator click / long_press coordinates against the recorded trees (before and exec State)
  D  join steps.jsonl <-> server calls.jsonl <-> runner calls.jsonl, jev_meta consistency
  E  runner screens vs the images the server received (decoded pixels; upstream client resize)
  F  timing and disk per step
"""
import argparse
import collections
import gzip
import hashlib
import io
import json
import os
import statistics
import sys

import numpy as np
from PIL import Image

J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J + '/checks/a11y_probe')
sys.path.insert(0, J + '/checks/dense_server')
import candidates_from_forest as cff  # noqa: E402
import old_log  # noqa: E402

TEMPLATE_TOKENS = {1: 10, 2: 12}   # chat-template tokens on top of the user text (server report)
SCREEN = (1080, 2400)


def jl(path):
  if not os.path.exists(path):
    return []
  with open(path) as f:
    return [json.loads(l) for l in f if l.strip()]


def mean(xs):
  xs = [x for x in xs if x is not None]
  return round(statistics.mean(xs), 4) if xs else None


def stats(xs):
  xs = [x for x in xs if x is not None]
  if not xs:
    return None
  return {'n': len(xs), 'mean': round(statistics.mean(xs), 4), 'min': round(min(xs), 4),
          'max': round(max(xs), 4), 'sum': round(sum(xs), 4)}


def load_tree(run_dir, rel):
  with gzip.open(os.path.join(run_dir, 'runner', rel)) as f:
    return json.load(f)


def nodes_containing(forest, x, y):
  """All visible nodes of all windows whose bounds contain (x, y): (window_type, node)."""
  out = []
  for w in forest.get('windows', []):
    for n in w.get('tree', {}).get('nodes', []):
      if not n.get('is_visible_to_user'):
        continue
      l, t, r, b = cff._bbox(n.get('bounds_in_screen'))
      if l <= x < r and t <= y < b:
        out.append((cff._wtype(w), n))
  return out


def hit_test(forest, x, y):
  cands = cff.extract_candidates(forest, SCREEN)
  inside = []
  for c in cands:
    l, t, r, b = c['bbox'] if 'bbox' in c else c['box']
    if l <= x < r and t <= y < b:
      inside.append(c)
  nodes = nodes_containing(forest, x, y)
  clickable_nodes = [n for _, n in nodes if n.get('is_clickable') or n.get('is_long_clickable')]
  if inside:
    cls = 'candidate'
  elif clickable_nodes:
    cls = 'clickable_node_not_candidate'
  elif nodes:
    cls = 'node'
  else:
    cls = 'nowhere'
  # smallest containing candidate = the most specific target
  def area(c):
    l, t, r, b = c['bbox'] if 'bbox' in c else c['box']
    return (r - l) * (b - t)
  best = min(inside, key=area) if inside else None
  deepest = min((n for _, n in nodes), key=lambda n: (lambda b: (b[2] - b[0]) * (b[3] - b[1]))(
      cff._bbox(n.get('bounds_in_screen'))), default=None)
  return {
      'class': cls, 'n_candidates': len(cands), 'n_candidates_containing': len(inside),
      'n_nodes_containing': len(nodes),
      'best_candidate': None if best is None else {
          k: best.get(k) for k in ('label', 'label_source', 'bbox', 'box', 'class_name', 'unique_id',
                                   'center', 'window_type') if k in best},
      'deepest_node': None if deepest is None else {
          'text': deepest.get('text'), 'content_description': deepest.get('content_description'),
          'class_name': deepest.get('class_name'), 'bounds': cff._bbox(deepest.get('bounds_in_screen')),
          'is_clickable': deepest.get('is_clickable', False),
          'view_id': deepest.get('view_id_resource_name')},
  }


def client_resize(img):
  """Exactly what UP infer_ma3.image_to_base64 does after Image.open."""
  from qwen_vl_utils import smart_resize
  h, w = smart_resize(img.height, img.width, factor=28, min_pixels=3136, max_pixels=10035200)
  return img.resize((w, h))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('run_dir')
  ap.add_argument('--out', required=True)
  a = ap.parse_args()
  run = os.path.abspath(a.run_dir)
  R = {}

  steps = jl(f'{run}/runner/steps.jsonl')
  eps = jl(f'{run}/runner/episodes.jsonl')
  scalls = jl(f'{run}/server/calls.jsonl')
  rcalls = jl(f'{run}/runner/calls.jsonl')
  sc_by_id = {c['call_id']: c for c in scalls}

  # ---------------- A results
  R['A_results'] = [{k: e.get(k) for k in ('task', 'is_successful', 'episode_length', 'run_time',
                                             'errored', 'error_cause')}
                    for e in eps if e.get('event') == 'end']

  # ---------------- B calls / tokens
  by_role = collections.defaultdict(list)
  for c in scalls:
    by_role[c.get('role')].append(c)
  B = {'n_server_calls': len(scalls), 'per_role': {}}
  for role, cs in sorted(by_role.items()):
    v_per_img = sorted({c['vision_tokens'] / max(1, c['n_images']) for c in cs})
    user_txt = [c['text_tokens'] - TEMPLATE_TOKENS.get(c['n_images'], 0) for c in cs]
    B['per_role'][role] = {
        'calls': len(cs), 'errors': sum(1 for c in cs if c.get('error')),
        'n_images': sorted({c['n_images'] for c in cs}),
        'vision_tokens_per_image': v_per_img,
        'image_received_size': sorted({tuple(s) for c in cs for s in c['image_received_size']}),
        'image_processed_size': sorted({tuple(s) for c in cs for s in c['image_processed_size']}),
        'text_tokens_server': stats([c['text_tokens'] for c in cs]),
        'user_text_tokens(text_tokens-template)': stats(user_txt),
        'completion_tokens': stats([c['completion_tokens'] for c in cs]),
        'prefill_s': stats([c['prefill_s'] for c in cs]),
        'decode_s': stats([c['decode_s'] for c in cs]),
        'prefill_s_excl_first_call': stats([c['prefill_s'] for c in cs if c['seq'] != 1]),
        'decode_ms_per_token': stats([1000 * c['decode_s'] / max(1, c['completion_tokens'] - 1)
                                      for c in cs if c['completion_tokens'] > 1]),
        'preprocess_s': stats([c['preprocess_s'] for c in cs]),
        'total_s': stats([c['total_s'] for c in cs]),
        'finish_reason': dict(collections.Counter(c['finish_reason'] for c in cs)),
        'client_retry_count': dict(collections.Counter(str(c.get('client_retry_count')) for c in cs)),
    }
  R['B_calls'] = B

  # old baseline log, same tasks: last episode of each task
  old_calls = old_log.parse()
  old_eps = {}
  for ep in old_log.episodes(old_calls):
    old_eps[ep[0]['task']] = old_log.annotate_steps(ep)
  cmp_rows = []
  for c in scalls:
    ep = old_eps.get(c['task'])
    row = {'call_id': c['call_id'], 'task': c['task'], 'step': c['step'], 'role': c['role']}
    if ep is None:
      row['old'] = 'task not in old log'
      cmp_rows.append(row)
      continue
    olds = [o for o in ep if o['role'] == c['role'] and o['step_idx'] == c['step']]
    if not olds:
      row['old'] = 'no old call at this step/role'
      cmp_rows.append(row)
      continue
    o = olds[-1]
    req = json.load(open(f"{run}/server/{c['request_file']}"))
    texts = [it['text'] for m in req['messages'] for it in m['content'] if it.get('type') == 'text']
    new_text = ''.join(texts)
    row.update({
        'user_text_tokens_new': c['text_tokens'] - TEMPLATE_TOKENS.get(c['n_images'], 0),
        'user_text_tokens_old': o['user_txt_tokens'],
        'image_tokens_new': c['vision_tokens'], 'image_tokens_old': o['image_tokens'],
        'prompt_tokens_new': c['prompt_tokens'], 'prompt_tokens_old': o['total_in'],
        'prompt_text_identical': (o.get('text') == new_text) if o.get('text') is not None else None,
        'output_identical': o['output'] == c['output_text'],
        'out_tokens_new': c['completion_tokens'], 'out_tokens_old': o['out_tokens'],
    })
    cmp_rows.append(row)
  R['B_old_compare_rows'] = cmp_rows
  comp = [r for r in cmp_rows if 'output_identical' in r]
  R['B_old_compare'] = {
      'compared': len(comp),
      'prompt_text_identical': sum(1 for r in comp if r['prompt_text_identical']),
      'output_identical': sum(1 for r in comp if r['output_identical']),
      'image_tokens_equal': sum(1 for r in comp if r['image_tokens_new'] == r['image_tokens_old']),
      'user_text_tokens_equal': sum(1 for r in comp if r['user_text_tokens_new'] == r['user_text_tokens_old']),
      'first_output_difference': next(({k: r[k] for k in ('call_id', 'task', 'step', 'role')}
                                       for r in comp if not r['output_identical']), None),
      'old_steps_per_task': {t: max(o['step_idx'] for o in ep) + 1 for t, ep in old_eps.items()
                             if t in {s['task'] for s in steps}},
  }

  # ---------------- C hit test
  hits = []
  for s in steps:
    da = s.get('device_action') or {}
    if da.get('action_type') not in ('click', 'long_press'):
      continue
    x, y = da['x'], da['y']
    row = {'task': s['task'], 'step': s['step'], 'action': s['operator'].get('action_str'),
           'description': s['operator'].get('description'), 'x': x, 'y': y,
           'coordinate_1000': s['operator'].get('coordinate_1000'),
           'inside_screen': 0 <= x < SCREEN[0] and 0 <= y < SCREEN[1]}
    for kind in ('before', 'exec'):
      st = s['states'].get(kind) or {}
      if not st.get('tree'):
        row[kind] = 'no tree'
        continue
      tr = load_tree(run, st['tree'])
      row[kind] = hit_test(tr['forest'], x, y)
      # ui_elements (what upstream builds) as a second view
      ue = [u for u in tr['ui_elements'] if u.get('bbox_pixels') and
            u['bbox_pixels']['x_min'] <= x < u['bbox_pixels']['x_max'] and
            u['bbox_pixels']['y_min'] <= y < u['bbox_pixels']['y_max']]
      row[kind]['n_ui_elements_containing'] = len(ue)
      row[kind]['n_clickable_ui_elements_containing'] = sum(1 for u in ue if u.get('is_clickable'))
    # did before and exec trees agree?
    if isinstance(row.get('before'), dict) and isinstance(row.get('exec'), dict):
      row['before_exec_tree_same'] = (load_tree(run, s['states']['before']['tree'])['forest_pb_b64'] ==
                                      load_tree(run, s['states']['exec']['tree'])['forest_pb_b64'])
    hits.append(row)
  R['C_hits'] = hits
  def cnt(kind):
    return dict(collections.Counter(h[kind]['class'] for h in hits if isinstance(h.get(kind), dict)))
  R['C_hit_summary'] = {'n_click_like': len(hits),
                        'inside_screen': sum(1 for h in hits if h['inside_screen']),
                        'before_tree': cnt('before'), 'exec_tree': cnt('exec')}

  # ---------------- D joins
  D = {'steps': len(steps), 'step_call_ids': 0, 'found_in_server': 0, 'meta_mismatch': [],
       'server_calls_unreferenced': [], 'runner_calls': len(rcalls)}
  referenced = set()
  for s in steps:
    for c in s['calls']:
      D['step_call_ids'] += 1
      cid = c.get('call_id')
      sc = sc_by_id.get(cid)
      if sc is None:
        continue
      D['found_in_server'] += 1
      referenced.add(cid)
      exp = {'task': s['task'], 'step': s['step'], 'role': c['role'], 'call_index': c['call_index'],
             'run': s['run']}
      got = {k: sc.get(k) for k in exp}
      if exp != got:
        D['meta_mismatch'].append({'call_id': cid, 'expected': exp, 'server': got})
      for k_r, k_s in (('output', 'output_text'),):
        if c.get(k_r) != sc.get(k_s):
          D['meta_mismatch'].append({'call_id': cid, 'field': 'output differs'})
      if c.get('image_sha256') != sc.get('image_sha256'):
        D['meta_mismatch'].append({'call_id': cid, 'field': 'image_sha256 differs',
                                   'runner': c.get('image_sha256'), 'server': sc.get('image_sha256')})
      if (c.get('usage') or {}).get('prompt_tokens') != sc.get('prompt_tokens'):
        D['meta_mismatch'].append({'call_id': cid, 'field': 'prompt_tokens differs'})
  D['server_calls_unreferenced'] = [c['call_id'] for c in scalls if c['call_id'] not in referenced]
  D['runner_calls_ok'] = sum(1 for c in rcalls if c.get('ok'))
  R['D_join'] = D

  # ---------------- E screens vs server images
  E = []
  for s in steps:
    for c in s['calls']:
      sc = sc_by_id.get(c.get('call_id'))
      if sc is None:
        continue
      kinds = {'manager': ['before'], 'operator': ['before'], 'reflector': ['before', 'after'],
               'notetaker': ['after']}[c['role']]
      for kind, sha in zip(kinds, sc['image_sha256']):
        st = s['states'].get(kind) or {}
        rel = st.get('screen')
        row = {'call_id': sc['call_id'], 'role': c['role'], 'kind': kind, 'screen': rel}
        if not rel:
          row['result'] = 'no runner screen'
          E.append(row)
          continue
        raw = Image.open(os.path.join(run, 'runner', rel))
        raw.load()
        raw_arr = np.asarray(raw.convert('RGB'))
        row['raw_pixels_sha256_match_record'] = (
            hashlib.sha256(np.ascontiguousarray(np.asarray(raw)).tobytes()).hexdigest() ==
            st.get('pixels_sha256'))
        srv_path = os.path.join(run, 'server', 'images', sha + '.png')
        srv_bytes = open(srv_path, 'rb').read()
        srv = Image.open(io.BytesIO(srv_bytes))
        srv_arr = np.asarray(srv.convert('RGB'))
        rs = client_resize(raw)
        rs_arr = np.asarray(rs.convert('RGB'))
        buf = io.BytesIO()
        rs.save(buf, format='PNG')
        row.update({
            'raw_size': raw.size, 'server_size': srv.size, 'resized_size': rs.size,
            'resized_pixels_equal': rs_arr.shape == srv_arr.shape and bool((rs_arr == srv_arr).all()),
            'resized_png_bytes_equal': buf.getvalue() == srv_bytes,
            'max_abs_diff': int(np.abs(rs_arr.astype(int) - srv_arr.astype(int)).max())
                            if rs_arr.shape == srv_arr.shape else None,
        })
        E.append(row)
  R['E_screens'] = {
      'n_image_refs': len(E),
      'resized_pixels_equal': sum(1 for r in E if r.get('resized_pixels_equal')),
      'resized_png_bytes_equal': sum(1 for r in E if r.get('resized_png_bytes_equal')),
      'raw_pixels_sha256_match_record': sum(1 for r in E if r.get('raw_pixels_sha256_match_record')),
      'sizes': sorted({(tuple(r.get('raw_size') or ()), tuple(r.get('server_size') or ())) for r in E}),
      'not_equal': [r for r in E if not r.get('resized_pixels_equal')],
  }

  # ---------------- F timing / disk
  per_step = []
  for s in steps:
    model_s = sum(c.get('latency_s') or 0 for c in s['calls'])
    srv_s = sum((sc_by_id.get(c.get('call_id')) or {}).get('total_s') or 0 for c in s['calls'])
    fetch_s = sum((s['states'].get(k) or {}).get('fetch_s') or 0 for k in ('before', 'exec', 'after'))
    exe_s = (s.get('executed') or {}).get('duration_s') or 0
    per_step.append({'task': s['task'], 'step': s['step'], 'wall_s': s['duration_s'],
                     'client_model_s': round(model_s, 3), 'server_total_s': round(srv_s, 3),
                     'state_fetch_s': round(fetch_s, 3), 'execute_s': round(exe_s, 3),
                     'other_s': round(s['duration_s'] - model_s - fetch_s - exe_s, 3),
                     'record_overhead_s': s.get('record_overhead_s'), 'n_calls': len(s['calls'])})
  R['F_per_step'] = per_step
  R['F_step_stats'] = {k: stats([p[k] for p in per_step]) for k in
                       ('wall_s', 'client_model_s', 'server_total_s', 'state_fetch_s', 'execute_s',
                        'other_s', 'record_overhead_s')}
  ends = {e['task']: e for e in eps if e.get('event') == 'end'}
  begins = {e['task']: e for e in eps if e.get('event') == 'begin'}
  R['F_task'] = []
  for t, e in ends.items():
    st = [p for p in per_step if p['task'] == t]
    R['F_task'].append({'task': t, 'run_time_s': e.get('run_time'),
                        'episode_wall_s(begin->end, incl. init/teardown)':
                            round(e['t_end'] - begins[t]['t_start'], 2),
                        'sum_step_wall_s': round(sum(p['wall_s'] for p in st), 2),
                        'n_steps': len(st)})

  def du(p):
    tot = 0
    for root, _, files in os.walk(p):
      for f in files:
        tot += os.path.getsize(os.path.join(root, f))
    return tot
  disk = {'server': du(f'{run}/server'), 'server_images': du(f'{run}/server/images'),
          'server_requests': du(f'{run}/server/requests'),
          'server_calls_jsonl': os.path.getsize(f'{run}/server/calls.jsonl'),
          'runner': du(f'{run}/runner'), 'runner_screens': du(f'{run}/runner/screens'),
          'runner_trees': du(f'{run}/runner/trees'), 'runner_traj': du(f'{run}/runner/traj'),
          'runner_steps_jsonl': os.path.getsize(f'{run}/runner/steps.jsonl'),
          'runner_calls_jsonl': os.path.getsize(f'{run}/runner/calls.jsonl'),
          'runtime': du(f'{run}/runtime')}
  n = max(1, len(steps))
  disk['per_step'] = {k: int(v / n) for k, v in disk.items()}
  R['F_disk_bytes'] = disk

  with open(a.out, 'w') as f:
    json.dump(R, f, indent=1, default=str)
  # console digest
  print(json.dumps({k: R[k] for k in ('A_results', 'B_old_compare', 'C_hit_summary', 'D_join',
                                       'F_step_stats', 'F_task')}, indent=1, default=str))
  print('E', json.dumps({k: v for k, v in R['E_screens'].items() if k != 'not_equal'}, default=str),
        'not_equal:', len(R['E_screens']['not_equal']))


if __name__ == '__main__':
  main()
