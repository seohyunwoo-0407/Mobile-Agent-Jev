"""S1 metrics (contract ab-contract-v4, section 7.5). Pure: stdlib + numpy.

Input: decision rows (decisions.jsonl, format jev.s1.decision.v1, one per EvalItem; q1/q2 are
BDecision dicts or None when no call was made). Output: one JSON-ready dict.

Calibration helpers (ECE, NLL temperature fit, 2-fold cross-fit) are a reimplementation of
so1/calibration.py from third_party/open-alternative-jev (Apache-2.0, "so1"); the tests check
equality against that file.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

Q1_NAMES = ["click", "long_press", "type", "swipe_up", "swipe_down", "swipe_left", "swipe_right",
            "back", "home", "open_app", "answer", "wait"]   # == core.actions.Q1_NAMES (checked in tests)
Q2_TYPES = ("click", "long_press", "type")
CONF_THRESHOLDS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
N_BINS_DEFAULT = (1, 5), (6, 10), (11, 26), (27, 52), (53, 10 ** 9)
TEMP_GRID = [x / 20 for x in range(4, 81)]                 # 0.2 .. 4.0 step 0.05 (so1 grid)


# ----------------------------------------------------------------------------- calibration
def softmax_t(scores, temperature=1.0):
  m = max(scores)
  e = [math.exp((s - m) / temperature) for s in scores]
  z = sum(e)
  return [v / z for v in e]


def scale_probs(p, temperature):
  """Temperature scaling of a probability vector: softmax(log p / T) (so1 _scale)."""
  return softmax_t([math.log(max(v, 1e-30)) for v in p], temperature)


def nll(probs, correct):
  return -sum(math.log(max(p[y], 1e-30)) for p, y in zip(probs, correct)) / len(correct)


def ece_from_probs(probs, correct, bins=10):
  """so1-compatible ECE: confidence = max(p), hit = argmax(p) == y."""
  conf = [max(p) for p in probs]
  hit = [max(range(len(p)), key=p.__getitem__) == y for p, y in zip(probs, correct)]
  return ece(conf, hit, bins)


def ece(conf, hit, bins=10):
  """Expected calibration error with equal-width bins, bin = min(int(c * bins), bins - 1)."""
  n = len(conf)
  if n == 0:
    return None
  total = 0.0
  for b in range(bins):
    ix = [i for i, c in enumerate(conf) if min(int(c * bins), bins - 1) == b]
    if ix:
      total += len(ix) / n * abs(sum(conf[i] for i in ix) / len(ix) - sum(hit[i] for i in ix) / len(ix))
  return total


def reliability(conf, hit, bins=10):
  out = []
  for b in range(bins):
    ix = [i for i, c in enumerate(conf) if min(int(c * bins), bins - 1) == b]
    out.append({'bin': [b / bins, (b + 1) / bins], 'n': len(ix),
                'mean_conf': _r(sum(conf[i] for i in ix) / len(ix)) if ix else None,
                'accuracy': _r(sum(hit[i] for i in ix) / len(ix)) if ix else None})
  return out


def fit_temperature(probs, correct, grid=None):
  grid = list(grid) if grid is not None else TEMP_GRID
  return min(grid, key=lambda t: nll([scale_probs(p, t) for p in probs], correct))


def cross_fit_temperature(probs, correct, folds=2, grid=None):
  """Scale each example with T fitted on the other folds (fold = index % folds). (scaled, Ts)."""
  n = len(correct)
  scaled = [None] * n
  temps = []
  for k in range(folds):
    ev = [i for i in range(n) if i % folds == k]
    fit = [i for i in range(n) if i % folds != k]
    t = fit_temperature([probs[i] for i in fit], [correct[i] for i in fit], grid)
    temps.append(t)
    for i in ev:
      scaled[i] = scale_probs(probs[i], t)
  return scaled, temps


# ----------------------------------------------------------------------------- utilities
def _r(x, n=6):
  if x is None:
    return None
  if isinstance(x, float) and not math.isfinite(x):
    return None
  return round(float(x), n)


def _mean(v):
  return (sum(v) / len(v)) if v else None


def bootstrap_ci(values, clusters, n_boot=1000, seed=0, alpha=0.05):
  """Cluster bootstrap CI of the mean of `values` (0/1 or floats), resampling clusters."""
  vals = np.asarray(values, dtype=float)
  if len(vals) == 0 or n_boot <= 0:
    return None
  keys = sorted(set(clusters))
  idx = {k: i for i, k in enumerate(keys)}
  cl = np.array([idx[c] for c in clusters])
  sums = np.bincount(cl, weights=vals, minlength=len(keys))
  cnts = np.bincount(cl, minlength=len(keys)).astype(float)
  rng = np.random.default_rng(seed)
  draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
  s = sums[draws].sum(axis=1)
  c = cnts[draws].sum(axis=1)
  means = s / np.maximum(c, 1)
  lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
  return [_r(lo), _r(hi)]


def acc_stat(flags, clusters, n_boot, seed):
  flags = [bool(f) for f in flags]
  n = len(flags)
  return {'n': n, 'correct': sum(flags), 'acc': _r(sum(flags) / n) if n else None,
          'ci95': bootstrap_ci([float(f) for f in flags], clusters, n_boot, seed) if n else None}


def _cluster(r):
  return f"{r.get('source')}:{r.get('run', '')}/{r.get('episode_dir')}"


def _nbin(n):
  for lo, hi in N_BINS_DEFAULT:
    if lo <= n <= hi:
      return f'{lo}-{hi}' if hi < 10 ** 9 else f'{lo}+'
  return '0'


def _q2_gt_option(r):
  """Index of the strict GT candidate inside the Q2 options (None if absent)."""
  q2 = r.get('q2')
  uid = r.get('gt_q2_uid')
  if not q2 or uid is None or not q2.get('option_uids'):
    return None
  try:
    return q2['option_uids'].index(uid)
  except ValueError:
    return None


def _q1_gt_option(r):
  try:
    return Q1_NAMES.index(r.get('gt_q1'))
  except ValueError:
    return None


# ----------------------------------------------------------------------------- subsets
def headline(r) -> bool:
  q = r.get('gt_quality') or {}
  return q.get('reflector_outcome') == 'A' or (bool(q.get('answer_step')) and q.get('episode_success') is True)


SUBSETS = {
    'headline': headline,
    'all': lambda r: True,
    'episode_success': lambda r: (r.get('gt_quality') or {}).get('episode_success') is True,
    'episode_failure': lambda r: (r.get('gt_quality') or {}).get('episode_success') is False,
}


# ----------------------------------------------------------------------------- blocks
def q1_rows(rows):
  return [r for r in rows if r.get('gt_q1_status') == 'ok' and r.get('q1')]


def q2_rows(rows):
  return [r for r in rows if r.get('gt_q2_status') == 'ok' and r.get('q2')
          and r['q2'].get('choice_index', -1) is not None]


def _by(rows, keyf, flagf, n_boot, seed):
  groups: dict = {}
  for r in rows:
    groups.setdefault(str(keyf(r)), []).append(r)
  return {k: acc_stat([flagf(r) for r in v], [_cluster(r) for r in v], n_boot, seed)
          for k, v in sorted(groups.items())}


def q1_block(rows, n_boot, seed):
  rs = q1_rows(rows)
  cl = [_cluster(r) for r in rs]
  conf = [[0] * 12 for _ in range(12)]
  for r in rs:
    g = _q1_gt_option(r)
    p = Q1_NAMES.index(r['q1_pred']) if r.get('q1_pred') in Q1_NAMES else None
    if g is not None and p is not None:
      conf[g][p] += 1
  return {
      'raw': acc_stat([r['q1_correct'] for r in rs], cl, n_boot, seed),
      'masked': acc_stat([r['q1_correct_masked'] for r in rs], cl, n_boot, seed),
      'by_gt_type_raw': _by(rs, lambda r: r['gt_q1'], lambda r: r['q1_correct'], n_boot, seed),
      'by_gt_type_masked': _by(rs, lambda r: r['gt_q1'], lambda r: r['q1_correct_masked'], n_boot, seed),
      'confusion_raw': {'labels': Q1_NAMES, 'rows_gt_cols_pred': conf},
  }


def q2_decided(r) -> bool:
  """The model chose among >= 2 options (no single_option / no_options skip). v4: with the none
  option offered, a single candidate is a 2-way decision (candidate vs none)."""
  d = r.get('q2') or {}
  n = (d.get('n_options') or 0) + (1 if d.get('none_offered') else 0)
  return not d.get('skipped_reason') and n >= 2


def none_block(rs, n_boot, seed):
  """v4: how often B chose 'none of the elements above matches' (GT is never none) and the strict
  accuracy of the best candidate ignoring the none option."""
  off = [r for r in rs if (r.get('q2') or {}).get('none_offered')]
  ch = [r for r in off if (r.get('q2') or {}).get('chose_none')]
  ign = [r for r in rs if r.get('q2_correct_strict_ignoring_none') is not None]
  probs = [float(r['q2']['none_prob']) for r in off if r['q2'].get('none_prob') is not None]
  return {'n_offered': len(off), 'n_chose_none': len(ch), 'share_chose_none': _r(len(ch) / len(off)) if off else None,
          'none_prob_mean': _r(_mean(probs)) if probs else None,
          'none_prob_max': _r(max(probs)) if probs else None,
          'items_chose_none': [r.get('item_id') for r in ch][:50],
          'strict_ignoring_none': acc_stat([r['q2_correct_strict_ignoring_none'] for r in ign],
                                           [_cluster(r) for r in ign], n_boot, seed)}


def q2_block(rows, n_boot, seed):
  """strict / lenient (headline) = model-decided items only; single-option skips are correct by
  construction and are reported apart ('skipped', 'strict_incl_skipped')."""
  rs_all = q2_rows(rows)
  rs = [r for r in rs_all if q2_decided(r)]
  sk = [r for r in rs_all if not q2_decided(r)]
  strict_all = [r for r in rs_all if r.get('q2_correct_strict') is not None]
  strict = [r for r in rs if r.get('q2_correct_strict') is not None]
  pat = lambda r, k: (r.get('patterns') or {}).get(k)  # noqa: E731
  sf = lambda r: r['q2_correct_strict']  # noqa: E731
  return {
      'strict': acc_stat([sf(r) for r in strict], [_cluster(r) for r in strict], n_boot, seed),
      'lenient': acc_stat([r['q2_correct_lenient'] for r in rs], [_cluster(r) for r in rs], n_boot, seed),
      'strict_by': {
          'gt_type': _by(strict, lambda r: r['gt_q1'], sf, n_boot, seed),
          'top_package': _by(strict, lambda r: r.get('top_package'), sf, n_boot, seed),
          'n_candidates': _by(strict, lambda r: _nbin(r['q2']['n_options']), sf, n_boot, seed),
          'n_candidates_screen': _by(strict, lambda r: _nbin(r.get('n_candidates') or 0), sf, n_boot, seed),
          'keyboard': _by(strict, lambda r: pat(r, 'keyboard'), sf, n_boot, seed),
          'popup': _by(strict, lambda r: pat(r, 'popup'), sf, n_boot, seed),
          'gt_label_source': _by(strict, lambda r: pat(r, 'gt_label_source'), sf, n_boot, seed),
          'gt_label_duplicate': _by(strict, lambda r: pat(r, 'gt_label_duplicate'), sf, n_boot, seed),
          'grouped': _by(strict, lambda r: pat(r, 'grouped'), sf, n_boot, seed),
          'gt_q2_rule': _by(strict, lambda r: r.get('gt_q2_rule'), sf, n_boot, seed),
      },
      'lenient_by_rule': _by(rs, lambda r: r.get('gt_q2_rule'), lambda r: r['q2_correct_lenient'],
                             n_boot, seed),
      'skipped': {'n': len(sk),
                  'by_reason': dict(Counter((r['q2'] or {}).get('skipped_reason') for r in sk)),
                  'by_rule': dict(Counter(r.get('gt_q2_rule') for r in sk)),
                  'correct_strict': sum(1 for r in sk if r.get('q2_correct_strict'))},
      'strict_incl_skipped': acc_stat([sf(r) for r in strict_all], [_cluster(r) for r in strict_all],
                                      n_boot, seed),
      'none_option': none_block(rs, n_boot, seed),
  }


def joint_block(rows, n_boot, seed):
  out = []
  for r in q1_rows(rows):
    if r['gt_q1'] in Q2_TYPES:
      if r.get('q2_correct_strict') is None:
        continue
      out.append((r, bool(r['q1_correct']) and bool(r['q2_correct_strict'])))
    else:
      out.append((r, bool(r['q1_correct'])))
  outm = []
  for r in q1_rows(rows):
    if r['gt_q1'] in Q2_TYPES:
      if r.get('q2_correct_strict') is None:
        continue
      outm.append((r, bool(r['q1_correct_masked']) and bool(r['q2_correct_strict'])))
    else:
      outm.append((r, bool(r['q1_correct_masked'])))
  return {'raw': acc_stat([f for _, f in out], [_cluster(r) for r, _ in out], n_boot, seed),
          'masked': acc_stat([f for _, f in outm], [_cluster(r) for r, _ in outm], n_boot, seed)}


def upper_bounds(rows):
  cl = [r for r in rows if r.get('gt_q1') in ('click', 'long_press')]
  ty = [r for r in rows if r.get('gt_q1') == 'type']
  nc = sum(1 for r in cl if r.get('gt_q2_status') == 'no_candidate_contains')
  tu = sum(1 for r in ty if r.get('gt_q2_status') == 'type_unresolved')
  drop = Counter((r.get('gt_dropped_by') or {}).get('reason') for r in cl
                 if r.get('gt_q2_status') == 'no_candidate_contains')
  pts = [r for r in cl if r.get('gt_q2_status') in ('ok', 'no_candidate_contains')]
  return {
      'click_long_press': {'n': len(cl), 'no_candidate_contains': nc,
                           'share': _r(nc / len(cl)) if cl else None,
                           'no_point': sum(1 for r in cl if r.get('gt_q2_status') == 'no_point')},
      'type': {'n': len(ty), 'type_unresolved': tu, 'share': _r(tu / len(ty)) if ty else None,
               'by_rule': dict(Counter(r.get('gt_q2_rule') for r in ty if r.get('gt_q2_rule')))},
      'gt_point_in_dropped_candidate': {
          'n_points': len(pts),
          'n': sum(v for k, v in drop.items() if k is not None),
          'share': _r(sum(v for k, v in drop.items() if k is not None) / len(pts)) if pts else None,
          'by_reason': {str(k): v for k, v in drop.items()}},
      'gt_q2_status': dict(Counter(r.get('gt_q2_status') for r in rows)),
      'gt_q1_status': dict(Counter(r.get('gt_q1_status') for r in rows)),
  }


def swipe_block(rows):
  sw = [r for r in rows if (r.get('gt_q1') or '').startswith('swipe_') and r.get('swipe')]
  tested = [r for r in sw if r['swipe'].get('s0_start_in_region') is not None]
  outside = [r for r in tested if r['swipe']['s0_start_in_region'] is False]
  by = {}
  for r in sw:
    k = f"{r['gt_q1']}|{r['swipe'].get('rule')}|{r['swipe'].get('region_test')}"
    v = r['swipe'].get('s0_start_in_region')
    by.setdefault(k, Counter())[str(v)] += 1
  return {'n_swipe_items': len(sw), 'n_tested': len(tested), 'n_outside': len(outside),
          'share_outside': _r(len(outside) / len(tested)) if tested else None,
          'by_name_rule_region': {k: dict(v) for k, v in sorted(by.items())},
          'outside_items': [r['item_id'] for r in outside][:50]}


def _decision_hits(r, q):
  """(conf, hit, probs, gt_option) of the deciding call for calibration; None if n/a."""
  d = r.get(q.lower())
  if not d or d.get('skipped_reason'):
    return None
  if (d.get('choice_index', -1) is None or d.get('choice_index', -1) < 0) and not d.get('chose_none'):
    return None
  if q == 'Q1':
    hit = bool(r.get('q1_correct'))
    g = _q1_gt_option(r)
  else:
    if r.get('q2_correct_strict') is None:
      return None
    hit = bool(r['q2_correct_strict'])
    g = _q2_gt_option(r)
  probs = d.get('probs') if not d.get('grouped') else None
  if probs is not None and d.get('none_offered') and d.get('none_prob') is not None:
    probs = list(probs) + [d['none_prob']]      # v4: full distribution (none option last)
  return float(d['confidence']), hit, probs, g


def calibration_block(rows, q):
  rs = q1_rows(rows) if q == 'Q1' else q2_rows(rows)
  data = [x for x in (_decision_hits(r, q) for r in rs) if x is not None]
  conf = [x[0] for x in data]
  hit = [x[1] for x in data]
  out = {'n': len(data)}
  if not data:
    return out
  out['ece'] = _r(ece(conf, hit))
  out['brier'] = _r(_mean([(c - h) ** 2 for c, h in zip(conf, hit)]))
  out['mean_confidence'] = _r(_mean(conf))
  out['accuracy'] = _r(_mean([float(h) for h in hit]))
  out['bins'] = reliability(conf, hit)
  out['at_threshold'] = []
  for t in CONF_THRESHOLDS:
    sel = [h for c, h in zip(conf, hit) if c >= t]
    out['at_threshold'].append({'threshold': t, 'coverage': _r(len(sel) / len(hit)),
                                'n': len(sel), 'accuracy': _r(_mean([float(h) for h in sel]))})
  # temperature: single-pass decisions whose GT is among the options
  tp = [(x[2], x[3]) for x in data if x[2] is not None and x[3] is not None and len(x[2]) >= 2]
  if len(tp) >= 4:
    probs = [p for p, _ in tp]
    gts = [g for _, g in tp]
    scaled, temps = cross_fit_temperature(probs, gts, 2)
    out['temperature'] = {'n': len(tp), 'folds': 2, 'temperatures': temps,
                          'ece_before': _r(ece_from_probs(probs, gts)),
                          'ece_after': _r(ece_from_probs(scaled, gts)),
                          'nll_before': _r(nll(probs, gts)), 'nll_after': _r(nll(scaled, gts))}
  else:
    out['temperature'] = {'n': len(tp), 'skipped': 'fewer than 4 single-pass decisions'}
  return out


def order_block(rows, q):
  rs = q1_rows(rows) if q == 'Q1' else q2_rows(rows)
  agree = []
  acc_g, acc_r, acc_a = [], [], []
  skipped = Counter()
  for r in rs:
    d = r[q.lower()]
    rv = d.get('reversed')
    if not rv:
      skipped['not_requested' if not d.get('skipped_reason') else d['skipped_reason']] += 1
      continue
    if 'skipped' in rv or rv.get('choice_index') is None:
      skipped[str(rv.get('skipped'))] += 1
      continue
    agree.append(bool(rv.get('agree')))
    if q == 'Q1':
      g = _q1_gt_option(r)
    else:
      if r.get('q2_correct_strict') is None:
        continue
      g = _q2_gt_option(r)
    if g is None:
      continue
    p = list(d['probs'])
    pm = list(rv['probs_mapped'])
    if d.get('none_offered') and d.get('none_prob') is not None and rv.get('none_prob') is not None:
      p, pm = p + [d['none_prob']], pm + [rv['none_prob']]   # v4: none option last in both orders
    p = np.asarray(p, dtype=float)
    pm = np.asarray(pm, dtype=float)
    acc_g.append(int(d['choice_index']) == g)
    acc_r.append(int(rv['choice_index']) == g)
    acc_a.append(int(np.argmax((p + pm) / 2)) == g)
  out ={'n_reversed': len(agree), 'agreement': _r(_mean([float(a) for a in agree])),
         'skipped': dict(skipped),
         'accuracy_given': _r(_mean([float(a) for a in acc_g])),
         'accuracy_reversed': _r(_mean([float(a) for a in acc_r])),
         'accuracy_prob_avg': _r(_mean([float(a) for a in acc_a])), 'n_scored': len(acc_g)}
  return out


def position_bias_block(rows):
  """Q2: chosen vs GT relative position idx / (n - 1) (list is top-to-bottom, F4)."""
  ch, gt_, first_c, first_g = [], [], [], []
  n_none = 0
  for r in q2_rows(rows):
    d = r['q2']
    n = d.get('n_options') or 0
    if n < 2 or d.get('skipped_reason') or r.get('q2_correct_strict') is None:
      continue
    if d.get('chose_none'):       # v4: no position chosen
      n_none += 1
      continue
    g = _q2_gt_option(r)
    if g is None:
      continue
    c = int(d['choice_index'])
    ch.append(c / (n - 1))
    gt_.append(g / (n - 1))
    first_c.append(c == 0)
    first_g.append(g == 0)
  def hist(v):
    h = [0] * 10
    for x in v:
      h[min(int(x * 10), 9)] += 1
    return h
  return {'n': len(ch), 'n_chose_none_excluded': n_none, 'chosen_deciles': hist(ch), 'gt_deciles': hist(gt_),
          'p_choose_first': _r(_mean([float(x) for x in first_c])),
          'p_gt_first': _r(_mean([float(x) for x in first_g])),
          'mean_chosen_rel': _r(_mean(ch)), 'mean_gt_rel': _r(_mean(gt_)),
          'mean_chosen_minus_gt': _r(_mean(ch) - _mean(gt_)) if ch else None}


def label_mass_block(rows, q):
  rs = q1_rows(rows) if q == 'Q1' else q2_rows(rows)
  lm = []
  tops = Counter()
  for r in rs:
    d = r[q.lower()]
    if d.get('skipped_reason') or d.get('label_mass') is None:
      continue
    lm.append(float(d.get('label_mass_min', d['label_mass'])))
    tn = d.get('top_nonlabel')
    if tn:
      tops[repr(tn.get('text'))] += 1
  if not lm:
    return {'n': 0}
  a = np.asarray(lm)
  return {'n': len(lm), 'mean': _r(a.mean()), 'p5': _r(np.quantile(a, 0.05)), 'min': _r(a.min()),
          'share_below_0.9': _r(float((a < 0.9).mean())),
          'top_nonlabel_tokens': tops.most_common(10)}


def q2_error_block(rows):
  errs = [r for r in q2_rows(rows) if r.get('q2_correct_strict') is False]
  multi = Counter()
  primary = Counter()
  for r in errs:
    p = r.get('patterns') or {}
    tags = []
    if (r.get('q2') or {}).get('chose_none'):
      tags.append('chose_none')
    if p.get('gt_label_source') in ('resource_id', 'none'):
      tags.append('gt_label_weak')
    if p.get('gt_label_duplicate'):
      tags.append('gt_label_duplicate')
    if p.get('n_gt_26'):
      tags.append('n_gt_26')
    if p.get('keyboard'):
      tags.append('keyboard')
    if p.get('popup'):
      tags.append('popup')
    if r.get('q2_nesting'):
      tags.append('nesting')
    if not tags:
      tags.append('model')
    multi.update(tags)
    primary[tags[0]] += 1
  return {'n_errors': len(errs), 'primary_first_match': dict(primary), 'tag_counts': dict(multi)}


def compute(rows, *, n_boot=1000, seed=0) -> dict:
  out = {'n_rows': len(rows), 'upper_bounds': upper_bounds(rows), 'swipe': swipe_block(rows),
         'subsets': {}}
  for name, f in SUBSETS.items():
    rs = [r for r in rows if f(r)]
    out['subsets'][name] = {
        'n_rows': len(rs),
        'q1': q1_block(rs, n_boot, seed),
        'q2': q2_block(rs, n_boot, seed),
        'joint': joint_block(rs, n_boot, seed),
        'calibration': {'Q1': calibration_block(rs, 'Q1'), 'Q2': calibration_block(rs, 'Q2')},
        'order': {'Q1': order_block(rs, 'Q1'), 'Q2': order_block(rs, 'Q2')},
        'position_bias_q2': position_bias_block(rs),
        'label_mass': {'Q1': label_mass_block(rs, 'Q1'), 'Q2': label_mass_block(rs, 'Q2')},
        'q2_errors': q2_error_block(rs),
        'confidence': confidence_stats(rs),
    }
  return out


def confidence_stats(rows):
  out = {}
  for q in ('Q1', 'Q2'):
    rs = q1_rows(rows) if q == 'Q1' else q2_rows(rows)
    c = [float(r[q.lower()]['confidence']) for r in rs
         if not r[q.lower()].get('skipped_reason') and r[q.lower()].get('confidence') is not None]
    if not c:
      out[q] = {'n': 0}
      continue
    a = np.asarray(c)
    out[q] = {'n': len(c), 'mean': _r(a.mean()), 'median': _r(np.median(a)),
              'p10': _r(np.quantile(a, 0.1)), 'min': _r(a.min())}
  return out
