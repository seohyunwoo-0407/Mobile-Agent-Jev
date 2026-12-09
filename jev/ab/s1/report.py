"""S1 report: metrics.md + metrics_table.csv from metrics.json (contract 7.5/7.6). Pure stdlib.

  python -m jev.ab.s1.report --run-dir DIR             re-render DIR/metrics.md from DIR/metrics.json
  python -m jev.ab.s1.report --compare DIR1 DIR2 ...   side-by-side table of several runs (ablations)
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # noqa: E402

import argparse
import csv
import io
import json
import os

CAVEAT = (
    'Caveat: the stand-in Next line is the S0 Operator Description, which the Operator wrote '
    'AFTER choosing its coordinate (post hoc, often naming the target exactly). S1 accuracy is '
    'therefore closer to an upper bound than to live accuracy with A\'s Next. Q2 is '
    'teacher-forced with the ground-truth action type. Q2 strict / lenient accuracy counts only '
    'model-decided items (>= 2 options); single-option skips are listed apart. v4: Q2 also offers '
    '"none of the elements above matches" (as the live loop); the ground truth is never none, so a '
    'none choice counts as a Q2 error; its rate and the accuracy of the best candidate ignoring none '
    'are reported.')

ARG_CAVEAT = {
    'gt': ('Argument mode "gt" (default, v4): the stand-in Argument is "none" on the items whose ground '
           'truth is not type / open_app / answer, which is what the v4 A instruction asks live A to '
           'write ("For any other action write exactly: none"). The hint is real only as far as live A '
           'complies: compare with the live argument_check compliance (summarize_ab '
           'b.argument_compliance) and with a run with --argument-mode description. Headline Q1 = raw.'),
    'description': ('Argument mode "description" (ablation): non-argument items carry the Operator '
                    'Description as Argument (as v2-era live A wrote it: 17/17 non-argument device steps), '
                    'so neither the prompt nor the mask can rule out type / open_app / answer. '
                    'Headline Q1 = raw.'),
}


def _f(x, pct=True):
  if x is None:
    return '-'
  return f'{100 * x:.1f}%' if pct else f'{x:.3f}'


def _acc(s):
  if not s or not s.get('n'):
    return '- (n=0)'
  ci = s.get('ci95')
  cis = f' [{_f(ci[0])}, {_f(ci[1])}]' if ci else ''
  return f"{_f(s['acc'])} ({s['correct']}/{s['n']}){cis}"


def _cfg_line(m):
  a = (m.get('config') or {}).get('args') or {}
  keys = ('s0_run', 'synthetic', 'alphabet', 'q1_candidates', 'history', 'delta_mode',
          'next_coord', 'argument_mode', 'q2_none', 'reverse_check', 'limit', 'dry_run')
  return ', '.join(f'{k}={a.get(k)}' for k in keys if k in a)


def table_rows(m):
  """(metric, subset, n, acc, ci_lo, ci_hi) rows for the CSV."""
  out = []
  for sname, s in (m.get('subsets') or {}).items():
    for metric, st in (('q1_raw', s['q1']['raw']), ('q1_masked', s['q1']['masked']),
                       ('q2_strict', s['q2']['strict']), ('q2_lenient', s['q2']['lenient']),
                       ('joint_raw', s['joint']['raw']), ('joint_masked', s['joint']['masked'])):
      ci = st.get('ci95') or [None, None]
      out.append((metric, sname, st.get('n'), st.get('acc'), ci[0], ci[1]))
  return out


def render_md(m) -> str:
  L = []
  cfg = m.get('config') or {}
  L.append(f"# S1 B evaluation: {os.path.basename(str((cfg.get('args') or {}).get('run_name', '')))}")
  L.append('')
  L.append(f"Config: {_cfg_line(m)}; prompt {cfg.get('prompt_version')}, extractor "
           f"{cfg.get('extractor_version')}.")
  L.append('')
  L.append(CAVEAT)
  L.append('')
  L.append(ARG_CAVEAT.get((cfg.get('args') or {}).get('argument_mode') or 'gt', ''))
  L.append('')
  if (cfg.get('args') or {}).get('dry_run'):
    L.append('**Dry run: no model calls; accuracy fields are empty.**')
    L.append('')
  if (cfg.get('args') or {}).get('synthetic') and not (cfg.get('args') or {}).get('s0_run'):
    L.append('**Synthetic probe items: the Next text names the target; this tests mechanics, '
             'not accuracy.**')
    L.append('')
  isum = m.get('items_summary') or {}
  L.append('## Items')
  L.append('')
  L.append(f"episodes {isum.get('n_episodes')}, steps {isum.get('n_steps')}, items "
           f"{isum.get('n_items')}, decision rows {m.get('n_rows')}; skipped steps "
           f"{isum.get('skipped')}")
  L.append('')
  L.append(f"GT Q1 status: {isum.get('gt_q1_status')}")
  L.append('')
  L.append(f"GT Q2 status: {isum.get('gt_q2_status')}; rules {isum.get('gt_q2_rule')}")
  L.append('')
  cp = isum.get('click_point_in_candidate') or {}
  L.append(f"Click/long-press point inside a candidate: {cp.get('hit')}/{cp.get('n')} "
           f"({_f(cp.get('rate'))})")
  L.append('')
  L.append('## Accuracy (95 % cluster-bootstrap CI over episodes)')
  L.append('')
  L.append('| subset | rows | Q1 raw (headline) | Q1 masked | Q2 strict (model-decided) | Q2 lenient '
           '(model-decided) | Q2 skipped (single option / none) | Q2 strict incl. skipped | joint (raw) |')
  L.append('|---|---|---|---|---|---|---|---|---|')
  for sname, s in (m.get('subsets') or {}).items():
    q2 = s['q2']
    L.append(f"| {sname} | {s['n_rows']} | {_acc(s['q1']['raw'])} | {_acc(s['q1']['masked'])} | "
             f"{_acc(q2['strict'])} | {_acc(q2['lenient'])} | {(q2.get('skipped') or {}).get('n', 0)} "
             f"{(q2.get('skipped') or {}).get('by_reason', {})} | {_acc(q2.get('strict_incl_skipped'))} | "
             f"{_acc(s['joint']['raw'])} |")
  L.append('')
  for sname in ('headline', 'all'):
    s = (m.get('subsets') or {}).get(sname)
    if not s or not s['n_rows']:
      continue
    L.append(f'## Breakdown ({sname})')
    L.append('')
    L.append('Q1 raw by GT type: ' + ', '.join(f"{k} {_acc(v)}" for k, v in s['q1']['by_gt_type_raw'].items()))
    L.append('')
    for k, v in s['q2']['strict_by'].items():
      if v:
        L.append(f'Q2 strict by {k}: ' + ', '.join(f"{kk} {_acc(vv)}" for kk, vv in v.items()))
        L.append('')
    L.append('| question | n | conf mean | ECE | Brier | T (2-fold) | ECE after T | label mass mean / p5 / min | share mass<0.9 | reversal agree | acc given / reversed / avg |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for q in ('Q1', 'Q2'):
      c = s['calibration'][q]
      lm = s['label_mass'][q]
      o = s['order'][q]
      t = c.get('temperature') or {}
      L.append(f"| {q} | {c.get('n')} | {_f(c.get('mean_confidence'), False)} | "
               f"{_f(c.get('ece'), False)} | {_f(c.get('brier'), False)} | {t.get('temperatures', '-')} | "
               f"{_f(t.get('ece_after'), False)} | {_f(lm.get('mean'), False)} / {_f(lm.get('p5'), False)} / "
               f"{_f(lm.get('min'), False)} | {_f(lm.get('share_below_0.9'))} | "
               f"{_f(o.get('agreement'))} (n={o.get('n_reversed')}) | {_f(o.get('accuracy_given'))} / "
               f"{_f(o.get('accuracy_reversed'))} / {_f(o.get('accuracy_prob_avg'))} |")
    L.append('')
    pb = s['position_bias_q2']
    L.append(f"Q2 position bias (list top-to-bottom): n {pb['n']}, P(choose first) "
             f"{_f(pb['p_choose_first'])} vs P(GT first) {_f(pb['p_gt_first'])}, mean chosen - GT "
             f"relative position {_f(pb['mean_chosen_minus_gt'], False)}; chosen deciles "
             f"{pb['chosen_deciles']}, GT deciles {pb['gt_deciles']}")
    L.append('')
    L.append('Reliability Q1 (bin: n / conf / acc): ' + '; '.join(
        f"{b['bin'][0]:.1f}: {b['n']}/{_f(b['mean_conf'], False)}/{_f(b['accuracy'], False)}"
        for b in s['calibration']['Q1'].get('bins', []) if b['n']))
    L.append('')
    L.append('Reliability Q2 (bin: n / conf / acc): ' + '; '.join(
        f"{b['bin'][0]:.1f}: {b['n']}/{_f(b['mean_conf'], False)}/{_f(b['accuracy'], False)}"
        for b in s['calibration']['Q2'].get('bins', []) if b['n']))
    L.append('')
    L.append(f"Coverage / accuracy at confidence thresholds (Q2): " + '; '.join(
        f">={t['threshold']}: cov {_f(t['coverage'])} acc {_f(t['accuracy'])}"
        for t in s['calibration']['Q2'].get('at_threshold', [])))
    L.append('')
    no = s['q2'].get('none_option') or {}
    L.append(f"Q2 none option (v4): offered on {no.get('n_offered')} model-decided items, chosen "
             f"{no.get('n_chose_none')} ({_f(no.get('share_chose_none'))}), mean none prob "
             f"{_f(no.get('none_prob_mean'), False)}; strict accuracy of the best candidate ignoring none "
             f"{_acc(no.get('strict_ignoring_none'))}")
    L.append('')
    e = s['q2_errors']
    L.append(f"Q2 strict errors: {e['n_errors']}; first-match category {e['primary_first_match']}; "
             f"tags {e['tag_counts']}")
    L.append('')
    L.append(f"Top non-label tokens: Q1 {s['label_mass']['Q1'].get('top_nonlabel_tokens')}, Q2 "
             f"{s['label_mass']['Q2'].get('top_nonlabel_tokens')}")
    L.append('')
  ub = m.get('upper_bounds') or {}
  L.append('## Upper bounds and ground-truth losses (all items)')
  L.append('')
  cl = ub.get('click_long_press') or {}
  ty = ub.get('type') or {}
  dr = ub.get('gt_point_in_dropped_candidate') or {}
  L.append(f"click/long_press without a containing candidate: {cl.get('no_candidate_contains')}/"
           f"{cl.get('n')} ({_f(cl.get('share'))}); type unresolved {ty.get('type_unresolved')}/"
           f"{ty.get('n')} ({_f(ty.get('share'))}), rules {ty.get('by_rule')}; GT point in a candidate "
           f"dropped by r4f-v2: {dr.get('n')}/{dr.get('n_points')} ({_f(dr.get('share'))}) "
           f"{dr.get('by_reason')}")
  L.append('')
  sw = m.get('swipe') or {}
  L.append(f"Swipes: {sw.get('n_swipe_items')} items, region-tested {sw.get('n_tested')}, S0 start "
           f"outside the rule's region {sw.get('n_outside')} ({_f(sw.get('share_outside'))}); "
           f"{sw.get('by_name_rule_region')}")
  L.append('')
  return '\n'.join(L)


def write_report(out_dir, m):
  out_dir = str(out_dir)
  with open(os.path.join(out_dir, 'metrics.md'), 'w', encoding='utf-8') as f:
    f.write(render_md(m) + '\n')
  with open(os.path.join(out_dir, 'metrics_table.csv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['metric', 'subset', 'n', 'acc', 'ci_lo', 'ci_hi'])
    for r in table_rows(m):
      w.writerow(r)


def short_summary(m) -> str:
  s = (m.get('subsets') or {}).get('all') or {}
  if not s:
    return '[s1] no rows'
  h = (m.get('subsets') or {}).get('headline') or {}
  def acc(x):
    return _acc(x) if x else '-'
  no = s['q2'].get('none_option') or {}
  return (f"[s1] all: Q1 {acc(s['q1']['raw'])} masked {acc(s['q1']['masked'])}; Q2 strict "
          f"{acc(s['q2']['strict'])} lenient {acc(s['q2']['lenient'])}; Q2 none chosen "
          f"{no.get('n_chose_none')}/{no.get('n_offered')}; reversal agree Q1 "
          f"{_f(s['order']['Q1'].get('agreement'))} Q2 {_f(s['order']['Q2'].get('agreement'))} | "
          f"headline rows {h.get('n_rows')}")


def compare_md(run_dirs) -> str:
  rows = []
  for d in run_dirs:
    with open(os.path.join(d, 'metrics.json'), encoding='utf-8') as f:
      m = json.load(f)
    rows.append((os.path.basename(os.path.normpath(d)), _cfg_line(m), m))
  buf = io.StringIO()
  for sname in ('headline', 'all'):
    buf.write(f'### {sname}\n\n| run | config | Q1 raw | Q1 masked | Q2 strict | Q2 lenient | joint | Q2 rev. agree '
              f'| Q2 none chosen |\n')
    buf.write('|---|---|---|---|---|---|---|---|---|\n')
    for name, cfg, m in rows:
      s = m['subsets'][sname]
      no = s['q2'].get('none_option') or {}
      buf.write(f"| {name} | {cfg} | {_acc(s['q1']['raw'])} | {_acc(s['q1']['masked'])} | "
                f"{_acc(s['q2']['strict'])} | {_acc(s['q2']['lenient'])} | {_acc(s['joint']['raw'])} | "
                f"{_f(s['order']['Q2'].get('agreement'))} | {no.get('n_chose_none', '-')}/{no.get('n_offered', '-')} |\n")
    buf.write('\n')
  return buf.getvalue()


def main(argv=None):
  p = argparse.ArgumentParser(prog='jev.ab.s1.report')
  p.add_argument('--run-dir')
  p.add_argument('--compare', nargs='+')
  p.add_argument('--out', default=None)
  a = p.parse_args(argv)
  if a.compare:
    text = compare_md(a.compare)
    if a.out:
      with open(a.out, 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)
    return 0
  if not a.run_dir:
    p.error('--run-dir or --compare')
  with open(os.path.join(a.run_dir, 'metrics.json'), encoding='utf-8') as f:
    m = json.load(f)
  write_report(a.run_dir, m)
  print(short_summary(m))
  return 0


if __name__ == '__main__':
  sys.exit(main())
