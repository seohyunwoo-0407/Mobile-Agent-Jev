"""S1 evaluator entry (contract ab-contract-v4, section 7.4). Model env (MPY), in-process engine.

  MPY -m jev.ab.s1.run_s1 (--s0-run DIR ... | --synthetic) --run-name NAME [--results-root DIR]
      [--limit N] [--tasks A,B] [--alphabet AZ26|AZaz09_62] [--q1-candidates unlabeled|labeled|none]
      [--history full|actions_only|none] [--delta-mode full|next_only] [--next-coord on|off]
      [--reverse-check on|off] [--argument-mode gt|description] [--q2-none on|off] [--dry-run]
      [--bootstrap 1000] [--seed 0] [--metrics-only] [--overwrite]

Per episode one engine session; EVERY step of the episode is staged (stand-in delta) and
committed (S0 action line) in order, so step numbers stay contiguous; evaluated steps get run_q1
and, when the ground-truth action type needs a target, run_q2 with the GROUND-TRUTH type
(teacher forcing), both between the stage and the commit. history='actions_only' stages an empty
delta for every step except the evaluated one (re-staged empty before its commit);
history='none' opens a fresh session per item (shown as Update 1).

Outputs in <results-root>/<run-name>/: config.json, items.jsonl, items_summary.json,
engine/ (engine_calls.jsonl, sessions/), decisions.jsonl, metrics.json, metrics.md,
metrics_table.csv, errors.jsonl.
Additions to the contract (documented): --metrics-only (recompute metrics from decisions.jsonl),
--overwrite (otherwise an existing decisions.jsonl is refused), metrics_table.csv,
--argument-mode (stand-in Argument on non-argument steps). v4: the default 'gt' writes "none", which
is exactly what the v4 A instruction asks live A to write ("For any other action write exactly: none"),
so S1 gives B no hint that the live prompt does not ask for; 'description' (ablation) puts the Operator
Description there, as v2-era live A did. The live loop logs how often A complies (argument_check,
summarize_ab b.argument_compliance) so the two can be compared after S2.
--q2-none (v4, default on = the live engine default): Q2 also offers "none of the elements above
matches"; the ground truth is never none, so a none choice is a Q2 error; its rate is reported.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # noqa: E402

import argparse
import datetime
import json
import os
import time
import traceback
from pathlib import Path

J = Path(__file__).resolve().parents[3]
if str(J) not in sys.path:
  sys.path.insert(0, str(J))

from jev.ab.s1 import groundtruth as gt  # noqa: E402
from jev.ab.s1 import items as items_mod  # noqa: E402
from jev.ab.s1 import metrics as metrics_mod  # noqa: E402
from jev.ab.s1 import report as report_mod  # noqa: E402

DECISION_FORMAT = 'jev.s1.decision.v1'


def _dumps(o):
  return json.dumps(o, ensure_ascii=False, default=_default)


def _default(o):
  if hasattr(o, 'to_dict'):
    return o.to_dict()
  if isinstance(o, (set, tuple)):
    return list(o)
  try:
    import numpy as np  # pylint: disable=import-outside-toplevel
    if isinstance(o, np.generic):
      return o.item()
  except ImportError:
    pass
  return str(o)


def _onoff(v: str) -> bool:
  v = str(v).strip().lower()
  if v in ('on', 'true', '1', 'yes'):
    return True
  if v in ('off', 'false', '0', 'no'):
    return False
  raise argparse.ArgumentTypeError(f'expected on/off, got {v!r}')


def parse_args(argv=None):
  p = argparse.ArgumentParser(prog='jev.ab.s1.run_s1', description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('--s0-run', action='append', default=[], help='S0 run dir (repeatable)')
  p.add_argument('--synthetic', action='store_true', help='items from checks/a11y_probe')
  p.add_argument('--probe-dir', default=str(J / 'checks' / 'a11y_probe'))
  p.add_argument('--run-name', required=True)
  p.add_argument('--results-root', default=str(J / 'results' / 's1'))
  p.add_argument('--limit', type=int, default=None, help='max evaluated items')
  p.add_argument('--tasks', default=None, help='comma-separated task names')
  p.add_argument('--alphabet', default='AZ26', choices=['AZ26', 'AZaz09_62'])
  p.add_argument('--q1-candidates', default='unlabeled', choices=['unlabeled', 'labeled', 'none'])
  p.add_argument('--history', default='full', choices=['full', 'actions_only', 'none'])
  p.add_argument('--delta-mode', default='full', choices=['full', 'next_only'])
  p.add_argument('--next-coord', type=_onoff, default=False)
  p.add_argument('--argument-mode', default='gt', choices=list(items_mod.ARGUMENT_MODES),
                 help="stand-in Argument on non-argument steps: 'gt' = none (default; what the v4 A "
                      "prompt instructs), 'description' = Operator Description (ablation: v2-era live A)")
  p.add_argument('--q2-none', type=_onoff, default=True,
                 help="offer Q2 the 'none of the elements above matches' option (v4, default on as live)")
  p.add_argument('--reverse-check', type=_onoff, default=True)
  p.add_argument('--dry-run', action='store_true', help='tokenizer only (CPU): branches, tokens, GT')
  p.add_argument('--bootstrap', type=int, default=1000)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--model-path', default=None, help='override EngineConfig.model_path')
  p.add_argument('--backend', default='recompute', choices=['recompute', 'fake'],
                 help="engine backend; 'fake' = deterministic CPU backend (tests only)")
  p.add_argument('--warmup', type=_onoff, default=True)
  p.add_argument('--metrics-only', action='store_true',
                 help='recompute metrics.json/metrics.md from an existing decisions.jsonl')
  p.add_argument('--overwrite', action='store_true')
  a = p.parse_args(argv)
  if not a.metrics_only and not a.s0_run and not a.synthetic:
    p.error('one of --s0-run or --synthetic is required')
  return a


# ----------------------------------------------------------------------------- engine glue
def make_engine(args, out_dir):
  from jev.ab.engine.config import EngineConfig  # pylint: disable=import-outside-toplevel
  from jev.ab.engine.engine import AbEngine  # pylint: disable=import-outside-toplevel
  kw = dict(alphabet=args.alphabet, q1_candidates=args.q1_candidates,
            reverse_check=args.reverse_check, log_dir=str(out_dir / 'engine'), warmup=args.warmup,
            backend=args.backend, q2_none=args.q2_none)
  if args.model_path:
    kw['model_path'] = args.model_path
  cfg = EngineConfig(**kw)
  if args.dry_run:
    return AbEngine.tokenizer_only(cfg), cfg
  return AbEngine.load(cfg), cfg


def _sid(sess):
  return getattr(sess, 'session_id', sess)


def _rec_dict(r):
  return r.to_dict() if hasattr(r, 'to_dict') else r


def _dec_dict(d):
  return d.to_dict() if hasattr(d, 'to_dict') else d


class Evaluator:
  """Runs B on the items of one episode and builds decision rows."""

  def __init__(self, engine, args, core):
    self.engine = engine
    self.args = args
    self.actions, self.cands, self.render, self.labels = core
    self.extractor_version = self.cands.EXTRACTOR_VERSION

  # ---------------------------------------------------------------- sessions
  def open(self, ep, item=None):
    meta = {'run': ep.run, 'task': ep.task, 'instance': ep.instance, 'attempt': ep.attempt,
            'episode_dir': ep.episode_dir, 'goal': ep.goal,
            's1_item': item.item_id if item is not None else None}
    ov = {'alphabet': self.args.alphabet, 'q1_candidates': self.args.q1_candidates,
          'reverse_check': self.args.reverse_check, 'q2_none': bool(self.args.q2_none)}
    return self.engine.open_session(meta, ov)

  # ---------------------------------------------------------------- one item
  def decide(self, sess, estep, item) -> dict:
    """Q1 (+ Q2 with the GT action type) for one item at engine step `estep`."""
    sc = item.screen_candidates()
    wh = sc.screen_wh
    cands = [{'uid': c.uid, 'body': self.render.candidate_body(c, wh)} for c in sc.candidates]
    rc = self.args.reverse_check
    row = base_row(item, self.extractor_version)
    row['engine_step'] = estep
    t0 = time.time()
    tokens = {}
    call_ids = {'q1': [], 'q2': []}
    # ---------------- Q1
    if self.args.dry_run:
      tokens.update(self._dry_tokens(sess, estep, item, sc, cands))
      q1d = None
    else:
      q1d, recs = self.engine.run_q1(sess, estep, cands, sc.keyboard_visible, reverse_check=rc,
                                     extractor_version=self.extractor_version)
      q1d = _dec_dict(q1d)
      recs = [_rec_dict(r) for r in recs]
      call_ids['q1'] = [r.get('call_id') for r in recs]
      if recs:
        tokens['trunk'] = recs[0].get('trunk_tokens')
        tokens['q1_prompt'] = recs[0].get('prompt_tokens')
        tokens['q1_forward_total'] = sum(r.get('prompt_tokens') or 0 for r in recs)
    row['q1'] = q1d
    if q1d is not None:
      names = q1d.get('option_names') or self.actions.Q1_NAMES
      ci = q1d['choice_index']
      row['q1_pred'] = names[ci] if 0 <= ci < len(names) else None
      allowed = self.actions.q1_allowed(item.argument, len(cands), False)
      masked, mchoice, changed = self.actions.apply_q1_mask(list(q1d['probs']), allowed)
      row['q1_pred_masked'] = names[mchoice] if 0 <= mchoice < len(names) else None
      row['q1_mask'] = {'allowed': allowed, 'masked_probs': [round(float(p), 6) for p in masked],
                        'changed': bool(changed)}
      row['q1_correct'] = row['q1_pred'] == item.gt_q1
      row['q1_correct_masked'] = row['q1_pred_masked'] == item.gt_q1
    # ---------------- Q2 (teacher-forced with the GT action type)
    if item.gt_q1 in self.actions.Q2_TYPES and item.gt_q2_status == 'ok':
      if item.gt_q1 == 'type':
        opts = [c for c in sc.candidates if c.editable]
        option_list = 'editable'
      else:
        opts = list(sc.candidates)
        option_list = 'all'
      ocands = [{'uid': c.uid, 'body': self.render.candidate_body(c, wh)} for c in opts]
      row['q2_option_list'] = option_list
      row['patterns']['n_gt_26'] = len(ocands) > 26
      if not self.args.dry_run:
        q2d, recs2 = self.engine.run_q2(sess, estep, ocands, sc.keyboard_visible,
                                        action_type=item.gt_q1, argument=item.argument,
                                        reverse_check=rc, option_list=option_list,
                                        extractor_version=self.extractor_version)
        q2d = _dec_dict(q2d)
        recs2 = [_rec_dict(r) for r in recs2]
        call_ids['q2'] = [r.get('call_id') for r in recs2]
        if recs2:
          tokens['q2_prompt'] = recs2[0].get('prompt_tokens')
          tokens['q2_forward_total'] = sum(r.get('prompt_tokens') or 0 for r in recs2)
          tokens.setdefault('trunk', recs2[0].get('trunk_tokens'))
        row['q2'] = q2d
        row['patterns']['grouped'] = bool(q2d.get('grouped'))
        ci = q2d.get('choice_index', -1)
        uids = q2d.get('option_uids') or [c['uid'] for c in ocands]
        by_uid = {c.uid: c for c in sc.candidates}

        def to_idx(i):
          u = uids[i] if i is not None and 0 <= i < len(uids) else None
          return u, (by_uid[u].idx if u in by_uid else None)
        pred_uid, pred = to_idx(ci)           # chose none -> ci == -1 -> no prediction (wrong)
        row['q2_pred_uid'] = pred_uid
        row['q2_pred'] = pred
        row['q2_correct_strict'] = ((pred == item.gt_q2_index) if gt.scored_strict(item.gt_q2_rule)
                                    else None)
        row['q2_correct_lenient'] = pred in (item.gt_q2_lenient or [])
        row['q2_nesting'] = _nesting(sc, pred, item.gt_q2_index)
        # v4: the none option. GT is never none; also score the best candidate ignoring none.
        row['q2_none_offered'] = bool(q2d.get('none_offered'))
        row['q2_chose_none'] = bool(q2d.get('chose_none'))
        _, best = to_idx(q2d.get('best_index'))
        row['q2_best_pred'] = best
        row['q2_correct_strict_ignoring_none'] = ((best == item.gt_q2_index)
                                                  if gt.scored_strict(item.gt_q2_rule) else None)
    row['tokens'] = tokens
    row['call_ids'] = call_ids
    row['s1_wall_s'] = round(time.time() - t0, 4)
    return row

  def _dry_tokens(self, sess, estep, item, sc, cands):
    """Token counts of the branches the real run would build (no model call)."""
    out = {}
    bodies = [c['body'] for c in cands]
    br = self.engine.build_b_branch(sess, estep, 'Q1', bodies, sc.keyboard_visible)
    out['trunk'] = br.trunk_len
    out['q1_prompt'] = len(br.ids)
    if item.gt_q1 in self.actions.Q2_TYPES and item.gt_q2_status == 'ok':
      opts = ([c for c in sc.candidates if c.editable] if item.gt_q1 == 'type'
              else list(sc.candidates))
      ob = [self.render.candidate_body(c, sc.screen_wh) for c in opts]
      n = len(ob)
      lay = self.engine.q2_layout(sess, n)       # same layout as run_q2 (v4: none option)
      kw = dict(action_type=item.gt_q1, argument=item.argument)
      if lay['mode'] == 'skip':
        out['q2_prompt'] = 0
        out['q2_skipped'] = lay['skipped_reason']
      elif lay['mode'] == 'single':
        br2 = self.engine.build_b_branch(sess, estep, 'Q2', ob, sc.keyboard_visible, none=lay['none'], **kw)
        out['q2_prompt'] = len(br2.ids)
      else:
        plan = lay['groups']
        lens = []
        for g, (off, ln) in enumerate(plan):
          brg = self.engine.build_b_branch(sess, estep, 'Q2', ob[off:off + ln], sc.keyboard_visible,
                                           part=f'part {g + 1} of {len(plan)}', **kw)
          lens.append(len(brg.ids))
        winners = [ob[off] for off, _ in plan]   # stand-in play-off members (first of each group)
        brp = self.engine.build_b_branch(sess, estep, 'Q2', winners, sc.keyboard_visible,
                                         part='best of each part', none=lay['none'], **kw)
        lens.append(len(brp.ids))
        out['q2_prompt'] = lens[0]
        out['q2_forward_total'] = sum(lens)
        out['q2_grouped_calls'] = len(lens)
    return out


def _nesting(sc, pred, gt_idx):
  if pred is None or gt_idx is None or pred == gt_idx:
    return False
  a = sc.candidates[pred].bbox
  b = sc.candidates[gt_idx].bbox
  inside = lambda x, y: x[0] >= y[0] and x[1] >= y[1] and x[2] <= y[2] and x[3] <= y[3]  # noqa: E731
  return inside(a, b) or inside(b, a)


def base_row(item, extractor_version) -> dict:
  m = item.meta or {}
  gt_uid = None
  if item.gt_q2_index is not None:
    gt_uid = item.screen['candidates'][item.gt_q2_index]['uid']
  from jev.ab import PROMPT_VERSION  # pylint: disable=import-outside-toplevel
  return {
      'format': DECISION_FORMAT, 'item_id': item.item_id, 'source': item.source, 'run': item.run,
      'task': item.task, 'episode_dir': item.episode_dir, 'step': item.step,
      'top_package': m.get('top_package'), 'n_candidates': m.get('n_candidates'),
      'keyboard_visible': m.get('keyboard_visible'), 'popup_active': m.get('popup_active'),
      'gt_q1': item.gt_q1, 'gt_q1_status': item.gt_q1_status,
      'q1': None, 'q1_pred': None, 'q1_pred_masked': None, 'q1_correct': None,
      'q1_correct_masked': None, 'q1_mask': None,
      'gt_q2_index': item.gt_q2_index, 'gt_q2_uid': gt_uid, 'gt_q2_lenient': item.gt_q2_lenient,
      'gt_q2_status': item.gt_q2_status, 'gt_q2_rule': item.gt_q2_rule,
      'gt_quality': item.gt_quality,
      'q2': None, 'q2_pred': None, 'q2_pred_uid': None, 'q2_correct_strict': None,
      'q2_correct_lenient': None, 'q2_nesting': None, 'q2_option_list': None,
      'q2_none_offered': None, 'q2_chose_none': None, 'q2_best_pred': None,
      'q2_correct_strict_ignoring_none': None,
      'patterns': {'gt_label_source': m.get('gt_label_source'),
                   'gt_label_duplicate': m.get('gt_label_duplicate'),
                   'n_gt_26': (m.get('n_candidates') or 0) > 26,
                   'keyboard': m.get('keyboard_visible'), 'popup': m.get('popup_active'),
                   'grouped': None},
      'swipe': m.get('swipe'), 'gt_dropped_by': m.get('gt_dropped_by'),
      'tokens': {}, 'call_ids': {}, 'prompt_version': PROMPT_VERSION,
      'extractor_version': extractor_version,
  }


def evaluable(item) -> bool:
  return item is not None and item.gt_q1_status == 'ok'


def run_episode(ev: Evaluator, ep, budget: list, write_row, write_err):
  """Replays one episode. budget = [remaining evaluated items or None]."""
  engine = ev.engine
  hist = ev.args.history
  steps = ep.steps
  targets = [i for i, st in enumerate(steps) if evaluable(st.item)]
  if not targets:
    return
  if hist == 'none':
    for i in targets:
      if budget[0] is not None and budget[0] <= 0:
        return
      it = steps[i].item
      sess = ev.open(ep, it)
      try:
        engine.stage_delta_text(sess, 0, it.delta_text)
        write_row(ev.decide(sess, 0, it))
      except Exception as e:  # pylint: disable=broad-except
        write_err(ep, it, e)
      finally:
        engine.close_session(_sid(sess))
      if budget[0] is not None:
        budget[0] -= 1
    return
  sess = ev.open(ep)
  try:
    for i, st in enumerate(steps[:targets[-1] + 1]):
      if budget[0] is not None and budget[0] <= 0:
        return
      it = st.item if evaluable(st.item) else None
      delta = st.delta_text if (hist == 'full' or it is not None) else ''
      engine.stage_delta_text(sess, st.step, delta)
      if it is not None:
        try:
          write_row(ev.decide(sess, st.step, it))
        except Exception as e:  # pylint: disable=broad-except
          write_err(ep, it, e)
        if budget[0] is not None:
          budget[0] -= 1
        if hist == 'actions_only':
          engine.stage_delta_text(sess, st.step, '')   # replaces the pending full delta
      engine.commit(sess, st.step, st.action_desc)
  finally:
    engine.close_session(_sid(sess))


def _write_jsonl(path, rows):
  with open(path, 'w', encoding='utf-8') as f:
    for r in rows:
      f.write(_dumps(r) + '\n')


def finalize(out_dir: Path, args_dict: dict | None = None, n_boot=1000, seed=0):
  rows = []
  p = out_dir / 'decisions.jsonl'
  if p.is_file():
    with open(p, encoding='utf-8') as f:
      rows = [json.loads(line) for line in f if line.strip()]
  m = metrics_mod.compute(rows, n_boot=n_boot, seed=seed)
  cfg = {}
  if (out_dir / 'config.json').is_file():
    cfg = json.loads((out_dir / 'config.json').read_text(encoding='utf-8'))
  summ = {}
  if (out_dir / 'items_summary.json').is_file():
    summ = json.loads((out_dir / 'items_summary.json').read_text(encoding='utf-8'))
  m['config'] = cfg
  m['items_summary'] = summ
  (out_dir / 'metrics.json').write_text(_dumps(m), encoding='utf-8')
  report_mod.write_report(out_dir, m)
  return m


def main(argv=None) -> int:
  os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
  args = parse_args(argv)
  out_dir = Path(args.results_root) / args.run_name
  out_dir.mkdir(parents=True, exist_ok=True)
  if args.metrics_only:
    m = finalize(out_dir, n_boot=args.bootstrap, seed=args.seed)
    print(report_mod.short_summary(m))
    return 0
  if (out_dir / 'decisions.jsonl').exists() and not args.overwrite:
    print(f'refusing: {out_dir}/decisions.jsonl exists (use --overwrite or another --run-name)',
          file=sys.stderr)
    return 2
  for name in ('decisions.jsonl', 'errors.jsonl', 'items.jsonl'):
    if (out_dir / name).exists():
      (out_dir / name).unlink()
  # Integration fix: the engine appends to engine/engine_calls.jsonl and engine/sessions/, so an
  # overwritten run used to mix the previous run's calls and sessions with the new decisions.
  # Move the old engine logs aside (kept, not deleted).
  if (out_dir / 'engine').exists():
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    (out_dir / 'engine').rename(out_dir / f'engine.replaced_{stamp}')
  from jev.ab.core import actions, candidates, labels, render  # pylint: disable=import-outside-toplevel
  from jev.ab import PROMPT_VERSION, CONTRACT_VERSION  # pylint: disable=import-outside-toplevel
  tasks = set(t for t in args.tasks.split(',') if t) if args.tasks else None
  t0 = time.time()
  episodes = []
  for d in args.s0_run:
    episodes += items_mod.episodes_from_s0(d, history=args.history, delta_mode=args.delta_mode,
                                           next_coord=args.next_coord, tasks=tasks,
                                           argument_mode=args.argument_mode)
  if args.synthetic:
    episodes += items_mod.episodes_from_probe(args.probe_dir, history=args.history, tasks=tasks)
  t_items = time.time() - t0
  summ = items_mod.summarize_items(episodes)
  summ['build_s'] = round(t_items, 3)
  with open(out_dir / 'items.jsonl', 'w', encoding='utf-8') as f:
    for ep in episodes:
      for it in ep.items():
        f.write(_dumps(it.to_dict()) + '\n')
  (out_dir / 'items_summary.json').write_text(_dumps(summ), encoding='utf-8')
  engine, cfg = make_engine(args, out_dir)
  config = {
      'argv': sys.argv if argv is None else list(argv), 'args': vars(args),
      'prompt_version': PROMPT_VERSION, 'contract_version': CONTRACT_VERSION,
      'extractor_version': candidates.EXTRACTOR_VERSION,
      'engine_config': cfg.to_dict() if hasattr(cfg, 'to_dict') else str(cfg),
      'engine_health': _safe(lambda: engine.health()),
      'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
      'started': datetime.datetime.now().isoformat(timespec='seconds'),
      'n_episodes': len(episodes), 'n_items': summ['n_items'],
  }
  (out_dir / 'config.json').write_text(_dumps(config), encoding='utf-8')
  ev = Evaluator(engine, args, (actions, candidates, render, labels))
  dec_f = open(out_dir / 'decisions.jsonl', 'w', encoding='utf-8')
  err_f = open(out_dir / 'errors.jsonl', 'w', encoding='utf-8')
  n_rows = [0]
  n_err = [0]

  def write_row(row):
    dec_f.write(_dumps(row) + '\n')
    dec_f.flush()
    n_rows[0] += 1

  def write_err(ep, it, e):
    n_err[0] += 1
    err_f.write(_dumps({'episode': ep.key, 'item_id': getattr(it, 'item_id', None),
                        'error': f'{type(e).__name__}: {e}',
                        'traceback': traceback.format_exc()}) + '\n')
    err_f.flush()
    print(f'[s1] error {getattr(it, "item_id", ep.key)}: {type(e).__name__}: {e}', file=sys.stderr)

  budget = [args.limit]
  t1 = time.time()
  try:
    for ep in episodes:
      if budget[0] is not None and budget[0] <= 0:
        break
      try:
        run_episode(ev, ep, budget, write_row, write_err)
      except Exception as e:  # pylint: disable=broad-except
        write_err(ep, None, e)
  finally:
    dec_f.close()
    err_f.close()
  config['eval_s'] = round(time.time() - t1, 3)
  config['n_rows'] = n_rows[0]
  config['n_errors'] = n_err[0]
  config['finished'] = datetime.datetime.now().isoformat(timespec='seconds')
  (out_dir / 'config.json').write_text(_dumps(config), encoding='utf-8')
  m = finalize(out_dir, n_boot=args.bootstrap, seed=args.seed)
  print(report_mod.short_summary(m))
  print(f'[s1] rows={n_rows[0]} errors={n_err[0]} eval_s={config["eval_s"]} out={out_dir}')
  return 0 if n_err[0] == 0 else 1


def _safe(fn):
  try:
    return fn()
  except Exception as e:  # pylint: disable=broad-except
    return {'error': f'{type(e).__name__}: {e}'}


if __name__ == '__main__':
  sys.exit(main())
