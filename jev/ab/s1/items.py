"""S1 evaluation items (contract ab-contract-v4, section 7.2). Pure: stdlib only (+ CORE).

Two sources:
  items_from_s0(run_dir)   S0 records (jev.step.v1 lines + jev.tree.v1 tree files) written by
                           jev/baseline/recorder.py; one item per included Operator step.
  items_from_probe()       the a11y probe crawl (checks/a11y_probe/{states,forests,tasks}.jsonl);
                           synthetic Next texts that name the target: mechanics, not accuracy.

run_s1 needs every step of an episode (history replay stages and commits every S0 step, also the
steps that are not evaluated), so the primary API is episodes_from_s0 / episodes_from_probe,
which return EpisodeEval objects (step entries with stand-in delta, action line and the EvalItem
when the step is evaluated). items_from_* iterate over the items of those episodes.

Stand-in update (contract 7.2): built from the roles A replaces, in A's format, through
core.prompts.delta_standin_text. History lines through core.render.describe_action only.
Implementation choices that the contract leaves open (documented, see the S1 report):
  - Observation when the previous step has no Reflector verdict (answer steps, invalid output):
    "Action {t} was executed." (or "... was not executed." when S0 did not execute it).
  - Notetaker notes are added only when they changed and are not the "No important notes" stub.
  - Plan at step 0 without a Manager plan: "unchanged" is not meaningful, so "none" is written.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Iterator

from jev.ab.s1 import groundtruth as gt

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PROBE_DIR = os.path.join(J, 'checks', 'a11y_probe')
SCREEN_WH_DEFAULT = (1080, 2400)
ERR_DESC_CHARS = 200


def _core():
  # Imported lazily so that `import jev.ab.s1.items` works before CORE exists (tests stub it).
  from jev.ab.core import actions, candidates, forest, prompts, render, types  # pylint: disable=import-outside-toplevel
  return actions, candidates, forest, prompts, render, types


# ----------------------------------------------------------------------------- dataclasses
@dataclass
class HistoryStep:
  step: int
  delta_text: str            # stand-in update (A format)
  action: object             # core.types.ActionRecord (via='s0')
  action_desc: str           # = core.render.describe_action(action)

  def to_dict(self) -> dict:
    a = self.action.to_dict() if hasattr(self.action, 'to_dict') else self.action
    return {'step': self.step, 'delta_text': self.delta_text, 'action': a,
            'action_desc': self.action_desc}

  @staticmethod
  def from_dict(d: dict) -> 'HistoryStep':
    types = _core()[5]
    a = d.get('action')
    if isinstance(a, dict):
      a = types.ActionRecord.from_dict(a)
    return HistoryStep(step=d['step'], delta_text=d['delta_text'], action=a,
                       action_desc=d['action_desc'])


@dataclass
class EvalItem:
  item_id: str
  source: str                # 's0' | 'synthetic'
  run: str
  task: str
  instance: int
  attempt: int
  episode_dir: str
  step: int
  goal: str
  history: list              # list[HistoryStep]
  delta_text: str
  argument: str | None
  screen: dict               # ScreenCandidates.to_dict()
  tree_path: str
  screen_path: str
  gt_q1: str | None
  gt_q1_status: str
  gt_point: list | None
  gt_q2_index: int | None
  gt_q2_lenient: list
  gt_q2_status: str
  gt_q2_rule: str | None
  gt_quality: dict
  meta: dict

  def to_dict(self) -> dict:
    d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
    d['history'] = [h.to_dict() if hasattr(h, 'to_dict') else h for h in self.history]
    return d

  @staticmethod
  def from_dict(d: dict) -> 'EvalItem':
    kw = dict(d)
    kw['history'] = [HistoryStep.from_dict(h) if isinstance(h, dict) else h
                     for h in d.get('history') or []]
    return EvalItem(**kw)

  def screen_candidates(self):
    """ScreenCandidates object of this item's screen."""
    types = _core()[5]
    return types.ScreenCandidates.from_dict(self.screen)


@dataclass
class StepEntry:
  """One step of an episode as run_s1 replays it."""
  step: int
  delta_text: str            # stand-in update of this step (full; history modes are applied by run_s1)
  action_desc: str           # action line of this step (what S0 executed)
  item: EvalItem | None      # set when the step is evaluated
  skip_reason: str | None    # why the step is not an item (None if it is one)


@dataclass
class EpisodeEval:
  source: str
  run: str
  task: str
  instance: int
  attempt: int
  episode_dir: str
  goal: str
  episode_success: bool | None
  steps: list = field(default_factory=list)   # list[StepEntry], ordered, contiguous from 0
  warnings: list = field(default_factory=list)

  @property
  def key(self) -> str:
    return f'{self.run}/{self.episode_dir}'

  def items(self) -> list:
    return [s.item for s in self.steps if s.item is not None]


# ----------------------------------------------------------------------------- helpers
def _cut(s, n):
  s = ' '.join(str(s).split())
  return s if len(s) <= n else s[:n - 1] + '…'


def _read_jsonl(path):
  out = []
  with open(path, encoding='utf-8') as f:
    for line in f:
      line = line.strip()
      if line:
        out.append(json.loads(line))
  return out


def _load_tree(path):
  """jev.tree.v1 record (dict with 'forest', 'pixels_shape', ...)."""
  return _core()[2].load_tree_file(path)


def _probe_module():
  """checks/a11y_probe/candidates_from_forest.py (read only), for the R4 'raw' list."""
  name = '_jev_s1_probe_cff'
  if name in sys.modules:
    return sys.modules[name]
  path = os.path.join(PROBE_DIR, 'candidates_from_forest.py')
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


def _in_box(b, x, y):
  return b[0] <= x < b[2] and b[1] <= y < b[3]


def dropped_reason(forest: dict, screen_wh, x: int, y: int) -> dict | None:
  """Why no r4f-v2 candidate contains (x, y) although an R4-level candidate does.

  Returns None if no candidate contains the point under any variant, else
  {'reason': ..., 'r4_labels': [...]}. Reasons, first match: 'ime' (only a keyboard candidate),
  'F5:under_popup', 'F2:bar_covered', 'fixes' (some other fix), 'refine' (R4 candidate that the
  refinement drops: no free tap point / nested checkable / duplicate).
  """
  _, cands, _, _, _, _ = _core()
  full = ('F1', 'F2', 'F3', 'F4', 'F5')

  def hits(**kw):
    sc = cands.extract(forest, screen_wh, **kw)
    return [c.label for c in sc.candidates if _in_box(c.bbox, x, y)]

  r4_labels = []
  try:
    pm = _probe_module()
    raw = pm.extract_candidates(forest, tuple(screen_wh), drop_ime=True, drop_system_bars=True,
                                drop_occluded=False, dedup=True)
    r4_labels = [c.get('label', '') for c in raw if _in_box(c['bbox'], x, y)]
    raw_ime = pm.extract_candidates(forest, tuple(screen_wh), drop_ime=False,
                                    drop_system_bars=True, drop_occluded=False, dedup=True)
    ime_hits = [c for c in raw_ime if _in_box(c['bbox'], x, y)]
  except Exception:  # pylint: disable=broad-except
    ime_hits = []
  if hits(fixes=tuple(f for f in full if f != 'F5')):
    return {'reason': 'F5:under_popup', 'r4_labels': r4_labels}
  if hits(fixes=tuple(f for f in full if f != 'F2')):
    return {'reason': 'F2:bar_covered', 'r4_labels': r4_labels}
  if hits(fixes=()):
    return {'reason': 'fixes', 'r4_labels': r4_labels}
  if r4_labels:
    return {'reason': 'refine', 'r4_labels': r4_labels}
  if ime_hits:
    return {'reason': 'ime', 'r4_labels': [c.get('label', '') for c in ime_hits]}
  return None


def swipe_meta(name: str, sc, start) -> dict:
  """Swipe executability (contract 7.5): rule/path the live loop would use, and whether the S0
  start point lies in the region that rule uses (None = no region test applies)."""
  actions = _core()[0]
  path, rule = actions.swipe_path(name, sc)
  W, H = sc.screen_wh
  in_region = None
  region = None
  if start is not None:
    sx, sy = start
    if name in ('swipe_left', 'swipe_right'):
      hr = (sc.scroll or {}).get('h_region')
      if hr:
        region = 'h_region'
        in_region = _in_box(hr['bbox'], sx, sy)
    elif name == 'swipe_down':
      region = 'top_edge'
      in_region = (sy < 0.06 * H) == (rule == 'top_edge')
  return {'rule': rule, 'path': list(path), 's0_start': list(start) if start else None,
          'region_test': region, 's0_start_in_region': in_region}


def _label_duplicate(sc, idx) -> bool:
  if idx is None:
    return False
  lab = sc.candidates[idx].label.strip().lower()
  if not lab:
    return False
  return sum(1 for c in sc.candidates if c.label.strip().lower() == lab) > 1


def _target_ref(sc, x, y):
  _, cands, _, _, render, _ = _core()
  if sc is not None:
    i = cands.hit_test(sc, int(x), int(y))
    if i is not None:
      c = sc.candidates[i]
      return c.uid, render.candidate_ref(c, sc.screen_wh)
  wh = sc.screen_wh if sc is not None else SCREEN_WH_DEFAULT
  x1, y1 = render.norm_pos(x, y, wh)
  return None, f'at ({x1}, {y1})'


# ----------------------------------------------------------------------------- S0 source
def _s0_point(rec, wh):
  """Executed pixel of a click/long_press; else the Operator's 0-1000 coordinate converted."""
  render = _core()[4]
  dev = rec.get('device_action') or {}
  if dev.get('x') is not None and dev.get('y') is not None:
    return int(dev['x']), int(dev['y'])
  c = (rec.get('operator') or {}).get('coordinate_1000')
  if isinstance(c, (list, tuple)) and len(c) >= 2:
    try:
      return tuple(render.from_1000(float(c[0]), float(c[1]), wh))
    except (TypeError, ValueError):
      return None
  return None


def _s0_swipe_start(rec, wh):
  render = _core()[4]
  dev = rec.get('device_action') or {}
  sw = dev.get('swipe')
  if isinstance(sw, list) and len(sw) >= 2:
    return int(sw[0]), int(sw[1])
  c = (rec.get('operator') or {}).get('coordinate_1000')
  if isinstance(c, (list, tuple)) and len(c) >= 2:
    return tuple(render.from_1000(float(c[0]), float(c[1]), wh))
  return None


def _screen_wh(rec, tree):
  s = rec.get('screen_size_used')
  if isinstance(s, list) and len(s) == 2 and all(isinstance(v, int) and v > 0 for v in s):
    return (s[0], s[1])
  ps = (tree or {}).get('pixels_shape')
  if isinstance(ps, list) and len(ps) >= 2:
    return (int(ps[1]), int(ps[0]))
  return SCREEN_WH_DEFAULT


def _episode_success(run_dir):
  """(task, instance, attempt) -> is_successful (bool) or None (errored), from episodes.jsonl."""
  out = {}
  p = os.path.join(run_dir, 'runner', 'episodes.jsonl')
  if not os.path.isfile(p):
    return out
  for e in _read_jsonl(p):
    if e.get('event') != 'end':
      continue
    k = (e.get('task'), e.get('instance'), e.get('attempt'))
    if e.get('errored'):
      out[k] = None
    else:
      v = e.get('is_successful')
      out[k] = None if v is None else bool(float(v) > 0.5)
  return out


def _s0_action_record(rec, gt_q1, status, sc, wh, type_target_uid, type_target_ref):
  """ActionRecord (via='s0') of what S0 executed at this step (contract 7.2)."""
  actions, _, _, _, _, types = _core()
  op = rec.get('operator') or {}
  ex = rec.get('executed') or None
  dev = rec.get('device_action') or {}
  error = (ex or {}).get('error')
  executed = ex is not None and not error
  aj = op.get('action_json') if isinstance(op.get('action_json'), dict) else None
  kw = dict(q1='none', via='s0', target_uid=None, target_ref=None, tap=None, argument=None,
            app_name=None, swipe=None, swipe_rule=None, type_mode=None,
            json_action=(ex or {}).get('action'), executed=executed, error=error,
            invalid_reason=None)
  if not op.get('called') or not op.get('well_formed') or aj is None:
    kw.update(invalid_reason='invalid_output', executed=False)
    return types.ActionRecord(**kw)
  text = op.get('text')
  if status == 'unmapped:enter':
    kw['q1'] = 'enter'
  elif status == 'excluded:terminal':
    pass                       # Operator said done/terminate: line "none" (nothing to execute)
  elif status != 'ok':
    kw['invalid_reason'] = 'invalid_output'
  elif gt_q1 in ('click', 'long_press'):
    kw['q1'] = gt_q1
    pt = _s0_point(rec, wh)
    if pt is not None:
      kw['tap'] = (int(pt[0]), int(pt[1]))
      kw['target_uid'], kw['target_ref'] = _target_ref(sc, pt[0], pt[1])
  elif gt_q1 == 'type':
    kw['q1'] = 'type'
    kw['argument'] = text if isinstance(text, str) else None
    kw['target_uid'], kw['target_ref'] = type_target_uid, type_target_ref
  elif gt_q1.startswith('swipe_'):
    kw['q1'] = gt_q1
    sw = dev.get('swipe')
    kw['swipe'] = [int(v) for v in sw] if isinstance(sw, list) else None
  elif gt_q1 == 'open_app':
    kw['q1'] = 'open_app'
    kw['argument'] = text if isinstance(text, str) else None
    kw['app_name'] = actions.resolve_app(text if isinstance(text, str) else None)
  elif gt_q1 == 'answer':
    kw['q1'] = 'answer'
    kw['argument'] = text if isinstance(text, str) else None
  else:  # back, home, wait
    kw['q1'] = gt_q1
  return types.ActionRecord(**kw)


def _notes_stub(s):
  s = (s or '').strip().lower()
  return not s or s.startswith('no important notes')


ARGUMENT_MODES = ('gt', 'description')
ARG_DESC_CHARS = 120


def standin_argument(op: dict, gt_q1, argument_mode: str = 'gt'):
  """Stand-in Argument (contract 7.2).

  'gt' (default): the Operator text for type / open_app / answer, else none. v4: this is what the
      A instruction asks live A to write ("For any other action write exactly: none"), so S1 hands B
      no hint the live prompt does not ask for; how often live A complies is logged per step
      (argument_check) and summarised (summarize_ab b.argument_compliance).
  'description' (ablation, mimics v2-era live A, which filled Argument on 17/17 non-argument device
      steps): non-argument steps get the Operator Description (cut to 120 chars) as Argument, so
      neither the prompt nor the mask can rule out type / open_app / answer.
  """
  if argument_mode not in ARGUMENT_MODES:
    raise ValueError(f'argument_mode must be one of {ARGUMENT_MODES}, got {argument_mode!r}')
  actions = _core()[0]
  if gt_q1 in ('type', 'open_app', 'answer'):
    return actions.normalize_argument(op.get('text') if isinstance(op.get('text'), str) else None)
  if argument_mode == 'description':
    d = ' '.join((op.get('description') or '').split())
    return actions.normalize_argument(_cut(d, ARG_DESC_CHARS)) if d else None
  return None


def standin_s0(t, rec, prev_rec, plan_text, notes_text, delta_mode, next_coord, gt_q1,
               argument_mode: str = 'gt'):
  """Stand-in update text for S0 step t (contract 7.2)."""
  prompts = _core()[3]
  actions = _core()[0]
  op = rec.get('operator') or {}
  # Observation from the previous step's Reflector (and Notetaker)
  if t == 0 or prev_rec is None:
    obs = 'The starting screen is shown.'
  else:
    refl = prev_rec.get('reflector') or {}
    outcome = refl.get('outcome')
    err = _cut(((refl.get('parsed') or {}).get('error_description') or ''), ERR_DESC_CHARS)
    if outcome == 'A':
      obs = f'Action {t} worked.'
    elif outcome == 'B':
      obs = f'Action {t} led to a wrong page: {err}'
    elif outcome == 'C':
      obs = f'Action {t} had no effect: {err}'
    else:
      ex = prev_rec.get('executed')
      done = ex is not None and not (ex or {}).get('error')
      obs = f'Action {t} was executed.' if done else f'Action {t} was not executed.'
    if notes_text:
      obs += f' Notes: {notes_text}'
  nxt = (op.get('description') or '').strip()
  if next_coord and gt_q1 in ('click', 'long_press'):
    c = op.get('coordinate_1000')
    if isinstance(c, (list, tuple)) and len(c) >= 2:
      nxt = nxt.rstrip()
      tail = '.' if nxt.endswith('.') else ''
      nxt = (nxt[:-1] if tail else nxt) + f' at ({int(round(float(c[0])))}, {int(round(float(c[1])))})' + tail
  arg = standin_argument(op, gt_q1, argument_mode)
  if delta_mode == 'next_only':
    return prompts.delta_standin_text('unchanged', 'unchanged', nxt, None, 'continue'), arg
  return prompts.delta_standin_text(obs, plan_text, nxt, arg, 'continue'), arg


def episodes_from_s0(run_dir: str, *, history: str = 'full', delta_mode: str = 'full',
                     next_coord: bool = False, tasks=None, keep_trees: bool = False,
                     argument_mode: str = 'gt') -> list[EpisodeEval]:
  """All episodes of an S0 run dir (or a dir that directly holds steps.jsonl), in file order."""
  actions, cands_mod, _, _, render, _ = _core()
  run_dir = os.path.abspath(run_dir)
  runner = os.path.join(run_dir, 'runner')
  if not os.path.isfile(os.path.join(runner, 'steps.jsonl')) and os.path.isfile(
      os.path.join(run_dir, 'steps.jsonl')):
    runner, run_dir = run_dir, os.path.dirname(run_dir)
  recs = _read_jsonl(os.path.join(runner, 'steps.jsonl'))
  success = _episode_success(run_dir)
  groups: dict = {}
  order = []
  for r in recs:
    if r.get('format') not in (None, 'jev.step.v1'):
      continue
    k = (r.get('task'), r.get('instance'), r.get('attempt'), r.get('episode_dir'))
    if tasks and r.get('task') not in tasks:
      continue
    if k not in groups:
      groups[k] = {}
      order.append(k)
    groups[k][r.get('step')] = r      # a duplicate step number keeps the last line
  out = []
  for k in order:
    task, instance, attempt, episode_dir = k
    steps = groups[k]
    nums = sorted(s for s in steps if isinstance(s, int))
    run_label = next(iter(steps.values())).get('run') or os.path.basename(run_dir)
    goal = next((steps[s].get('goal') for s in nums if steps[s].get('goal')), '') or ''
    ep = EpisodeEval(source='s0', run=run_label, task=task, instance=instance or 0,
                     attempt=attempt or 0, episode_dir=episode_dir, goal=goal,
                     episode_success=success.get((task, instance, attempt)))
    if nums != list(range(len(nums))):
      ep.warnings.append(f'non-contiguous steps {nums[:5]}...; replay follows file order')
    last_plan = None
    last_notes = None
    prev_rec = None
    prev_click = None
    hist: list = []
    last_step = nums[-1] if nums else None
    for t_i, s in enumerate(nums):
      rec = steps[s]
      t = t_i  # contiguous replay index (== s for well-formed runs)
      op = rec.get('operator') or {}
      # notes changed in the previous step?
      notes_text = None
      if prev_rec is not None:
        nt = prev_rec.get('notetaker') or {}
        if nt.get('called'):
          notes = ((nt.get('parsed') or {}).get('important_notes') or '').strip()
          if notes != (last_notes or '') and not _notes_stub(notes):
            notes_text = _cut(notes, 400)
          last_notes = notes
      # plan
      mg = rec.get('manager') or {}
      plan = ((mg.get('parsed') or {}).get('plan') or '').strip() if mg.get('called') else ''
      if plan and plan != last_plan:
        plan_text = plan
        last_plan = plan
      else:
        plan_text = 'unchanged' if (t > 0 or last_plan) else 'none'
      gt_q1, q1_status = gt.s0_q1(op) if op.get('called') else (None, 'excluded:not_called')
      delta_text, arg = standin_s0(t, rec, prev_rec, plan_text, notes_text, delta_mode,
                                   next_coord, gt_q1, argument_mode)
      # screen
      tree_rel = ((rec.get('states') or {}).get('before') or {}).get('tree')
      screen_rel = ((rec.get('states') or {}).get('before') or {}).get('screen')
      tree_abs = os.path.join(runner, tree_rel) if tree_rel else None
      sc = None
      forest = None
      wh = SCREEN_WH_DEFAULT
      if tree_abs and os.path.isfile(tree_abs):
        tree = _load_tree(tree_abs)
        wh = _screen_wh(rec, tree)
        forest = tree.get('forest')
        if forest is not None:
          sc = cands_mod.extract(forest, wh)
      # ground truth Q2 (also needed for the history line of a type step)
      point = _s0_point(rec, wh) if gt_q1 in ('click', 'long_press') else None
      q2_idx, q2_len, q2_status, q2_rule = gt.q2_ground_truth_ex(sc, gt_q1, point, prev_click)
      type_uid = type_ref = None
      if gt_q1 == 'type' and q2_idx is not None and gt.scored_strict(q2_rule):
        c = sc.candidates[q2_idx]
        type_uid, type_ref = c.uid, render.candidate_ref(c, sc.screen_wh)
      arec = _s0_action_record(rec, gt_q1, q1_status, sc, wh, type_uid, type_ref)
      action_desc = render.describe_action(arec)
      # inclusion
      skip = None
      if not op.get('called'):
        skip = 'finished_by_planner' if rec.get('finished_by_planner') else 'operator_not_called'
      elif not op.get('well_formed'):
        skip = 'operator_not_well_formed'
      elif rec.get('finished_by_planner'):
        skip = 'finished_by_planner'
      elif sc is None:
        skip = 'no_tree'
      item = None
      if skip is None:
        meta = {
            'operator_description': op.get('description'),
            'operator_action_json': op.get('action_json'),
            'operator_coordinate_1000': op.get('coordinate_1000'),
            'manager_plan': plan or None,
            'top_package': sc.top_package,
            'n_candidates': len(sc.candidates),
            'n_editable': sum(1 for c in sc.candidates if c.editable),
            'keyboard_visible': sc.keyboard_visible,
            'popup_active': sc.popup_active,
            'gt_label_source': (sc.candidates[q2_idx].label_source if q2_idx is not None else None),
            'gt_label_duplicate': _label_duplicate(sc, q2_idx),
            'gt_dropped_by': None,
            'swipe': None,
            'screen_wh': list(wh),
            'replay_index': t,
        }
        if q2_status == 'no_candidate_contains' and point is not None:
          meta['gt_dropped_by'] = dropped_reason(forest, wh, point[0], point[1])
        if gt_q1 and gt_q1.startswith('swipe_'):
          meta['swipe'] = swipe_meta(gt_q1, sc, _s0_swipe_start(rec, wh))
        refl = rec.get('reflector') or {}
        item = EvalItem(
            item_id=f's0:{run_label}/{episode_dir}/step{s:03d}', source='s0', run=run_label,
            task=task, instance=instance or 0, attempt=attempt or 0, episode_dir=episode_dir,
            step=s, goal=goal,
            history=list(hist) if history != 'none' else [],
            delta_text=delta_text, argument=arg, screen=sc.to_dict(), tree_path=tree_abs,
            screen_path=os.path.join(runner, screen_rel) if screen_rel else '',
            gt_q1=gt_q1, gt_q1_status=q1_status,
            gt_point=list(point) if point is not None else None,
            gt_q2_index=q2_idx, gt_q2_lenient=q2_len, gt_q2_status=q2_status, gt_q2_rule=q2_rule,
            gt_quality={'reflector_outcome': refl.get('outcome') if refl.get('called') else None,
                        'answer_step': gt_q1 == 'answer',
                        'last_step_of_success': bool(s == last_step and ep.episode_success),
                        'episode_success': ep.episode_success},
            meta=meta)
      ep.steps.append(StepEntry(step=t, delta_text=delta_text, action_desc=action_desc,
                                item=item, skip_reason=skip))
      hist.append(HistoryStep(step=t, delta_text=delta_text if history == 'full' else '',
                              action=arec, action_desc=action_desc))
      dev = rec.get('device_action') or {}
      prev_click = ((int(dev['x']), int(dev['y']))
                    if dev.get('action_type') == 'click' and dev.get('x') is not None else None)
      prev_rec = rec
    out.append(ep)
  return out


def items_from_s0(run_dir: str, *, history: str = 'full', delta_mode: str = 'full',
                  next_coord: bool = False, argument_mode: str = 'gt') -> Iterator[EvalItem]:
  for ep in episodes_from_s0(run_dir, history=history, delta_mode=delta_mode,
                             next_coord=next_coord, argument_mode=argument_mode):
    yield from ep.items()


# ----------------------------------------------------------------------------- probe source
def _probe_next(action, wh):
  """(gt_q1, next_text, argument) for a crawl action; None for actions that are not items."""
  render = _core()[4]
  t = action.get('type')
  if t == 'click':
    tg = action.get('target') or {}
    lab = (tg.get('label_with_descendants') or tg.get('content_description') or '').strip()
    lab = ' '.join(lab.split()).replace('"', "'")
    if lab:
      return 'click', f'Click "{lab}".', None
    x1, y1 = render.norm_pos(action['x'], action['y'], wh)
    return 'click', f'Click the element at ({x1}, {y1}).', None
  if t == 'back':
    return 'back', 'Go back.', None
  if t == 'open_app':
    app = action.get('app_name') or ''
    return 'open_app', f'Open the {app} app.', app
  return None


def episodes_from_probe(probe_dir: str = PROBE_DIR, *, history: str = 'full',
                        tasks=None) -> list[EpisodeEval]:
  actions, cands_mod, _, prompts, render, types = _core()
  probe_dir = os.path.abspath(probe_dir)
  states = _read_jsonl(os.path.join(probe_dir, 'states.jsonl'))
  forests = {}
  with open(os.path.join(probe_dir, 'forests.jsonl'), encoding='utf-8') as f:
    for line in f:
      d = json.loads(line)
      forests[d['state_id']] = d['forest']
  goals = {d['task']: d.get('goal') or '' for d in _read_jsonl(os.path.join(probe_dir, 'tasks.jsonl'))}
  by_task: dict = {}
  order = []
  for s in states:
    if tasks and s['task'] not in tasks:
      continue
    if s['task'] not in by_task:
      by_task[s['task']] = []
      order.append(s['task'])
    by_task[s['task']].append(s)
  out = []
  for task in order:
    seq = sorted(by_task[task], key=lambda s: s['step'])
    ep = EpisodeEval(source='synthetic', run='probe', task=task, instance=0, attempt=0,
                     episode_dir=f'crawl_{task}', goal=goals.get(task, ''), episode_success=None)
    hist = []
    t = 0
    for k in range(1, len(seq)):
      prev, cur = seq[k - 1], seq[k]
      if cur['step'] != prev['step'] + 1:
        ep.warnings.append(f'gap before {cur["state_id"]}')
      action = cur.get('action') or {}
      wh = tuple(prev.get('logical_screen_size') or SCREEN_WH_DEFAULT)
      nx = _probe_next(action, wh)
      if nx is None:
        continue
      gt_q1, next_text, arg = nx
      forest = forests.get(prev['state_id'])
      sc = cands_mod.extract(forest, wh) if forest is not None else None
      obs = 'The starting screen is shown.' if t == 0 else f'Action {t} worked.'
      plan = '1. Carry out the request step by step.' if t == 0 else 'unchanged'
      delta_text = prompts.delta_standin_text(obs, plan, next_text,
                                              actions.normalize_argument(arg), 'continue')
      point = (int(action['x']), int(action['y'])) if gt_q1 == 'click' else None
      q2_idx, q2_len, q2_status, q2_rule = gt.q2_ground_truth_ex(sc, gt_q1, point, None)
      kw = dict(q1=gt_q1, via='s0', target_uid=None, target_ref=None, tap=None, argument=None,
                app_name=None, swipe=None, swipe_rule=None, type_mode=None,
                json_action={k2: v for k2, v in action.items() if k2 in ('type', 'x', 'y', 'app_name')},
                executed=True, error=None, invalid_reason=None)
      if gt_q1 == 'click':
        kw['tap'] = point
        kw['target_uid'], kw['target_ref'] = _target_ref(sc, point[0], point[1])
      elif gt_q1 == 'open_app':
        kw['argument'] = arg
        kw['app_name'] = actions.resolve_app(arg)
      arec = types.ActionRecord(**kw)
      action_desc = render.describe_action(arec)
      item = None
      skip = None
      if sc is None:
        skip = 'no_tree'
      else:
        meta = {
            'operator_description': next_text, 'operator_action_json': action,
            'operator_coordinate_1000': (list(render.norm_pos(point[0], point[1], wh))
                                         if point else None),
            'manager_plan': None, 'top_package': sc.top_package,
            'n_candidates': len(sc.candidates),
            'n_editable': sum(1 for c in sc.candidates if c.editable),
            'keyboard_visible': sc.keyboard_visible, 'popup_active': sc.popup_active,
            'gt_label_source': sc.candidates[q2_idx].label_source if q2_idx is not None else None,
            'gt_label_duplicate': _label_duplicate(sc, q2_idx),
            'gt_dropped_by': (dropped_reason(forest, wh, point[0], point[1])
                              if q2_status == 'no_candidate_contains' else None),
            'swipe': None, 'screen_wh': list(wh), 'replay_index': t,
            'probe_state_screen': prev['state_id'], 'probe_state_action': cur['state_id'],
            'probe_target': action.get('target'),
        }
        item = EvalItem(
            item_id=f'synthetic:probe/{ep.episode_dir}/step{t:03d}', source='synthetic',
            run='probe', task=task, instance=0, attempt=0, episode_dir=ep.episode_dir, step=t,
            goal=ep.goal, history=list(hist) if history != 'none' else [],
            delta_text=delta_text, argument=actions.normalize_argument(arg),
            screen=sc.to_dict(), tree_path=f'{os.path.join(probe_dir, "forests.jsonl")}#{prev["state_id"]}',
            screen_path=os.path.join(probe_dir, prev.get('screenshot') or ''),
            gt_q1=gt_q1, gt_q1_status='ok', gt_point=list(point) if point else None,
            gt_q2_index=q2_idx, gt_q2_lenient=q2_len, gt_q2_status=q2_status, gt_q2_rule=q2_rule,
            gt_quality={'reflector_outcome': None, 'answer_step': False,
                        'last_step_of_success': False, 'episode_success': None},
            meta=meta)
      ep.steps.append(StepEntry(step=t, delta_text=delta_text, action_desc=action_desc,
                                item=item, skip_reason=skip))
      hist.append(HistoryStep(step=t, delta_text=delta_text if history == 'full' else '',
                              action=arec, action_desc=action_desc))
      t += 1
    out.append(ep)
  return out


def items_from_probe(probe_dir: str = PROBE_DIR, *, history: str = 'full') -> Iterator[EvalItem]:
  for ep in episodes_from_probe(probe_dir, history=history):
    yield from ep.items()


# ----------------------------------------------------------------------------- summary
def summarize_items(episodes: list) -> dict:
  """items_summary.json content: counts by inclusion, Q1/Q2 status and GT rule."""
  from collections import Counter  # pylint: disable=import-outside-toplevel
  n_steps = 0
  skip = Counter()
  q1s = Counter()
  q2s = Counter()
  rules = Counter()
  q2s_by_type: dict = {}
  dropped = Counter()
  n_items = 0
  hit_rate_num = hit_rate_den = 0
  warnings = []
  for ep in episodes:
    warnings += [f'{ep.key}: {w}' for w in ep.warnings]
    for st in ep.steps:
      n_steps += 1
      if st.item is None:
        skip[st.skip_reason] += 1
        continue
      it = st.item
      n_items += 1
      q1s[it.gt_q1_status if it.gt_q1_status != 'ok' else f'ok:{it.gt_q1}'] += 1
      q2s[it.gt_q2_status] += 1
      if it.gt_q2_rule:
        rules[it.gt_q2_rule] += 1
      if it.gt_q1 in ('click', 'long_press', 'type'):
        q2s_by_type.setdefault(it.gt_q1, Counter())[it.gt_q2_status] += 1
      if it.gt_q1 in ('click', 'long_press') and it.gt_q2_status in ('ok', 'no_candidate_contains'):
        hit_rate_den += 1
        hit_rate_num += it.gt_q2_status == 'ok'
      db = it.meta.get('gt_dropped_by')
      if db:
        dropped[db['reason']] += 1
  return {
      'n_episodes': len(episodes), 'n_steps': n_steps, 'n_items': n_items,
      'skipped': dict(skip), 'gt_q1_status': dict(q1s), 'gt_q2_status': dict(q2s),
      'gt_q2_status_by_type': {k: dict(v) for k, v in q2s_by_type.items()},
      'gt_q2_rule': dict(rules),
      'click_point_in_candidate': {'n': hit_rate_den, 'hit': hit_rate_num,
                                   'rate': (hit_rate_num / hit_rate_den) if hit_rate_den else None},
      'gt_dropped_by': dict(dropped),
      'warnings': warnings,
  }
