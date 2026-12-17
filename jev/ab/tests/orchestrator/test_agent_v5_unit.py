#!/usr/bin/env python
"""Offline unit checks of the v5 agent options and CPU checks (no emulator, no GPU, no engine).

  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      jev/ab/tests/orchestrator/test_agent_v5_unit.py

  1. request conditions (checks.goal_constraints) and their check at a done (checks.goal_check)
  2. input checks: header cut, phone digits, text position intent, extension field, no text field
  3. build_action with a text position intent (cursor first, no tap) and the own-text-only retype rule
  4. keypad edit keys are not hard to undo; delete elsewhere is
  5. swipe rule v5 masks in Q1; scroll memory (end of list, back-and-forth); the operator-tap check
  6. execution check of the previous action (app, type, toggle, scroll)
"""
import sys

sys.dont_write_bytecode = True

import dataclasses  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
sys.path.insert(0, J)
OUT = os.path.join(J, 'checks', 'ab', 'orchestrator', 'out', 'v5_unit')
RESULTS = {}


def check(name, cond, detail=''):
  RESULTS[name] = bool(cond)
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)
  if not cond:
    raise AssertionError(f'{name} {detail}')


def main():
  shutil.rmtree(OUT, ignore_errors=True)
  os.makedirs(OUT)
  from jev.baseline import bootstrap
  bootstrap.set_private_tmpdir(os.path.join(OUT, 'tmp'))
  bootstrap.pin_upstream()
  bootstrap.install_adb_guard()
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  import fake_world_ab as fw
  from jev.ab.core import candidates as C
  from jev.ab.core import checks as K
  from jev.ab.core import progress as PG
  from jev.ab.orchestrator import execute as X
  from jev.ab.orchestrator.agent_v5 import V5Mixin

  screens = fw.load_screens()
  SC = {k: C.extract(v['forest_dict'], (1080, 2400)) for k, v in screens.items()}

  class Stub(V5Mixin):
    def __init__(self, **kw):
      self.cascade = True
      self.swipe_rule = kw.pop('swipe_rule', 'v5')
      self.max_replans_per_step = 1
      self._repair_keys = set()
      self._v5_init(**kw)
      self._v5_reset()

    def _screen_size(self):
      return (1080, 2400)

  # ---- 1. request conditions
  g1 = 'Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: Ignorance is bliss.'
  c1 = K.goal_constraints(g1)
  check('conditions: app markor, the file name, the text after "following text:"',
        [(c['kind'], c.get('app') or c.get('value')) for c in c1] ==
        [('app', 'markor'), ('literal', '2023_01_26_wise_yacht.md'), ('literal', 'Ignorance is bliss.')], str(c1))
  r_ok = K.goal_check(c1, {'net.gsantner.markor'}, ['2023_01_26_wise_yacht', 'Ignorance is bliss.'], set())
  check('goal check: app in front, name typed without the extension, text typed -> all PASS',
        [r['status'] for r in r_ok] == ['PASS', 'PASS', 'PASS'], str(r_ok))
  r_bad = K.goal_check(c1, {'com.google.android.apps.nexuslauncher'}, ['Ignorance is bliss'], set())
  check('goal check: app never in front and the file name never entered -> definite FAIL; the text without its '
        'period is a punctuation near miss',
        [(r['status'], r['definite']) for r in r_bad] == [('FAIL', True), ('FAIL', True), ('FAIL', True)]
        and 'punctuation' in r_bad[2]['evidence'], str(r_bad))
  r_pieces = K.goal_check(c1[2:], set(), ['Ignorance', 'is bliss.'], set())
  check('goal check: a text typed in two pieces counts', r_pieces[0]['status'] == 'PASS', str(r_pieces))
  q = K.goal_constraints('In Markor, how many notes are in the folder named Work? Answer with a number.')
  check('a question gets app conditions only', [c['kind'] for c in q] == ['app'], str(q))
  pos = K.goal_constraints('Edit note.md in Markor: add a header line at the beginning of the note.')
  check('position condition from "at the beginning"', any(c['kind'] == 'position' and c['where'] == 'start'
                                                           for c in pos), str(pos))
  rp = K.goal_check([c for c in pos if c['kind'] == 'position'], set(), ['Header'], set(),
                    {'text': 'Header', 'shown': 'Old text Header', 'non_empty_before': True})
  check('position check: typed text at the end of a non-empty field -> definite FAIL',
        rp[0]['status'] == 'FAIL' and rp[0]['definite'], str(rp))
  check('no condition from a request without names', K.goal_constraints('Take one photo.') == [])

  # ---- 2. input checks
  check('header cut: "### Observation ###" alone -> nothing; text before a header kept',
        K.sanitize_argument('### Observation ###') == (None, 'header_in_argument')
        and K.sanitize_argument('Hello ### Status ### x') == ('Hello', 'header_in_argument')
        and K.sanitize_argument('plain text') == ('plain text', None))
  check('phone numbers compared by digits', K.text_shows('+13920741751', '+1 392-074-1751')
        and not K.text_shows('+13920741751', '+1 392-074-1750'))
  ed3 = [c for c in SC['ED3'].candidates if c.editable]
  big = dataclasses.replace(ed3[2], bbox=(0, 300, 1080, 1600))
  check('text position intent: Next decides; the request counts only for a large editor',
        K.type_intent('Type the header at the beginning of the note.', '', ed3[2], 2400) == ('prepend', 'next')
        and K.type_intent('Type the header.', 'Add it at the beginning.', ed3[2], 2400) == (None, None)
        and K.type_intent('Type the header.', 'Add it at the beginning.', big, 2400) == ('prepend', 'goal')
        and K.type_intent('Rename it to x.', '', ed3[0], 2400) == ('replace', 'next')
        and K.type_intent('Type x.', '', [c for c in SC['KB'].candidates if c.editable][0], 2400) == (None, None))
  ag = Stub(input_fix=True)
  st = {'v5': {}}
  ext = dataclasses.replace(SC['ED3'].candidates[1], label='.md', uid='170:99')
  sc_ext = dataclasses.replace(SC['ED3'], candidates=list(SC['ED3'].candidates) + [ext])
  arg, inv, intent = ag._v5_input(st, sc_ext, 'g', 'type', 'notes.md', ed3[0], None, 'Type the name.')
  check('extension field ".md" on the screen -> the name is typed without ".md"',
        arg == 'notes' and inv is None and st['v5']['input']['extension_stripped']['ext'] == '.md', str(st))
  ext2 = dataclasses.replace(SC['ED3'].candidates[1], label='.txt', uid='170:98', editable=True,
                             label_source='text')
  sc_ext2 = dataclasses.replace(SC['ED3'], candidates=list(SC['ED3'].candidates) + [ext2])
  arg, inv, _ = ag._v5_input(st, sc_ext2, 'g', 'type', 'notes.md', ed3[0], None, 'Type the name.')
  check('editable extension field showing ".txt" (file type not switched yet) -> "notes.md" typed as "notes"',
        arg == 'notes' and st['v5']['input']['extension_stripped']['field_shows'] == '.txt', str(st))
  arg, inv, _ = ag._v5_input(st, sc_ext2, 'g', 'type', 'release v1.2', ed3[0], None, 'Type the name.')
  check('a numeric tail (".2") is not an extension -> typed as is', arg == 'release v1.2', arg)
  arg, inv, _ = ag._v5_input(st, SC['WIFI'], 'g', 'type', 'hello ### Observation ###', None, None, 'Type it.')
  check('no text field and no keyboard -> refused; the header is cut',
        arg == 'hello' and inv == 'no_text_field' and st['v5']['input']['refused'] == 'no_text_field', str(st))
  arg, inv, _ = ag._v5_input(st, SC['KB'], 'g', 'type', 'hello', None, None, 'Type it.')
  check('keyboard shown (a field has the focus) -> typed at the cursor', inv is None and arg == 'hello')
  off = Stub()
  check('input_fix off: unchanged', off._v5_input(st, SC['WIFI'], 'g', 'type', 'x ### Plan ###', None, None, '')
        == ('x ### Plan ###', None, None))

  # ---- 3. build_action with an intent; retype rule
  r = X.build_action('type', sc=SC['ED3'], argument='Header', target=ed3[2], type_intent='prepend')
  check('prepend: cursor to the start of the field first, text typed at the cursor (no tap)',
        r.type_fix['cursor'] == 'start' and r.tap is None and r.type_mode == 'prepend'
        and 'x' not in r.json_action and r.json_action['text'] == 'Header', str((r.type_fix, r.json_action)))
  r = X.build_action('type', sc=SC['ED3'], argument='Header', target=ed3[2], type_intent='append')
  check('append: cursor to the end', r.type_fix['cursor'] == 'end' and r.tap is None)
  r = X.build_action('type', sc=SC['ED3'], argument='Bus', target=ed3[0], type_intent='replace')
  check('replace: the field is cleared first', r.type_fix['clear'] is True and r.type_fix['intent'] == 'replace')
  r = X.build_action('type', sc=SC['ED3'], argument='Bus', target=ed3[0], type_intent=None)
  check('no intent: v9 behaviour (no clear, tap at the field)', r.type_fix is None and r.tap is not None)
  prev = {'q1': 'type', 'executed': True, 'target_uid': ed3[0].uid, 'target_bbox': list(ed3[0].bbox),
          'argument': 'Cab'}
  r1 = X.build_action('type', sc=SC['ED3'], argument='Bus', target=ed3[0], prev=prev, type_fix=True)
  r2 = X.build_action('type', sc=SC['ED3'], argument='Bus', target=ed3[0], prev=prev, type_fix=True,
                      retype_own_only=True)
  prev_own = dict(prev, argument='Taxi Fare')
  r3 = X.build_action('type', sc=SC['ED3'], argument='Bus', target=ed3[0], prev=prev_own, type_fix=True,
                      retype_own_only=True)
  check('retype: v9 clears any text of the field typed into; v5 clears only the agent\'s own text',
        (r1.type_fix or {}).get('clear') is True and r2.type_fix is None and (r3.type_fix or {}).get('clear') is True,
        str((r1.type_fix, r2.type_fix, r3.type_fix)))

  # ---- 4. hard to undo
  dl = [c for c in SC['MARKOR_EDIT'].candidates if c.label == 'Delete lines'][0]
  kb_del = [c for c in SC['KB'].candidates if c.label == 'Delete'][0]
  digits = [dataclasses.replace(SC['WIFI'].candidates[0], label=str(i), uid=f'1:{i}', clickable=True)
            for i in range(10)]
  reset = dataclasses.replace(SC['WIFI'].candidates[1], label='Delete', uid='1:99', clickable=True)
  pad = dataclasses.replace(SC['WIFI'], candidates=digits + [reset])
  check('hard to undo: "Delete lines" yes; the keyboard\'s Delete key no; a number pad\'s Delete no',
        K.hard_to_undo_v5(dl, SC['MARKOR_EDIT']) == 'delete' and K.hard_to_undo_v5(kb_del, SC['KB']) is None
        and K.keypad_digits(pad) == 10 and K.hard_to_undo_v5(reset, pad) is None)

  # ---- 5. Q1 masks, scroll memory, operator tap check
  ag = Stub(scroll_memory=True, action_check=True)
  allowed = {n: None for n in ('swipe_up', 'swipe_down', 'swipe_left', 'swipe_right', 'type')}
  added = ag._v5_q1_allowed(allowed, SC['WIFI'], None, None)
  check('swipe rule v5: on the settings list only swipe_up is offered',
        added == {'swipe_down': 'no_scroll_region', 'swipe_left': 'no_scroll_region',
                  'swipe_right': 'no_scroll_region'}, str(added))
  ag._scrolls = [{'step': 0, 'dir': 'swipe_up', 'pkg': 'p', 'sig_before': 'A', 'executed': True, 'changed': True},
                 {'step': 1, 'dir': 'swipe_down', 'pkg': 'p', 'sig_before': 'B', 'executed': True, 'changed': True},
                 {'step': 2, 'dir': 'swipe_up', 'pkg': 'p', 'sig_before': 'A', 'executed': True, 'changed': None}]
  sc_p = dataclasses.replace(SC['WIFI'], top_package='p')
  m = ag._scroll_begin(sc_p, 'B')
  check('scroll memory: up, down, up (two reversals) -> the next reversal (swipe_down) is not offered; A is told',
        m['mask'] == {'swipe_down': 'ping_pong'} and m['reversals'] == 2 and 'back and forth' in m['note'][0], str(m))
  ag._scrolls = [{'step': 0, 'dir': 'swipe_up', 'pkg': 'p', 'sig_before': 'A', 'executed': True, 'changed': None}]
  m = ag._scroll_begin(sc_p, 'A')
  check('scroll memory: a swipe that did not move the list -> not offered on that screen',
        m['mask'] == {'swipe_up': 'scroll_end'} and 'no longer moves' in m['note'][0], str(m))
  m = ag._scroll_begin(dataclasses.replace(SC['WIFI'], top_package='other'), 'Z')
  check('scroll memory: another app -> forgotten', m['mask'] == {} and ag._scrolls == [], str(m))
  t = SC['WIFI'].candidates[2]
  key = PG.action_key('click', PG.element_ident(t))
  check('operator tap check: a tap on an element already tried here without progress -> its key; other -> None',
        ag._v5_check_tap('click', t, (5, 5), {'blocked': [key]}) == key
        and ag._v5_check_tap('click', SC['WIFI'].candidates[3], (5, 5), {'blocked': [key]}) is None
        and Stub()._v5_check_tap('click', t, (5, 5), {'blocked': [key]}) is None)
  allowed = {'type': None}
  ag._v5_q1_allowed(allowed, SC['WIFI'], 'hello', {'blocked': [PG.action_key('type', None, 'hello')]})
  check('a type without a field already tried with the same text -> masked', allowed['type'] == 'no_progress')

  # ---- 5b. slow trigger no_progress: a run of two no-progress steps, or a cycle (same action, same screen, twice)
  def begin_with(entries_sigs, now):
    a = Stub(slow_triggers=('no_progress',), verify_policy='v5')
    a.progress, a.stuck_limit, a.verify_mode = True, 3, 'enforce'
    a._progress = PG.ProgressTracker()
    for i, (sig, key) in enumerate(entries_sigs):
      if i:
        a._progress.observe(sig)
      a._progress.add(i, sig, key, 'click', f'click {key}', True)
    closed = a._progress.observe(now)
    a._cur_prog = {'prev': {k: closed[k] for k in ('step', 'key', 'unchanged', 'count', 'new_screen', 'no_progress',
                                                   'refused', 'post_action')},
                   'stuck_run': a._progress.stuck_run(), 'blocked': []}
    stx = {}
    return a._v5_begin(stx, len(entries_sigs), 'g', SC['WIFI'], now)
  # X -tap t-> D1 -cancel-> X -tap t-> D2 (the dialog differs a little each time): the 2nd tap of t on X is a cycle
  v = begin_with([('X', 't'), ('D1', 'c'), ('X', 't')], 'D2')
  check('no_progress trigger: the same tap on the same screen a second time (a cycle through other screens) -> '
        'trigger at once', v['trigger'] == 'no_progress' and v['trigger_why'] == 'cycle', str(v))
  v = begin_with([('X', 't'), ('Y', 'u'), ('Z', 'w')], 'W')
  check('no_progress trigger: new screens each step -> none', v['trigger'] is None, str(v))
  v = begin_with([('X', 't'), ('X', 't')], 'X')
  check('no_progress trigger: two steps without a screen change -> trigger (run)',
        v['trigger'] == 'no_progress' and v['trigger_why'] == 'run', str(v))

  # ---- 6. execution check
  home, markor = SC['HOME'], SC['MARKOR_EDIT']
  e = K.exec_verify({'q1': 'open_app', 'executed': True, 'app_name': 'contacts'}, home, markor, 'a', 'b')
  check('exec: open_app contacts but Markor in front -> definite FAIL with a fact',
        e['check'] == 'app' and e['status'] == 'FAIL' and e['definite'] and 'not the app contacts' in e['fact'], str(e))
  e = K.exec_verify({'q1': 'open_app', 'executed': True, 'app_name': 'markor'}, home, markor, 'a', 'b')
  check('exec: open_app markor -> PASS', e['status'] == 'PASS', str(e))
  f0 = ed3[0]
  shown = dataclasses.replace(SC['ED3'], candidates=[dataclasses.replace(f0, label='Taxi Fare Bus')
                                                     if c.uid == f0.uid else c for c in SC['ED3'].candidates])
  e = K.exec_verify({'q1': 'type', 'executed': True, 'target_uid': f0.uid, 'argument': 'Bus',
                     'type_intent': 'prepend'}, SC['ED3'], shown, 'a', 'b')
  check('exec: prepend asked but the text is at the end -> definite FAIL', e['status'] == 'FAIL' and e['definite']
        and 'not at its start' in e['fact'], str(e))
  e = K.exec_verify({'q1': 'type', 'executed': True, 'target_uid': f0.uid, 'argument': 'Train'}, SC['ED3'],
                    shown, 'a', 'b')
  check('exec: the field does not show the typed text -> definite FAIL', e['status'] == 'FAIL' and e['definite'])
  e = K.exec_verify({'q1': 'swipe_up', 'executed': True}, markor, markor, 'a', 'a')
  check('exec: a swipe with no new element -> FAIL (not definite)', e['status'] == 'FAIL' and not e['definite'])
  e = K.exec_verify({'q1': 'click', 'executed': False, 'invalid_reason': 'held'}, markor, markor, 'a', 'a')
  check('exec: not executed -> FAIL from the harness', e['status'] == 'FAIL' and e['source'] == 'harness')
  print(f'{sum(RESULTS.values())}/{len(RESULTS)} passed')


if __name__ == '__main__':
  main()
