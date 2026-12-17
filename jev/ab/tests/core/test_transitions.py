#!/usr/bin/env python
"""v6 stage 1: core.transitions on a small simulated device (no emulator, no GPU, no engine).

  python jev/ab/tests/core/test_transitions.py

A list app: list -> detail (delete icon) -> confirm dialog (looks the same for every item) -> list. The cases are the
ones the v6 brief asks for (section 6) plus those found in the recorded runs (checks/ab/v6/replay).
"""
import os
import sys
from types import SimpleNamespace as NS

sys.dont_write_bytecode = True
J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, J)

from jev.ab.core import checks as K  # noqa: E402
from jev.ab.core import progress as PG  # noqa: E402
from jev.ab.core import transitions as T  # noqa: E402

N = [0]


def check(name, cond, detail=''):
  N[0] += 1
  print(f'[{"PASS" if cond else "FAIL"}] {name} {detail if not cond else ""}', flush=True)
  if not cond:
    raise AssertionError(f'{name} {detail}')


def el(label, box, etype='Item', editable=False, checkable=False, checked=False, context='', source='text'):
  return NS(uid=f'1:{etype}:{"" if editable else label}:{box[1]}', etype=etype, label=label, bbox=tuple(box), editable=editable,
            checkable=checkable, checked=checked, context=context, window_kind='app', label_source=source,
            tap=((box[0] + box[2]) // 2, (box[1] + box[3]) // 2))


def screen(els, pkg='app.x', modal=False):
  return NS(candidates=list(els), top_package=pkg, popup_modal=modal, screen_wh=(1080, 2400))


def rows(items, top=276):
  return [el(x, (0, top + 186 * k, 1080, top + 186 * k + 184)) for k, x in enumerate(items)]


def lst(items, **kw):
  return screen([el('Filter', (953, 138, 1080, 264), 'Icon')] + rows(items), **kw)


def detail(item):
  return screen([el('', (880, 640, 920, 740), 'Icon', context='delete'), el('Close', (900, 560, 940, 610), 'Icon button'),
                 el(item, (42, 800, 1038, 900), 'Text')])


DIALOG = screen([el('CANCEL', (560, 2144, 1030, 2288), 'Button'), el('CONFIRM', (40, 2144, 530, 2288), 'Button')])


def sig(sc):
  return str(hash(tuple((c.etype, c.label, c.bbox, c.checked) for c in sc.candidates) + (sc.top_package,)))


class Run:
  """Feeds screens and actions to the v6 tracker and the v5 one."""

  def __init__(self):
    self.t, self.old, self.k, self.last = T.TransitionTracker(), PG.ProgressTracker(), 0, None

  def see(self, sc):
    self.sc, self.s = sc, sig(sc)
    ev = None
    if self.last is not None:
      p, psc, psig = self.last
      ev = K.exec_verify(p, psc, sc, psig, self.s, None)
      self.look = self.t.preview(self.s, sc, ev)
    self.snap = self.t.snapshots.observe(sc)
    e = self.t.observe(self.s, sc, ev)
    self.old.observe(self.s)
    return e

  def key(self, q1, target=None, arg=None, app=None):
    return PG.action_key(q1, PG.element_ident(target), arg, app)

  def get(self, label, etype=None):
    return next(c for c in self.sc.candidates if c.label == label and etype in (None, c.etype))

  def blocked(self, q1, target=None, arg=None):
    k = self.key(q1, target, arg)
    return k in self.t.blocked(self.s), k in self.old.blocked(self.s)

  def do(self, q1, target=None, arg=None, risky=None, executed=True, refused=None, error=None, app=None):
    k = self.key(q1, target, arg, app)
    at = self.t.begin_attempt(self.k, self.snap, k, target)
    if executed:
      assert self.t.send_once(at)
    e = self.t.add(self.k, self.s, k, q1, f'{q1} {target.label if target else ""}'.strip(), executed, refused=refused,
                   sc=self.sc, target=target, argument=arg, risky=risky, error=error, attempt=at)
    self.old.add(self.k, self.s, k, q1, q1, executed, refused=refused)
    self.last = ({'q1': q1, 'executed': executed, 'target_uid': target.uid if target else None, 'argument': arg,
                  'app_name': app, 'type_intent': None, 'invalid_reason': refused}, self.sc, self.s)
    self.k += 1
    return e

  def tap(self, label, **kw):
    return self.do('click', self.get(label), **kw)


# ---------------------------------------------------------------- lists
check('rows: a label that got more words is the same row; another file name is not',
      T.same_row('File a.md', 'File a.md 10/15/2023, 15:34') and not T.same_row('File bold', 'File bold_edited'))
B = ['Taxi', 'Ride', 'Flight', 'Books']
LC = T.list_change
check('list: removed / unchanged / other removed / scrolled away',
      LC(B, 1, ['Taxi', 'Flight', 'Books', 'New'])[0] == 'removed' and LC(B, 1, B)[0] == 'unchanged'
      and LC(B, 1, ['Taxi', 'Ride', 'Books']) == ('other_removed', 'Flight')
      and LC(B, 1, ['X', 'Y', 'Z'])[0] == 'not_visible')
check('list: a row added above is not a removal', LC(['x1', 'x2', 'x3'], 0, ['new', 'x1', 'x2', 'x3'])[0] == 'present')
check('list: the cut-off last row may change its label; the list moving down to fill its end is a removal',
      LC(['Flight', 'Well', 'Books', 'Health | 1'], 0, ['Well', 'Books', 'Health | Oct 5 | 1', 'Sem'])[0] == 'removed'
      and LC(['a', 'b', 'c', 'J', 'J'], 3, ['z', 'a', 'b', 'c', 'J'])[0] == 'removed')
check('list: a twin with the same label is no evidence that the row is still there',
      LC(['J', 'J', 'q'], 0, ['J', 'z', 'q'])[0] == 'not_visible')
check('list: several rows gone with the subject, toolbar row in another mode',
      LC(['Delete | More', 'Folder ..', 'Sel a', 'Sel b', 'File c'], 4, ['Markor', 'Folder ..'])[0] == 'removed')

# ---------------------------------------------------------------- ExpenseDeleteMultiple s1-s11
r = Run()
items = ['Taxi | 237', 'Ride | 290', 'Flight | 97', 'Books | 12', 'Rent | 800']
r.see(lst(items))
sent = []
for n, x in enumerate(items[:3]):
  r.tap(x)
  r.see(detail(x))
  r.tap('', risky='delete')
  r.see(DIALOG)
  b6, b5 = r.blocked('click', r.get('CONFIRM'))
  check(f'delete {n + 1}/3: CONFIRM is offered for "{x}" (v5 blocks the third one)', not b6 and b5 == (n == 2))
  e = r.tap('CONFIRM')
  sent.append((e['target_key'], e['attempt_id']))
  e = r.see(lst([y for y in items if y not in items[:n + 1]]))
  check(f'delete {n + 1}/3: confirmed by the list, no second look', e['outcome'] == T.CONFIRMED
        and e['evidence'] == 'item_removed' and r.look == (T.CONFIRMED, False), str((e, r.look)))
check('3 deletes: 3 attempts, all for different items', len(set(sent)) == 3 and len({a for _, a in sent}) == 3)
check('ledger: three items removed, three epochs, no cycle', len(r.t.facts) == 3 and r.t.epoch == 3 and not r.t.cycles)

# ---------------------------------------------------------------- the list still shows the item: no automatic re-send
r = Run()
r.see(lst(['a.mp3 | 21 B', 'b.mp3 | 22 B', 'c.mp3 | 23 B']))
for n in range(2):
  r.do('long_press', r.get('b.mp3 | 22 B'))
  r.see(screen([el('Delete', (800, 138, 900, 264), 'Icon')] + rows(['a.mp3 | 21 B', 'b.mp3 | 22 B', 'c.mp3 | 23 B'])))
  r.tap('Delete', risky='delete')
  r.see(screen([el('CANCEL', (500, 1200, 700, 1300), 'Button'), el('OK', (800, 1200, 900, 1300), 'Button')]))
  if n == 1:
    check('stale list: the same delete is not offered a second time', 'risky_resend' in
          r.t.blocked_why(r.s).values() and r.blocked('click', r.get('OK'))[0])
    break
  r.tap('OK')
  e = r.see(lst(['a.mp3 | 21 B', 'b.mp3 | 22 B', 'c.mp3 | 23 B']))
  check('stale list: ambiguous, wants a second look, A is told', e['outcome'] == T.AMBIGUOUS
        and e['evidence'] == 'still_listed' and r.look == (T.AMBIGUOUS, True)
        and any('still shows' in x for x in r.t.note_lines()), str((e, r.look, r.t.note_lines())))

# ---------------------------------------------------------------- another item went away
r = Run()
r.see(lst(['A1', 'B1', 'C1', 'D1']))
r.tap('B1')
r.see(detail('B1'))
r.tap('', risky='delete')
r.see(DIALOG)
r.tap('CONFIRM')
e = r.see(lst(['A1', 'B1', 'D1']))
check('another item removed: effect_mismatch, not a success', e['effect_mismatch'] == 'other_item'
      and e['outcome'] == T.AMBIGUOUS and not r.t.facts, str(e))

# ---------------------------------------------------------------- cycles
A_, B_, C_ = lst(['x1', 'x2', 'x3']), screen([el('M1', (500, 300, 900, 400)), el('M2', (500, 420, 900, 520))]), \
    screen([el('Deep', (100, 500, 900, 600), 'Button')])
r = Run()
r.see(A_); r.tap('x1'); r.see(B_); r.do('back'); e = r.see(A_)
check('A -> B -> A: the same tap is not offered again, another one is', r.blocked('click', r.get('x1'))[0]
      and not r.blocked('click', r.get('x2'))[0] and e['cycle']['length'] == 2
      and any('led back' in x for x in r.t.note_lines()))
r = Run()
r.see(A_); r.tap('x1'); r.see(B_); r.tap('M1'); r.see(C_); r.do('back'); e = r.see(A_)
check('A -> B -> C -> A: opening the menu again is allowed', e['cycle']['length'] == 3
      and not r.blocked('click', r.get('x1'))[0])
r.tap('x1'); r.see(B_)
check('... the entry that led nowhere is not offered, the other entry is', r.blocked('click', r.get('M1'))[0]
      and not r.blocked('click', r.get('M2'))[0])
r.tap('M2'); r.see(C_); r.do('back'); r.see(A_)
check('... after the second round the first tap is not offered either', r.blocked('click', r.get('x1'))[0])
up, down = lst(['x1', 'x2', 'x3']), lst(['x3', 'x4', 'x5'])
r = Run()
r.see(up); r.do('swipe_up'); r.see(down); r.do('swipe_down'); r.see(up)
check('reverse scroll: one round is allowed', not r.blocked('swipe_up')[0])
r.do('swipe_up'); r.see(down); r.do('swipe_down'); r.see(up)
check('reverse scroll: not after the second round', r.blocked('swipe_up')[0])
r = Run()
r.see(A_); r.tap('x1'); r.see(B_)
fld = el('Name', (100, 600, 900, 700), 'Text field', editable=True, source='hint')
form = screen([fld, el('OK', (800, 1200, 900, 1300), 'Button')])
r.tap('M1'); r.see(form); r.do('type', fld, arg='milk')
r.see(screen([el('milk', (100, 600, 900, 700), 'Text field', editable=True), el('OK', (800, 1200, 900, 1300), 'Button')]))
r.tap('OK'); e = r.see(lst(['milk', 'x1', 'x2', 'x3']))
check('progress: typed text confirmed, then listed -> new epochs, no cycle',
      {'text_entered', 'entered_text_listed'} <= {f['kind'] for f in r.t.facts} and not r.t.cycles, str(r.t.facts))

# ---------------------------------------------------------------- in place: a counter is not a cycle
r = Run()
sc0 = screen([el('Click Me', (400, 700, 680, 800), 'Button')], pkg='web')
for v in (9, 10, 9, 5):
  r.sc, r.s = sc0, f'num{v}'
  ev = K.exec_verify(*r.last[:2], sc0, r.last[2], r.s, None) if r.last else None
  r.snap = r.t.snapshots.observe(sc0)
  r.t.observe(r.s, sc0, ev); r.old.observe(r.s)
  check(f'counter at {v}: the button stays offered', not r.blocked('click', r.get('Click Me'))[0]
        and not r.t.stuck_run(), str(r.t.blocked_why(r.s)))
  r.tap('Click Me')

# ---------------------------------------------------------------- no effect
r = Run()
r.see(A_); r.tap('x1'); r.see(A_)
check('no effect once: one more try is offered (v5 blocks at once)', r.blocked('click', r.get('x1')) == (False, True))
r.tap('x1'); e = r.see(A_)
check('no effect twice: not offered', r.blocked('click', r.get('x1'))[0] and r.t.stuck_run() == 2
      and e['outcome'] == T.NO_EFFECT)
r = Run()
r.see(A_); r.do('swipe_up'); r.see(A_)
check('a swipe that does not move: once is enough', r.blocked('swipe_up')[0])
r = Run()
r.see(A_); r.do('swipe_left', executed=False, refused='no_scroll_region'); r.see(A_)
check('refused (no scroll region): stays refused on this screen', r.blocked('swipe_left')[0])

# ---------------------------------------------------------------- delivery
S = T.Snapshots()
o1 = S.observe(A_)
u = A_.candidates[1].uid
check('snapshot: an element of the newest read', S.check(o1, u) is None)
o2 = S.observe(B_)
check('snapshot swap: the old id and an element of the old read are refused', S.check(o1, u) == 'old_snapshot'
      and S.check(o2, u) == 'unknown_candidate')
tgt = DIALOG.candidates[1]
check('fresh read: same place', T.recheck_target(tgt, DIALOG, DIALOG)['status'] == 'same')
moved = screen([el('CANCEL', (560, 1144, 1030, 1288), 'Button'), el('CONFIRM', (40, 1144, 530, 1288), 'Button')])
m = T.recheck_target(tgt, DIALOG, moved)
check('fresh read: moved', m['status'] == 'moved' and m['target'].bbox[1] == 1144)
check('fresh read: gone / late popup / other app',
      T.recheck_target(tgt, DIALOG, A_)['status'] == 'stale'
      and T.recheck_target(tgt, DIALOG, screen(DIALOG.candidates, modal=True))['reason'] == 'popup'
      and T.recheck_target(tgt, DIALOG, screen(DIALOG.candidates, pkg='other'))['reason'] == 'other_app')
row = el('Remove', (900, 300, 1000, 400), 'Icon', context='row A')
row2 = el('Remove', (900, 300, 1000, 400), 'Icon', context='row B')
check('fresh read: the same button at the same place for another row is stale',
      T.recheck_target(row, screen([row]), screen([row2]))['status'] == 'stale')
r = Run()
r.see(lst(['A1', 'B1', 'C1', 'D1'])); r.tap('B1'); r.see(detail('B1')); r.tap('', risky='delete'); r.see(DIALOG)
at = r.t.begin_attempt(r.k, r.snap, 'k', None)
check('one attempt is sent once', r.t.send_once(at) and not r.t.send_once(at))
r.do('click', r.get('CONFIRM'), executed=False, error='RuntimeError: adb')
e = r.see(DIALOG)
check('lost response of a delete: ambiguous, second look, not offered again', e['outcome'] == T.AMBIGUOUS
      and r.look[1] and r.t.blocked_why(r.s).get(r.key('click', r.get('CONFIRM'))) == 'risky_resend', str((e, r.look)))
print(f'{N[0]} checks passed')
