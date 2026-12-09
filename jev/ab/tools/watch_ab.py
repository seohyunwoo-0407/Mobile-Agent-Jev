#!/usr/bin/env python
"""Follow an A->B run live: one block per step (A's update, B's choices, the executed action).

Read-only: it only reads <run_dir>/runner/steps.jsonl and episodes.jsonl (never touches the runner).

  python jev/ab/tools/watch_ab.py results/ab/s2_full1            # follow from now (last 5 steps first)
  python jev/ab/tools/watch_ab.py results/ab/s2_full1 --all      # print every step so far, then follow
  python jev/ab/tools/watch_ab.py results/ab/s2_full1 --full     # also print A's whole output
Ctrl-C stops this viewer only.
"""
import argparse
import json
import os
import sys
import time

C = {'dim': '\033[2m', 'b': '\033[1m', 'g': '\033[32m', 'r': '\033[31m', 'y': '\033[33m', 'c': '\033[36m',
     'x': '\033[0m'}


def col(k, s, on):
  return f"{C[k]}{s}{C['x']}" if on else s


def fmt_step(d, full, on):
  a = d.get('a') or {}
  f = a.get('fields') or {}
  tm = d.get('timing') or {}
  q1 = d.get('q1') or {}
  q2 = d.get('q2') or {}
  dec = q2.get('decision') or {}
  out = []
  head = f"{d.get('task')}  step {d.get('step')}/{d.get('max_steps')}  ({d.get('duration_s') or 0:.1f}s)"
  out.append(col('b', head, on))
  if a:
    out.append(f"  A  [{a.get('delta_tokens')} tok, {tm.get('a_s') or 0:.1f}s]  Status: {f.get('status')}")
    out.append(f"     Next: {f.get('next')}")
    if f.get('argument') is not None:
      out.append(f"     Argument: {col('c', f.get('argument'), on)}")
    if full:
      for k in ('observation', 'plan'):
        if f.get(k):
          out.append(col('dim', f"     {k.capitalize()}: " + ' / '.join(f[k].splitlines()), on))
  if q1:
    conf = q1.get('confidence_masked') or q1.get('confidence_raw') or 0
    out.append(f"  B  Q1: {q1.get('choice')} ({conf:.2f})"
               + (col('y', '  [masked]', on) if q1.get('mask_changed') else ''))
  app = d.get('app_question')
  if app:
    out.append(f"     App: {col('c', str(app.get('app')), on)} ({app.get('confidence') or 0:.2f})  [A gave no Argument]")
  if q2:
    if dec.get('chose_none'):
      out.append(col('y', f"     Q2: none of the elements ({dec.get('confidence') or 0:.2f})", on))
    elif dec.get('skipped_reason'):
      out.append(f"     Q2: skipped ({dec.get('skipped_reason')})")
    else:
      n = dec.get('n_options')
      out.append(f"     Q2: option {dec.get('choice_index')} of {n} ({dec.get('confidence') or 0:.2f})"
                 + ('  [grouped]' if dec.get('grouped') else ''))
    if dec.get('grouped'):
      gs = ', '.join('none' if g.get('chose_none') or g.get('winner_index') is None
                     else f"#{g.get('winner_index')} {g.get('winner_prob') or 0:.2f}" for g in dec.get('groups') or [])
      po = dec.get('playoff')
      out.append(col('dim', f"       groups: {gs}" + ('; play-off' if po else '; no play-off'), on))
  if d.get('termination'):
    t = d['termination']
    out.append(col('g', f"  END by A: {t.get('reason')}" + (f"  answer={t.get('answer_text')!r}"
                                                         if t.get('answer_text') else ''), on))
  if d.get('action_line'):
    out.append(f"  => {d['action_line']}")
  r = d.get('result') or {}
  if r.get('status') == 'exception':
    out.append(col('r', f"  EXCEPTION: {r.get('exception')}", on))
  return '\n'.join(out)


def fmt_episode(e, on):
  ok = e.get('is_successful')
  tag = 'ERRORED' if e.get('errored') else ('SUCCESS' if ok == 1.0 else 'FAIL')
  k = 'r' if tag != 'SUCCESS' else 'g'
  return col(k, f"==== {e.get('task')}: {tag}  ({e.get('episode_length')} steps, "
                f"{(e.get('run_time') or 0):.0f}s)", on)


class Follow:
  def __init__(self, path):
    self.path, self.pos = path, 0

  def lines(self):
    if not os.path.exists(self.path):
      return []
    with open(self.path, encoding='utf-8') as f:
      f.seek(self.pos)
      data = f.read()
    if not data.endswith('\n'):
      data = data[:data.rfind('\n') + 1]
    self.pos += len(data.encode('utf-8'))
    return [json.loads(l) for l in data.splitlines() if l.strip()]


def main():
  p = argparse.ArgumentParser()
  p.add_argument('run_dir')
  p.add_argument('--all', action='store_true')
  p.add_argument('--full', action='store_true')
  p.add_argument('--last', type=int, default=5)
  p.add_argument('--no-color', action='store_true')
  a = p.parse_args()
  on = not a.no_color and sys.stdout.isatty()
  runner = os.path.join(a.run_dir, 'runner')
  steps, eps = Follow(os.path.join(runner, 'steps.jsonl')), Follow(os.path.join(runner, 'episodes.jsonl'))
  first = steps.lines()
  done = [e for e in eps.lines() if e.get('event') == 'end']
  ok = sum(1 for e in done if e.get('is_successful') == 1.0)
  print(col('b', f"{a.run_dir}: {len(done)} tasks done, {ok} successful, {len(first)} steps so far", on))
  for d in (first if a.all else first[-a.last:]):
    print(fmt_step(d, a.full, on), flush=True)
  try:
    while True:
      for d in steps.lines():
        print(fmt_step(d, a.full, on), flush=True)
      for e in eps.lines():
        if e.get('event') == 'end':
          print(fmt_episode(e, on), flush=True)
        elif e.get('event') == 'begin':
          print(col('b', f"\n#### {e.get('task')}  (max {e.get('max_steps')} steps)  "
                         f"{e.get('goal_before_init') or ''}", on), flush=True)
      time.sleep(2)
  except KeyboardInterrupt:
    pass


if __name__ == '__main__':
  main()
