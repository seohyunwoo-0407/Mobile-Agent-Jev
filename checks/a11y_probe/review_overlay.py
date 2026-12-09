#!/usr/bin/env python
"""Draw the R4 candidates of chosen states on their screenshots (for the manual
review in task step 3).  Output: review/<state_id>.png (half size) and
review/<state_id>.txt (the labelled list B would get).

  python review_overlay.py STATE_ID [STATE_ID ...] [--keep-ime]
Needs PIL (android_world env python).
"""
import argparse
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import candidates_from_forest as cff  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('state_ids', nargs='+')
  ap.add_argument('--keep-ime', action='store_true')
  ap.add_argument('--scale', type=float, default=0.5)
  a = ap.parse_args()
  want = set(a.state_ids)
  states = {}
  for l in open(os.path.join(HERE, 'states.jsonl')):
    s = json.loads(l)
    if s['state_id'] in want:
      states[s['state_id']] = s
  forests = {}
  for l in open(os.path.join(HERE, 'forests.jsonl')):
    r = json.loads(l)
    if r['state_id'] in want:
      forests[r['state_id']] = r['forest']
  out = os.path.join(HERE, 'review')
  os.makedirs(out, exist_ok=True)
  try:
    font = ImageFont.truetype(
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 30)
  except Exception:  # pylint: disable=broad-except
    font = ImageFont.load_default()
  for sid in a.state_ids:
    s = states[sid]
    wh = tuple(s['logical_screen_size'])
    info = {}
    cands = cff.extract_candidates(forests[sid], wh, drop_ime=not a.keep_ime,
                                   info=info)
    img = Image.open(os.path.join(HERE, s['screenshot'])).convert('RGB')
    d = ImageDraw.Draw(img)
    lines = [f'{sid} fg={s["foreground_activity"]} action={s["action"].get("type")}'
             f' candidates={len(cands)} windows={info["windows"]}']
    for i, c in enumerate(cands):
      tag = cff.tag_for(i)
      l, t, r, b = c['bbox']
      weak = c['label_source'] in ('none', 'resource_id')
      col = (255, 0, 0) if weak else (0, 160, 0)
      d.rectangle([l, t, r - 1, b - 1], outline=col, width=4)
      d.rectangle([l, t, l + 44, t + 36], fill=col)
      d.text((l + 4, t), tag, fill=(255, 255, 255), font=font)
      lines.append(cff.format_candidate(c, tag))
    img = img.resize((int(img.width * a.scale), int(img.height * a.scale)))
    img.save(os.path.join(out, sid + '.png'))
    with open(os.path.join(out, sid + '.txt'), 'w') as f:
      f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print()


if __name__ == '__main__':
  main()
