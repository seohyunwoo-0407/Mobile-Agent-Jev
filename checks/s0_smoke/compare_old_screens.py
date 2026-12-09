#!/usr/bin/env python
"""Compare the runner's before/after screens with the old baseline's traj screenshots.

Old screenshot_<k>.png = before-screen of step k (re-saved with a 150x30 'before' label at the bottom
right after step k) ; the last file of an episode is the after-screen of the last step.  The label
region (and nothing else) is masked.  Prints, per step, whether the screens are equal and the
bounding box / pixel count of the differing region.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

OLD = ('/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828/result/traj/'
       'text_exp1_baseline')
run = sys.argv[1]
MASK = (slice(2400 - 30, 2400), slice(1080 - 150, 1080))   # m3a_utils.add_screenshot_label box
STATUS_H = 128   # status bar height on this AVD (window bounds of the systemui strip)

def _box(m, y0):
  ys, xs = np.nonzero(m[y0:])
  return [int(xs.min()), int(ys.min()) + y0, int(xs.max()) + 1, int(ys.max()) + 1 + y0]


for line in open(os.path.join(run, 'runner', 'steps.jsonl')):
  s = json.loads(line)
  k = s['step']
  for kind, idx in (('before', k), ('after', k + 1)):
    st = s['states'].get(kind) or {}
    p_old = os.path.join(OLD, s['task'], f'screenshot_{idx}.png')
    if not st.get('screen') or not os.path.exists(p_old):
      continue
    a = np.asarray(Image.open(os.path.join(run, 'runner', st['screen'])).convert('RGB')).astype(int)
    b = np.asarray(Image.open(p_old).convert('RGB')).astype(int)
    if a.shape != b.shape:
      print(s['task'], k, kind, 'shape', a.shape, b.shape)
      continue
    d = (np.abs(a - b).sum(-1) > 0)
    d_mask = d.copy()
    d_mask[MASK] = False
    ys, xs = np.nonzero(d_mask)
    box = None if len(ys) == 0 else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    print(f"{s['task']:28s} step {k} {kind:6s} old=screenshot_{idx}.png  "
          f"diff_px={int(d.sum()):7d}  label-masked={int(d_mask.sum()):7d}  "
          f"status_bar(y<{STATUS_H})={int(d_mask[:STATUS_H].sum()):6d}  body={int(d_mask[STATUS_H:].sum()):6d}  "
          f"body_box={None if not d_mask[STATUS_H:].any() else _box(d_mask, STATUS_H)}")
