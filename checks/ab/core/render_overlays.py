"""Draws r4f-v2 candidates over probe screenshots (CORE scratch; PIL only).

Green box + label letter = candidate, red dot = tap point, orange dashed box = R4p candidate that r4f-v2
dropped, blue box = window bounds of a popup top window. Right panel = the option lines B would see.
Output: J/checks/ab/core/overlays/<state>.png

Run: <PY> checks/ab/core/render_overlays.py [STATE_ID ...]
"""
import gzip
import json
import os
import sys

sys.dont_write_bytecode = True
J = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, J)
sys.path.insert(0, os.path.join(J, "jev", "ab", "tests", "core"))
import _probe  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from jev.ab.core import candidates as C  # noqa: E402
from jev.ab.core.labels import ALPHABETS  # noqa: E402
from jev.ab.core.render import candidate_body  # noqa: E402

DEFAULT = ["crawl_MarkorCreateNote_01", "crawl_ContactsNewContactDraft_05", "crawl_TasksDueOnDate_01",
           "crawl_ExpenseDeleteMultiple_02", "crawl_SportsTrackerActivitiesOnDate_04", "crawl_ClockTimerEntry_01",
           "crawl_SimpleDrawProCreateDrawing_07", "crawl_RetroCreatePlaylist_06", "crawl_SimpleSmsReply_05",
           "SMOKE", "DENSEST"]
OUT = os.path.join(J, "checks", "ab", "core", "overlays")
SCALE = 0.5


def font(size):
  for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
    if os.path.exists(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


def draw(sid, forest, png, out_path, cf):
  sc = C.extract(forest, (1080, 2400))
  r4p = cf.refine(cf.extract_candidates(forest, (1080, 2400)))
  kept = {c.uid for c in sc.candidates}
  img = Image.open(png).convert("RGB")
  w, h = img.size
  img = img.resize((int(w * SCALE), int(h * SCALE)))
  panel_w = 900
  canvas = Image.new("RGB", (img.width + panel_w, max(img.height, 60 + 22 * (len(sc.candidates) + 8))), "white")
  canvas.paste(img, (0, 0))
  d = ImageDraw.Draw(canvas)
  f_small, f_txt = font(14), font(15)
  letters = ALPHABETS["AZaz09_62"]

  def S(v):
    return int(v * SCALE)
  for c in r4p:
    u = f"{c['window_id']}:{c['unique_id']}"
    if u not in kept:
      l, t, r, b = c["bbox"]
      for k in range(S(l), S(r), 8):
        d.line([(k, S(t)), (min(k + 4, S(r)), S(t))], fill=(255, 140, 0), width=2)
        d.line([(k, S(b) - 1), (min(k + 4, S(r)), S(b) - 1)], fill=(255, 140, 0), width=2)
      for k in range(S(t), S(b), 8):
        d.line([(S(l), k), (S(l), min(k + 4, S(b)))], fill=(255, 140, 0), width=2)
        d.line([(S(r) - 1, k), (S(r) - 1, min(k + 4, S(b)))], fill=(255, 140, 0), width=2)
  if sc.popup_active:
    for wi in sc.windows:
      if wi["kind"] in ("app", "system_other") and wi["layer"] == max(
          x["layer"] for x in sc.windows if x["kind"] in ("app", "system_other") and x["n_nodes"]):
        l, t, r, b = wi["bounds"]
        d.rectangle([S(l), S(t), S(r) - 1, S(b) - 1], outline=(0, 90, 255), width=3)
  for c in sc.candidates:
    l, t, r, b = c.bbox
    col = (0, 170, 0) if c.window_kind != "ime" else (160, 0, 200)
    d.rectangle([S(l), S(t), S(r) - 1, S(b) - 1], outline=col, width=2)
    lab = letters[c.idx] if c.idx < len(letters) else "#"
    d.rectangle([S(l), S(t), S(l) + 16, S(t) + 17], fill=col)
    d.text((S(l) + 3, S(t) + 1), lab, fill="white", font=f_small)
    x, y = c.tap
    d.ellipse([S(x) - 4, S(y) - 4, S(x) + 4, S(y) + 4], fill=(230, 0, 0))
  x0 = img.width + 10
  head = (f"{sid}  n={len(sc.candidates)} (R4p {len(r4p)})  kb={sc.keyboard_visible}  popup={sc.popup_active}/"
          f"{sc.popup_modal}  dropped={ {k: v for k, v in sc.dropped.items() if v} }")
  d.text((x0, 8), head[:110], fill="black", font=f_txt)
  d.text((x0, 28), f"scroll={sc.scroll}"[:120], fill="black", font=f_small)
  y = 54
  for c in sc.candidates:
    lab = letters[c.idx] if c.idx < len(letters) else "#"
    line = f"{lab}. {candidate_body(c)}" + (f"   {c.fixes}" if c.fixes else "")
    d.text((x0, y), line[:118], fill=(0, 0, 0) if not c.fixes else (0, 0, 180), font=f_txt)
    y += 22
  canvas.save(out_path)
  return len(sc.candidates)


def main():
  ids = sys.argv[1:] or DEFAULT
  cf = _probe.load_probe_module()
  F = _probe.load_forests()
  os.makedirs(OUT, exist_ok=True)
  for sid in ids:
    if sid == "SMOKE":
      if not os.path.exists(_probe.SMOKE_FIXTURE):
        print("skip SMOKE (no fixture)")
        continue
      tr = json.load(gzip.open(_probe.SMOKE_FIXTURE, "rt"))
      forest = tr["forest"]
      png = os.path.join(_probe.FIXTURES, "smoke_ExpenseDeleteDuplicates_step_002_before.png")
      name = "smoke_ExpenseDeleteDuplicates_step_002"
    else:
      if sid == "DENSEST":
        sid = max(F, key=lambda s: len(C.extract(F[s], (1080, 2400)).candidates))
      forest = F[sid]
      png = os.path.join(_probe.PROBE, "screens", f"{sid}.png")
      name = sid
    out = os.path.join(OUT, f"{name}.png")
    n = draw(name, forest, png, out, cf)
    print(f"{out}  ({n} candidates)")


if __name__ == "__main__":
  main()
