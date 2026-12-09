"""CORE test 4 + outputs: candidate statistics and per-fix effects on the 258 probe states.

Writes J/checks/ab/core/candidate_stats.json (counts per unique screen and per state under R4, R4p and
r4f-v2: min/p25/median/mean/p75/p90/max, share > 26 / > 52 / > 62, keyboard screens, label-source
shares) and J/checks/ab/core/fix_effects.json (for each fix: states and candidates it changes, by
ablation: all fixes vs all fixes minus that one). Asserts that R4 / R4p equal stats_full.json
(no_sysbar_ime variant).

Run: <PY> jev/ab/tests/core/test_candidate_stats.py
"""
import collections
import json
import os
import statistics
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _probe  # noqa: E402

from jev.ab.core import candidates as C  # noqa: E402

WEAK = ("resource_id", "none")


def pct(v, q):
  if not v:
    return None
  if len(v) == 1:
    return v[0]
  pos = q * (len(v) - 1)
  lo = int(pos)
  hi = min(lo + 1, len(v) - 1)
  return round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 3)


def dist(vals):
  v = sorted(vals)
  if not v:
    return dict(n=0)
  return dict(n=len(v), min=v[0], p25=pct(v, .25), median=pct(v, .5), mean=round(statistics.fmean(v), 3),
              p75=pct(v, .75), p90=pct(v, .9), max=v[-1])


def share(a, b):
  return None if not b else round(a / b, 4)


def summarize(rows):
  """rows: list of (state_id, has_ime, [label_source...])."""
  counts = [len(s) for _, _, s in rows]
  src = collections.Counter(x for _, _, s in rows for x in s)
  n_c = sum(counts)
  return dict(
      n_screens=len(rows), n_candidates=n_c, per_screen=dist(counts),
      share_screens_gt26=share(sum(c > 26 for c in counts), len(rows)),
      share_screens_gt52=share(sum(c > 52 for c in counts), len(rows)),
      share_screens_gt62=share(sum(c > 62 for c in counts), len(rows)),
      n_screens_gt26=sum(c > 26 for c in counts),
      keyboard_screens=sum(1 for _, k, _ in rows if k),
      label_source_share={k: share(v, n_c) for k, v in src.most_common()},
      share_weak_label_resource_id_or_none=share(sum(src[k] for k in WEAK), n_c))


def cand_key(c):
  return (c.uid, c.label, tuple(c.tap), c.checkable, c.checked, c.label_source)


def main():
  ck = _probe.Checker("test_candidate_stats")
  cf = _probe.load_probe_module()
  states = _probe.load_states()
  forests = _probe.load_forests()
  uniq = _probe.unique_flags(states)
  rules = {"R4": [], "R4p": [], "r4f-v2": [], "r4f-v2_no_ime_keys": []}
  per_state = []
  for s in states:
    sid = s["state_id"]
    f = forests[sid]
    wh = tuple(s["logical_screen_size"])
    r4 = cf.extract_candidates(f, wh)
    r4p = cf.refine(cf.extract_candidates(f, wh))
    sc = C.extract(f, wh)
    sc0 = C.extract(f, wh, keep_ime_labels=())
    has_ime = sc.keyboard_visible

    def norm(src):
      return src.split("+")[0]
    rules["R4"].append((sid, has_ime, [norm(c["label_source"]) for c in r4]))
    rules["R4p"].append((sid, has_ime, [norm(c["label_source"]) for c in r4p]))
    rules["r4f-v2"].append((sid, has_ime, [c.label_source for c in sc.candidates]))
    rules["r4f-v2_no_ime_keys"].append((sid, has_ime, [c.label_source for c in sc0.candidates]))
    per_state.append(dict(state_id=sid, unique=uniq[sid], keyboard=has_ime, popup_active=sc.popup_active,
                          R4=len(r4), R4p=len(r4p), r4f_v2=len(sc.candidates), n_raw=sc.n_raw,
                          dropped={k: v for k, v in sc.dropped.items() if v}))
  out = {"note": "Probe crawl (checks/a11y_probe, 258 states, 163 unique screens); R4/R4p from "
                 "candidates_from_forest.py without IME and system bars; r4f-v2 = jev.ab.core.candidates.extract "
                 "defaults (F1-F5, IME 'Delete' key kept); r4f-v2_no_ime_keys = same with keep_ime_labels=().",
         "extractor_version": C.EXTRACTOR_VERSION, "scopes": {}}
  for scope in ("unique_screens", "all_states"):
    out["scopes"][scope] = {}
    for rule, rows in rules.items():
      rr = [r for r in rows if scope == "all_states" or uniq[r[0]]]
      out["scopes"][scope][rule] = summarize(rr)
      out["scopes"][scope][rule + "|keyboard_screens_only"] = summarize([r for r in rr if r[1]])
  out["per_state"] = per_state

  # compare with stats_full.json
  sf = json.load(open(os.path.join(_probe.PROBE, "stats_full.json"), encoding="utf-8"))
  for rule in ("R4", "R4p"):
    for scope in ("unique_screens", "all_states"):
      ref = sf["tables"][f"{rule}|no_sysbar_ime|{scope}"]
      mine = out["scopes"][scope][rule]
      for k in ("n_screens", "n_candidates", "per_screen", "share_screens_gt26", "share_screens_gt52",
                "share_screens_gt62"):
        ck.check(mine[k] == ref[k], f"{rule}|{scope}|{k} equals stats_full.json", f"{mine[k]} vs {ref[k]}")
  os.makedirs(_probe.OUT, exist_ok=True)
  with open(os.path.join(_probe.OUT, "candidate_stats.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)

  # per-fix effects by ablation
  effects = {}
  for fx in C.ALL_FIXES:
    rest = tuple(x for x in C.ALL_FIXES if x != fx)
    changed = []
    n_order = 0
    for s in states:
      sid = s["state_id"]
      wh = tuple(s["logical_screen_size"])
      a = C.extract(forests[sid], wh)
      b = C.extract(forests[sid], wh, fixes=rest)
      if fx == "F4":
        if [c.uid for c in a.candidates] != [c.uid for c in b.candidates]:
          n_order += 1
        continue
      ka = {c.uid: c for c in a.candidates}
      kb = {c.uid: c for c in b.candidates}
      items = []
      for u in kb:
        if u not in ka:
          items.append(dict(change="removed", uid=u, label=kb[u].label, bbox=list(kb[u].bbox)))
      for u in ka:
        if u not in kb:
          items.append(dict(change="added", uid=u, label=ka[u].label, bbox=list(ka[u].bbox),
                            tap=list(ka[u].tap)))
        elif cand_key(ka[u]) != cand_key(kb[u]):
          x, y = ka[u], kb[u]
          diff = {}
          if x.label != y.label or x.label_source != y.label_source:
            diff["label"] = [y.label, x.label]
            diff["label_source"] = [y.label_source, x.label_source]
          if tuple(x.tap) != tuple(y.tap):
            diff["tap"] = [list(y.tap), list(x.tap)]
          if (x.checkable, x.checked) != (y.checkable, y.checked):
            diff["checkable_checked"] = [[y.checkable, y.checked], [x.checkable, x.checked]]
          items.append(dict(change="changed", uid=u, label=x.label, bbox=list(x.bbox), diff=diff))
      if items:
        changed.append(dict(state_id=sid, n_before=len(b.candidates), n_after=len(a.candidates), items=items))
    if fx == "F4":
      effects[fx] = dict(states_with_order_change=n_order, n_states=len(states))
    else:
      effects[fx] = dict(n_states_changed=len(changed),
                         n_candidates_changed=sum(len(c["items"]) for c in changed),
                         states=changed)
  with open(os.path.join(_probe.OUT, "fix_effects.json"), "w", encoding="utf-8") as fh:
    json.dump(effects, fh, ensure_ascii=False, indent=1)

  for scope in ("unique_screens",):
    for rule in rules:
      m = out["scopes"][scope][rule]
      p = m["per_screen"]
      print(f"{scope:15s} {rule:20s} n={m['n_screens']} cands={m['n_candidates']} min={p['min']} p25={p['p25']} "
            f"med={p['median']} mean={p['mean']} p75={p['p75']} p90={p['p90']} max={p['max']} "
            f">26={m['share_screens_gt26']} >52={m['share_screens_gt52']} >62={m['share_screens_gt62']} "
            f"weak={m['share_weak_label_resource_id_or_none']}")
  for fx, e in effects.items():
    if fx == "F4":
      print(f"{fx}: order changed in {e['states_with_order_change']}/{e['n_states']} states")
    else:
      print(f"{fx}: {e['n_states_changed']} states, {e['n_candidates_changed']} candidates changed: "
            + ", ".join(sorted({s['state_id'] for s in e['states']})))
  ck.done()


if __name__ == "__main__":
  main()
