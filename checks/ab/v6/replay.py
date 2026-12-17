"""v6: the new transition tracker run over recorded episodes (no device, no model).

  /home/hyunwoo/miniconda3/envs/android_world/bin/python checks/ab/v6/replay.py --out checks/ab/v6/replay RUN [RUN ...]

For every recorded step the screens (trees, screenshots) and the executed action are given to
transitions.TransitionTracker. Reported per run:
  sig_mismatch   steps whose recomputed screen signature differs from the recorded one (must be 0)
  lifted         actions v5 did not offer / did not execute on a screen that v6 would offer
  added          actions v6 would not offer that v5 offered; `executed` marks the ones the recorded run executed on that
                 step (the step where a live v6 run would have left the recorded path)
  outcomes, facts, cycles, effect mismatches, second looks
The record only shows where the policies differ. It cannot say whether a task would succeed under v6.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import sys

sys.dont_write_bytecode = True
J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from jev.ab.core import candidates as C  # noqa: E402
from jev.ab.core import checks as K  # noqa: E402
from jev.ab.core import progress as PG  # noqa: E402
from jev.ab.core import render as RD  # noqa: E402
from jev.ab.core import transitions as T  # noqa: E402
from jev.ab.core.actions import LAUNCHER_PACKAGES  # noqa: E402

WH = (1080, 2400)


def jl(p):
  return [json.loads(l) for l in open(p) if l.strip()]


def replay_task(d, ss):
  tr, old = T.TransitionTracker(), PG.ProgressTracker()
  out = {"sig_mismatch": 0, "lifted": [], "added": [], "entries": [], "second_look": 0}
  prev = None
  for e in ss:
    ent = (e.get("states") or {}).get(e.get("screen_used") or "before")
    if not ent:
      continue
    f = json.load(gzip.open(os.path.join(d, ent["tree"])))["forest"]
    img = np.asarray(Image.open(os.path.join(d, ent["screen"])).convert("RGB"))
    sc = C.extract(f, WH)
    sig = PG.ui_signature(f, WH, pixels=img)
    rec = e.get("progress") or {}
    if rec.get("ui_sig") != sig:
      out["sig_mismatch"] += 1
    ev = None
    if prev is not None:
      ev = K.exec_verify(prev["prev"], prev["sc"], sc, prev["sig"], sig, prev["app_label"])
      out["second_look"] += int(tr.preview(sig, sc, ev)[1])
    tr.snapshots.observe(sc)
    closed = tr.observe(sig, sc, ev)
    old.observe(sig)
    if closed is not None:
      out["entries"].append(dict(tr.closed_record(closed), desc=closed["desc"]))
    a = e.get("action") or {}
    if not a.get("q1") or e.get("termination"):
      break
    b5, b6 = old.blocked(sig), tr.blocked_why(sig)
    target = next((c for c in sc.candidates if c.uid == a.get("target_uid")), None)
    ident = PG.element_ident(target, a.get("tap") if target is None else None)
    key = PG.action_key(a["q1"], ident, a.get("argument"), a.get("app_name"))
    for k in sorted(b5 - set(b6)):
      out["lifted"].append({"step": e["step"], "key": k[:90], "refused_here": a.get("invalid_reason")
                            == "blocked_by_progress" and k == key})
    for k in sorted(set(b6) - b5):
      out["added"].append({"step": e["step"], "key": k[:90], "why": b6[k],
                           "executed": bool(a.get("executed")) and k == key})
    risky = None
    if target is not None and a["q1"] in T.TAPS:
      risky = K.hard_to_undo_v5(target, sc, RD.candidate_ref(target, WH))
    refused = a.get("invalid_reason") if a.get("invalid_reason") in (
        "no_scroll_region", "cannot_scroll", "held", "blocked_by_progress", "no_text_field") else None
    line = e.get("action_line") or ""
    tr.add(e["step"], sig, key, a["q1"], line, bool(a.get("executed")), refused=refused,
           post_action=a.get("post_action"), sc=sc, target=target, argument=a.get("argument"), risky=risky,
           error=a.get("error"))
    old.add(e["step"], sig, key, a["q1"], line, bool(a.get("executed")), refused=refused,
            post_action=a.get("post_action"))
    prev = {"prev": {"q1": a["q1"], "executed": bool(a.get("executed")), "target_uid": a.get("target_uid"),
                     "argument": a.get("argument"), "app_name": a.get("app_name"),
                     "type_intent": (a.get("type_fix") or {}).get("intent"),
                     "invalid_reason": a.get("invalid_reason")}, "sc": sc, "sig": sig,
            "app_label": target.label if (a["q1"] == "click" and target is not None
                                          and sc.top_package in LAUNCHER_PACKAGES) else None}
  out["facts"] = tr.facts
  out["cycles"] = [dict(c, start=c["start"][1][:80], charged=c["charged"][1][:80]) for c in tr.cycles]
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("runs", nargs="+")
  ap.add_argument("--out", required=True)
  ap.add_argument("--tasks", default=None)
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)
  for run in a.runs:
    d = os.path.join(J, "results", "ab", run, "runner")
    ends = {e["task"]: e for e in jl(os.path.join(d, "episodes.jsonl")) if e.get("event") == "end"}
    by = collections.defaultdict(list)
    for s in jl(os.path.join(d, "steps.jsonl")):
      if s["task"] in ends and s.get("attempt") == ends[s["task"]].get("attempt"):
        by[s["task"]].append(s)
    res = {}
    for t, ss in sorted(by.items()):
      if a.tasks and t not in a.tasks.split(","):
        continue
      ss.sort(key=lambda s: s["step"])
      res[t] = dict(replay_task(d, ss), success=ends[t].get("is_successful"))
    with open(os.path.join(a.out, f"{run}.json"), "w") as f:
      json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    oc = collections.Counter(x["outcome"] for r in res.values() for x in r["entries"])
    fk = collections.Counter(x["kind"] for r in res.values() for x in r["facts"])
    print(f"== {run}: {len(res)} tasks, sig_mismatch {sum(r['sig_mismatch'] for r in res.values())}, "
          f"second looks {sum(r['second_look'] for r in res.values())}")
    print("   outcomes", dict(oc))
    print("   facts", dict(fk), "cycles", sum(len(r["cycles"]) for r in res.values()))
    for t, r in res.items():
      ok = "OK" if r["success"] == 1 else "--"
      for x in r["lifted"]:
        if x["refused_here"]:
          print(f"   {ok} {t} s{x['step']} LIFTED (v5 refused this step): {x['key']}")
      for x in r["added"]:
        if x["executed"]:
          print(f"   {ok} {t} s{x['step']} ADDED {x['why']} (the run executed it): {x['key']}")
      for x in r["entries"]:
        if x["effect_mismatch"] or x["resend_blocked"]:
          print(f"   {ok} {t} s{x['step']} {x['outcome']} mismatch={x['effect_mismatch']} "
                f"resend_blocked={x['resend_blocked']} ev={x['evidence']} subj={x['subject_label']} | {x['desc'][:60]}")


if __name__ == "__main__":
  main()
