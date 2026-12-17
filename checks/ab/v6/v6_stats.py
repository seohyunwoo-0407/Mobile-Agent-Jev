"""v6 stage 1: what the transition policy did in a run (st['v6'] of steps.jsonl), next to a base run.

  python checks/ab/v6/v6_stats.py --run-dir results/ab/v6_44 [--base results/ab/v5_V3_44]
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def jl(p):
  return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def load(rd):
  ends = {}
  for e in jl(os.path.join(rd, "runner", "episodes.jsonl")):
    if e.get("event") == "end":
      ends[e["task"]] = e
  steps = collections.defaultdict(list)
  for s in jl(os.path.join(rd, "runner", "steps.jsonl")):
    if s["task"] in ends and s.get("attempt") == ends[s["task"]].get("attempt"):
      steps[s["task"]].append(s)
  for v in steps.values():
    v.sort(key=lambda s: s["step"])
  return ends, steps


def why_end(ss):
  t = (ss[-1].get("termination") or {}) if ss else {}
  return t.get("terminated_by") or "step_limit"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run-dir", required=True)
  ap.add_argument("--base", default=None)
  a = ap.parse_args()
  ends, steps = load(a.run_dir)
  ok = {t: e.get("is_successful") for t, e in ends.items()}
  print(f"{a.run_dir}: {sum(1 for v in ok.values() if v == 1)}/{len(ok)} successes, score sum {sum(v or 0 for v in ok.values())}, "
        f"{sum(len(s) for s in steps.values())} steps")
  print("end reasons", dict(collections.Counter(why_end(s) for s in steps.values())))
  oc, facts, why, inv, look, chk, trig = [collections.Counter() for _ in range(7)]
  t_look, t_chk, lines = [], [], []
  for t, ss in steps.items():
    for s in ss:
      act = s.get("action") or {}
      if act.get("invalid_reason"):
        inv[act["invalid_reason"]] += 1
      v = s.get("v6")
      if not v:
        continue
      c = v.get("closed") or {}
      if c:
        oc[c["outcome"]] += 1
      for f in v["new_facts"]:
        facts[f["kind"]] += 1
      lk = v.get("look") or {}
      look["wanted"] += bool(lk.get("wanted"))
      look["done"] += bool(lk.get("done"))
      if lk.get("done"):
        look[f"{lk.get('outcome_before')} -> {lk.get('outcome_after')}"] += 1
        t_look.append(s["timing"].get("reobserve_s") or 0)
      pe = v.get("pre_exec") or {}
      r = pe.get("recheck")
      if r:
        chk[r["status"] + (f":{r['reason']}" if r.get("reason") else "")] += 1
        t_chk.append(s["timing"].get("recheck_s") or 0)
      tr = (s.get("v5") or {}).get("trigger")
      if tr:
        trig[tr] += 1
      for k, w in (v.get("blocked_v6") or {}).items():
        why[w] += 1
      key = pe.get("key")
      if key and key in (v.get("blocked_v5") or []) and act.get("executed"):
        lines.append(f"  {'OK' if ok[t] == 1 else '--'} {t} s{s['step']} executed, v5 would have refused it: {s.get('action_line')}")
      if act.get("invalid_reason") in ("blocked_by_progress", "target_stale", "risky_resend", "held_mismatch", "held"):
        lines.append(f"  {'OK' if ok[t] == 1 else '--'} {t} s{s['step']} not executed ({act['invalid_reason']}"
                     f"{'; v6 ' + str((v.get('blocked_v6') or {}).get(key)) if key else ''}): {s.get('action_line')}")
      if c.get("effect_mismatch") or c.get("resend_blocked"):
        lines.append(f"  {'OK' if ok[t] == 1 else '--'} {t} s{c['step']} {c['outcome']} {c['evidence']} mismatch={c['effect_mismatch']} "
                     f"resend_blocked={c['resend_blocked']} subject={c['subject_label']}")
  print("outcomes", dict(oc))
  print("confirmed facts", dict(facts))
  print("blocked keys by reason (per step)", dict(why))
  print("not executed", dict(inv))
  print("second looks", dict(look), "seconds", round(sum(t_look), 1))
  print("fresh reads before a risky tap", dict(chk), "seconds", round(sum(t_chk), 1))
  print("F2 triggers at the step start", dict(trig))
  print("\n".join(lines))
  if a.base:
    e0, s0 = load(a.base)
    print(f"\nper task: {a.base} -> {a.run_dir} (only tasks whose result differs)")
    for t in sorted(set(ends) | set(e0)):
      x, y = (e0.get(t) or {}).get("is_successful"), ok.get(t)
      if x != y:
        print(f"  {t}: {x} ({len(s0.get(t, []))} steps, {why_end(s0.get(t))}) -> {y} ({len(steps.get(t, []))} steps, {why_end(steps.get(t))})")


if __name__ == "__main__":
  main()
