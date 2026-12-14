"""v4 features: per-run statistics (V calls, re-planning, held actions, stuck handling, sub-goals, cost) and a
per-task comparison with a base run.

  python checks/ab/v4/v4_stats.py --run-dir results/ab/v4_44 --base results/ab/v9_44 [--out stats.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def load_jsonl(p):
  return [json.loads(l) for l in open(p) if l.strip()]


def final_episodes(run_dir):
  """task -> last 'end' record (the attempt that counts)."""
  out = {}
  for e in load_jsonl(os.path.join(run_dir, "runner", "episodes.jsonl")):
    if e.get("event") == "end":
      out[e["task"]] = e
  return out


def steps_by_task(run_dir, eps):
  out = collections.defaultdict(list)
  for s in load_jsonl(os.path.join(run_dir, "runner", "steps.jsonl")):
    e = eps.get(s["task"])
    if e is not None and s.get("attempt") == e.get("attempt"):
      out[s["task"]].append(s)
  for v in out.values():
    v.sort(key=lambda s: s["step"])
  return out


def model_seconds(run_dir, eps):
  """sum of prefill + decode per step (calls of the counted attempts), by agent."""
  tot = collections.Counter()
  n = collections.Counter()
  for c in load_jsonl(os.path.join(run_dir, "runner", "calls.jsonl")):
    e = eps.get(c.get("task"))
    if e is None or c.get("attempt") != e.get("attempt"):
      continue
    ag = c.get("agent") or "?"
    if ag == "A" and (c.get("purpose") or (c.get("a") or {}).get("purpose")):
      ag = "A_repair"
    tot[ag] += (c.get("prefill_s") or 0.0) + (c.get("decode_s") or 0.0)
    n[ag] += 1
  return tot, n


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run-dir", required=True)
  ap.add_argument("--base", default=None)
  ap.add_argument("--out", default=None)
  a = ap.parse_args()

  eps = final_episodes(a.run_dir)
  st = steps_by_task(a.run_dir, eps)
  base = final_episodes(a.base) if a.base else {}
  res = {"n_tasks": len(eps), "success": sum(float(e.get("is_successful") or 0) for e in eps.values()
                                             if not e.get("errored")),
         "errored": sorted(t for t, e in eps.items() if e.get("errored"))}
  if base:
    res["base_success"] = sum(float(e.get("is_successful") or 0) for e in base.values() if not e.get("errored"))
    diff = []
    res["base_success_same_tasks"] = sum(float((base.get(t) or {}).get("is_successful") or 0) for t in eps)
    for t in sorted(eps):
      x = float((eps.get(t) or {}).get("is_successful") or 0)
      y = float((base.get(t) or {}).get("is_successful") or 0)
      if x != y:
        diff.append((t, y, x))
    res["changed_vs_base"] = diff
  ver = collections.Counter()
  rep = collections.Counter()
  rep_out = collections.Counter()
  held = collections.Counter()
  term = collections.Counter()
  facts = 0
  sg = collections.Counter()
  per_task = {}
  steps_all = [s for v in st.values() for s in v]
  for t, ss in sorted(st.items()):
    ok = float((eps.get(t) or {}).get("is_successful") or 0)
    row = {"success": ok, "steps": len(ss), "events": []}
    for s in ss:
      v4 = s.get("v4") or {}
      for x in v4.get("verify") or []:
        acc = x.get("accepted")
        ver[(x["event"], x["choice"])] += 1
        if x["event"] in ("completion", "infeasible"):
          ver[(x["event"], "accepted" if acc else "rejected")] += 1
          ver[(x["event"], "rejected_in_" + ("success" if ok else "fail") + "_task")] += 0 if acc else 1
          row["events"].append(f"s{s['step']}:{x['event']}:{x['choice']}:{x['probs'][0]:.2f}"
                               f"{'' if acc else ':REJ'}")
      for x in v4.get("repair") or []:
        rep[x["reason"]] += 1
        f = x.get("fields") or {}
        if f:
          rep_out[(x["reason"], f.get("status"))] += 1
        row["events"].append(f"s{s['step']}:repair:{x['reason']}->{f.get('status', 'note')}")
      h = v4.get("held")
      if h:
        held["checked"] += 1
        held["held"] += bool(h.get("hold"))
        held["repaired"] += bool(h.get("repaired"))
        if h.get("hold"):
          row["events"].append(f"s{s['step']}:HOLD:{h['action'][:50]}")
      if v4.get("stuck"):
        row["events"].append(f"s{s['step']}:stuck_v:{v4['stuck']['p_a']:.2f}")
      facts += len(v4.get("facts") or [])
      if v4.get("facts"):
        row["events"].append(f"s{s['step']}:facts:{len(v4['facts'])}")
      c = v4.get("subgoal_check")
      if c:
        sg["checks"] += 1
        sg["check_" + c["status"]] += 1
      if v4.get("subgoal_q"):
        sg["questions"] += 1
      tr = s.get("termination")
      if tr:
        key = tr.get("terminated_by")
        if tr.get("unresolved"):
          key += "+unresolved"
        term[key] += 1
        row["end"] = key
    last = ss[-1].get("v4") or {} if ss else {}
    sgd = last.get("subgoals") or {}
    row["subgoals_final"] = collections.Counter(x["status"] for x in sgd.get("items") or [])
    per_task[t] = row
  tm = collections.Counter()
  for s in steps_all:
    for k, v in (s.get("timing") or {}).items():
      if v is not None:
        tm[k] += v
  ms, mn = model_seconds(a.run_dir, eps)
  res.update({
      "steps": len(steps_all),
      "verify": {f"{k[0]}:{k[1]}": v for k, v in sorted(ver.items()) if v},
      "repair": dict(rep), "repair_outcome": {f"{k[0]}->{k[1]}": v for k, v in rep_out.items()},
      "held": dict(held), "termination": dict(term), "transition_facts": facts, "subgoal": dict(sg),
      "time_per_step": {k: round(tm[k] / max(1, len(steps_all)), 3) for k in (
          "a_s", "verify_s", "repair_s", "subgoal_s", "q1_s", "q2_s", "op_s", "execute_s", "wait_s")},
      "model_s_per_step": {k: round(v / max(1, len(steps_all)), 3) for k, v in sorted(ms.items())},
      "model_s_per_step_total": round(sum(ms.values()) / max(1, len(steps_all)), 3),
      "calls": dict(mn),
      "per_task": per_task,
  })
  if a.base:
    beps = final_episodes(a.base)
    bst = steps_by_task(a.base, beps)
    bms, _ = model_seconds(a.base, beps)
    nb = sum(len(v) for v in bst.values())
    res["base_steps"] = nb
    res["base_model_s_per_step_total"] = round(sum(bms.values()) / max(1, nb), 3)
  txt = json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: dict(o))
  if a.out:
    with open(a.out, "w") as f:
      f.write(txt)
  print(txt)


if __name__ == "__main__":
  main()
