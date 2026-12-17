"""v5: per-run statistics (brief "v5" section 8) and a per-task comparison with a base run.

  python checks/ab/v5/v5_stats.py --run-dir results/ab/v5_b2_44 [--base results/ab/v9_44] [--out stats.json]

Model cost per step (seconds, counted attempts only), from calls.jsonl:
  shared_p      p_build_s of A / V / recovery calls (the step prefix P built once; v5 prefix_mode shared, and the P
                that a V call builds; runs before v5 folded this into V's prefill_s, so it reads 0 there)
  a_prefill     A's prefill (the A suffix after P when P is shared)       a_decode   A's decode
  b             B readouts (Q1, Q2, app, scroll, sub-goal, none cause)
  v_prefill     V readouts (the V suffix after P)
  recovery      recovery calls (prefill + decode) and v4 re-planning A calls (purpose repair:*)
  operator      operator and argument calls (prefill + decode)
  other         anything else (status completion, ...)
Latency: per step, the model-call wall time the agent waited for (timing keys of the model calls) and the step
duration, P50 / P95. Model time per success = all model seconds / successes.
"""
from __future__ import annotations

import argparse
import collections
import json
import os

MODEL_TIMING_KEYS = ("a_s", "a_retry_s", "verify_s", "repair_s", "recover_s", "q1_s", "q2_s", "app_s", "op_s",
                     "arg_s", "scroll_s", "subgoal_s", "none_cause_s", "plan_q1_s", "plan_q2_s", "stage_s")
COST_KEYS = ("shared_p", "a_prefill", "a_decode", "b", "v_prefill", "recovery", "operator", "other")


def load_jsonl(p):
  return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def final_episodes(run_dir):
  out = {}
  for e in load_jsonl(os.path.join(run_dir, "runner", "episodes.jsonl")):
    if e.get("event") == "end":
      out[e["task"]] = e
  return out


def counted(rec, eps):
  e = eps.get(rec.get("task"))
  return e is not None and rec.get("attempt") == e.get("attempt")


def pct(xs, q):
  xs = sorted(x for x in xs if x is not None)
  if not xs:
    return None
  i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
  return round(xs[i], 3)


def cost(run_dir, eps):
  tot = collections.Counter()
  n = collections.Counter()
  for c in load_jsonl(os.path.join(run_dir, "runner", "calls.jsonl")):
    if not counted(c, eps) or c.get("warmup"):
      continue
    ag = c.get("agent") or "?"
    pf = c.get("prefill_s") or 0.0
    dc = c.get("decode_s") or 0.0
    tot["shared_p"] += c.get("p_build_s") or 0.0
    purpose = c.get("purpose") or (c.get("a") or {}).get("purpose")
    if ag == "A" and c.get("stage") == "status_completion":
      tot["other"] += pf + dc
      n["A_status"] += 1
    elif ag == "A" and purpose:
      tot["recovery"] += pf + dc
      n["A_repair"] += 1
    elif ag == "A":
      tot["a_prefill"] += pf
      tot["a_decode"] += dc
      n["A"] += 1
    elif ag == "B":
      tot["b"] += pf + dc + (c.get("readout_s") or 0.0)
      n["B"] += 1
    elif ag == "V":
      tot["v_prefill"] += pf
      n["V"] += 1
    elif ag == "R":
      tot["recovery"] += pf + dc
      n["R"] += 1
    elif ag in ("OP", "ARG"):
      tot["operator"] += pf + dc
      n[ag] += 1
    else:
      tot["other"] += pf + dc
      n[ag] += 1
  return tot, n


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run-dir", required=True)
  ap.add_argument("--base", default=None)
  ap.add_argument("--out", default=None)
  a = ap.parse_args()

  eps = final_episodes(a.run_dir)
  steps = [s for s in load_jsonl(os.path.join(a.run_dir, "runner", "steps.jsonl")) if counted(s, eps)]
  by_task = collections.defaultdict(list)
  for s in steps:
    by_task[s["task"]].append(s)
  for v in by_task.values():
    v.sort(key=lambda s: s["step"])
  succ = sum(float(e.get("is_successful") or 0) for e in eps.values() if not e.get("errored"))
  res = {"run_dir": a.run_dir, "n_tasks": len(eps), "success": succ,
         "errored": sorted(t for t, e in eps.items() if e.get("errored")), "steps": len(steps)}
  if a.base:
    base = final_episodes(a.base)
    res["base_success_same_tasks"] = sum(float((base.get(t) or {}).get("is_successful") or 0) for t in eps)
    res["changed_vs_base"] = [(t, float((base.get(t) or {}).get("is_successful") or 0),
                               float(eps[t].get("is_successful") or 0)) for t in sorted(eps)
                              if float((base.get(t) or {}).get("is_successful") or 0)
                              != float(eps[t].get("is_successful") or 0)]

  tot, n = cost(a.run_dir, eps)
  ns = max(1, len(steps))
  res["model_s_per_step"] = {k: round(tot[k] / ns, 3) for k in COST_KEYS}
  res["model_s_per_step_total"] = round(sum(tot[k] for k in COST_KEYS) / ns, 3)
  res["model_s_per_success"] = round(sum(tot[k] for k in COST_KEYS) / succ, 2) if succ else None
  res["calls"] = dict(n)
  lat = [sum((s.get("timing") or {}).get(k) or 0.0 for k in MODEL_TIMING_KEYS) for s in steps]
  dur = [s.get("duration_s") for s in steps]
  res["decision_latency_s"] = {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95)}
  res["step_duration_s"] = {"p50": pct(dur, 0.5), "p95": pct(dur, 0.95)}

  v5c = collections.Counter()
  comp = []
  rec = collections.Counter()
  rec_out = collections.Counter()
  held = collections.Counter()
  nc = collections.Counter()
  ex = collections.Counter()
  inp = collections.Counter()
  scroll = collections.Counter()
  term = collections.Counter()
  per_task = {}
  for t, ss in sorted(by_task.items()):
    ok = float(eps[t].get("is_successful") or 0)
    row = {"success": ok, "steps": len(ss), "events": []}
    for s in ss:
      v5 = s.get("v5") or {}
      tr = s.get("termination")
      if tr:
        key = tr.get("terminated_by") or "?"
        if tr.get("unresolved"):
          key += "+unresolved"
        term[key] += 1
        row["end"] = key
      if not v5:
        continue
      v5c["steps_with_v5"] += 1
      e = v5.get("exec")
      if e:
        ex[f"{e['check']}:{e['status']}"] += 1
        if e["status"] == "FAIL" and e.get("definite"):
          row["events"].append(f"s{s['step']}:exec_fail:{e['check']}")
      if v5.get("trigger"):
        v5c["trigger_" + v5["trigger"]] += 1
      if v5.get("trigger_skipped"):
        v5c["trigger_skipped_" + v5["trigger_skipped"]] += 1
      c = v5.get("completion")
      if c:
        comp.append({"task": t, "step": s["step"], "success_task": ok, **{k: c.get(k) for k in (
            "event", "v_choice", "p_a", "accepted", "reason", "v4_policy_accept", "definite_fail")}})
        row["events"].append(f"s{s['step']}:end:{c.get('v_choice')}:{(c.get('p_a') or 0):.2f}:"
                             f"{'ACC' if c.get('accepted') else 'REJ:' + str(c.get('reason'))}")
      for r in v5.get("recovery") or []:
        rec[f"{r['mode']}:{r['reason']}"] += 1
        p = r.get("parsed") or {}
        if r["mode"] != "retry":
          rec_out[f"{r['reason']}->{p.get('status') if r.get('staged') else 'unparsed'}"] += 1
        row["events"].append(f"s{s['step']}:recover:{r['reason']}:{r['mode']}")
      h = v5.get("pre_action")
      if h:
        held["checked"] += 1
        held[str(h.get("result"))] += 1
        if h.get("hold"):
          row["events"].append(f"s{s['step']}:HOLD:{h.get('result')}:{(h.get('first_action') or '')[:40]}")
      x = v5.get("none_cause")
      if x:
        nc[f"{x['cause']}->{x.get('route')}"] += 1
      i = v5.get("input") or {}
      for k in i:
        inp[k] += 1
      sm = v5.get("scroll") or {}
      for d, why in (sm.get("mask") or {}).items():
        scroll[why] += 1
      if v5.get("ab_mismatch"):
        v5c["ab_mismatch"] += 1
    per_task[t] = row
  res.update({"v5": dict(v5c), "completion": comp, "recovery": dict(rec), "recovery_outcome": dict(rec_out),
              "pre_action": dict(held), "none_cause": dict(nc), "exec_verify": dict(ex), "input_fix": dict(inp),
              "scroll_mask": dict(scroll), "termination": dict(term), "per_task": per_task})
  if comp:
    agree = sum(1 for c in comp if c.get("v4_policy_accept") is not None
                and bool(c["v4_policy_accept"]) == bool(c["accepted"]))
    res["completion_v4_policy_agreement"] = f"{agree}/{len(comp)}"
  txt = json.dumps(res, ensure_ascii=False, indent=1)
  if a.out:
    with open(a.out, "w") as f:
      f.write(txt)
  print(txt)


if __name__ == "__main__":
  main()
