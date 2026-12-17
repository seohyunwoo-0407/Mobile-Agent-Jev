"""v5 §2.1 helper: one task's trajectories in S0 / v8 / v9 / v4, as readable text (one block per step).

Usage (any python3):
  python3 checks/ab/v5/dump_traj.py --task MarkorDeleteNote [--runs s0,v8,v9,v4] > /tmp/x.txt

Screens are printed as absolute paths (before / after the step's action); open them with an image viewer / Read.
Nothing is written; the result folders are read only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

J = Path(__file__).resolve().parents[3]
RUNS = {
    "s0": J / "results/baseline/full1/runner",
    "v8": J / "results/ab/v8_44/runner",
    "v9": J / "results/ab/v9_44/runner",
    "v4": J / "results/ab/v4_44/runner",
}


def _load(path: Path, task: str) -> list:
  out = []
  with open(path) as f:
    for line in f:
      if f'"task": "{task}"' not in line and f'"task":"{task}"' not in line:
        continue
      d = json.loads(line)
      if d.get("task") == task:
        out.append(d)
  return out


def _score(run_dir: Path, task: str):
  p = run_dir / "episodes.jsonl"
  if not p.exists():
    return None
  best = None
  for line in open(p):
    d = json.loads(line)
    if d.get("task") != task:
      continue
    for k in ("is_successful", "success", "score", "result"):
      if k in d and d[k] is not None and not isinstance(d[k], dict):
        best = d[k]
  return best


def _screen(run_dir: Path, st: dict, kind: str):
  s = (st.get("states") or {}).get(kind) or {}
  p = s.get("screen")
  return str(run_dir / p) if p else None


def _short(x, n=400):
  if x is None:
    return None
  t = " ".join(str(x).split())
  return t if len(t) <= n else t[:n] + " ..."


def dump_ab(run: str, run_dir: Path, task: str) -> str:
  rows = sorted(_load(run_dir / "steps.jsonl", task), key=lambda r: r["step"])
  if not rows:
    return f"## {run}: no steps\n"
  out = [f"## {run}  ({run_dir})  steps={len(rows)}  score={_score(run_dir, task)}",
         f"goal: {rows[0].get('goal')}"]
  for r in rows:
    a = (r.get("a") or {}).get("fields") or {}
    q1 = r.get("q1") or {}
    q2 = r.get("q2") or {}
    dec = q2.get("decision") or {}
    used = r.get("screen_used") or "before"
    out.append(f"\n### {run} step {r['step']}  outcome={r.get('outcome')}  term={(r.get('termination') or {}).get('terminated_by')}")
    out.append(f"screen_before: {_screen(run_dir, r, used)}")
    out.append(f"screen_after:  {_screen(run_dir, r, 'after')}")
    out.append(f"top_package: {(r.get('screen') or {}).get('top_package')}  n_cands={(r.get('screen') or {}).get('n_candidates')}")
    if a:
      out.append(f"A.Observation: {_short(a.get('observation'))}")
      out.append(f"A.Status: {a.get('status')} | A.Next: {a.get('next')} | A.Argument: {a.get('argument')}")
      out.append(f"A.Plan: {_short(a.get('plan'), 300)}")
      if (r.get("a") or {}).get("repaired"):
        rj = (r.get("a") or {}).get("rejected_fields") or {}
        out.append(f"A.repaired={r['a']['repaired']} (rejected Next: {rj.get('next')} / Status {rj.get('status')})")
    if q1:
      out.append(f"B.Q1: {q1.get('choice')} conf_raw={q1.get('confidence_raw')} conf_masked={q1.get('confidence_masked')} "
                 f"mask_changed={q1.get('mask_changed')}")
    if q2:
      uid = q2.get("choice_uid")
      lab = None
      for c in r.get("candidates") or []:
        if c.get("uid") == uid:
          lab = f"{c.get('label')} ({c.get('etype')}) bbox={c.get('bbox')}"
      out.append(f"B.Q2: choice_uid={uid} -> {lab} conf={dec.get('confidence')} none_prob={dec.get('none_prob')} "
                 f"chose_none={q2.get('chose_none')} cascade={(q2.get('cascade') or {}).get('reason')} "
                 f"fallback={'yes' if q2.get('fallback') else 'no'} scroll={(q2.get('scroll') or {}).get('choice')}")
    out.append(f"action_line: {r.get('action_line')}")
    act = r.get("action") or {}
    if act:
      out.append(f"action: q1={act.get('q1')} via={act.get('via')} executed={act.get('executed')} "
                 f"invalid={act.get('invalid_reason')} tap={act.get('tap')} arg={act.get('argument')} "
                 f"type_mode={act.get('type_mode')}")
    pr = r.get("progress") or {}
    if pr:
      out.append(f"progress: stuck_run={pr.get('stuck_run')} blocked={pr.get('blocked')} note={pr.get('note')}")
    v4 = r.get("v4")
    if v4:
      for v in v4.get("verify") or []:
        if v.get("event") == "subgoal":
          continue
        out.append(f"V[{v.get('event')}]: choice={v.get('choice')} probs={v.get('probs')} accepted={v.get('accepted')} "
                   f"facts={v.get('facts')} params={v.get('params')}")
      for rp in v4.get("repair") or []:
        out.append(f"repair[{rp.get('reason')}]: rejected={rp.get('rejected')} new_next={(rp.get('fields') or {}).get('next')}")
      if v4.get("facts"):
        out.append(f"transition facts: {v4.get('facts')}")
      if v4.get("held"):
        out.append(f"held: {v4.get('held')}")
  return "\n".join(out) + "\n"


def dump_s0(run_dir: Path, task: str) -> str:
  rows = sorted(_load(run_dir / "steps.jsonl", task), key=lambda r: r["step"])
  if not rows:
    return "## s0: no steps\n"
  out = [f"## s0  ({run_dir})  steps={len(rows)}  score={_score(run_dir, task)}", f"goal: {rows[0].get('goal')}"]
  for r in rows:
    m = r.get("manager") or {}
    mp = m.get("parsed") or {}
    op = r.get("operator") or {}
    opp = op.get("parsed") or {}
    rf = r.get("reflector") or {}
    out.append(f"\n### s0 step {r['step']}  finished_by_planner={r.get('finished_by_planner')} outcome={r.get('action_outcome')}")
    out.append(f"screen_before: {_screen(run_dir, r, 'before')}")
    out.append(f"screen_after:  {_screen(run_dir, r, 'after')}")
    if m.get("called"):
      out.append(f"Manager.thought: {_short(mp.get('thought'))}")
      out.append(f"Manager.plan: {_short(mp.get('plan'), 300)}")
    if op.get("called"):
      out.append(f"Operator.thought: {_short(opp.get('thought'))}")
      out.append(f"Operator.action: {opp.get('action')} | description: {_short(opp.get('description'), 200)}")
    out.append(f"device_action: {r.get('device_action')}")
    if rf.get("called"):
      out.append(f"Reflector: {rf.get('outcome')} {_short((rf.get('parsed') or {}).get('error_description'), 200)}")
  return "\n".join(out) + "\n"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", required=True)
  ap.add_argument("--runs", default="s0,v8,v9,v4")
  a = ap.parse_args()
  for run in a.runs.split(","):
    d = RUNS[run]
    print(dump_s0(d, a.task) if run == "s0" else dump_ab(run, d, a.task))


if __name__ == "__main__":
  main()
