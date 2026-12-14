"""v4 Feature 1 offline check (Notion v4 section 4.3): the V question on stored v9 records, before any online run.

For each case the prefix P of that step (trunk of the episode up to the step, the screen, the screen-element list) is
rebuilt from the run's engine session log (exact trunk ids) and steps.jsonl (screen and candidates). Then:
  pre_a     V = P + v_instr + tail                   (the current A's conclusion is NOT in the input)
  after_a   V = A's input + A's output + b_turn + v_instr + tail   (control: A's done claim is visible)
and the A/B/C label probabilities are read (one forward each, full recompute; no session KV).

Cases: every A done (completion / completion_answer), A infeasible (infeasible), stuck terminations (completion at the
stuck step), and executed taps on a hard-to-undo target (pre_action). The episode's final score is the outcome label.

Usage (model python, one GPU):
  CUDA_VISIBLE_DEVICES=2 $PY checks/ab/v4/offline_verify.py --run-dir results/ab/v9_44 --out checks/ab/v4/offline_v9_44.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

J = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(J))

from jev.ab.core import prompts as P  # noqa: E402
from jev.ab.core import render as render_lib  # noqa: E402
from jev.ab.core.types import Candidate  # noqa: E402
from jev.ab.core.checks import is_hard_to_undo, is_question  # noqa: E402


def load_jsonl(p):
  return [json.loads(l) for l in open(p) if l.strip()]


def session_trunks(run_dir):
  """session_id -> (open segments, {step: commit segments}, {step: last staged delta segment})"""
  out = {}
  for f in glob.glob(os.path.join(run_dir, "engine", "sessions", "*.jsonl")):
    ev = load_jsonl(f)
    sid = os.path.basename(f)[:-6]
    opened, commits, staged = None, {}, {}
    for e in ev:
      if e["event"] == "open":
        opened = e["segments"]
      elif e["event"] == "commit":
        commits[e["step"]] = e["segments"]
      elif e["event"] == "stage":
        staged[e["step"]] = e["segments"]
    out[sid] = (opened, commits, staged)
  return out


def trunk_ids(tr, step):
  opened, commits, _ = tr
  ids = []
  for s in opened:
    ids.extend(s["ids"])
  for k in sorted(commits):
    if k < step:
      for s in commits[k]:
        ids.extend(s["ids"])
  return ids


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run-dir", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--limit", type=int, default=0)
  ap.add_argument("--no-after-a", action="store_true")
  ap.add_argument("--kinds", default="done,infeasible,stuck,pre_action")
  a = ap.parse_args()

  from jev.ab.engine.config import EngineConfig
  from jev.ab.engine.engine import AbEngine
  from jev.ab.engine.readout import label_readout
  from jev.ab.engine.segments import Branch, Segment, image_segment, tail_segment, text_segment

  run_dir = os.path.abspath(a.run_dir)
  R = os.path.join(run_dir, "runner")
  steps = load_jsonl(os.path.join(R, "steps.jsonl"))
  eps = [e for e in load_jsonl(os.path.join(R, "episodes.jsonl")) if e.get("event") == "end"]
  score = {e["task"]: float(e.get("is_successful") or 0) for e in eps}
  calls = {}
  for c in load_jsonl(os.path.join(R, "calls.jsonl")):
    if c.get("agent") == "A":
      calls[(c["task"], c["step"])] = c          # last A call of the step (the retry, if any)
  trunks = session_trunks(run_dir)

  cases = []
  for s in steps:
    t, k = s["task"], s["step"]
    term = s.get("termination") or {}
    by = term.get("terminated_by")
    fields = (s.get("a") or {}).get("fields") or {}
    if by == "A_done":
      q = "completion_answer" if is_question(s.get("goal")) else "completion"
      cases.append(dict(kind="done", question=q, s=s))
    elif by == "A_infeasible":
      cases.append(dict(kind="infeasible", question="infeasible", s=s))
    elif by == "stuck":
      cases.append(dict(kind="stuck", question="completion_answer" if is_question(s.get("goal")) else "completion",
                        s=s))
    act = s.get("action") or {}
    if act.get("executed") and act.get("q1") in ("click", "long_press") and is_hard_to_undo(act.get("target_ref")):
      cases.append(dict(kind="pre_action", question="pre_action", s=s, action=s.get("action_line")))
  kinds = set(a.kinds.split(","))
  cases = [c for c in cases if c["kind"] in kinds]
  if a.limit:
    cases = cases[: a.limit]
  print(f"{len(cases)} cases", flush=True)

  cfg = EngineConfig(backend="recompute", warmup=False, log_dir=None)
  eng = AbEngine.load(cfg)
  st = eng.st
  label_ids = st.validate_letters(P.V_LETTERS)

  class _S:
    session_id = "offline"

  out = open(a.out, "w")
  for i, c in enumerate(cases):
    s = c["s"]
    t, k = s["task"], s["step"]
    tr = trunks[s["session_id"]]
    tids = trunk_ids(tr, k)
    shot = os.path.join(R, "screens", t, f"step_{k:03d}_before.png")
    rec_a = calls.get((t, k))
    if rec_a is not None and rec_a.get("image"):
      shot = rec_a["image"]["path"]
    img = eng._image(shot)
    cands = [Candidate.from_dict(d) for d in (s.get("candidates") or [])]
    wh = tuple((s.get("screen") or {}).get("screen_wh") or (1080, 2400))
    kb = bool((s.get("screen") or {}).get("keyboard_visible"))
    bodies = [render_lib.candidate_body(x, wh) for x in cands]
    cands_text = P.cands_segment_text(bodies, kb)
    p_segs = [Segment(kind="trunk", step=None, ids=tids, text=None), image_segment(st, img.n_pad, k),
              text_segment(st, "a_cands", k, cands_text)]
    # sanity: the rebuilt a_cands ids equal the ones A saw (when A was called)
    same_cands = None
    if rec_a is not None:
      seg = next((x for x in rec_a["branch_segments"] if x["kind"] == "a_cands"), None)
      same_cands = seg is not None and seg.get("ids") == p_segs[2].ids
    kw = {"action": c["action"]} if c["question"] == "pre_action" else {}
    v_text = P.v_instruction_text(c["question"], cands=True, **kw)
    res = {"task": t, "step": k, "kind": c["kind"], "question": c["question"], "score": score.get(t),
           "same_cands": same_cands, "action": c.get("action")}
    variants = [("pre_a", p_segs + [text_segment(st, "v_instr", k, v_text), tail_segment(st, k)])]
    if c["kind"] in ("done", "infeasible") and rec_a is not None and not a.no_after_a:
      bs = rec_a["branch_segments"]
      a_rest = [Segment(kind=x["kind"], step=k, ids=x["ids"], text=None) for x in bs
                if x["kind"] in ("a_instr", "a_note", "tail")]
      staged = tr[2].get(k)
      delta = next(x for x in staged if x["kind"] == "delta")["ids"]
      variants.append(("after_a", p_segs + a_rest + [Segment(kind="a_output", step=k, ids=delta, text=None),
                                                     text_segment(st, "b_turn", k, P.B_TURN_TEXT),
                                                     text_segment(st, "v_instr", k, v_text), tail_segment(st, k)]))
    for name, segs in variants:
      br = Branch(kind="V", step=k, segments=segs, trunk_len=len(tids), shared_len=len(tids), image=img,
                  labels=list(P.V_LETTERS), label_ids=label_ids, n_trunk_segments=1)
      t0 = time.perf_counter()
      out_r = eng.backend.readout(_S(), br)
      r = label_readout(out_r.last_logits, label_ids, st)
      res[name] = {"probs": [round(x, 4) for x in r["probs"]], "choice": P.V_LETTERS[r["choice_index"]],
                   "label_mass": round(r["label_mass"], 4), "prompt_tokens": len(br.ids),
                   "s": round(time.perf_counter() - t0, 3)}
    out.write(json.dumps(res) + "\n")
    out.flush()
    print(i, t, k, c["kind"], res.get("score"), res["pre_a"]["choice"], res["pre_a"]["probs"],
          res.get("after_a", {}).get("choice"), flush=True)
  out.close()


if __name__ == "__main__":
  main()
