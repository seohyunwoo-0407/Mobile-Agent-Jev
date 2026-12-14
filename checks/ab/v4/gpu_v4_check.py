"""v4 features GPU check (backend a_kv; about 40 model calls on one GPU).

On recorded v9_44 steps (screenshot, candidates, goal, executed action line) the engine is driven as the v4 agent
drives it, and the KV shortcuts are compared with full recomputation:
  (1) V on the prefix P (P's KV built by V, kept for the step) vs the same V branch fully recomputed
      (RecomputeBackend.readout): A/B/C probabilities.
  (2) A on the kept P (only A's own instruction / note / goals prefilled) vs A by a full generate (cache dropped):
      the generated text.
  (3) B Q1 after A on A's kept KV vs full recompute (the existing v8 path; control).
  (4) a sub-goal Q2 ('subgoal' action type) runs on A's KV.
Then the recorded action line is committed and the next step follows.

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    /home/hyeonrae/yes/envs/qwen3-vl/bin/python checks/ab/v4/gpu_v4_check.py --run-dir results/ab/v9_44 \
    --tasks MarkorDeleteNote,ExpenseDeleteSingle --steps 3 --out checks/ab/v4/gpu_v4_check.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

J = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(J))

from jev.ab.core import render as render_lib  # noqa: E402
from jev.ab.core.types import Candidate  # noqa: E402

OVERRIDES = {"b_context": "after_a", "a_format": "long", "a_cands": True, "a_note": True, "q2_group_none": True,
             "infeasible_guard": True, "swipe_names": "content"}


def load_jsonl(p):
  return [json.loads(l) for l in open(p) if l.strip()]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run-dir", required=True)
  ap.add_argument("--tasks", required=True)
  ap.add_argument("--steps", type=int, default=3)
  ap.add_argument("--out", required=True)
  a = ap.parse_args()

  import torch
  from jev.ab.engine.backend_recompute import RecomputeBackend
  from jev.ab.engine.config import EngineConfig
  from jev.ab.engine.engine import AbEngine
  from jev.ab.engine.readout import label_readout

  steps = load_jsonl(os.path.join(a.run_dir, "runner", "steps.jsonl"))
  calls = {c["call_id"]: c for c in load_jsonl(os.path.join(a.run_dir, "runner", "calls.jsonl"))}
  log_dir = str(J / "checks/ab/v4/gpu_v4_logs")
  eng = AbEngine.load(EngineConfig(backend="a_kv", log_dir=log_dir, warmup=True, a_max_new_tokens=1024,
                                   a_max_new_tokens_first=1024))
  be = eng.backend
  out = {"cases": [], "fail": []}
  for task in a.tasks.split(","):
    ep = sorted([s for s in steps if s["task"] == task and s.get("action_line")], key=lambda s: s["step"])
    ep = [s for s in ep if s["step"] < a.steps]
    if not ep:
      continue
    sess = eng.open_session({"run": "gpu_v4_check", "task": task, "instance": 0, "attempt": 0,
                             "episode_dir": task, "goal": ep[0]["goal"]}, dict(OVERRIDES))
    for s in ep:
      k = s["step"]
      shot = None
      cid = s["call_ids"].get("a")
      if cid and cid in calls:
        shot = calls[cid].get("screenshot_before")
      shot = str((Path(a.run_dir) / "runner" / (shot or s["states"][s["screen_used"]]["screen"])).resolve())
      wh = tuple(s["screen"]["screen_wh"])
      payload = [{"uid": d["uid"], "body": render_lib.candidate_body(Candidate.from_dict(d), wh)}
                 for d in s["candidates"]]
      kb = bool(s["screen"]["keyboard_visible"])
      case = {"task": task, "step": k}
      # (1) V on P (builds P's KV) vs full recompute
      t0 = time.perf_counter()
      v = eng.run_verify(sess, k, shot, "completion", candidates=payload, keyboard_visible=kb, facts=[])
      case["v_kv_s"] = round(time.perf_counter() - t0, 3)
      br = eng.build_v_branch(sess, k, shot, "completion", candidates=payload, keyboard_visible=kb, facts=[])
      full = RecomputeBackend.readout(be, sess, br)
      rf = label_readout(full.last_logits, br.label_ids, eng.st)
      case["v_probs_kv"] = [round(x, 4) for x in v["probs"]]
      case["v_probs_full"] = [round(x, 4) for x in rf["probs"]]
      case["v_maxdiff"] = round(max(abs(x - y) for x, y in zip(v["probs"], rf["probs"])), 5)
      case["v_p_len"] = v["p_len"]
      case["v_prefill_s"] = v["prefill_s"]
      case["v_saved"] = v["record"]["kv"].get("saved_tokens")
      # (2) A on the kept P vs full generate
      goals = ["1. Open the app: tried at step 1, not confirmed yet", "2. Finish the request: not started"]
      ra = eng.run_a(sess, k, shot, candidates=payload, keyboard_visible=kb, goals=goals)
      case["a_kv_reused"] = ra["record"]["kv"].get("reused_tokens")
      case["a_kv_prefill_s"] = ra["record"].get("prefill_s")
      be._drop(sess)
      rb = eng.run_a(sess, k, shot, candidates=payload, keyboard_visible=kb, goals=goals)
      case["a_full_prefill_s"] = rb["record"].get("prefill_s")
      case["a_same_text"] = ra["text"] == rb["text"]
      if not case["a_same_text"]:
        case["a_text_kv"] = ra["text"][:600]
        case["a_text_full"] = rb["text"][:600]
      # A again on the prefix (repair path: a second A call of the step on the kept P) -> must equal ra
      v2 = eng.run_verify(sess, k, shot, "completion", candidates=payload, keyboard_visible=kb, facts=[])
      rc = eng.run_a(sess, k, shot, candidates=payload, keyboard_visible=kb, goals=goals)
      case["a_repair_path_same_as_first"] = rc["text"] == ra["text"]
      case["v_after_a_same"] = [round(x, 4) for x in v2["probs"]] == case["v_probs_kv"]
      # (3) B Q1 on A's KV (v8 path), and (4) the sub-goal Q2 on A's KV
      dec, recs = eng.run_q1(sess, k, payload, kb)
      case["q1_choice"] = dec.choice_index
      case["q1_reused"] = recs[0]["kv"].get("reused_tokens") if recs else None
      sg_c = [{"uid": "g0", "body": "Open the app"}, {"uid": "g1", "body": "Finish the request"}]
      dec2, recs2 = eng.run_q2(sess, k, sg_c, kb, "subgoal", None, option_list="all")
      case["subgoal_probs"] = [round(x, 4) for x in dec2.probs]
      case["subgoal_reused"] = recs2[0]["kv"].get("reused_tokens") if recs2 else None
      eng.commit(sess, k, s["action_line"])
      print(json.dumps(case, ensure_ascii=False), flush=True)
      out["cases"].append(case)
      if case["v_maxdiff"] > 0.02:
        out["fail"].append(("v", task, k))
    eng.close_session(sess.session_id)
  out["n"] = len(out["cases"])
  out["a_same"] = sum(1 for c in out["cases"] if c["a_same_text"])
  out["a_repair_same"] = sum(1 for c in out["cases"] if c["a_repair_path_same_as_first"])
  out["v_maxdiff"] = max((c["v_maxdiff"] for c in out["cases"]), default=None)
  with open(a.out, "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
  print("SUMMARY", json.dumps({k: out[k] for k in ("n", "a_same", "a_repair_same", "v_maxdiff", "fail")}))
  del torch


if __name__ == "__main__":
  main()
