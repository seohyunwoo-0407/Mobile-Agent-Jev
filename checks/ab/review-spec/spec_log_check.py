#!/usr/bin/env python
"""Spec-lens review check over A->B run logs (pure JSON; no tokenizer, no GPU).

  python3 checks/ab/review-spec/spec_log_check.py RUN_DIR [RUN_DIR ...]

Checks, per run dir (runner/ + engine/):
  S1 branch layout: A = [image, a_instr, tail] (+ a_partial, status_head for status_completion),
     B = [update_head, delta, update_tail, cands, b_instr, tail]; trunk segments text-only.
  S2 B never generates: output_tokens 0, decode_s 0, len(probs) == n_options == len(label_ids),
     probs sum ~ 1, choice == argmax, Q1 label ids 32..43 (or 64..75), Q2 ids in the alphabet.
  S3 B sees exactly the delta that A's call staged (ids equal).
  S4 Q2 only when the step's Q1 choice is click / long_press / type; Q1 options == spec's 12.
  S5 screen reads per step (calls with vision tokens > 0).
  S6 commit text == 'Action k: ' + action_line; trunk_tokens of each call == trunk at its version.
  S7 wait_s ~ 3.0 for every non-terminal step; group sizes <= 26.
  S8 spec-8 keys present in every merged call line.
"""
import collections
import json
import os
import sys

sys.dont_write_bytecode = True

SPEC12 = ["click", "long_press", "type", "swipe_up", "swipe_down", "swipe_left", "swipe_right",
          "back", "home", "open_app", "answer", "wait"]
SPEC8 = ["task", "step", "agent", "branch", "question", "trunk_tokens", "computed_vision_tokens",
         "computed_text_tokens", "output_tokens", "prefill_s", "decode_s", "executed_action",
         "screenshot_before", "screenshot_after", "tree_before", "tree_after", "kv"]


def rj(p):
  with open(p, encoding="utf-8") as f:
    return [json.loads(l) for l in f if l.strip()]


def check(spec):
  run, _, eng = spec.partition("::")
  eng = eng or os.path.join(run, "engine")
  out = collections.Counter()
  probs_ = []
  calls = rj(os.path.join(run, "runner", "calls.jsonl"))
  steps = rj(os.path.join(run, "runner", "steps.jsonl"))
  sess_ids = {c["session_id"] for c in calls}
  sessions = {}
  for sid in sess_ids:
    sessions[sid] = rj(os.path.join(eng, "sessions", sid + ".jsonl"))
  # trunk per version, staged deltas per step
  trunk_at = {}
  staged = {}
  commits = {}
  for sid, ev in sessions.items():
    trunk = []
    for e in ev:
      if e["event"] == "open":
        trunk = list(e["segments"])
        trunk_at[(sid, 0)] = list(trunk)
      elif e["event"] == "stage":
        staged[(sid, e["step"], e.get("call_id"))] = e["segments"]
        staged[(sid, e["step"], "last")] = e["segments"]
      elif e["event"] == "commit":
        trunk = trunk + e["segments"]
        trunk_at[(sid, e["trunk_version"])] = list(trunk)
        commits[(sid, e["step"])] = e["segments"]
  for (sid, v), tr in trunk_at.items():
    kinds = {s["kind"] for s in tr}
    if not kinds <= {"system", "task", "update_head", "delta", "update_tail", "action"}:
      out["FAIL trunk_non_text"] += 1
    if any("n_vision" in s for s in tr):
      out["FAIL trunk_has_image"] += 1
  out["trunk_versions_checked"] = len(trunk_at)
  step_by = {(s["session_id"], s["step"]): s for s in steps}
  a_call_of_step = {}
  reads = collections.Counter()
  for c in calls:
    if any(k not in c for k in SPEC8):
      out["FAIL spec8_key_missing"] += 1
      out["missing:" + ",".join(k for k in SPEC8 if k not in c)] += 1
    kinds = [s["kind"] for s in c["branch_segments"]]
    key = (c["session_id"], c["step"])
    if (c.get("computed_vision_tokens") or 0) > 0:
      reads[key] += 1
    tr = trunk_at.get((c["session_id"], c["trunk_version"]))
    if tr is None or sum(s["n_tokens"] for s in tr) != c["trunk_tokens"]:
      out["FAIL trunk_tokens_mismatch"] += 1
    if c["agent"] == "A":
      exp = ["image", "a_instr", "tail"]
      if c.get("stage") == "status_completion":
        exp = exp + ["a_partial", "status_head"]
      else:
        a_call_of_step[key] = c["call_id"]
      if kinds != exp:
        out["FAIL a_layout " + "/".join(kinds)] += 1
      else:
        out["ok a_layout"] += 1
    elif c["agent"] == "B":
      if kinds != ["update_head", "delta", "update_tail", "cands", "b_instr", "tail"]:
        out["FAIL b_layout " + "/".join(kinds)] += 1
      else:
        out["ok b_layout"] += 1
      b = c["b"]
      if c["output_tokens"] != 0 or c["decode_s"] != 0.0 or c.get("output_token_ids"):
        out["FAIL b_generated"] += 1
      n = b["n_options"]
      p = b["probs"]
      if not (len(p) == n == len(b["label_ids"])):
        out["FAIL b_len"] += 1
      if abs(sum(p) - 1) > 1e-4:
        out["FAIL b_sum"] += 1
      if p.index(max(p)) != b["choice_index"]:
        out["FAIL b_argmax"] += 1
      if c["question"] == "Q1":
        if b["option_names"] != SPEC12 and c["order"] == "given":
          out["FAIL q1_names"] += 1
        if b["label_ids"] not in (list(range(32, 44)), list(range(64, 76))):
          out["FAIL q1_label_ids"] += 1
        st = step_by.get(key)
      else:
        if not set(b["label_ids"]) <= set(range(32, 58)) | set(range(64, 90)) | set(range(15, 25)):
          out["FAIL q2_label_ids"] += 1
        if c.get("stage") == "group" and n > 26:
          out["FAIL group_gt26"] += 1
        st = step_by.get(key)
        if st is None or (st.get("q1") or {}).get("choice") not in ("click", "long_press", "type"):
          out["FAIL q2_without_q2_type"] += 1
        else:
          out["ok q2_only_for_q2_types"] += 1
      probs_.append((c["question"], c["b"]["confidence"]))
  # B sees A's staged delta
  for c in calls:
    if c["agent"] != "B":
      continue
    key = (c["session_id"], c["step"])
    a_id = a_call_of_step.get(key)
    st = staged.get((c["session_id"], c["step"], a_id))
    if st is None:
      out["FAIL no_stage_for_b"] += 1
      continue
    bd = [s for s in c["branch_segments"] if s["kind"] == "delta"][0]["ids"]
    sd = [s for s in st if s["kind"] == "delta"][0]["ids"]
    out["ok b_delta_eq_a_stage" if bd == sd else "FAIL b_delta_ne_a_stage"] += 1
  # commits and waits
  for s in steps:
    key = (s["session_id"], s["step"])
    if s.get("termination"):
      out["terminal_steps"] += 1
      if key in commits:
        out["FAIL commit_after_termination"] += 1
      continue
    seg = commits.get(key)
    exp = f"Action {s['step'] + 1}: {s['action_line']}\n\n"
    if seg is None or seg[-1]["kind"] != "action" or seg[-1]["text"] != exp:
      out["FAIL commit_text"] += 1
    else:
      out["ok commit_text"] += 1
    w = (s.get("timing") or {}).get("wait_s")
    if w is None or abs(w - 3.0) > 0.1:
      out["FAIL wait_not_3s"] += 1
    else:
      out["ok wait_3s"] += 1
  out["screen_reads_per_step"] = dict(collections.Counter(reads[(s["session_id"], s["step"])] for s in steps))
  return dict(out)


if __name__ == "__main__":
  res = {r: check(r) for r in sys.argv[1:]}
  print(json.dumps(res, indent=1, default=str))
