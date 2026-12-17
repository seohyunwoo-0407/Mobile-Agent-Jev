"""v5 KV equivalence check (brief "v5" section 6), backend a_kv, prefix_mode shared; about 15 model calls per step.

On recorded steps of a run (screenshot, candidates, goal, executed action line) the engine is driven as the v5 agent
drives it, and every KV shortcut is compared with full recomputation of the same token ids:
  ids        the A branch from P + suffix and the full branch are the same ids (P = trunk, screen, screen elements)
  v_order    V before A and V after A on the same P give the same probabilities (P is not changed by A)
  v_kv_full  V on the kept P vs V fully recomputed: probs, argmax, the 0.9 threshold decision
  a_tf       teacher forcing: A's generated ids fed to (P KV + suffix) and to the full ids: per-position argmax
             agreement, max |logit diff|, the first position whose argmax differs and the full path's top-1 / top-2
             margin there (a small margin = a bf16 near tie; a large one would mean a KV / position bug)
  a_gen      A by model.generate on the full ids (legacy, no P) vs A on P (shared): first divergent token, same
             Status / Next action type / Argument
  b          B Q1 and Q2 (click) on A's kept KV vs full recompute: argmax and max |prob diff|
  recovery   the recovery call on P vs the same branch fully generated; B Q1 after it on KV vs full
  cache      after every readout / generate the kept cache length equals its ids (no branch KV left after a crop);
             after commit no KV of the step is kept (no stale previous-step KV)
Generation config: both paths are greedy argmax (engine: do_sample=False; _generate_on_prefix: argmax), so any
difference is numeric.

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    /home/hyeonrae/yes/envs/qwen3-vl/bin/python checks/ab/v5/gpu_v5_kv_check.py --run-dir results/ab/v9_44 \
    --tasks MarkorDeleteNote,ExpenseDeleteSingle --steps 3 --out checks/ab/v5/gpu_v5_kv_check.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

J = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(J))

from jev.ab.core import prompts as P  # noqa: E402
from jev.ab.core import render as render_lib  # noqa: E402
from jev.ab.core.parse_a import parse_a, then_action  # noqa: E402
from jev.ab.core.prompts import A_FIELD_ORDER_LONG  # noqa: E402
from jev.ab.core.types import Candidate  # noqa: E402

OVERRIDES = {"b_context": "after_a", "a_format": "long", "a_cands": True, "a_note": True, "q2_group_none": True,
             "infeasible_guard": True, "swipe_names": "finger_v5", "prefix_mode": "shared"}


def load_jsonl(p):
  return [json.loads(l) for l in open(p) if l.strip()]


def first_diff(a, b):
  for i, (x, y) in enumerate(zip(a, b)):
    if x != y:
      return i
  return None if len(a) == len(b) else min(len(a), len(b))


def fields_of(text):
  f = parse_a(text, order_fields=A_FIELD_ORDER_LONG)
  return {"status": f.status, "next_type": then_action(f.next), "argument": f.argument}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run-dir", required=True)
  ap.add_argument("--tasks", required=True)
  ap.add_argument("--steps", type=int, default=3)
  ap.add_argument("--out", required=True)
  a = ap.parse_args()

  import torch
  from transformers import DynamicCache
  from jev.ab.engine.backend_recompute import RecomputeBackend
  from jev.ab.engine.config import EngineConfig
  from jev.ab.engine.engine import AbEngine
  from jev.ab.engine.readout import label_readout
  from jev.ab.engine.segments import build_r

  steps = load_jsonl(os.path.join(a.run_dir, "runner", "steps.jsonl"))
  calls = {c["call_id"]: c for c in load_jsonl(os.path.join(a.run_dir, "runner", "calls.jsonl"))}
  log_dir = str(J / "checks/ab/v5/gpu_v5_logs")
  eng = AbEngine.load(EngineConfig(backend="a_kv", log_dir=log_dir, warmup=True, a_max_new_tokens=1024,
                                   a_max_new_tokens_first=1024))
  be = eng.backend
  st = eng.st
  out = {"cases": [], "fail": []}

  def cache_ok(sess):
    ent = be._a.get(sess.session_id)
    return ent is None or int(ent["cache"].get_seq_length()) == len(ent["ids"])

  def probs_of(logits, br):
    return label_readout(logits, br.label_ids, st)["probs"]

  def teacher_forced(br, gen):
    """(full logits, P+suffix logits) [n, V] at the positions that predict gen (gen[:-1] fed after the prompt)."""
    n = len(gen)
    ids = list(br.ids) + list(gen[:-1])
    x = torch.tensor([ids], dtype=torch.long, device=be.device)
    am = torch.ones_like(x)
    grid = br.image.image_grid_thw.to(be.device)
    pv = br.image.pixel_values.to(be.device)
    with torch.inference_mode():
      pos = be.positions(x, am, grid)
      full = be.model(input_ids=x, attention_mask=am, position_ids=pos, use_cache=False, logits_to_keep=n,
                      pixel_values=pv, image_grid_thw=grid).logits[0].float()
      p_len = int(br.meta["p_len"])
      cache = DynamicCache()
      be.model(input_ids=x[:, :p_len], attention_mask=am[:, :p_len], position_ids=pos[:, :, :p_len],
               past_key_values=cache, use_cache=True, logits_to_keep=1, pixel_values=pv, image_grid_thw=grid)
      kv = be.model(input_ids=x[:, p_len:], attention_mask=am, position_ids=pos[:, :, p_len:], past_key_values=cache,
                    use_cache=True, logits_to_keep=n).logits[0].float()
    return full, kv

  for task in a.tasks.split(","):
    ep = sorted([s for s in steps if s["task"] == task and s.get("action_line")], key=lambda s: s["step"])
    ep = [s for s in ep if s["step"] < a.steps]
    if not ep:
      continue
    sess = eng.open_session({"run": "gpu_v5_kv_check", "task": task, "instance": 0, "attempt": 0,
                             "episode_dir": task, "goal": ep[0]["goal"]}, dict(OVERRIDES))
    for s in ep:
      k = s["step"]
      shot = None
      cid = s["call_ids"].get("a")
      if cid and cid in calls:
        shot = calls[cid].get("screenshot_before")
      shot = str((Path(a.run_dir) / "runner" / (shot or s["states"][s["screen_used"]]["screen"])).resolve())
      wh = tuple(s["screen"]["screen_wh"])
      cands = [Candidate.from_dict(d) for d in s["candidates"]]
      payload = [{"uid": c.uid, "body": render_lib.candidate_body(c, wh)} for c in cands]
      kb = bool(s["screen"]["keyboard_visible"])
      case = {"task": task, "step": k, "n_cands": len(payload)}
      ok = case.setdefault("cache_ok", [])
      # V before A (builds P)
      v1 = eng.run_verify(sess, k, shot, "completion_v5", candidates=payload, keyboard_visible=kb,
                          conditions=["UNKNOWN: nothing checked"])
      ok.append(cache_ok(sess))
      # A on P (shared)
      ra = eng.run_a(sess, k, shot, candidates=payload, keyboard_visible=kb)
      ok.append(cache_ok(sess))
      gen = list(ra["record"]["output_token_ids"])
      case["a_reused"] = ra["record"]["kv"].get("reused_tokens")
      case["p_len"] = ra["record"].get("p_len")
      case["p_build_s"] = ra["record"].get("p_build_s")
      case["a_prefill_s"] = ra["record"].get("prefill_s")
      case["a_decode_s"] = ra["record"].get("decode_s")
      br_a = eng.build_a_branch(sess, k, shot, candidates=payload, keyboard_visible=kb)
      case["ids_p_prefix"] = br_a.ids[:br_a.meta["p_len"]] == eng.build_v_branch(
          sess, k, shot, "completion_v5", candidates=payload, keyboard_visible=kb).ids[:br_a.meta["p_len"]]
      # B on A's KV vs full (Q1, Q2 click)
      br_q1 = eng.build_b_branch(sess, k, "Q1", payload, kb)
      kv1 = be.readout(sess, br_q1)
      ok.append(cache_ok(sess))
      f1 = RecomputeBackend.readout(be, sess, br_q1)
      p_kv, p_full = probs_of(kv1.last_logits, br_q1), probs_of(f1.last_logits, br_q1)
      case["b_q1_reused"] = kv1.kv.reused_tokens
      case["b_q1_same_argmax"] = max(range(len(p_kv)), key=p_kv.__getitem__) == max(range(len(p_full)),
                                                                                   key=p_full.__getitem__)
      case["b_q1_maxdiff"] = round(max(abs(x - y) for x, y in zip(p_kv, p_full)), 5)
      if 2 <= len(payload) <= 25:
        br_q2 = eng.build_b_branch(sess, k, "Q2", [p["body"] for p in payload], kb, action_type="click", none=True)
        kv2 = be.readout(sess, br_q2)
        f2 = RecomputeBackend.readout(be, sess, br_q2)
        q_kv, q_full = probs_of(kv2.last_logits, br_q2), probs_of(f2.last_logits, br_q2)
        case["b_q2_same_argmax"] = max(range(len(q_kv)), key=q_kv.__getitem__) == max(range(len(q_full)),
                                                                                     key=q_full.__getitem__)
        case["b_q2_maxdiff"] = round(max(abs(x - y) for x, y in zip(q_kv, q_full)), 5)
      # V after A (A's KV is cropped back to P) == V before A; V on KV vs full
      v2 = eng.run_verify(sess, k, shot, "completion_v5", candidates=payload, keyboard_visible=kb,
                          conditions=["UNKNOWN: nothing checked"])
      ok.append(cache_ok(sess))
      case["v_before_after_maxdiff"] = round(max(abs(x - y) for x, y in zip(v1["probs"], v2["probs"])), 6)
      case["v_reused_before_after"] = [v1["reused_tokens"], v2["reused_tokens"]]
      br_v = eng.build_v_branch(sess, k, shot, "completion_v5", candidates=payload, keyboard_visible=kb,
                                conditions=["UNKNOWN: nothing checked"])
      fv = label_readout(RecomputeBackend.readout(be, sess, br_v).last_logits, br_v.label_ids, st)
      case["v_probs_kv"] = [round(x, 4) for x in v1["probs"]]
      case["v_probs_full"] = [round(x, 4) for x in fv["probs"]]
      case["v_maxdiff"] = round(max(abs(x - y) for x, y in zip(v1["probs"], fv["probs"])), 5)
      case["v_same_threshold"] = (v1["probs"][0] >= 0.9) == (fv["probs"][0] >= 0.9)
      case["v_same_argmax"] = v1["choice"] == "ABC"[max(range(3), key=fv["probs"].__getitem__)]
      case["v_label_mass"] = v1["label_mass"]
      # teacher forcing of A's output: P+suffix vs full
      full_l, kv_l = teacher_forced(br_a, gen)
      am_f, am_k = full_l.argmax(-1), kv_l.argmax(-1)
      agree = (am_f == am_k)
      case["a_tf_positions"] = int(agree.numel())
      case["a_tf_argmax_agree"] = int(agree.sum())
      case["a_tf_max_logit_diff"] = round(float((full_l - kv_l).abs().max()), 4)
      top1 = am_f.unsqueeze(-1)
      case["a_tf_top1_logit_diff"] = round(float((full_l.gather(-1, top1) - kv_l.gather(-1, top1)).abs().max()), 4)
      if not bool(agree.all()):
        i = int((~agree).nonzero()[0])
        top2 = full_l[i].topk(2).values
        case["a_tf_first_flip"] = i
        case["a_tf_flip_margin_full"] = round(float(top2[0] - top2[1]), 4)
      # A by model.generate on the full ids (legacy) vs A on P
      gfull = RecomputeBackend.generate(be, sess, br_a, 1024)
      ids_full = list(gfull.ids)
      case["a_gen_same_ids"] = ids_full == gen
      case["a_gen_first_diff"] = first_diff(ids_full, gen)
      t_full = st.decode(ids_full, skip_special_tokens=True)
      fk, ff = fields_of(ra["text"]), fields_of(t_full)
      case["a_fields_same"] = {k2: fk[k2] == ff[k2] for k2 in fk}
      if not case["a_gen_same_ids"]:
        case["a_text_kv"] = ra["text"][:400]
        case["a_text_full"] = t_full[:400]
      # recovery on P vs full generate of the same branch, B after it
      rr = eng.run_recovery(sess, k, shot, "reasoning", "completion", candidates=payload, keyboard_visible=kb,
                            evidence=["the verifier chose B"], rejected="Status done; Next: none")
      ok.append(cache_ok(sess))
      case["r_reused"] = rr["record"]["kv"].get("reused_tokens")
      r_text = P.recovery_instruction_text(k + 1, "completion", cands=True, evidence=["the verifier chose B"],
                                           rejected="Status done; Next: none", failed=None)
      br_r = build_r(st, sess.trunk, k, eng._image(shot), r_text, a_cands=eng._a_cands_text(sess, payload, kb))
      case["r_ids_match_record"] = br_r.ids[:br_r.meta["p_len"]] == br_a.ids[:br_a.meta["p_len"]]
      gr = RecomputeBackend.generate(be, sess, br_r, 320)
      case["r_same_ids"] = list(gr.ids) == list(rr["record"]["output_token_ids"])
      case["r_first_diff"] = first_diff(list(gr.ids), list(rr["record"]["output_token_ids"]))
      case["r_parsed_ok"] = rr["parsed"]["ok"]
      r_gen = list(rr["record"]["output_token_ids"])
      rf_l, rk_l = teacher_forced(br_r, r_gen)
      r_agree = rf_l.argmax(-1) == rk_l.argmax(-1)
      case["r_tf_argmax_agree"] = f"{int(r_agree.sum())}/{int(r_agree.numel())}"
      if not bool(r_agree.all()):
        i = int((~r_agree).nonzero()[0])
        t2 = rf_l[i].topk(2).values
        case["r_tf_first_flip"] = i
        case["r_tf_flip_margin_full"] = round(float(t2[0] - t2[1]), 4)
      if not case["r_same_ids"]:
        j = case["r_first_diff"]
        if j is not None and j < len(r_gen):
          t2 = rk_l[j].topk(2).values      # the KV path's own margin where the two generations part
          case["r_gen_diff_margin_kv"] = round(float(t2[0] - t2[1]), 4)
      if rr["staged"]:
        br_q1r = eng.build_b_branch(sess, k, "Q1", payload, kb)
        kvr = be.readout(sess, br_q1r)
        fr = RecomputeBackend.readout(be, sess, br_q1r)
        pr_kv, pr_full = probs_of(kvr.last_logits, br_q1r), probs_of(fr.last_logits, br_q1r)
        case["b_after_r_reused"] = kvr.kv.reused_tokens
        case["b_after_r_maxdiff"] = round(max(abs(x - y) for x, y in zip(pr_kv, pr_full)), 5)
      eng.commit(sess, k, s["action_line"])
      case["no_stale_kv_after_commit"] = be._a.get(sess.session_id) is None
      case["cache_ok"] = all(ok)
      print(json.dumps(case, ensure_ascii=False), flush=True)
      out["cases"].append(case)
      if case["v_maxdiff"] > 0.02 or not case["v_same_threshold"] or not case["cache_ok"] \
          or not case["no_stale_kv_after_commit"] or not case["ids_p_prefix"] or case["v_before_after_maxdiff"] > 1e-3:
        out["fail"].append((task, k))
    eng.close_session(sess.session_id)
  cs = out["cases"]
  out["n"] = len(cs)
  out["summary"] = {
      "a_gen_same_ids": sum(c["a_gen_same_ids"] for c in cs),
      "a_status_same": sum(c["a_fields_same"]["status"] for c in cs),
      "a_next_type_same": sum(c["a_fields_same"]["next_type"] for c in cs),
      "a_argument_same": sum(c["a_fields_same"]["argument"] for c in cs),
      "a_tf_argmax_agree": f"{sum(c['a_tf_argmax_agree'] for c in cs)}/{sum(c['a_tf_positions'] for c in cs)}",
      "a_tf_max_logit_diff": max((c["a_tf_max_logit_diff"] for c in cs), default=None),
      "a_tf_top1_logit_diff": max((c["a_tf_top1_logit_diff"] for c in cs), default=None),
      "a_tf_flip_margins": [c.get("a_tf_flip_margin_full") for c in cs if "a_tf_flip_margin_full" in c],
      "b_q1_same_argmax": sum(c["b_q1_same_argmax"] for c in cs),
      "b_q1_maxdiff": max((c["b_q1_maxdiff"] for c in cs), default=None),
      "b_q2_same_argmax": sum(c.get("b_q2_same_argmax", True) for c in cs),
      "b_q2_maxdiff": max((c.get("b_q2_maxdiff", 0.0) for c in cs), default=None),
      "v_same_argmax": sum(c["v_same_argmax"] for c in cs),
      "v_same_threshold": sum(c["v_same_threshold"] for c in cs),
      "v_maxdiff": max((c["v_maxdiff"] for c in cs), default=None),
      "v_before_after_maxdiff": max((c["v_before_after_maxdiff"] for c in cs), default=None),
      "r_same_ids": sum(c["r_same_ids"] for c in cs),
      "r_tf_argmax_agree": [c["r_tf_argmax_agree"] for c in cs],
      "r_tf_flip_margins": [c.get("r_tf_flip_margin_full") for c in cs if "r_tf_flip_margin_full" in c],
      "r_gen_diff_margins_kv": [c.get("r_gen_diff_margin_kv") for c in cs if "r_gen_diff_margin_kv" in c],
      "cache_ok": sum(c["cache_ok"] for c in cs),
      "no_stale_kv": sum(c["no_stale_kv_after_commit"] for c in cs),
      "ids_p_prefix": sum(c["ids_p_prefix"] for c in cs)}
  with open(a.out, "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
  print("SUMMARY", json.dumps({"n": out["n"], "fail": out["fail"], **out["summary"]}))


if __name__ == "__main__":
  main()
