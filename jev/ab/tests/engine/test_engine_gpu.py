"""ENGINE GPU smoke test (contract 9, ENGINE 3). ONE GPU from {2,3,4,5,7} with < 100 MiB used;
about three dozen model calls (2 warm-up + 5 A + ~25 B + 1 OP + 1 generate + 1 plain forward + 2 HTTP).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> PYTHONDONTWRITEBYTECODE=1 \
        /home/hyeonrae/yes/envs/qwen3-vl/bin/python jev/ab/tests/engine/test_engine_gpu.py

(a) A on 5 real probe screenshots (2 episodes, steps 0-2 / 0-1; goals from tasks.jsonl): 2,550
    vision tokens, branch order text -> image -> instruction on the ids, parsed fields, output length
    vs the 80-token target, prefill / decode times.
(b) B Q1 / Q2 on real candidate lists (CORE extract + render): label mass, choice, confidence,
    order reversal; the contract 4.2 Markor example (expect Q1 'A' = click, Q2 'H'); a real screen
    with > 26 candidates grouped (AZ26) and in one pass (AZaz09_62); forced small groups (size 5).
(c) trunk prefix property asserted on ids for every A / B / OP branch and the next trunk.
(d) full-recompute sanity: the same Q2 prompt through the engine vs a plain model(...) forward
    (no explicit positions, all logits): same label argmax; plus a 1-token greedy generate equals
    the readout argmax when label mass > 0.5.
(e) HTTP round trip: the FastAPI app on this engine (uvicorn in a thread, 127.0.0.1), client.py.
(f) GPU release is confirmed by the caller with nvidia-smi after the process exits.

Outputs: J/checks/ab/engine/gpu_smoke.json, logs in J/checks/ab/engine/gpu_logs/.
"""
import os
import shutil
import socket
import sys
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import _common as C  # noqa: E402

from jev.ab.core.candidates import hit_test  # noqa: E402
from jev.ab.core.render import candidate_ref  # noqa: E402
from jev.ab.engine.config import EngineConfig  # noqa: E402
from jev.ab.engine.engine import AbEngine  # noqa: E402
from jev.ab.engine.segments import prompt_sha256  # noqa: E402

N_CALLS = {"n": 0}


def dec_brief(d, recs):
    return {"choice_index": d.choice_index, "confidence": d.confidence, "confidence_joint": d.confidence_joint,
            "margin": d.margin, "label_mass": d.label_mass, "label_mass_min": d.label_mass_min,
            "top_nonlabel": d.top_nonlabel, "grouped": d.grouped, "n_options": d.n_options,
            "reversed": d.reversed, "n_calls": len(recs),
            "choice_label": recs[0]["b"]["choice_label"] if recs and not d.grouped else None,
            "prefill_s": [r["prefill_s"] for r in recs], "prompt_tokens": [r["prompt_tokens"] for r in recs],
            "top5": recs[0]["b"]["top5"] if recs else None}


def main():
    ck = C.Checks()
    log_dir = os.path.join(C.OUT, "gpu_logs")
    shutil.rmtree(log_dir, ignore_errors=True)
    t0 = time.time()
    eng = AbEngine.load(EngineConfig(log_dir=log_dir, warmup=True))
    load_s = time.time() - t0
    st = eng.st
    out = {"load_and_warmup_s": round(load_s, 1), "loader_info": {k: eng.loader_info.get(k) for k in
                                                                  ("gpu_name", "gpu", "dtype", "model_code_path",
                                                                   "load_seconds")}}
    print("loaded", out, flush=True)
    import torch

    states = {r["state_id"]: r for r in C.load_states()}
    goals = C.load_goals()

    def check_prefix(sess, branches, label):
        T = sess.trunk_ids()
        ok = all(br.ids[:len(T)] == T and br.trunk_len == len(T) for br in branches)
        return ok

    prefix_ok = True
    a_rows, b_rows = [], []

    # ---------------------------------------------------------------- (a) + (b) + (c): two episodes
    episodes = [("MarkorCreateNote", ["crawl_MarkorCreateNote_00", "crawl_MarkorCreateNote_01",
                                      "crawl_MarkorCreateNote_02"]),
                ("SystemWifiTurnOn", ["crawl_SystemWifiTurnOn_00", "crawl_SystemWifiTurnOn_01"])]
    forests = C.load_forests({s for _, ss in episodes for s in ss} | {"crawl_MarkorCreateNote_01"})
    for task, sids in episodes:
        sess = eng.open_session({"run": "gpu_smoke", "task": task, "instance": 0, "attempt": 0,
                                 "episode_dir": f"{task}_0", "goal": goals[task]})
        for step, sid in enumerate(sids):
            img = C.screen(sid)
            a_br = eng.build_a_branch(sess, step, img)
            prefix_ok &= check_prefix(sess, [a_br], "A")
            kinds = [s.kind for s in a_br.branch_segments]
            ids = a_br.ids
            T = a_br.trunk_len
            vs = ids.index(st.vision_start)
            ve = ids.index(st.vision_end)
            instr_start = len(ids) - len(a_br.segments[-1].ids) - len(a_br.segments[-2].ids)
            order_ok = (kinds == ["image", "a_instr", "tail"] and T <= vs < ve < instr_start
                        and ids.count(st.image_pad) == 2550 and all(i == st.image_pad for i in ids[vs + 1:ve])
                        and st.image_pad not in ids[:vs] and st.image_pad not in ids[ve:])
            ra = eng.run_a(sess, step, img)
            N_CALLS["n"] += 1
            rec = ra["record"]
            same = rec["prompt_sha256"] == prompt_sha256(ids)
            ck.ok(f"A {sid} step {step}: 2550 vision, text->image->instruction on ids, ran the asserted branch",
                  rec["vision_tokens"] == 2550 and order_ok and same,
                  {"prompt": rec["prompt_tokens"], "trunk": rec["trunk_tokens"], "out": rec["output_tokens"],
                   "delta": ra["delta_tokens"], "prefill_s": rec["prefill_s"], "decode_s": rec["decode_s"]})
            gen = rec["output_token_ids"]
            delta_ids = sess.pending[1].ids
            exp = list(gen)
            while exp and exp[-1] in st.eos_ids:
                exp.pop()
            exp = exp[:len(exp) - rec["a"]["delta_ws_stripped"]] if rec["a"]["delta_ws_stripped"] else exp
            ck.ok(f"A {sid}: delta ids == generated ids minus eos / trailing whitespace", delta_ids == exp)
            a_rows.append({"state": sid, "task": task, "step": step, "text": ra["text"],
                           "fields": ra["fields"].to_dict(), "well_formed": ra["fields"].well_formed,
                           "output_tokens": ra["output_tokens"], "delta_tokens": ra["delta_tokens"],
                           "content_tokens": rec["a"]["content_tokens"], "finish_reason": ra["finish_reason"],
                           "prompt_tokens": rec["prompt_tokens"], "vision_tokens": rec["vision_tokens"],
                           "trunk_tokens": rec["trunk_tokens"], "preprocess_s": rec["preprocess_s"],
                           "prefill_s": rec["prefill_s"], "decode_s": rec["decode_s"], "total_s": rec["total_s"],
                           "decode_ms_per_token": (round(1000 * rec["decode_s"] / max(1, rec["output_tokens"] - 1), 2)
                                                   if rec["decode_s"] else None),
                           "image": rec["image"]})
            print("A", sid, step, repr(ra["text"]), flush=True)
            # B on this screen's real candidates, with A's own delta
            sc, cands = C.screen_candidates(forests[sid])
            rc = step < 2            # reversal on the first two steps of each episode
            q1b = eng.build_b_branch(sess, step, "Q1", [c["body"] for c in cands], sc.keyboard_visible)
            d1, r1 = eng.run_q1(sess, step, cands, sc.keyboard_visible, reverse_check=rc,
                                extractor_version="r4f-v2")
            N_CALLS["n"] += len(r1)
            branches = [q1b]
            row = {"state": sid, "step": step, "n_candidates": len(cands), "next": ra["fields"].next,
                   "q1": dec_brief(d1, r1), "q1_choice": d1.option_names[d1.choice_index]}
            if len(cands) >= 2 and rc:
                q2b = eng.build_b_branch(sess, step, "Q2", [c["body"] for c in cands], sc.keyboard_visible,
                                         action_type="click")
                branches.append(q2b)
                d2, r2 = eng.run_q2(sess, step, cands, sc.keyboard_visible, "click", None, reverse_check=True,
                                    extractor_version="r4f-v2")
                N_CALLS["n"] += len(r2)
                row["q2"] = dec_brief(d2, r2)
                row["q2_choice_body"] = cands[d2.choice_index]["body"]
                ck.ok(f"B Q2 {sid}: ran the asserted branch", r2[0]["prompt_sha256"] == prompt_sha256(q2b.ids))
            ck.ok(f"B Q1 {sid}: ran the asserted branch", r1[0]["prompt_sha256"] == prompt_sha256(q1b.ids))
            opb = eng.build_op_branch(sess, step, img, "click")
            branches.append(opb)
            prefix_ok &= check_prefix(sess, branches, "B/OP")
            b_rows.append(row)
            print("B", sid, row["q1_choice"], row["q1"]["confidence"], row["q1"]["label_mass"],
                  row.get("q2_choice_body"), flush=True)
            # commit the crawl's real next action
            if step + 1 < len(sids):
                nxt = states[sids[step + 1]]["action"]
                if nxt["type"] == "open_app":
                    desc = f'open_app "{nxt["app_name"]}"'
                else:
                    hi = hit_test(sc, nxt["x"], nxt["y"])
                    desc = (f"click {candidate_ref(sc.candidates[hi], sc.screen_wh)}" if hi is not None
                            else f"click at ({nxt['x']}, {nxt['y']})")
                T_before = sess.trunk_ids()
                shared = q1b.ids[:q1b.shared_len]
                eng.commit(sess, step, desc)
                T_after = sess.trunk_ids()
                prefix_ok &= T_after[:len(T_before)] == T_before and T_after[:len(shared)] == shared
        eng.close_session(sess.session_id)
    ck.ok("(c) trunk ids are an exact prefix of every A / B / OP branch and of the next trunk", prefix_ok)

    # ---------------------------------------------------------------- (b) Markor example of contract 4.2
    sc, cands = C.screen_candidates(forests["crawl_MarkorCreateNote_01"])
    sess = eng.open_session({"run": "gpu_smoke", "task": "MarkorCreateNote", "instance": 0, "attempt": 0,
                             "episode_dir": "markor_42", "goal": C.MARKOR_GOAL})
    eng.stage_delta_text(sess, 0, C.MARKOR_D1)
    eng.commit(sess, 0, 'open_app "markor"')
    eng.stage_delta_text(sess, 1, C.MARKOR_D2)
    d1, r1 = eng.run_q1(sess, 1, cands, False, reverse_check=True)
    d2, r2 = eng.run_q2(sess, 1, cands, False, "click", None, reverse_check=True)
    N_CALLS["n"] += len(r1) + len(r2)
    ex = {"q1": dec_brief(d1, r1), "q2": dec_brief(d2, r2), "trunk_tokens": r1[0]["trunk_tokens"],
          "q1_prompt": r1[0]["prompt_tokens"], "q2_prompt": r2[0]["prompt_tokens"],
          "q2_choice_body": cands[d2.choice_index]["body"]}
    ck.ok("4.2 example: Q1 = A (click), Q2 = H ('Create a new file or folder'), label mass > 0.9",
          r1[0]["b"]["choice_label"] == "A" and r2[0]["b"]["choice_label"] == "H"
          and d1.label_mass > 0.9 and d2.label_mass > 0.9,
          {"q1": (r1[0]["b"]["choice_label"], d1.confidence, d1.label_mass, d1.reversed["agree"]),
           "q2": (r2[0]["b"]["choice_label"], d2.confidence, d2.label_mass, d2.reversed["agree"])})
    ck.ok("4.2 example token counts (contract: trunk 1012, Q1 1397, Q2 1338)",
          (ex["trunk_tokens"], ex["q1_prompt"], ex["q2_prompt"]) == (1012, 1397, 1338),
          (ex["trunk_tokens"], ex["q1_prompt"], ex["q2_prompt"]))
    # forced small groups (size 5) on the same 11 candidates
    eng.cfg.max_group_size = 5
    dg, rg = eng.run_q2(sess, 1, cands, False, "click", None, reverse_check=True)
    eng.cfg.max_group_size = None
    N_CALLS["n"] += len(rg)
    ex["forced_groups"] = dec_brief(dg, rg)
    ex["forced_groups"]["groups"] = dg.groups
    ex["forced_groups"]["playoff"] = dg.playoff
    ck.ok("forced grouping (size 5): 11 -> 4+4+3 + play-off; same choice as single pass",
          [g["size"] for g in dg.groups] == [4, 4, 3] and len(rg) == 4 and dg.choice_index == d2.choice_index,
          {"choice": dg.choice_index, "conf": dg.confidence, "joint": dg.confidence_joint,
           "winners": dg.playoff["member_indices"]})

    # ---------------------------------------------------------------- (d) plain forward + 1-token generate
    br = eng.build_b_branch(sess, 1, "Q2", [c["body"] for c in cands], False, action_type="click")
    x = torch.tensor([br.ids], device=eng.model.device)
    with torch.inference_mode():
        plain = eng.model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, -1].float().cpu()
        g = eng.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=1, do_sample=False,
                               temperature=None)
    N_CALLS["n"] += 2
    lid = torch.tensor(br.label_ids)
    plain_choice = int(plain[lid].argmax())
    eng_logits = torch.tensor(r2[0]["b"]["label_logits"])
    gen_tok = int(g[0, -1])
    ck.ok("(d) plain model(...) forward gives the same label argmax as the engine readout",
          plain_choice == d2.choice_index,
          {"plain": br.labels[plain_choice], "engine": r2[0]["b"]["choice_label"],
           "max_abs_label_logit_diff": round(float((plain[lid] - eng_logits).abs().max()), 4)})
    ck.ok("(d) 1-token greedy generate == readout argmax (label mass > 0.5)",
          d2.label_mass <= 0.5 or gen_tok == br.label_ids[d2.choice_index],
          {"generated": st.decode([gen_tok]), "label_mass": d2.label_mass})
    ex["plain_forward"] = {"choice": br.labels[plain_choice], "generated": st.decode([gen_tok]),
                           "max_abs_label_logit_diff": round(float((plain[lid] - eng_logits).abs().max()), 4)}

    # one operator call
    rop = eng.run_operator(sess, 1, C.screen("crawl_MarkorCreateNote_01"), "click")
    N_CALLS["n"] += 1
    ex["operator"] = {"text": rop["text"], "parsed": rop["parsed"], "prefill_s": rop["record"]["prefill_s"],
                      "decode_s": rop["record"]["decode_s"], "output_tokens": rop["record"]["output_tokens"]}
    hx, hy = rop["parsed"]["x_1000"], rop["parsed"]["y_1000"]
    ck.ok("operator call parsed a coordinate", rop["parsed"]["ok"], ex["operator"])
    if rop["parsed"]["ok"]:
        hi = hit_test(sc, int(hx / 1000 * 1080), int(hy / 1000 * 2400))
        ex["operator"]["hit"] = None if hi is None else cands[hi]["body"]
    eng.close_session(sess.session_id)

    # ---------------------------------------------------------------- (b) > 26 candidates: grouped vs 62 labels
    from jev.ab.core.candidates import extract
    allf = C.load_forests()
    best = max(((len(extract(f, C.WH).candidates), sid) for sid, f in allf.items()), key=lambda t: t[0])
    big_sid = best[1]
    sc_b, cands_b = C.screen_candidates(allf[big_sid])
    task_b = states[big_sid]["task"]
    big = {"state": big_sid, "n_candidates": len(cands_b)}
    for alpha in ("AZ26", "AZaz09_62"):
        s2 = eng.open_session({"run": "gpu_smoke", "task": task_b, "instance": 0, "attempt": 0,
                               "episode_dir": f"big_{alpha}", "goal": goals[task_b]}, {"alphabet": alpha})
        # a delta naming the candidate in the middle of the list (a known target)
        tgt = cands_b[len(cands_b) // 2]
        name = tgt["body"].split(" (")[0]
        eng.stage_delta_text(s2, 0, f"### Observation ###\nThe screen shows a long list.\n### Plan ###\n"
                                    f"1. Click {name}.\n### Next ###\nClick {name}.\n### Argument ###\nnone\n"
                                    f"### Status ###\ncontinue")
        d, r = eng.run_q2(s2, 0, cands_b, sc_b.keyboard_visible, "click", None, reverse_check=(alpha != "AZ26"))
        N_CALLS["n"] += len(r)
        big[alpha] = dec_brief(d, r)
        big[alpha]["target_index"] = len(cands_b) // 2
        big[alpha]["choice_body"] = cands_b[d.choice_index]["body"]
        if d.grouped:
            big[alpha]["groups"] = d.groups
            big[alpha]["playoff"] = d.playoff
        eng.close_session(s2.session_id)
    ck.ok(f"> 26 candidates ({big['n_candidates']} on {big_sid}): AZ26 grouped, AZaz09_62 one pass",
          big["AZ26"]["grouped"] and not big["AZaz09_62"]["grouped"] and big["AZaz09_62"]["n_calls"] == 2,
          {"AZ26": (big["AZ26"]["choice_body"], big["AZ26"]["confidence"], big["AZ26"]["confidence_joint"]),
           "AZaz09_62": (big["AZaz09_62"]["choice_body"], big["AZaz09_62"]["confidence"],
                         big["AZaz09_62"]["label_mass"]), "target": cands_b[len(cands_b) // 2]["body"]})

    # ---------------------------------------------------------------- (e) HTTP round trip on this engine
    import uvicorn

    from jev.ab.engine.client import EngineClient
    from jev.ab.engine.server import create_app

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    server = uvicorn.Server(uvicorn.Config(create_app(eng), host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    c = EngineClient(f"http://127.0.0.1:{port}", timeout=600)
    http = {"health": c.health()}
    o = c.open_session({"run": "gpu_smoke", "task": "MarkorCreateNote", "instance": 0, "attempt": 0,
                        "episode_dir": "http", "goal": C.MARKOR_GOAL})
    sid = o["session_id"]
    img = C.screen("crawl_MarkorCreateNote_01")
    a = c.a(sid, 0, img)
    q1 = c.b(sid, 0, "Q1", cands, False, extractor_version="r4f-v2")
    N_CALLS["n"] += 2
    cm = c.commit(sid, 0, "wait")
    tr = c.trunk(sid)
    cl = c.close(sid)
    http.update({"a_fields": a["fields"], "a_text": a["text"], "a_record_keys": sorted(a["record"]),
                 "q1_decision": q1["decision"], "commit": cm, "trunk_kinds": [x["kind"] for x in tr["segments"]],
                 "close": cl})
    ck.ok("(e) HTTP round trip (health, open, A, B Q1, commit, trunk, close)",
          http["health"]["backend"] == "recompute" and a["record"]["vision_tokens"] == 2550
          and len(q1["decision"]["probs"]) == 12 and cm["trunk_version"] == 1 and cl["closed"]
          and isinstance(a["fields"], dict) and q1["records"][0]["lock_wait_s"] is not None,
          {"a_status": a["fields"]["status"], "q1_choice": q1["decision"]["option_names"][q1["decision"][
              "choice_index"]], "lock_wait_s": a["record"]["lock_wait_s"]})
    server.should_exit = True
    th.join(timeout=10)

    # ---------------------------------------------------------------- summary
    import json
    calls = [json.loads(l) for l in open(os.path.join(log_dir, "engine_calls.jsonl"), encoding="utf-8")]
    n_warm = sum(r["warmup"] for r in calls)
    later = [r for r in a_rows if r["step"] > 0]
    out.update({
        "n_model_calls_logged": len(calls), "n_warmup_calls": n_warm, "n_calls_counted_by_test": N_CALLS["n"],
        "a": a_rows, "b": b_rows, "markor_4_2": ex, "big_screen": big, "http": http,
        "a_length": {"delta_tokens_all": [r["delta_tokens"] for r in a_rows],
                     "delta_tokens_step_gt0": [r["delta_tokens"] for r in later],
                     "share_step_gt0_over_80": (sum(r["delta_tokens"] > 80 for r in later) / len(later)) if later
                     else None,
                     "well_formed": [r["well_formed"] for r in a_rows]},
        "a_timing": {"prefill_s": [r["prefill_s"] for r in a_rows], "decode_s": [r["decode_s"] for r in a_rows],
                     "decode_ms_per_token": [r["decode_ms_per_token"] for r in a_rows]},
        "b_prefill_s": [r["prefill_s"] for r in calls if r["agent"] == "B" and not r["warmup"]],
        "b_prompt_tokens": [r["prompt_tokens"] for r in calls if r["agent"] == "B" and not r["warmup"]],
        "checks": ck.summary(),
    })
    print("wrote", C.write_json("gpu_smoke.json", out))
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} checks passed; {len(calls)} calls logged "
          f"({n_warm} warm-up)", flush=True)
    del eng
    torch.cuda.empty_cache()
    return 1 if ck.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
