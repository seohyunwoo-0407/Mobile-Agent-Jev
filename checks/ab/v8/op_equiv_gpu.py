"""v8 cascade GPU check (2026-12-10): the operator on A's KV (backend a_kv) == the operator recomputed from scratch.

    CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 /home/hyeonrae/yes/envs/qwen3-vl/bin/python checks/ab/v8/op_equiv_gpu.py

Per screen (session: after_a, a_format long, a_cands, infeasible_guard = the devcheck12 setting): A runs with the
screen-element list (a_kv keeps its cache); the operator branch (after A's turn) is generated (a) on A's cache and
(b) by a full recompute; compares the parsed coordinates (the decision) and the text, and the timing. Then a Q1 branch is read on the cache and by a
recompute, to show the operator left A's cache intact. Writes checks/ab/v8/op_equiv_gpu.json.
"""
import json
import os
import sys

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)
sys.path.insert(0, os.path.join(J, "jev/ab/tests/engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main():
    import torch
    from _common import MARKOR_GOAL, load_forests, screen, screen_candidates
    from jev.ab.engine.backend_recompute import RecomputeBackend
    from jev.ab.engine.config import EngineConfig
    from jev.ab.engine.engine import AbEngine
    from jev.ab.engine.readout import label_readout
    from jev.ab.engine.engine import parse_operator_output

    cfg = EngineConfig(backend="a_kv", warmup=True, a_max_new_tokens=1024, a_max_new_tokens_first=1024,
                       log_dir=os.path.join(J, "checks/ab/v8/op_equiv_logs"))
    eng = AbEngine.load(cfg)
    rec_be = RecomputeBackend(eng.model, eng.st)
    st = eng.st
    forests = load_forests()
    keys = [k for k in forests if os.path.exists(screen(k))][:4]
    rows = []
    for key in keys:
        sess = eng.open_session({"run": "op_equiv", "task": key, "instance": 0, "attempt": 0, "episode_dir": key,
                                 "goal": MARKOR_GOAL},
                                {"b_context": "after_a", "a_format": "long", "a_cands": True,
                                 "infeasible_guard": True})
        img = screen(key)
        _sc, cands = screen_candidates(forests[key])
        eng.run_a(sess, 0, img, candidates=cands, keyboard_visible=False)
        row = {"screen": key}
        for at in ("click", "long_press"):
            br = eng.build_op_branch(sess, 0, img, at)
            o_kv = eng.backend.generate(sess, br, cfg.op_max_new_tokens)
            o_rc = rec_be.generate(sess, br, cfg.op_max_new_tokens)
            t_kv = st.decode(o_kv.ids, skip_special_tokens=True)
            t_rc = st.decode(o_rc.ids, skip_special_tokens=True)
            p_kv, p_rc = parse_operator_output(t_kv), parse_operator_output(t_rc)
            row[at] = {"prompt_tokens": len(br.ids), "reused": o_kv.kv.reused_tokens, "same_text": t_kv == t_rc,
                       "same_xy": (p_kv["x_1000"], p_kv["y_1000"]) == (p_rc["x_1000"], p_rc["y_1000"]),
                       "text_kv": t_kv, "text_rc": t_rc, "out_tokens": len(o_kv.ids),
                       "kv_prefill_s": round(o_kv.prefill_s, 4), "kv_decode_s": round(o_kv.decode_s, 4),
                       "rc_prefill_s": round(o_rc.prefill_s or 0, 4), "rc_decode_s": round(o_rc.decode_s or 0, 4)}
        b1 = eng.build_b_branch(sess, 0, "Q1", [c["body"] for c in cands], False)
        r_kv = label_readout(eng.backend.readout(sess, b1).last_logits, b1.label_ids, st)
        r_rc = label_readout(rec_be.readout(sess, b1).last_logits, b1.label_ids, st)
        row["q1_after_op"] = {"same_choice": r_kv["choice_index"] == r_rc["choice_index"],
                              "max_prob_diff": round(max(abs(a - b) for a, b in zip(r_kv["probs"], r_rc["probs"])), 5)}
        eng.close_session(sess.session_id)
        rows.append(row)
        print(json.dumps(row), flush=True)
    ok = all(r[a]["same_xy"] for r in rows for a in ("click", "long_press")) and \
        all(r["q1_after_op"]["same_choice"] for r in rows)
    out = {"rows": rows, "all_same_xy": ok,
           "same_text": sum(r[a]["same_text"] for r in rows for a in ("click", "long_press")), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    with open(os.path.join(J, "checks/ab/v8/op_equiv_gpu.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("all_same_xy", ok, "same_text", out["same_text"], "of", 2 * len(rows))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
