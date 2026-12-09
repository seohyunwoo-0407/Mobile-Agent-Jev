"""v8 GPU check: B on A's KV (backend a_kv) == B recomputed from scratch, same branch.

    CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 /home/hyeonrae/yes/envs/qwen3-vl/bin/python checks/ab/v8/kv_equiv_gpu.py

Per screen: A runs (a_kv keeps its cache); for Q1, Q2 single, Q2 grouped (30 candidates, group none) and the app
question, the same branch is read (a) on A's cache and (b) by a full recompute; compares the choice, max |prob
diff| and the timing. Writes checks/ab/v8/kv_equiv_gpu.json.
"""
import json
import os
import sys
import time

J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)
sys.path.insert(0, os.path.join(J, "jev/ab/tests/engine"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main():
    import torch
    from _common import MARKOR_GOAL, load_forests, screen, screen_candidates
    from jev.ab.core.actions import APP_LINES, APP_NAMES
    from jev.ab.engine.backend_recompute import RecomputeBackend
    from jev.ab.engine.config import EngineConfig
    from jev.ab.engine.engine import AbEngine
    from jev.ab.engine.readout import label_readout

    cfg = EngineConfig(backend="a_kv", warmup=True, log_dir=os.path.join(J, "checks/ab/v8/kv_equiv_logs"))
    eng = AbEngine.load(cfg)
    rec_be = RecomputeBackend(eng.model, eng.st)
    st = eng.st
    forests = load_forests()
    ids = [k for k in forests if os.path.exists(screen(k))][:3]
    rows = []
    for k, sid_ in enumerate(ids):
        sess = eng.open_session({"run": "kv_equiv", "task": sid_, "instance": 0, "attempt": 0, "episode_dir": sid_,
                                 "goal": MARKOR_GOAL}, {"b_context": "after_a", "q2_group_none": True})
        img = screen(sid_)
        ra = eng.run_a(sess, 0, img)
        _sc, cands = screen_candidates(forests[sid_])
        bodies = ([c["body"] for c in cands] or ['"x" (Button) at (500, 500)'])[:25]
        many = ([c["body"] for c in cands] * 4)[:30]
        cases = [("Q1", eng.build_b_branch(sess, 0, "Q1", bodies, False)),
                 ("Q2", eng.build_b_branch(sess, 0, "Q2", bodies[:12], False, action_type="click", none=True)),
                 ("Q2_group", eng.build_b_branch(sess, 0, "Q2", many[:15], False, action_type="click",
                                                 part="part 1 of 2", none=True)),
                 ("app", eng.build_b_branch(sess, 0, "Q2", list(APP_LINES), False, action_type="open_app"))]
        for name, br in cases:
            o_kv = eng.backend.readout(sess, br)
            o_rc = rec_be.readout(sess, br)
            r_kv = label_readout(o_kv.last_logits, br.label_ids, st)
            r_rc = label_readout(o_rc.last_logits, br.label_ids, st)
            dp = max(abs(a - b) for a, b in zip(r_kv["probs"], r_rc["probs"]))
            rows.append({"screen": sid_, "q": name, "prompt_tokens": len(br.ids),
                         "reused": o_kv.kv.reused_tokens, "computed_kv": len(br.ids) - (o_kv.kv.reused_tokens or 0),
                         "choice_kv": r_kv["choice_index"], "choice_rc": r_rc["choice_index"],
                         "same_choice": r_kv["choice_index"] == r_rc["choice_index"], "max_prob_diff": round(dp, 5),
                         "prefill_kv_s": round(o_kv.prefill_s, 4), "prefill_rc_s": round(o_rc.prefill_s, 4)})
            print(json.dumps(rows[-1]), flush=True)
        # the engine path too (run_q1 / run_q2 through the a_kv backend)
        d1, r1 = eng.run_q1(sess, 0, [{"uid": str(i), "body": b} for i, b in enumerate(bodies)], False)
        d2, r2 = eng.run_q2(sess, 0, [{"uid": str(i), "body": b} for i, b in enumerate(many)], False, "click", None)
        print(f"engine path: Q1 kv={r1[0]['kv']}  Q2 grouped calls={len(r2)} kv={[x['kv']['reused_tokens'] for x in r2]}",
              flush=True)
        eng.commit(sess, 0, "click X")
        ok_drop = sess.session_id not in eng.backend._a
        print("cache dropped at commit:", ok_drop, flush=True)
        eng.close_session(sess.session_id)
    out = {"rows": rows, "all_same_choice": all(r["same_choice"] for r in rows),
           "max_prob_diff": max(r["max_prob_diff"] for r in rows),
           "mean_prefill_kv_s": sum(r["prefill_kv_s"] for r in rows) / len(rows),
           "mean_prefill_rc_s": sum(r["prefill_rc_s"] for r in rows) / len(rows),
           "gpu_mem_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    json.dump(out, open(os.path.join(J, "checks/ab/v8/kv_equiv_gpu.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return 0 if out["all_same_choice"] else 1


if __name__ == "__main__":
    sys.exit(main())
