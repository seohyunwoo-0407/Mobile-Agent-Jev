"""v4 engine checks, CPU only (real tokenizer, scripted / fake backends, no weights).

    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /home/hyeonrae/yes/envs/qwen3-vl/bin/python \
        jev/ab/tests/engine/test_engine_v4_cpu.py

1. Generation cap 120 at every step (defaults); a long A output in the v4 order is cut at 120 tokens:
   finish_reason 'length', only the Plan is cut (cut_fields ['plan'], plan_state 'cut'), the output
   stays well formed, the record logs truncated / cut_fields / truncated_missing; a cut inside the
   Observation is a parse error ('truncated', cut_fields ['observation', 'plan']).
2. Q2 'none of these' option, single pass: the none label is the last option (next letter), its line
   '<L>. none of the elements above matches' is in the b_instr segment, the cands segment is unchanged;
   FakeBackend never picks it, NoneFakeBackend always does (chose_none, choice_index -1, confidence ==
   none_prob, best_index = best candidate); reverse check keeps none last and maps it to -1.
3. Q2 none option with grouping: groups carry no none option, the play-off does; chose_none in the
   play-off -> choice -1, confidence_joint == none prob. 25 candidates = one pass of 26 labels (Z =
   none); 26 candidates = one group + play-off (winner + none).
4. Session override q2_none False removes the option (single candidate auto-picked again).
5. The trunk is an exact id prefix of every branch, incl. the none-option branches.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import J, Checks, MARKOR_D2, MARKOR_GOAL, screen, synthetic_candidates, write_json  # noqa: E402

import shutil  # noqa: E402

LONG_PLAN = " ".join(f"{i}. Do sub-goal number {i} carefully." for i in range(1, 40))
LONG_V4 = ("### Status ###\ncontinue\n### Next ###\nOpen the Tasks app.\n### Argument ###\ntasks\n"
           "### Observation ###\nThe home screen is shown with the clock and the search bar.\n### Plan ###\n"
           + LONG_PLAN)
LONG_OBS = ("### Status ###\ncontinue\n### Next ###\nOpen the Tasks app.\n### Argument ###\ntasks\n"
            "### Observation ###\n" + " ".join(["The screen shows many things."] * 40))


class ScriptedA:
    name = "fake"

    def __init__(self, st):
        self.st = st
        self.text = ""
        self.calls = []

    def generate(self, sess, br, max_new_tokens):
        from jev.ab.engine.backend_base import GenOut, null_kv
        self.calls.append(max_new_tokens)
        ids = (self.st.enc(self.text) + [self.st.im_end])[:max_new_tokens]
        return GenOut(ids=ids, prefill_s=0.001, decode_s=0.001, kv=null_kv(), hook_calls=len(ids), generate_s=0.002)

    def readout(self, sess, br):
        raise AssertionError("no B call")

    def on_stage(self, sess, pending):
        from jev.ab.engine.backend_base import KVStats
        return KVStats()

    on_unstage = on_commit = on_stage

    def on_close(self, sess):
        return None


def cands_text(st, rec, kind):
    return st.decode(sum((s["ids"] for s in rec["branch_segments"] if s["kind"] == kind), []))


def main():
    from jev.ab.engine.backend_fake import FakeBackend, NoneFakeBackend
    from jev.ab.engine.config import EngineConfig
    from jev.ab.engine.engine import AbEngine

    ck = Checks()
    img = screen("crawl_MarkorCreateNote_01")
    log_dir = os.path.join(J, "checks", "ab", "v4", "engine_v4_cpu_logs")
    shutil.rmtree(log_dir, ignore_errors=True)
    cfg = EngineConfig(backend="fake", warmup=False, log_dir=log_dir)
    ck.ok("defaults (v5): A cap 200 / 200, status completion off, leak trim on, q2_none on",
          (cfg.a_max_new_tokens_first, cfg.a_max_new_tokens, cfg.a_status_completion, cfg.a_trim_leaks, cfg.q2_none)
          == (200, 200, False, True, True))
    # The truncation checks below keep the v4 cap of 120 (set explicitly; the cut logic is cap-independent).
    cfg.a_max_new_tokens_first = cfg.a_max_new_tokens = 120
    eng = AbEngine.tokenizer_only(cfg)
    st = eng.st
    meta = {"run": "v4_cpu", "task": "t", "instance": 0, "attempt": 0, "episode_dir": "e", "goal": MARKOR_GOAL}
    out = {}

    # 1. cap 120 and truncation -----------------------------------------------------------------
    be = ScriptedA(st)
    eng.backend = be
    sess = eng.open_session(dict(meta, episode_dir="cap"))
    be.text = LONG_V4
    r0 = eng.run_a(sess, 0, img)
    a0 = r0["record"]["a"]
    f0 = r0["fields"]
    ck.ok("step 0 uses max_new_tokens 120 and is cut at 120 tokens", be.calls == [120] and r0["output_tokens"] == 120
          and r0["finish_reason"] == "length" and a0["max_new_tokens"] == 120, (be.calls, r0["output_tokens"]))
    ck.ok("cut inside the Plan: well formed, cut_fields ['plan'], plan_state 'cut', nothing missing",
          f0.well_formed and f0.cut_fields == ["plan"] and f0.plan_state == "cut" and f0.truncated
          and a0["truncated"] is True and a0["cut_fields"] == ["plan"] and a0["truncated_missing"] == []
          and f0.status == "continue" and f0.argument == "tasks" and f0.next == "Open the Tasks app.",
          (f0.to_dict(), a0["cut_fields"], a0["truncated_missing"]))
    ck.ok("the 120 ids go to the trunk as generated (no re-tokenisation)",
          sess.pending[1].ids == st.enc(LONG_V4)[:120] and r0["delta_tokens"] == 120)
    eng.commit(sess, 0, 'open_app "tasks"')
    be.text = LONG_OBS
    r1 = eng.run_a(sess, 1, img)
    f1 = r1["fields"]
    ck.ok("later step: cap 120; cut inside the Observation -> 'truncated' error, cut_fields [observation, plan]",
          be.calls == [120, 120] and r1["finish_reason"] == "length" and f1.cut_fields == ["observation", "plan"]
          and "truncated" in f1.parse_errors and not f1.well_formed
          and r1["record"]["a"]["truncated_missing"] == ["plan"], (f1.to_dict(), r1["record"]["a"]["truncated_missing"]))
    eng.close_session(sess.session_id)
    out["cap"] = {"step0": f0.to_dict(), "step1": f1.to_dict()}

    # 2. Q2 none option, single pass ----------------------------------------------------------------
    eng.backend = FakeBackend(st, 3)
    sess = eng.open_session(dict(meta, episode_dir="none_single"))
    T0 = sess.trunk_ids()
    eng.stage_delta_text(sess, 0, MARKOR_D2)
    cands = synthetic_candidates(11)
    d, recs = eng.run_q2(sess, 0, cands, False, "click", None, reverse_check=True)
    b = recs[0]["b"]
    instr = cands_text(st, recs[0], "b_instr")
    ctext = cands_text(st, recs[0], "cands")
    ck.ok("single pass: 12 labels (11 candidates + none 'L'), none last, line in b_instr, not in cands",
          b["labels"] == list("ABCDEFGHIJKL") and b["none_index"] == 11 and b["none_label"] == "L"
          and "\nL. none of the elements above matches\nReply with only its letter." in instr
          and "none of the elements" not in ctext and b["label_ids"][-1] == 43, (b["labels"], instr[-140:]))
    ck.ok("FakeBackend: none offered, not chosen; probs over candidates + none_prob sum to 1",
          d.none_offered and not d.chose_none and d.choice_index == d.best_index and len(d.probs) == 11
          and d.none_prob is not None and abs(sum(d.probs) + d.none_prob - 1.0) < 1e-4, d.to_dict())
    rv = recs[1]["b"]
    ck.ok("reverse check: none stays last ('L'), candidate order reversed, none_prob mapped",
          rv["none_label"] == "L" and rv["none_index"] == 11 and d.reversed.get("none_prob") is not None
          and len(d.reversed["probs_mapped"]) == 11, d.reversed)
    eng.backend = NoneFakeBackend(st, 3)
    dn, rn = eng.run_q2(sess, 0, cands, False, "long_press", None, reverse_check=True)
    ck.ok("NoneFakeBackend: chose_none, choice_index -1, confidence == none_prob, best_index set, reversed -> -1",
          dn.chose_none and dn.choice_index == -1 and abs(dn.confidence - dn.none_prob) < 1e-9
          and 0 <= dn.best_index < 11 and dn.reversed["choice_index"] == -1 and dn.reversed["agree"] is True
          and rn[0]["b"]["chose_none"] is True, dn.to_dict())
    dt, rt = eng.run_q2(sess, 0, synthetic_candidates(1), False, "type", "hello", option_list="editable")
    ck.ok("type over a single editable: asked (candidate vs none), none chosen -> -1",
          len(rt) == 1 and rt[0]["b"]["labels"] == ["A", "B"] and dt.chose_none and dt.choice_index == -1
          and "B. none of the elements above matches" in cands_text(st, rt[0], "b_instr"), dt.to_dict())
    out["single"] = {"not_chosen": d.to_dict(), "chosen": dn.to_dict()}

    # 3. grouped --------------------------------------------------------------------------------------
    eng.backend = FakeBackend(st, 3)
    d25, r25 = eng.run_q2(sess, 0, synthetic_candidates(25), False, "click", None)
    ck.ok("25 candidates: one pass with 26 labels, none = Z", len(r25) == 1 and not d25.grouped
          and r25[0]["b"]["labels"][-1] == "Z" and r25[0]["b"]["none_index"] == 25, r25[0]["b"]["labels"][-3:])
    d26, r26 = eng.run_q2(sess, 0, synthetic_candidates(26), False, "click", None)
    ck.ok("26 candidates: one group of 26 (no none) + play-off (winner + none)",
          [x["stage"] for x in r26] == ["group", "playoff"] and r26[0]["b"]["none_index"] is None
          and r26[0]["b"]["labels"][-1] == "Z" and r26[1]["b"]["labels"] == ["A", "B"]
          and r26[1]["b"]["none_index"] == 1 and d26.grouped and not d26.chose_none, [x["b"]["labels"] for x in r26])
    d30, r30 = eng.run_q2(sess, 0, synthetic_candidates(30), False, "click", None)
    ck.ok("30 candidates: groups 15+15 without none, play-off 'A','B' + none 'C'",
          [g["size"] for g in d30.groups] == [15, 15] and all(x["b"]["none_index"] is None for x in r30[:2])
          and r30[2]["b"]["labels"] == ["A", "B", "C"] and r30[2]["b"]["none_label"] == "C"
          and d30.playoff.get("none_prob") is not None and len(d30.playoff["probs"]) == 2
          and "C. none of the elements above matches" in cands_text(st, r30[2], "b_instr")
          and "none of the elements" not in cands_text(st, r30[0], "b_instr"), d30.playoff)
    eng.backend = NoneFakeBackend(st, 3)
    d30n, r30n = eng.run_q2(sess, 0, synthetic_candidates(30), False, "click", None)
    ck.ok("grouped, none chosen in the play-off: choice -1, confidence_joint == confidence == none_prob",
          d30n.chose_none and d30n.choice_index == -1 and abs(d30n.confidence_joint - d30n.confidence) < 1e-9
          and abs(d30n.confidence - d30n.none_prob) < 1e-9 and d30n.best_index in d30n.playoff["member_indices"],
          d30n.to_dict())
    out["grouped"] = {"n30": d30.to_dict(), "n30_none": d30n.to_dict()}

    # 5. trunk prefix over every logged branch of this session -----------------------------------
    from jev.ab.engine.calllog import read_session_events, replay_prompt_ids
    from jev.ab.engine.segments import prompt_sha256
    import json
    calls = [json.loads(l) for l in open(os.path.join(log_dir, "engine_calls.jsonl"), encoding="utf-8")]
    ev = read_session_events(os.path.join(log_dir, "sessions", sess.session_id + ".jsonl"))
    mine = [c for c in calls if c["session_id"] == sess.session_id]
    bad = []
    for c in mine:
        ids = replay_prompt_ids(ev, c, st)
        if prompt_sha256(ids) != c["prompt_sha256"] or ids[:len(T0)] != T0:
            bad.append(c["call_id"])
    ck.ok(f"trunk is an id prefix of all {len(mine)} B branches (incl. none option) and the log replays them",
          not bad and len(mine) >= 10, bad[:5])
    eng.close_session(sess.session_id)

    # 4. override off ---------------------------------------------------------------------------------
    eng.backend = NoneFakeBackend(st, 3)
    so = eng.open_session(dict(meta, episode_dir="off"), {"q2_none": False})
    eng.stage_delta_text(so, 0, MARKOR_D2)
    doff, roff = eng.run_q2(so, 0, cands, False, "click", None)
    d1, r1_ = eng.run_q2(so, 0, synthetic_candidates(1), False, "click", None)
    ck.ok("q2_none off: 11 labels, no none option even with a none-loving backend; n=1 skipped again",
          roff[0]["b"]["labels"] == list("ABCDEFGHIJK") and not doff.none_offered and not doff.chose_none
          and doff.choice_index >= 0 and d1.skipped_reason == "single_option" and not r1_,
          (roff[0]["b"]["labels"], doff.to_dict()))
    ck.ok("session config carries q2_none", so.config.q2_none is False and eng.health()["q2_none"] is True)
    eng.close_session(so.session_id)

    write_json("../v4/engine_v4_cpu.json", {"checks": ck.summary(), "decisions": out})
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} checks passed")
    return 1 if ck.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
