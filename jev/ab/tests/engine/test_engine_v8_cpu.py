"""v8 engine checks, CPU only (real tokenizer, fake backends, no weights).

    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /home/hyeonrae/yes/envs/qwen3-vl/bin/python \
        jev/ab/tests/engine/test_engine_v8_cpu.py

1. b_context 'after_a': the B branch is A's branch (trunk, image, a_instr, tail) + A's output ids (= the staged
   delta) + B_TURN_TEXT + cands + question; B sees the image (vision tokens, Branch.image); the system text
   names the executor as seeing the screen; Q1 / Q2 questions carry SCREEN_SENTENCE; A's prompt ids are an
   exact prefix of B's (S3 can reuse A's KV); the call log replays every branch.
2. after_a with a delta staged as text (no A call) falls back to the trunk layout.
3. b_context 'trunk' (default): branch layout and texts exactly as v7 (no image, no screen sentence).
4. App question (Q2 action_type 'open_app'): 20 app lines under '### Apps ###', labels A..T, no none option.
5. q2_group_none: every group offers none; groups that chose an element go to a play-off WITHOUT none;
   one such group -> its winner, no play-off; all groups none -> chose_none, no play-off.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import J, Checks, MARKOR_D2, MARKOR_GOAL, screen, synthetic_candidates, write_json  # noqa: E402

import json  # noqa: E402
import shutil  # noqa: E402


def seg_text(st, rec, kind):
    return st.decode(sum((s.get("ids", []) for s in rec["branch_segments"] if s["kind"] == kind), []))


def main():
    from jev.ab.core import prompts as P
    from jev.ab.core.actions import APP_LINES, APP_NAMES
    from jev.ab.engine.backend_fake import FakeBackend, NoneFakeBackend
    from jev.ab.engine.calllog import read_session_events, replay_prompt_ids
    from jev.ab.engine.config import EngineConfig
    from jev.ab.engine.engine import AbEngine
    from jev.ab.engine.segments import build_a, prompt_sha256

    class Part2NoneBackend(FakeBackend):
        """none wins only in group 2 (part 2 of N)."""

        def readout(self, sess, br):
            out = super().readout(sess, br)
            ni = br.meta.get("none_index")
            if ni is not None and str(br.meta.get("part") or "").startswith("part 2 "):
                out.last_logits[br.label_ids[ni]] = 40.0
            return out

    ck = Checks()
    img_path = screen("crawl_MarkorCreateNote_01")
    log_dir = os.path.join(J, "checks", "ab", "v8", "engine_v8_cpu_logs")
    shutil.rmtree(log_dir, ignore_errors=True)
    cfg = EngineConfig(backend="fake", warmup=False, log_dir=log_dir)
    ck.ok("defaults: b_context trunk, q2_group_none off", (cfg.b_context, cfg.q2_group_none) == ("trunk", False))
    eng = AbEngine.tokenizer_only(cfg)
    st = eng.st
    eng.backend = FakeBackend(st, 9)
    meta = {"run": "v8_cpu", "task": "t", "instance": 0, "attempt": 0, "episode_dir": "e", "goal": MARKOR_GOAL}
    out = {}

    # 1. after_a ---------------------------------------------------------------------------------
    sa = eng.open_session(dict(meta, episode_dir="after_a"), {"b_context": "after_a"})
    sys_text = st.decode(sa.trunk[0].ids)
    ck.ok("after_a system text: executor sees the screen", "The executor sees the same screen" in sys_text
          and "never sees the screen" not in sys_text, sys_text[:300])
    ra = eng.run_a(sa, 0, img_path)
    a_ids = build_a(st, sa.trunk, 0, eng._image(img_path)).ids
    delta = sa.pending[1].ids
    cands = synthetic_candidates(11)
    d1, r1 = eng.run_q1(sa, 0, cands, False)
    rec = r1[0]
    kinds = [s["kind"] for s in rec["branch_segments"]]
    ck.ok("Q1 branch segments: image, a_instr, tail, a_output, b_turn, cands, b_instr, tail",
          kinds == ["image", "a_instr", "tail", "a_output", "b_turn", "cands", "b_instr", "tail"], kinds)
    ck.ok("B sees the image: vision tokens == A's", rec["vision_tokens"] == ra["record"]["vision_tokens"] > 0,
          (rec["vision_tokens"], ra["record"]["vision_tokens"]))
    ck.ok("a_output ids == the staged delta == A's kept output",
          [s for s in rec["branch_segments"] if s["kind"] == "a_output"][0]["ids"] == delta
          and len(delta) == ra["delta_tokens"])
    ck.ok("b_turn text closes A's turn and opens a user turn", seg_text(st, rec, "b_turn") == P.B_TURN_TEXT)
    ck.ok("Q1 question has the screen sentence", P.SCREEN_SENTENCE in seg_text(st, rec, "b_instr"),
          seg_text(st, rec, "b_instr")[:160])
    d2, r2 = eng.run_q2(sa, 0, cands, False, "click", None)
    rec2 = r2[0]
    ck.ok("Q2 question has the screen sentence and the none option",
          P.SCREEN_SENTENCE in seg_text(st, rec2, "b_instr")
          and "none of the elements above matches" in seg_text(st, rec2, "b_instr"))
    # A's prompt ids + delta are a prefix of every B branch (from the log replay)
    ev = read_session_events(os.path.join(log_dir, "sessions", sa.session_id + ".jsonl"))
    calls = [json.loads(l) for l in open(os.path.join(log_dir, "engine_calls.jsonl"), encoding="utf-8")]
    mine = [c for c in calls if c["session_id"] == sa.session_id]
    bad_replay, bad_prefix = [], []
    for c in mine:
        ids = replay_prompt_ids(ev, c, st)
        if prompt_sha256(ids) != c["prompt_sha256"]:
            bad_replay.append(c["call_id"])
        if c["agent"] == "B" and ids[:len(a_ids) + len(delta)] != a_ids + delta:
            bad_prefix.append(c["call_id"])
    ck.ok(f"log replays all {len(mine)} calls; A prompt + A output is a prefix of every B branch",
          not bad_replay and not bad_prefix and len(mine) == 3, (bad_replay, bad_prefix))
    ck.ok("shared_len of B = A prompt + A output + b_turn",
          rec["shared_tokens"] == len(a_ids) + len(delta) + len(st.enc(P.B_TURN_TEXT)),
          (rec["shared_tokens"], len(a_ids), len(delta)))
    eng.commit(sa, 0, "click X")
    ck.ok("commit clears the pending screen", sa.pending_image is None)
    # 2. text-staged delta -> trunk layout
    eng.stage_delta_text(sa, 1, MARKOR_D2)
    dt, rt = eng.run_q1(sa, 1, cands, False)
    kt = [s["kind"] for s in rt[0]["branch_segments"]]
    ck.ok("after_a + text-staged delta: trunk layout (no image)", kt[:3] == ["update_head", "delta", "update_tail"]
          and rt[0]["vision_tokens"] == 0, kt)
    eng.close_session(sa.session_id)
    out["after_a"] = {"q1_kinds": kinds, "shared_tokens": rec["shared_tokens"], "prompt_tokens": rec["prompt_tokens"]}

    # 3. trunk default unchanged -----------------------------------------------------------------
    s0 = eng.open_session(dict(meta, episode_dir="trunk"))
    ck.ok("trunk system text == v7 SYSTEM_TEXT", st.decode(s0.trunk[0].ids) == P.system_segment_text()
          and "never sees the screen" in st.decode(s0.trunk[0].ids))
    eng.run_a(s0, 0, img_path)
    _, rq = eng.run_q1(s0, 0, cands, False)
    kq = [s["kind"] for s in rq[0]["branch_segments"]]
    ck.ok("trunk: B layout update_head, delta, update_tail, cands, b_instr, tail; no image; no screen sentence",
          kq == ["update_head", "delta", "update_tail", "cands", "b_instr", "tail"] and rq[0]["vision_tokens"] == 0
          and P.SCREEN_SENTENCE not in seg_text(st, rq[0], "b_instr"), kq)

    # 4. app question ----------------------------------------------------------------------------
    apps = [{"uid": n, "body": l} for n, l in zip(APP_NAMES, APP_LINES)]
    da, ra_ = eng.run_q2(s0, 0, apps, False, "open_app", None)
    b = ra_[0]["b"]
    ct = seg_text(st, ra_[0], "cands")
    ck.ok("app question: 20 labels A..T, no none option, '### Apps ###' list, open_app question",
          b["labels"] == list("ABCDEFGHIJKLMNOPQRST") and b["none_index"] is None and not da.none_offered
          and ct.startswith("### Apps ###\nA. simple calendar pro") and "T. simple draw pro" in ct
          and "The action type is open_app" in seg_text(st, ra_[0], "b_instr") and 0 <= da.choice_index < 20,
          (b["labels"], ct[:80]))
    eng.close_session(s0.session_id)

    # 5. q2_group_none ---------------------------------------------------------------------------
    sg = eng.open_session(dict(meta, episode_dir="group_none"), {"q2_group_none": True})
    eng.stage_delta_text(sg, 0, MARKOR_D2)
    c30 = synthetic_candidates(30)
    eng.backend = FakeBackend(st, 9)
    d, r = eng.run_q2(sg, 0, c30, False, "click", None)
    ck.ok("30 cands, no group picks none: groups 15+15 each with none, play-off over 2 winners WITHOUT none",
          [x["stage"] for x in r] == ["group", "group", "playoff"]
          and [x["b"]["none_index"] for x in r] == [15, 15, None] and r[2]["b"]["labels"] == ["A", "B"]
          and not d.chose_none and d.choice_index in d.playoff["member_indices"] and d.playoff["none_prob"] is None
          and len(d.probs) == 30, [(x["stage"], x["b"]["labels"][-1], x["b"]["none_index"]) for x in r])
    eng.backend = Part2NoneBackend(st, 9)
    d, r = eng.run_q2(sg, 0, c30, False, "click", None)
    ck.ok("group 2 picks none: group 1's winner, no play-off", [x["stage"] for x in r] == ["group", "group"]
          and d.playoff is None and not d.chose_none and 0 <= d.choice_index < 15
          and d.groups[1]["chose_none"] and d.groups[0]["winner_index"] == d.choice_index, d.to_dict())
    eng.backend = NoneFakeBackend(st, 9)
    d, r = eng.run_q2(sg, 0, c30, False, "click", None)
    ck.ok("all groups none: chose_none, choice -1, no play-off", len(r) == 2 and d.chose_none
          and d.choice_index == -1 and d.playoff is None and d.best_index is not None, d.to_dict())
    d26, r26 = eng.run_q2(sg, 0, synthetic_candidates(26), False, "click", None)
    ck.ok("26 cands with group none: groups of <= 25 (13+13)", [g["size"] for g in d26.groups] == [13, 13],
          [g["size"] for g in d26.groups])
    eng.close_session(sg.session_id)
    out["group_none"] = {"n30_all_none": d.to_dict()}

    # 6. a_format 'long' (2026-12-10): no length limits, Observation first -----------------------------
    from jev.ab.core.parse_a import parse_a

    class LongFakeBackend(FakeBackend):
        def a_text(self, step):
            plan = "1. Look at the screen. 2. Finish." if step == 0 else "unchanged"
            return (f"### Observation ###\nFake observation for step {step}.\n### Status ###\ncontinue\n"
                    f"### Next ###\nClick the first element.\n### Argument ###\nnone\n### Plan ###\n{plan}\n"
                    f"Action 2: leaked trunk line")

    ck.ok("default a_format short", cfg.a_format == "short")
    eng.backend = LongFakeBackend(st, 9)
    sl = eng.open_session(dict(meta, episode_dir="a_long"), {"a_format": "long", "b_context": "after_a"})
    rl = eng.run_a(sl, 0, img_path)
    instr = seg_text(st, rl["record"], "a_instr")
    ck.ok("long A text: Observation section first, no word / sentence limits",
          instr.index("### Observation ###") < instr.index("### Status ###") < instr.index("### Plan ###")
          and "40 words" not in instr and "2 sentences" not in instr, instr)
    f = rl["fields"]
    ck.ok("long A output parsed with the long order: no field_order error, leak after Plan trimmed",
          "field_order" not in f.parse_errors and f.status == "continue" and f.plan_state == "written"
          and rl["record"]["a"]["repair"]["leak_trimmed_tokens"] > 0
          and "Action 2" not in st.decode(sl.pending[1].ids), (f.parse_errors, rl["record"]["a"]["repair"]))
    d1l, r1l = eng.run_q1(sl, 0, synthetic_candidates(5), False)
    ck.ok("after_a + long: B's a_instr is the long text", seg_text(st, r1l[0], "a_instr") == instr)
    eng.close_session(sl.session_id)
    short_text = FakeBackend(st, 9).a_text(1)
    ck.ok("short-order text under the long order -> field_order error (and vice versa ok)",
          "field_order" in parse_a(short_text, order_fields=P.A_FIELD_ORDER_LONG).parse_errors
          and "field_order" not in parse_a(short_text).parse_errors)
    cut = parse_a("### Observation ###\nx\n### Status ###\ncontinue\n### Next ###\nClick", truncated=True,
                  order_fields=P.A_FIELD_ORDER_LONG)
    ck.ok("long order cut in Next: Next, Argument, Then, Plan lost", cut.cut_fields == ["next", "argument", "then",
                                                                                      "plan"], cut.cut_fields)
    try:
        from jev.ab.engine.config import session_config
        session_config(cfg, {"a_format": "medium"})
        ck.ok("bad a_format refused", False)
    except ValueError:
        ck.ok("bad a_format refused", True)

    # 7. a_cands (2026-12-10): A sees the screen-element list; B's Q1 does not repeat it ------------------
    ck.ok("default a_cands off", cfg.a_cands is False)
    eng.backend = LongFakeBackend(st, 9)
    c9 = synthetic_candidates(9)
    sc_ = eng.open_session(dict(meta, episode_dir="a_cands"),
                           {"a_format": "long", "b_context": "after_a", "a_cands": True})
    rc_ = eng.run_a(sc_, 0, img_path, candidates=c9, keyboard_visible=False)
    kinds_a = [s["kind"] for s in rc_["record"]["branch_segments"]]
    cand_txt = seg_text(st, rc_["record"], "a_cands")
    instr_c = seg_text(st, rc_["record"], "a_instr")
    ck.ok("A branch: image, a_cands (bulleted list), a_instr, tail",
          kinds_a[-4:] == ["image", "a_cands", "a_instr", "tail"] and cand_txt.startswith("### Screen elements ###")
          and "\n- " in cand_txt and "\nA. " not in cand_txt
          and "screen element list above" in instr_c, kinds_a[-5:])
    d1c, r1c = eng.run_q1(sc_, 0, c9, False)
    kq1 = [s["kind"] for s in r1c[0]["branch_segments"]]
    b_ids = [i for s in r1c[0]["branch_segments"] for i in s.get("ids", [])]
    a_br = [i for s in rc_["record"]["branch_segments"] for i in s.get("ids", [])]   # A's branch part (log omits trunk)
    ck.ok("Q1: A's ids (with the list) are a prefix of B's; no second cands segment",
          kq1.count("a_cands") == 1 and "cands" not in kq1
          and kq1[-8:] == ["image", "a_cands", "a_instr", "tail", "a_output", "b_turn", "b_instr", "tail"]
          and b_ids[:len(a_br)] == a_br and len(a_br) > 0, kq1[-8:])
    d2c, r2c = eng.run_q2(sc_, 0, c9, False, "click", None)
    q2_cands = seg_text(st, r2c[0], "cands")
    ck.ok("Q2 still shows the labeled list after A's turn", "\nA. " in q2_cands and
          [s["kind"] for s in r2c[0]["branch_segments"]][-4:] == ["b_turn", "cands", "b_instr", "tail"])
    eng.commit(sc_, 0, "click X")
    ck.ok("commit clears the pending list", sc_.pending_a_cands is None)
    eng.close_session(sc_.session_id)
    ck.ok("a_cands on but no list sent -> A branch without a_cands",
          "a_cands" not in [s.kind for s in build_a(st, sc_.trunk, 1, eng._image(img_path), a_format="long").segments])

    # 8. infeasible_guard (2026-12-10): the Status line says a missing app / element is no reason -------------
    sgd = eng.open_session(dict(meta, episode_dir="guard"),
                           {"a_format": "long", "b_context": "after_a", "a_cands": True, "infeasible_guard": True})
    rg = eng.run_a(sgd, 0, img_path, candidates=c9, keyboard_visible=False)
    ig = seg_text(st, rg["record"], "a_instr")
    d1g, r1g = eng.run_q1(sgd, 0, c9, False)
    ck.ok("guard on: A text has the guard sentence (also in B's copy); off: not in the v2 / a_cands texts",
          P.INFEASIBLE_GUARD_TEXT.strip() in ig and seg_text(st, r1g[0], "a_instr") == ig
          and P.INFEASIBLE_GUARD_TEXT.strip() not in instr and P.INFEASIBLE_GUARD_TEXT.strip() not in instr_c, ig)
    # 9. cascade operator (2026-12-10): after_a -> asked right after A's turn, A's branch is its prefix --------
    opg = eng.run_operator(sgd, 0, img_path, "click")
    ko = [s["kind"] for s in opg["record"]["branch_segments"]]
    o_ids = [i for s in opg["record"]["branch_segments"] for i in s.get("ids", [])]
    a_br_g = [i for s in rg["record"]["branch_segments"] for i in s.get("ids", [])]
    ck.ok("operator after A's turn: one image, A's branch + output as prefix, then op_instr; parsed",
          ko[-8:] == ["image", "a_cands", "a_instr", "tail", "a_output", "b_turn", "op_instr", "tail"]
          and ko.count("image") == 1 and o_ids[:len(a_br_g)] == a_br_g and opg["parsed"]["ok"], (ko[-9:], opg["parsed"]))
    eng.close_session(sgd.session_id)

    # 10. v9 (2026-12-14): system note to A, argument question, scroll-direction question, content swipe names ----
    from jev.ab.engine.segments import initial_trunk
    sv = eng.open_session(dict(meta, episode_dir="v9"),
                          {"a_format": "long", "b_context": "after_a", "a_cands": True, "infeasible_guard": True,
                           "a_note": True, "swipe_names": "content"})
    sys_v = st.decode(sv.trunk[0].ids)
    ck.ok("content swipe names in the system text; finger text unchanged by default",
          "show_below" in sys_v and "show_below" not in st.decode(initial_trunk(st, MARKOR_GOAL)[0].ids))
    note = ["The previous action (show_below) did not change the screen."]
    rv = eng.run_a(sv, 0, img_path, candidates=c9, keyboard_visible=False, note=note)
    kv_ = [s["kind"] for s in rv["record"]["branch_segments"]]
    nt = seg_text(st, rv["record"], "a_note")
    iv = seg_text(st, rv["record"], "a_instr")
    ck.ok("A branch: image, a_cands, a_instr, a_note, tail; note text after the instruction; rule sentence in a_instr",
          kv_[-5:] == ["image", "a_cands", "a_instr", "a_note", "tail"] and nt.strip().startswith(P.NOTE_HEAD)
          and note[0] in nt and P.A_NOTE_RULE_TEXT.strip() in iv, kv_[-6:])
    d1v, r1v = eng.run_q1(sv, 0, c9, False)
    kb = [s["kind"] for s in r1v[0]["branch_segments"]]
    b_ids_v = [i for s in r1v[0]["branch_segments"] for i in s.get("ids", [])]
    a_ids_v = [i for s in rv["record"]["branch_segments"] for i in s.get("ids", [])]
    ck.ok("Q1 after a noted A: A's branch (with the note) is a prefix of B's; Q1 options use show_below / show_above",
          b_ids_v[:len(a_ids_v)] == a_ids_v and kb.count("a_note") == 1
          and "show_below" in seg_text(st, r1v[0], "b_instr"), kb[-9:])
    dirs = [{"uid": "swipe_up", "body": P.SCROLL_DIR_TEXT["swipe_up"]},
            {"uid": "swipe_left", "body": P.SCROLL_DIR_TEXT["swipe_left"]}]
    dsc, rsc = eng.run_q2(sv, 0, dirs, False, "scroll", None)
    ck.ok("scroll question: 2 labels, no none option, '### Scroll directions ###' list",
          rsc[0]["b"]["labels"] == ["A", "B"] and rsc[0]["b"]["none_index"] is None and not dsc.none_offered
          and seg_text(st, rsc[0], "cands").startswith("### Scroll directions ###\nA. show what is further down")
          and 0 <= dsc.choice_index < 2, (rsc[0]["b"], seg_text(st, rsc[0], "cands")[:80]))
    ar = eng.run_arg(sv, 0)
    ka = [s["kind"] for s in ar["record"]["branch_segments"]]
    arg_ids = [i for s in ar["record"]["branch_segments"] for i in s.get("ids", [])]
    ck.ok("argument question: A's branch + output as prefix, one image, short decode, agent ARG",
          arg_ids[:len(a_ids_v)] == a_ids_v and ka.count("image") == 1 and ar["record"]["agent"] == "ARG"
          and ar["record"]["output_tokens"] <= 48 and "Argument is none" in seg_text(st, ar["record"], "op_instr"),
          (ka[-9:], ar["record"]["output_tokens"]))
    eng.commit(sv, 0, "show_below")
    ck.ok("commit clears the pending note", sv.pending_a_note is None)
    ck.ok("the note is not in the trunk", P.NOTE_HEAD not in st.decode([i for s in sv.trunk for i in s.ids]))
    eng.close_session(sv.session_id)
    try:
        session_config(cfg, {"a_note": True})
        ck.ok("a_note with the short A format refused", False)
    except ValueError:
        ck.ok("a_note with the short A format refused", True)

    write_json("../v8/engine_v8_cpu.json", {"checks": ck.summary(), "decisions": out})
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} checks passed")
    return 1 if ck.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
