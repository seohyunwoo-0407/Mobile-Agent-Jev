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

    write_json("../v8/engine_v8_cpu.json", {"checks": ck.summary(), "decisions": out})
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} checks passed")
    return 1 if ck.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
