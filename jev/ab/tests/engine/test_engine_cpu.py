"""ENGINE CPU test (contract 9, ENGINE 1). MPY, tokenizer only + fake backend, no GPU, no weights.

    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /home/hyeonrae/yes/envs/qwen3-vl/bin/python \
        jev/ab/tests/engine/test_engine_cpu.py

Writes J/checks/ab/engine/cpu_test.json and logs under J/checks/ab/engine/cpu_logs/.
"""
import os
import shutil
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import _common as C  # noqa: E402

from jev.ab.core import prompts as P  # noqa: E402
from jev.ab.core.labels import EXPECTED_IDS  # noqa: E402
from jev.ab.engine.calllog import read_session_events, replay_prompt_ids  # noqa: E402
from jev.ab.engine.config import EngineConfig  # noqa: E402
from jev.ab.engine.engine import AbEngine, EngineError, parse_operator_output  # noqa: E402
from jev.ab.engine.segments import prompt_sha256  # noqa: E402


def main():
    ck = C.Checks()
    log_dir = os.path.join(C.OUT, "cpu_logs")
    shutil.rmtree(log_dir, ignore_errors=True)
    eng = AbEngine.tokenizer_only(EngineConfig(backend="fake", log_dir=log_dir, warmup=False))
    st = eng.st

    # -- counting wrapper around the fake backend's session hooks -----------------------------
    counts = {"stage": 0, "unstage": 0, "commit": 0, "close": 0}
    be = eng.backend
    for name in ("stage", "unstage", "commit"):
        orig = getattr(be, f"on_{name}")

        def wrap(sess, segs, _o=orig, _n=name):
            counts[_n] += 1
            return _o(sess, segs)
        setattr(be, f"on_{name}", wrap)
    orig_close = be.on_close

    def wclose(sess):
        counts["close"] += 1
        return orig_close(sess)
    be.on_close = wclose

    # 1. label validation ---------------------------------------------------------------------
    for name in ("AZ26", "AZaz09_62"):
        ids = st.validate_alphabet(name)
        ck.ok(f"alphabet {name} ids == EXPECTED_IDS", ids == EXPECTED_IDS[name], f"n={len(ids)}")
    ck.ok("tail ids", st.tail_ids == [151645, 198, 151644, 77091, 198], st.tail_ids)
    ck.ok("eos ids include 151645 and 151643", {151645, 151643} <= set(st.eos_ids), st.eos_ids)

    # 2. scripted 6-step session: trunk is a prefix of every branch -----------------------------
    meta = {"run": "cpu_test", "task": "MarkorCreateNote", "instance": 0, "attempt": 0,
            "episode_dir": "MarkorCreateNote_0", "goal": C.MARKOR_GOAL}
    sess = eng.open_session(meta)
    forest = C.load_forests({"crawl_MarkorCreateNote_01"})["crawl_MarkorCreateNote_01"]
    sc, cands = C.screen_candidates(forest)
    img = C.screen("crawl_MarkorCreateNote_01")
    deltas = [C.MARKOR_D1, C.MARKOR_D2, "### Next ###\nType the text.\n### Observation ###\nThe note is open.",
              "Ends with a colon:", "Ends with a period.", "### Status ###\ncontinue\n"]
    prefix_ok, n_branches, branch_shas = True, 0, []
    for step, d in enumerate(deltas):
        a_br = eng.build_a_branch(sess, step, img)
        T = sess.trunk_ids()
        prefix_ok &= a_br.ids[:len(T)] == T and a_br.trunk_len == len(T)
        eng.stage_delta_text(sess, step, d)
        q1b = eng.build_b_branch(sess, step, "Q1", [c["body"] for c in cands], sc.keyboard_visible)
        q2b = eng.build_b_branch(sess, step, "Q2", [c["body"] for c in cands], sc.keyboard_visible,
                                 action_type="click")
        opb = eng.build_op_branch(sess, step, img, "click")
        for br in (q1b, q2b, opb):
            prefix_ok &= br.ids[:len(T)] == T
            # shared part (trunk + update head + delta + update tail) == next trunk minus the action line
            prefix_ok &= br.ids[:br.shared_len] == T + sum((s.ids for s in sess.pending), [])
        n_branches += 4
        dec, recs = eng.run_q2(sess, step, cands, sc.keyboard_visible, "click", None)
        branch_shas += [(r["call_id"], r["prompt_sha256"]) for r in recs]
        eng.commit(sess, step, f'click "Thing {step}" (Button)')
        T2 = sess.trunk_ids()
        prefix_ok &= T2[:len(T)] == T and q2b.ids[:q2b.shared_len] == T2[:q2b.shared_len]
    ck.ok("trunk ids are a prefix of every A/B/OP branch and of the next trunk (6 steps)", prefix_ok,
          f"{n_branches} branches")
    dsegs = {s.step: s for s in sess.trunk if s.kind == "delta"}
    seg_ok = all(dsegs[i].ids == st.enc(deltas[i]) for i in range(6))
    whole = st.enc(st.decode(sess.trunk_ids()))
    ck.ok("deltas ending ':' / '.' / newline stored as their own segment ids", seg_ok and
          [s.kind for s in sess.trunk[2:6]] == ["update_head", "delta", "update_tail", "action"],
          f"segment-wise == whole-string tokenisation of the trunk text: {whole == sess.trunk_ids()}")

    # 3. step-1 A branch ids == apply_chat_template ids (system + user[text, image, text]) -------
    sess1 = eng.open_session(dict(meta, episode_dir="tmpl"))
    a1 = eng.build_a_branch(sess1, 0, img)
    from PIL import Image
    from qwen_vl_utils import smart_resize
    im = Image.open(img)
    h, w = smart_resize(im.height, im.width, factor=28, min_pixels=3136, max_pixels=10035200)
    im_r = im.resize((w, h)).convert("RGB")
    task_text = P.task_segment_text(C.MARKOR_GOAL)[len("<|im_start|>user\n"):]
    conv = [{"role": "system", "content": [{"type": "text", "text": P.SYSTEM_TEXT}]},
            {"role": "user", "content": [{"type": "text", "text": task_text + P.IMAGE_PRE_TEXT},
                                         {"type": "image", "image": im_r},
                                         {"type": "text", "text": P.IMAGE_POST_TEXT + P.a_instruction_text(1)}]}]
    enc = eng.processor.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, return_dict=True,
                                            return_tensors="pt")
    tmpl_ids = enc["input_ids"][0].tolist()
    import torch
    ck.ok("step-1 A branch ids == apply_chat_template ids", tmpl_ids == a1.ids,
          f"len {len(a1.ids)} vs {len(tmpl_ids)}")
    ck.ok("pixel_values == template pixel_values", bool(torch.equal(enc["pixel_values"], a1.image.pixel_values)))
    ck.ok("image segment has 2,550 pads", a1.n_vision == 2550 and a1.ids.count(st.image_pad) == 2550,
          a1.image.info)
    kinds = [s.kind for s in a1.segments]
    ck.ok("A branch order text -> image -> instruction", kinds == ["system", "task", "image", "a_instr", "tail"],
          kinds)
    eng.close_session(sess1.session_id)

    # 4. group plans and group / play-off branch texts (30, 60 synthetic candidates) -------------
    sess2 = eng.open_session(dict(meta, episode_dir="groups"))
    eng.stage_delta_text(sess2, 0, C.MARKOR_D2)
    group_info = {}
    for n, sizes in ((30, [15, 15]), (60, [20, 20, 20])):
        dec, recs = eng.run_q2(sess2, 0, C.synthetic_candidates(n), False, "click", None, reverse_check=True)
        got = [g["size"] for g in dec.groups]
        stages = [r["stage"] for r in recs]
        parts_ok = all(f"### Screen elements (part {i + 1} of {len(sizes)}) ###" in st.decode(
            sum((s["ids"] for s in r["branch_segments"] if s["kind"] == "cands"), [])) for i, r in enumerate(recs[:-1]))
        play_txt = st.decode(sum((s["ids"] for s in recs[-1]["branch_segments"] if s["kind"] == "cands"), []))
        labels_restart = all(r["b"]["labels"][0] == "A" for r in recs)
        ck.ok(f"Q2 n={n}: balanced groups {sizes} + play-off", got == sizes and stages ==
              ["group"] * len(sizes) + ["playoff"] and dec.grouped and len(dec.probs) == n, (got, stages))
        ck.ok(f"Q2 n={n}: part texts, play-off header, labels restart at A",
              parts_ok and "### Screen elements (best of each part) ###" in play_txt and labels_restart)
        ck.ok(f"Q2 n={n}: choice = play-off winner, joint = group x play-off, reversed skipped",
              dec.choice_index == dec.playoff["member_indices"][recs[-1]["b"]["choice_index"]]
              and abs(dec.confidence_joint - dec.groups[recs[-1]["b"]["choice_index"]]["winner_prob"]
                      * dec.confidence) < 1e-5 and dec.reversed == {"skipped": "grouped"})
        group_info[n] = {"groups": dec.groups, "playoff": dec.playoff, "choice": dec.choice_index}
    # 62-label mode: 60 candidates in one pass
    sess62 = eng.open_session(dict(meta, episode_dir="az62"), {"alphabet": "AZaz09_62"})
    eng.stage_delta_text(sess62, 0, C.MARKOR_D2)
    dec62, recs62 = eng.run_q2(sess62, 0, C.synthetic_candidates(60), False, "click", None)
    ck.ok("AZaz09_62: 60 candidates + none option in one call, labels A..Z a..z 0..7, none = 8",
          len(recs62) == 1 and not dec62.grouped and recs62[0]["b"]["labels"][-2] == "7"
          and recs62[0]["b"]["none_label"] == "8" and recs62[0]["b"]["labels"][-1] == "8"
          and recs62[0]["b"]["label_ids"][26] == 64, recs62[0]["b"]["labels"][24:30])

    # 5. single / no options skip the model ----------------------------------------------------
    d0, r0 = eng.run_q2(sess2, 0, [], False, "click", None)
    d1, r1 = eng.run_q2(sess2, 0, C.synthetic_candidates(1), False, "type", "x", option_list="editable")
    ck.ok("Q2 n=0 -> no_options, no call", d0.skipped_reason == "no_options" and d0.choice_index == -1 and not r0)
    ck.ok("Q2 n=1 with the none option (v4 default) -> one call over 2 labels (candidate, none)",
          d1.skipped_reason is None and d1.none_offered and len(r1) == 1 and r1[0]["b"]["labels"] == ["A", "B"]
          and d1.choice_index == 0 and d1.option_list == "editable", (d1.to_dict(), [x["b"]["labels"] for x in r1]))
    sno = eng.open_session(dict(meta, episode_dir="no_none"), {"q2_none": False})
    eng.stage_delta_text(sno, 0, C.MARKOR_D2)
    d1n, r1n = eng.run_q2(sno, 0, C.synthetic_candidates(1), False, "type", "x", option_list="editable")
    ck.ok("Q2 n=1 with q2_none off -> single_option, no call", d1n.skipped_reason == "single_option"
          and d1n.confidence == 1.0 and not r1n and d1n.option_list == "editable" and not d1n.none_offered)

    # 6. reverse check: Q2 bodies reversed + labels from A, probabilities mapped back ------------
    dq, rq = eng.run_q2(sess2, 0, cands, False, "click", None, reverse_check=True)
    rev_txt = st.decode(sum((s["ids"] for s in rq[1]["branch_segments"] if s["kind"] == "cands"), []))
    first_line = [ln for ln in rev_txt.split("\n") if ln.startswith("A. ")][0]
    ck.ok("Q2 reversed: option A is the last candidate", first_line == "A. " + cands[-1]["body"], first_line)
    n = len(cands)
    mapped_ok = all(abs(dq.reversed["probs_mapped"][n - 1 - j] - rq[1]["b"]["probs"][j]) < 1e-9 for j in range(n))
    ck.ok("Q2 reversed: probs mapped back to the original order", mapped_ok and rq[1]["order"] == "reversed")
    dq1, rq1 = eng.run_q1(sess2, 0, cands, False, reverse_check=True)
    instr_rev = st.decode(sum((s["ids"] for s in rq1[1]["branch_segments"] if s["kind"] == "b_instr"), []))
    ck.ok("Q1 reversed: 'A. wait' ... 'L. click'", "\nA. wait\n" in instr_rev and "\nL. click\n" in instr_rev)
    ck.ok("Q1 decision: fake prefers click in both orders, agree", dq1.choice_index == 0
          and dq1.reversed["choice_index"] == 0 and dq1.reversed["agree"] is True)

    # 7. q1_candidates='labeled' -> a..l (64..75); fallback to unlabeled for n > 26 -------------
    sl = eng.open_session(dict(meta, episode_dir="labeled"), {"q1_candidates": "labeled"})
    eng.stage_delta_text(sl, 0, C.MARKOR_D2)
    dl, rl = eng.run_q1(sl, 0, cands, False)
    ck.ok("labeled Q1 uses a-l ids 64..75 and an A.. labeled list",
          rl[0]["b"]["label_ids"] == list(range(64, 76)) and dl.alphabet == "az"
          and rl[0]["b"]["q1_candidates_effective"] == "labeled"
          and "\nA. " in st.decode(sum((s["ids"] for s in rl[0]["branch_segments"] if s["kind"] == "cands"), [])))
    dl2, rl2 = eng.run_q1(sl, 0, C.synthetic_candidates(30), False)
    ck.ok("labeled Q1 with 30 candidates falls back to unlabeled (A-L)",
          rl2[0]["b"]["q1_candidates_effective"] == "unlabeled" and rl2[0]["b"]["label_ids"] == list(range(32, 44)))
    sn = eng.open_session(dict(meta, episode_dir="none"), {"q1_candidates": "none"})
    eng.stage_delta_text(sn, 0, C.MARKOR_D2)
    dn, rn = eng.run_q1(sn, 0, cands, False)
    ck.ok("q1_candidates='none' omits the cands segment",
          [s["kind"] for s in rn[0]["branch_segments"]] == ["update_head", "delta", "update_tail", "b_instr", "tail"])

    # 8. ordering errors ------------------------------------------------------------------------
    so = eng.open_session(dict(meta, episode_dir="order"))
    ck.raises("b before any delta -> no_pending_delta", lambda: eng.run_q1(so, 0, cands, False), "no_pending_delta")
    ck.raises("commit before any delta -> no_pending_delta", lambda: eng.commit(so, 0, "x"), "no_pending_delta")
    ck.raises("run_a step 1 on a fresh session -> bad_step_order", lambda: eng.run_a(so, 1, img), "bad_step_order")
    eng.stage_delta_text(so, 0, "d")
    ck.raises("b for another step -> bad_step_order", lambda: eng.run_q1(so, 1, cands, False), "bad_step_order")
    ck.raises("commit for another step -> bad_step_order", lambda: eng.commit(so, 1, "x"), "bad_step_order")
    ck.raises("unknown session -> unknown_session", lambda: eng.get_session("sdeadbeef0000"), "unknown_session")
    ck.raises("relative image path -> path_not_allowed", lambda: eng.run_a(so, 0, "x.png"), "path_not_allowed")
    ck.raises("image outside J -> path_not_allowed", lambda: eng.run_a(so, 0, "/etc/hostname"), "path_not_allowed")
    ck.raises("missing image -> image_not_found", lambda: eng.run_a(so, 0, os.path.join(C.J, "nope.png")),
              "image_not_found")
    ck.raises("Q2 bad action type -> bad_request", lambda: eng.run_q2(so, 0, cands, False, "swipe_up", None),
              "bad_request")
    ck.raises("bad override -> bad_request", lambda: eng.open_session(meta, {"alphabet": "XYZ"}), "bad_request")
    ck.raises("meta without goal -> bad_request", lambda: eng.open_session({"run": "x"}), "bad_request")

    # 9. unstage: replace a pending delta and close with a pending delta --------------------------
    c0 = dict(counts)
    su = eng.open_session(dict(meta, episode_dir="unstage"))
    ra = eng.run_a(su, 0, img)                 # stage (fake A)
    ra2 = eng.run_a(su, 0, img)                # replaces -> unstage 'replaced'
    eng.close_session(su.session_id)           # pending -> unstage 'close'
    ev = read_session_events(os.path.join(log_dir, "sessions", f"{su.session_id}.jsonl"))
    un = [e["reason"] for e in ev if e["event"] == "unstage"]
    ck.ok("replace + close-with-pending call on_unstage once each and log unstage events",
          counts["unstage"] - c0["unstage"] == 2 and un == ["replaced", "close"]
          and counts["close"] - c0["close"] == 1, un)
    ck.ok("fake A: fields parse, delta = generated ids minus eos",
          ra["fields"].well_formed and ra["record"]["output_token_ids"][:-1] == ra["record"]["output_token_ids"][:ra[
              "delta_tokens"]] and ra["record"]["output_token_ids"][-1] == 151645 and ra["finish_reason"] == "stop",
          ra["record"]["a"])
    ck.ok("A record: vision 2550, prompt = trunk + branch text + vision",
          ra["record"]["vision_tokens"] == 2550 and ra["record"]["prompt_tokens"] == ra["record"]["trunk_tokens"]
          + ra["record"]["branch_text_tokens"] + 2550)

    # 10. operator parsing ---------------------------------------------------------------------
    po = [parse_operator_output('{"action": "click", "coordinate": [893, 864]}'),
          parse_operator_output("click at 12, 34"), parse_operator_output("nothing")]
    ck.ok("operator output parsing (json / integers / none)",
          po[0]["x_1000"] == 893 and po[0]["y_1000"] == 864 and po[1]["x_1000"] == 12 and not po[2]["ok"])
    sop = eng.open_session(dict(meta, episode_dir="op"))
    eng.stage_delta_text(sop, 0, C.MARKOR_D2)
    rop = eng.run_operator(sop, 0, img, "type")
    ck.ok("fake operator call: OP branch with image, parsed", rop["parsed"]["ok"] and rop["record"]["vision_tokens"]
          == 2550 and "as a click on the" in st.decode(sum((s["ids"] for s in rop["record"]["branch_segments"]
                                                            if s["kind"] == "op_instr"), [])))

    # 11. session log replay reproduces every call's prompt (prompt_sha256) ---------------------
    import json
    calls = [json.loads(l) for l in open(os.path.join(log_dir, "engine_calls.jsonl"), encoding="utf-8")]
    bad, n_checked = [], 0
    ev_cache = {}
    for rec in calls:
        sid = rec["session_id"]
        if sid not in ev_cache:
            ev_cache[sid] = read_session_events(os.path.join(log_dir, "sessions", f"{sid}.jsonl"))
        ids = replay_prompt_ids(ev_cache[sid], rec, st)
        n_checked += 1
        if prompt_sha256(ids) != rec["prompt_sha256"] or len(ids) != rec["prompt_tokens"]:
            bad.append(rec["call_id"])
    ck.ok("session-log replay reproduces every call's prompt ids (sha256)", not bad and n_checked == len(calls),
          f"{n_checked} calls, mismatches {bad[:5]}")
    seqs = [r["seq"] for r in calls]
    ck.ok("call seq strictly increasing, call_id format", seqs == sorted(set(seqs))
          and all(r["call_id"].startswith(f"{r['seq']:06d}-") for r in calls))
    keys = ["format", "call_id", "seq", "time", "time_unix", "warmup", "session_id", "run", "task", "instance",
            "attempt", "episode_dir", "step", "agent", "branch", "question", "stage", "group_index", "order",
            "backend", "prompt_version", "extractor_version", "trunk_version", "trunk_tokens", "shared_tokens",
            "prompt_tokens", "vision_tokens", "text_tokens", "branch_text_tokens", "computed_text_tokens",
            "computed_vision_tokens", "branch_segments", "prompt_sha256", "output_tokens", "output_token_ids",
            "output_text", "finish_reason", "lock_wait_s", "preprocess_s", "prefill_s", "decode_s", "readout_s",
            "total_s", "image", "a", "b", "op", "kv", "gpu_name", "cuda_visible_devices", "error"]
    missing = sorted({k for r in calls for k in keys if k not in r})
    ck.ok("every call record has all contract keys", not missing, missing)

    # 12. tokenizer-only without a backend refuses model calls ---------------------------------
    eng_t = AbEngine.tokenizer_only(EngineConfig(backend="recompute", log_dir=None, warmup=False))
    st_ = eng_t.open_session(meta)
    eng_t.stage_delta_text(st_, 0, "x")
    try:
        eng_t.run_q1(st_, 0, cands, False)
        ck.ok("tokenizer_only: model call raises RuntimeError('tokenizer_only')", False)
    except RuntimeError as e:
        ck.ok("tokenizer_only: model call raises RuntimeError('tokenizer_only')", str(e) == "tokenizer_only")
    br = eng_t.build_b_branch(st_, 0, "Q1", [c["body"] for c in cands], False)
    ck.ok("tokenizer_only: branches still build", len(br.ids) > 1000, len(br.ids))

    res = {"checks": ck.summary(), "group_info": group_info, "unstage_events": un,
           "markor_counts": {"trunk_after_6": sess.trunk_tokens, "a_step1_tokens": len(a1.ids)}}
    print("wrote", C.write_json("cpu_test.json", res))
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} checks passed")
    return 1 if ck.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
