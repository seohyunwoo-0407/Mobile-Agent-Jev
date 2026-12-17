"""v5 engine checks, CPU only (real tokenizer, scripted backends, no weights).

    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /home/hyeonrae/yes/envs/qwen3-vl/bin/python \
        jev/ab/tests/engine/test_engine_v5_cpu.py

1. V5 completion question: the V branch is trunk + image + a_cands + v_instr + tail (A's output is not in it); the
   text has the facts and the request conditions; the record keeps probs, margin, label_mass, label logits.
2. Recovery 'reasoning' after an A call: its branch shares the prefix P (trunk, image, a_cands) with A's branch, the
   rejected proposal and the evidence are in its instruction; the Recovery Analysis is parsed apart; the staged Update
   is the planner format without the analysis; B then reads A's instruction (with A's note) and this Update; after the
   commit the trunk has the Update and not the analysis.
3. Recovery standing in for A (no A call of the step): B reads A's usual instruction with the given note.
4. Recovery 'manager': S0 Manager sections; the first plan item becomes Next; 'Finished' alone -> done.
5. An unparseable recovery output leaves the staged Update unchanged.
6. prefix_mode 'shared': the backend's build_prefix is called before A's generate (p_build_s recorded); 'legacy'
   never calls it.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import J, Checks, MARKOR_GOAL, screen, synthetic_candidates, write_json  # noqa: E402

import shutil  # noqa: E402

A_TEXT = ("### Observation ###\nThe editor is open.\n### Status ###\ndone\n### Next ###\nnone\n### Argument ###\nnone\n"
          "### Plan ###\n1. Done.")
R_TEXT = ("### Recovery Analysis ###\nThe note text is not saved yet.\n### Observation ###\nThe editor shows the text."
          "\n### Status ###\ncontinue\n### Next ###\nClick \"Save\".\n### Argument ###\nnone\n### Plan ###\n1. Save.")
M_TEXT = ("### Thought ###\nThe file must be saved.\n\n### Historical Operations ###\nTyped the text.\n\n### Plan ###\n"
          "1. click \"Save\"\n2. Finished")


def seg_text(st, rec, kind):
    return st.decode(sum((s["ids"] for s in rec["branch_segments"] if s["kind"] == kind), []))


def main():
    from jev.ab.core import prompts as P
    from jev.ab.engine.backend_base import GenOut, null_kv
    from jev.ab.engine.backend_fake import FakeBackend
    from jev.ab.engine.config import EngineConfig
    from jev.ab.engine.engine import AbEngine
    from jev.ab.engine.segments import build_a, build_r

    class Scripted(FakeBackend):
        """A / recovery text by branch (instruction kind), readout as FakeBackend; build_prefix spy."""

        def __init__(self, st):
            super().__init__(st, 99)
            self.r_text = R_TEXT
            self.prefix_calls = 0

        def generate(self, sess, br, max_new_tokens):
            kinds = [s.kind for s in br.segments]
            if "r_instr" in kinds:
                text = self.r_text
            elif br.kind == "A":
                text = A_TEXT
            else:
                return super().generate(sess, br, max_new_tokens)
            ids = (self.st.enc(text) + [self.st.im_end])[:max_new_tokens]
            return GenOut(ids=ids, prefill_s=0.001, decode_s=0.002, kv=null_kv(), hook_calls=len(ids),
                          generate_s=0.003)

        def build_prefix(self, sess, br):
            self.prefix_calls += 1
            return 0.01

    ck = Checks()
    img_path = screen("crawl_MarkorCreateNote_01")
    log_dir = os.path.join(J, "checks", "ab", "v5", "engine_v5_cpu_logs")
    shutil.rmtree(log_dir, ignore_errors=True)
    cfg = EngineConfig(backend="fake", warmup=False, log_dir=log_dir)
    ck.ok("default prefix_mode legacy", cfg.prefix_mode == "legacy")
    eng = AbEngine.tokenizer_only(cfg)
    st = eng.st
    be = Scripted(st)
    eng.backend = be
    meta = {"run": "v5_cpu", "task": "t", "instance": 0, "attempt": 0, "episode_dir": "e", "goal": MARKOR_GOAL}
    ov = {"b_context": "after_a", "a_format": "long", "a_cands": True, "infeasible_guard": True}
    cands = synthetic_candidates(6)
    out = {}

    # 1. v5 completion question --------------------------------------------------------------------------
    s1 = eng.open_session(dict(meta, episode_dir="v"), ov)
    vr = eng.run_verify(s1, 0, img_path, "completion_v5", candidates=cands, facts=["The field shows \"abc\"."],
                        conditions=["PASS: the app markor is used (markor was in front)"])
    rec = vr["record"]
    kinds = [s["kind"] for s in rec["branch_segments"]]
    vt = seg_text(st, rec, "v_instr")
    ck.ok("V branch: image, a_cands, v_instr, tail (no A output)", kinds == ["image", "a_cands", "v_instr", "tail"],
          kinds)
    ck.ok("V5 text: verifier head, facts, request conditions, options A/B/C",
          vt.startswith("### Your turn: verifier ###") and P.V5_EVIDENCE_HEAD in vt and P.V5_CONDITIONS_HEAD in vt
          and "- PASS: the app markor is used" in vt and "C. The available evidence is insufficient" in vt
          and "may be wrong" in vt, vt[:400])
    v = rec["v"]
    ck.ok("V record: version v5, probs, margin, label_mass, label logits, conditions",
          v["version"] == P.V5_PROMPT_VERSION and len(v["probs"]) == 3 and v["margin"] is not None
          and v["label_mass"] is not None and len(v["label_logits"] or []) == 3
          and v["conditions"] == ["PASS: the app markor is used (markor was in front)"], v)
    ck.raises("conditions must be strings", lambda: eng.run_verify(s1, 0, img_path, "completion_v5",
                                                                   candidates=cands, conditions=[1]), "bad_request")

    # 2. recovery 'reasoning' after an A call ---------------------------------------------------------
    ra = eng.run_a(s1, 0, img_path, candidates=cands, note=["The previous action did not change the screen."])
    a_br = build_a(st, s1.trunk, 0, eng._image(img_path), a_format="long",
                   a_cands=eng._a_cands_text(s1, cands, False), guard=True)
    rr = eng.run_recovery(s1, 0, img_path, "reasoning", "completion", candidates=cands,
                          evidence=["the verifier chose B"], rejected="Status done; Next: none",
                          failed=["click \"Back\""])
    rrec = rr["record"]
    r_br = build_r(st, s1.trunk, 0, eng._image(img_path), rrec["r"]["r_text"], a_cands=eng._a_cands_text(s1, cands,
                                                                                                         False))
    p_len = r_br.meta["p_len"]
    ck.ok("recovery branch shares P (trunk, image, a_cands) with A's branch",
          p_len == a_br.meta["p_len"] and r_br.ids[:p_len] == a_br.ids[:p_len]
          and [s["kind"] for s in rrec["branch_segments"]] == ["image", "a_cands", "r_instr", "tail"],
          (p_len, a_br.meta["p_len"]))
    rt = rrec["r"]["r_text"]
    ck.ok("recovery text: problem, evidence, rejected proposal, failed actions, the output format",
          "### Your turn: recovery ###" in rt and "the verifier chose B" in rt and "Status done; Next: none" in rt
          and "click \"Back\"" in rt and P.RECOVERY_ANALYSIS_HEAD in rt and "### Plan ###" in rt, rt[-500:])
    pr = rr["parsed"]
    ck.ok("parsed: analysis apart, planner fields", pr["ok"] and pr["analysis"] == "The note text is not saved yet."
          and pr["next"] == 'Click "Save".' and pr["status"] == "continue" and pr["argument"] is None, pr)
    staged = st.decode(s1.pending[1].ids)
    ck.ok("staged Update = planner format without the analysis", rr["staged"] and "Recovery Analysis" not in staged
          and staged.startswith("### Observation ###") and 'Click "Save".' in staged, staged)
    ck.ok("A's screen / screen elements / note kept for B", s1.pending_image is not None
          and s1.pending_a_cands is not None and "did not change" in (s1.pending_a_note or ""))
    d1, r1 = eng.run_q1(s1, 0, cands, False)
    bkinds = [s["kind"] for s in r1[0]["branch_segments"]]
    ck.ok("B after recovery: A's instruction + note, then the recovery Update as A's output",
          bkinds[:4] == ["image", "a_cands", "a_instr", "a_note"] and "a_output" in bkinds
          and 'Click "Save".' in seg_text(st, r1[0], "a_output")
          and "Recovery Analysis" not in seg_text(st, r1[0], "a_output"), bkinds)
    eng.commit(s1, 0, 'click "Save"')
    trunk_txt = st.decode(sum((s.ids for s in s1.trunk), []))
    ck.ok("trunk after commit: the recovery Update, not the analysis, not the rejected done",
          'Click "Save".' in trunk_txt and "Recovery Analysis" not in trunk_txt
          and "The note text is not saved yet" not in trunk_txt, trunk_txt[-300:])
    out["reasoning"] = {"p_len": p_len, "prompt_tokens": rrec["prompt_tokens"], "output_tokens": rrec["output_tokens"]}

    # 3. recovery standing in for A ------------------------------------------------------------------
    rr2 = eng.run_recovery(s1, 1, img_path, "reasoning", "no_progress", candidates=cands,
                           evidence=["No progress after: back; back"], note=["Scrolling on this screen so far."])
    ck.ok("recovery without an A call: staged; B context = A's instruction + the given note",
          rr2["staged"] and rr2["record"]["r"]["replaced_a"] is True and s1.pending_image is not None
          and "Scrolling on this screen" in (s1.pending_a_note or ""))
    d2, r2 = eng.run_q1(s1, 1, cands, False)
    ck.ok("B branch after a recovery that replaced A has a_instr and a_output",
          [s["kind"] for s in r2[0]["branch_segments"]][:4] == ["image", "a_cands", "a_instr", "a_note"])
    eng.commit(s1, 1, "back")

    # 4. manager ---------------------------------------------------------------------------------
    be.r_text = M_TEXT
    rm = eng.run_recovery(s1, 2, img_path, "manager", "stuck", candidates=cands, failed=["back", "back"],
                          plan="1. Save the note", last_action="back")
    mt = rm["record"]["r"]["r_text"]
    pm = rm["parsed"]
    ck.ok("manager text: S0 Manager guidelines, the plan, Potentially Stuck block, output sections",
          "### Your turn: manager ###" in mt and "### Potentially Stuck! ###" in mt and "1. Save the note" in mt
          and "### Historical Operations ###" in mt and 'mark the plan as "Finished"' in mt, mt[-400:])
    ck.ok("manager parsed: first item -> Next, thought -> Observation, continue",
          pm["ok"] and pm["next"] == 'click "Save"' and pm["status"] == "continue"
          and pm["observation"] == "The file must be saved.", pm)
    be.r_text = "### Thought ###\nAll done.\n### Plan ###\nFinished"
    rm2 = eng.run_recovery(s1, 2, img_path, "manager", "completion", candidates=cands)
    ck.ok("manager 'Finished' alone -> status done", rm2["parsed"]["status"] == "done" and rm2["staged"],
          rm2["parsed"])

    # 5. unparseable output -----------------------------------------------------------------------
    before = list(s1.pending[1].ids)
    be.r_text = "I do not know."
    ru = eng.run_recovery(s1, 2, img_path, "reasoning", "completion", candidates=cands)
    ck.ok("unparseable recovery output: not staged, the staged Update unchanged",
          ru["staged"] is False and s1.pending[1].ids == before and ru["parsed"]["ok"] is False, ru["parsed"])
    ck.raises("unknown mode", lambda: eng.run_recovery(s1, 2, img_path, "other", "x"), "bad_request")
    eng.close_session(s1.session_id)

    # 6. prefix_mode ------------------------------------------------------------------------------
    be.prefix_calls = 0
    s2 = eng.open_session(dict(meta, episode_dir="legacy"), ov)
    eng.run_a(s2, 0, img_path, candidates=cands)
    ck.ok("legacy: A does not build P first", be.prefix_calls == 0)
    eng.close_session(s2.session_id)
    s3 = eng.open_session(dict(meta, episode_dir="shared"), dict(ov, prefix_mode="shared"))
    ra3 = eng.run_a(s3, 0, img_path, candidates=cands)
    ck.ok("shared: P built before A's call, p_build_s and p_len recorded",
          be.prefix_calls == 1 and ra3["record"]["p_build_s"] == 0.01 and ra3["record"]["p_len"] > 0,
          (be.prefix_calls, ra3["record"].get("p_build_s")))
    eng.close_session(s3.session_id)

    write_json("engine_v5_cpu.json", {"summary": ck.summary(), "out": out})
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} passed")
    sys.exit(1 if ck.n_fail else 0)


if __name__ == "__main__":
    main()
