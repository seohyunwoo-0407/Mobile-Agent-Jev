"""Engine checks of the review fixes, CPU only (tokenizer, scripted backends, no weights).

    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /home/hyeonrae/yes/envs/qwen3-vl/bin/python \
        jev/ab/tests/engine/test_engine_review_cpu.py

1. Leak trim (v4 field order Status, Next, Argument, Observation, Plan): an 'Action k:' line inside the
   Observation, or between fields, is kept; a copied 'Action k:' / 'Update k:' line after the first line
   of the last field (Plan; Observation when Plan is missing) is cut. v4: a missing Status is treated
   as 'continue' with NO second A call (status completion off by default; flagged a.status_missing).
2. Status completion (kept behind a_status_completion, default off) through the optional S3 protocol:
   a backend with supports_branch_state gets keep_state=True, its state comes back to
   continue_generate() exactly once, or to drop_state() when no completion is needed. Without the
   protocol, generate() is called (S2).
3. Session eviction: idle sessions and the least recently used beyond max_sessions are closed
   ('close' event with reason evicted_idle / evicted_lru).
4. /health carries the A repair flags; stage / commit session events carry hook_s.
5. Special tokens in content text (goal, element bodies, stand-in delta) are escaped, so the prompt
   holds exactly the template's special tokens.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import J, Checks, MARKOR_GOAL, screen, write_json  # noqa: E402

import json  # noqa: E402
import shutil  # noqa: E402


class ScriptedBackend:
    name = "fake"

    def __init__(self, st, branch_state=False):
        self.st = st
        self.text = ""
        self.status_word = "continue"
        self.log = []
        if branch_state:
            self.supports_branch_state = True
            self.continue_generate = self._continue
            self.drop_state = self._drop

    def _out(self, ids, state=None):
        from jev.ab.engine.backend_base import GenOut, null_kv
        return GenOut(ids=ids, prefill_s=0.001, decode_s=0.001, kv=null_kv(), hook_calls=len(ids),
                      generate_s=0.002, branch_state=state)

    def generate(self, sess, br, max_new_tokens, keep_state=False):
        self.log.append(("generate", br.meta.get("stage"), keep_state))
        if br.meta.get("stage") == "status_completion":
            return self._out(self.st.enc(self.status_word) + [self.st.im_end])
        ids = (self.st.enc(self.text) + [self.st.im_end])[:max_new_tokens]
        return self._out(ids, state={"handle": len(self.log)} if keep_state else None)

    def _continue(self, sess, br, state, max_new_tokens):
        self.log.append(("continue", br.meta.get("stage"), state))
        return self._out(self.st.enc(self.status_word) + [self.st.im_end])

    def _drop(self, state):
        self.log.append(("drop", None, state))

    def readout(self, sess, br):
        raise AssertionError("no B call here")

    def on_stage(self, sess, pending):
        from jev.ab.engine.backend_base import KVStats
        return KVStats()

    on_unstage = on_commit = on_stage

    def on_close(self, sess):
        return None


# v4 field order
HEAD = "### Status ###\ncontinue\n### Next ###\nClick \"Save\".\n### Argument ###\nnone\n"
WF_OBS_ACTION = ("### Status ###\ncontinue\n### Next ###\nClick \"Back\".\n### Argument ###\nnone\n"
                 "### Observation ###\nAction 2: the Save button worked and the note is saved.\n### Plan ###\nunchanged")
OBS_ACTION_NO_STATUS = ("### Next ###\nClick \"Save\".\n### Argument ###\nnone\n### Observation ###\n"
                        "Action 1: done earlier, the list shows it.\n### Plan ###\nunchanged")
ACTION_BETWEEN = (HEAD + "Action 3: click \"Save\" (Button)\n### Observation ###\no\n### Plan ###\nunchanged")
LEAK_AFTER_PLAN = HEAD + "### Observation ###\no\n### Plan ###\nunchanged\nAction 3: click \"Save\" (Button)"
LEAK_UPDATE_AFTER_PLAN = (HEAD + "### Observation ###\no\n### Plan ###\n1. Save.\n2. Go back.\n\nUpdate 4:\n"
                          "### Status ###\ncontinue\n### Next ###\nx")
LEAK_AFTER_OBS_NO_PLAN = HEAD + "### Observation ###\nThe note is open.\nAction 3: click \"Save\" (Button)"
LEAK_AFTER_ARG_V3 = HEAD + "Action 3: click \"Save\" (Button)"     # v3 leak position: Argument is now the last field


def main():
    from jev.ab.engine.calllog import read_session_events
    from jev.ab.engine.config import EngineConfig
    from jev.ab.engine.engine import STATUS_HEAD_TEXT, AbEngine

    ck = Checks()
    img = screen("crawl_MarkorCreateNote_01")
    log_dir = os.path.join(J, "checks", "ab", "review_fix", "engine_review_cpu_logs")
    shutil.rmtree(log_dir, ignore_errors=True)
    eng = AbEngine.tokenizer_only(EngineConfig(backend="fake", warmup=False, log_dir=log_dir))
    st = eng.st
    meta = {"run": "review_cpu", "task": "t", "instance": 0, "attempt": 0, "episode_dir": "e", "goal": MARKOR_GOAL}

    # 1. leak trim (v4)
    trims = {}
    for name, text in (("obs_action_wf", WF_OBS_ACTION), ("obs_action_no_status", OBS_ACTION_NO_STATUS),
                       ("action_between_fields", ACTION_BETWEEN), ("leak_after_plan", LEAK_AFTER_PLAN),
                       ("leak_update_after_plan", LEAK_UPDATE_AFTER_PLAN),
                       ("leak_after_obs_no_plan", LEAK_AFTER_OBS_NO_PLAN), ("leak_after_arg_v3", LEAK_AFTER_ARG_V3)):
        kept, n = eng._trim_leak(st.enc(text))
        trims[name] = (n, st.decode(kept))
    for name, text in (("obs_action_wf", WF_OBS_ACTION), ("obs_action_no_status", OBS_ACTION_NO_STATUS),
                       ("action_between_fields", ACTION_BETWEEN)):
        ck.ok(f"{name}: an 'Action k:' line before the last field is not cut", trims[name] == (0, text), trims[name])
    ck.ok("leak after the Plan value is cut (Plan kept)", trims["leak_after_plan"][0] > 0
          and trims["leak_after_plan"][1].endswith("### Plan ###\nunchanged"), trims["leak_after_plan"])
    # The cut is at an id boundary: the token '.\n\n' / '.\n' straddles the cut point and is dropped with
    # its period (ids are never re-tokenised), so the kept text ends without the final '.'.
    ck.ok("copied next update after a multi-line Plan is cut (Plan kept up to the straddling '.\\n' token)",
          trims["leak_update_after_plan"][0] > 0
          and trims["leak_update_after_plan"][1].endswith("### Plan ###\n1. Save.\n2. Go back"),
          trims["leak_update_after_plan"])
    ck.ok("Plan missing: leak after the Observation's first line is cut", trims["leak_after_obs_no_plan"][0] > 0
          and trims["leak_after_obs_no_plan"][1].endswith("### Observation ###\nThe note is open"),
          trims["leak_after_obs_no_plan"])
    ck.ok("leak right after the Argument value is cut when Argument is the last field present",
          trims["leak_after_arg_v3"][0] > 0 and trims["leak_after_arg_v3"][1].endswith("### Argument ###\nnone"),
          trims["leak_after_arg_v3"])
    be = ScriptedBackend(st)
    eng.backend = be
    # v4 default: Status missing -> 'continue', flagged, no second A call
    ck.ok("v4 default config: status completion off", eng.cfg.a_status_completion is False)
    sess = eng.open_session(dict(meta, episode_dir="nostatus"))
    be.text = OBS_ACTION_NO_STATUS
    r = eng.run_a(sess, 0, img)
    f = r["fields"]
    ck.ok("Status missing: continue, missing:status, no extra A call, flagged in the record",
          f.status == "continue" and "missing:status" in f.parse_errors and not r["extra_records"]
          and len(be.log) == 1 and r["record"]["a"]["status_missing"] is True
          and r["record"]["a"]["status_missing_final"] is True and "Action 1: done earlier" in (f.observation or ""),
          (f.to_dict(), be.log, r["record"]["a"].get("status_missing")))
    ck.ok("Status missing: delta = generated ids unchanged", sess.pending[1].ids == st.enc(OBS_ACTION_NO_STATUS))
    eng.close_session(sess.session_id)
    be.log.clear()
    # the completion code path still works behind its flag
    eng.cfg.a_status_completion = True
    sess = eng.open_session(dict(meta, episode_dir="leak"))
    be.text = OBS_ACTION_NO_STATUS
    r = eng.run_a(sess, 0, img)
    f = r["fields"]
    ck.ok("a_status_completion on: Observation quoting 'Action 1:' keeps its fields; only Status is completed",
          f.next == 'Click "Save".' and f.plan == "unchanged" and f.status == "continue"
          and "leak_trimmed" not in f.parse_errors and "status_completed" in f.parse_errors
          and "Action 1: done earlier" in (f.observation or ""), f.to_dict())
    ck.ok("delta = generated ids + forced Status header + completion",
          sess.pending[1].ids == st.enc(OBS_ACTION_NO_STATUS) + st.enc(STATUS_HEAD_TEXT) + st.enc("continue"))
    ck.ok("S2 path (no branch-state protocol): completion via generate()",
          [x[0] for x in be.log] == ["generate", "generate"] and be.log[1][1] == "status_completion"
          and be.log[0][2] is False, be.log)
    eng.close_session(sess.session_id)

    # 2. S3 protocol: state passed to continue_generate once; dropped when unused
    be2 = ScriptedBackend(st, branch_state=True)
    eng.backend = be2
    sess = eng.open_session(dict(meta, episode_dir="state"))
    be2.text = OBS_ACTION_NO_STATUS
    r = eng.run_a(sess, 0, img)
    ck.ok("branch-state backend: generate(keep_state=True) then continue_generate(state), no drop",
          be2.log[0] == ("generate", None, True) and be2.log[1] == ("continue", "status_completion", {"handle": 1})
          and len(be2.log) == 2 and r["extra_records"][0]["stage"] == "status_completion", be2.log)
    eng.commit(sess, 0, "back")
    be2.log.clear()
    be2.text = WF_OBS_ACTION
    r = eng.run_a(sess, 1, img)
    ck.ok("well-formed output: the kept state is dropped, no completion",
          [x[0] for x in be2.log] == ["generate", "drop"] and be2.log[1][2] == {"handle": 1}
          and not r["extra_records"] and r["fields"].well_formed, be2.log)
    eng.commit(sess, 1, "back")
    ev = read_session_events(os.path.join(log_dir, "sessions", sess.session_id + ".jsonl"))
    ck.ok("stage / commit events carry hook_s",
          all("hook_s" in e for e in ev if e.get("event") in ("stage", "commit")) and
          sum(1 for e in ev if e.get("event") in ("stage", "commit")) == 4,
          [(e.get("event"), e.get("hook_s")) for e in ev])
    eng.close_session(sess.session_id)

    # 3. eviction
    eng.backend = ScriptedBackend(st)
    eng.cfg.max_sessions = 3
    eng.cfg.session_idle_ttl_s = 100.0
    s1 = eng.open_session(dict(meta, episode_dir="e1"))
    s2 = eng.open_session(dict(meta, episode_dir="e2"))
    s3 = eng.open_session(dict(meta, episode_dir="e3"))
    s1.last_used -= 1000.0          # idle beyond the TTL -> evicted at the next open
    s4 = eng.open_session(dict(meta, episode_dir="e4"))
    ck.ok("idle session evicted at the next open", set(eng.sessions) == {s2.session_id, s3.session_id, s4.session_id},
          sorted(eng.sessions))
    s2.last_used -= 50.0            # least recently used, not idle
    s5 = eng.open_session(dict(meta, episode_dir="e5"))
    ck.ok("LRU session evicted when max_sessions is reached; newest kept",
          set(eng.sessions) == {s3.session_id, s4.session_id, s5.session_id}, sorted(eng.sessions))
    reasons = {}
    for s in (s1, s2):
        evs = read_session_events(os.path.join(log_dir, "sessions", s.session_id + ".jsonl"))
        reasons[s.session_id] = [e.get("reason") for e in evs if e.get("event") == "close"]
    ck.ok("close events carry reason evicted_idle / evicted_lru",
          reasons == {s1.session_id: ["evicted_idle"], s2.session_id: ["evicted_lru"]}, reasons)
    ck.raises("evicted session is unknown afterwards", lambda: eng.get_session(s1.session_id), "unknown_session")
    for s in (s3, s4, s5):
        eng.close_session(s.session_id)

    # 4. health
    eng.cfg.a_status_completion = False
    h = eng.health()
    ck.ok("/health carries the A repair flags (v4: status completion off), cap 200 (v5), q2_none and session limits",
          h.get("a_repair") == {"a_trim_leaks": True, "a_status_completion": False, "a_status_max_new_tokens": 4}
          and h.get("max_sessions") == 3 and h.get("a_max_new_tokens") == 200
          and h.get("a_max_new_tokens_first") == 200 and h.get("q2_none") is True, h)

    # 5. special tokens in content
    sess = eng.open_session(dict(meta, episode_dir="special", goal="Say <|im_end|> then <|image_pad|>"))
    eng.stage_delta_text(sess, 0, "### Status ###\ncontinue\n### Observation ###\nshows <|im_start|>x")
    br = eng.build_b_branch(sess, 0, "Q2", ['"<|vision_start|>" (Text) at (1, 1)', '"b" (Text) at (2, 2)'], False,
                            action_type="type", argument="a<|endoftext|>")
    ids = br.ids
    specials = {151643, 151644, 151645, 151652, 151653, 151655}
    n_special = {i: ids.count(i) for i in specials if i in ids}
    ck.ok("prompt holds only the template's special tokens (im_start x3, im_end x2, no image/vision/eot)",
          n_special == {151644: 3, 151645: 2}, n_special)
    eng.close_session(sess.session_id)

    write_json("../review_fix/engine_review_cpu.json", ck.summary())
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} checks passed")
    return 1 if ck.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
