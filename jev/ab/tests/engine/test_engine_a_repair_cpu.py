"""A-output repair (integration addition): leak trim + Status completion, CPU only.

    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /home/hyeonrae/yes/envs/qwen3-vl/bin/python \
        jev/ab/tests/engine/test_engine_a_repair_cpu.py

Replays the 11 REAL A outputs of the first device check (fixture
J/checks/ab/integration/fixtures/a_outputs_devcheck1.json: 6 without a Status line, 2 of them
followed by a copied "Action k:" line) through the engine with a scripted backend (tokenizer
only, no weights): the A call returns the recorded ids, the status-completion call returns a
scripted word. Checks the delta ids, the parse codes, the extra call record, the session log
replay (prompt_sha256) and the trunk prefix property; then the same with both repairs off.
v4: these outputs are in the v2 field order and were generated with a 384-token cap, so both are
replayed with a_max_new_tokens 384 and both repair flags set explicitly (v4 defaults: cap 120, status
completion off); with the repairs off the fields must equal the v4 parser's reading of the text.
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
    """generate(): the next recorded A output, or the scripted status word for a completion."""
    name = "fake"

    def __init__(self, st):
        self.st = st
        self.next_a = None
        self.status_word = "continue"
        self.calls = []

    def generate(self, sess, br, max_new_tokens):
        from jev.ab.engine.backend_base import GenOut, null_kv
        if br.meta.get("stage") == "status_completion":
            ids = self.st.enc(self.status_word) + [self.st.im_end]
        else:
            ids = list(self.next_a)
        self.calls.append((br.meta.get("stage"), len(br.ids)))
        ids = ids[:max_new_tokens]
        return GenOut(ids=ids, prefill_s=0.001, decode_s=0.001, kv=null_kv(), hook_calls=len(ids), generate_s=0.002)

    def readout(self, sess, br):
        raise AssertionError("no B call here")

    def on_stage(self, sess, pending):
        from jev.ab.engine.backend_base import KVStats
        return KVStats()

    on_unstage = on_commit = on_stage

    def on_close(self, sess):
        return None


def main():
    from jev.ab.engine.calllog import read_session_events, replay_prompt_ids, trunk_ids_at
    from jev.ab.engine.config import EngineConfig
    from jev.ab.engine.engine import STATUS_HEAD_TEXT, AbEngine
    from jev.ab.engine.segments import prompt_sha256
    from jev.ab.core.parse_a import parse_a

    ck = Checks()
    fx = json.load(open(os.path.join(J, "checks", "ab", "integration", "fixtures", "a_outputs_devcheck1.json")))
    outs = fx["outputs"]
    img = screen("crawl_MarkorCreateNote_01")
    summary = {}
    for mode in ("on", "off"):
        log_dir = os.path.join(J, "checks", "ab", "integration", "repair_cpu_logs", mode)
        shutil.rmtree(log_dir, ignore_errors=True)
        cfg = EngineConfig(backend="fake", warmup=False, log_dir=log_dir,
                           a_trim_leaks=(mode == "on"), a_status_completion=(mode == "on"),
                           a_max_new_tokens=384, a_max_new_tokens_first=384)
        eng = AbEngine.tokenizer_only(cfg)
        st = eng.st
        be = ScriptedBackend(st)
        eng.backend = be
        rows = []
        by_task = {}
        for o in outs:
            by_task.setdefault(o["task"], []).append(o)
        for task, lst in by_task.items():
            sess = eng.open_session({"run": "repair_cpu", "task": task, "instance": 0, "attempt": 1,
                                     "episode_dir": task, "goal": MARKOR_GOAL})
            for o in sorted(lst, key=lambda x: x["step"]):
                be.next_a = o["output_token_ids"]
                be.status_word = "continue"
                r = eng.run_a(sess, o["step"], img)
                rec = r["record"]
                gen = list(o["output_token_ids"])
                f = r["fields"]
                rows.append({"task": task, "step": o["step"], "orig_errors": o["parse_errors"],
                             "final_errors": f.parse_errors, "status": f.status, "argument": f.argument,
                             "n_extra": len(r["extra_records"]), "delta_tokens": r["delta_tokens"],
                             "delta_tail": st.decode(sess.pending[1].ids)[-60:]})
                missing = "missing:status" in o["parse_errors"]
                leaked = "\nAction " in o["output_text"]
                if mode == "on":
                    ck.ok(f"{task} {o['step']}: one extra status-completion call iff Status was missing",
                          len(r["extra_records"]) == (1 if missing else 0), rows[-1])
                    if missing:
                        ck.ok(f"{task} {o['step']}: final fields have a Status, codes recorded",
                              f.status in ("continue", "done") and "status_completed" in f.parse_errors
                              and not f.well_formed and "missing:status" not in f.parse_errors
                              and (("leak_trimmed" in f.parse_errors) == leaked), f.parse_errors)
                        rep = rec["a"]["repair"]
                        want = [t for t in gen if t not in set(st.eos_ids)]
                        want = want[:rep["gen_kept_tokens"]] + st.enc(STATUS_HEAD_TEXT) + st.enc("continue")
                        ck.ok(f"{task} {o['step']}: delta ids = kept generated ids + forced header + completion",
                              sess.pending[1].ids == want and r["delta_tokens"] == len(want))
                        txt = st.decode(sess.pending[1].ids)
                        ck.ok(f"{task} {o['step']}: no leaked 'Action k:' line left in the delta",
                              "\nAction " not in txt and txt.endswith("### Status ###\ncontinue"), repr(txt[-80:]))
                        x = r["extra_records"][0]
                        ck.ok(f"{task} {o['step']}: completion record: agent A, stage status_completion, "
                              "2550 vision tokens, prompt = A branch + partial + header",
                              x["agent"] == "A" and x["stage"] == "status_completion" and x["vision_tokens"] == 2550
                              and x["prompt_tokens"] == rec["prompt_tokens"] + rep["gen_kept_tokens"]
                              + len(st.enc(STATUS_HEAD_TEXT)))
                    else:
                        ck.ok(f"{task} {o['step']}: complete output unchanged (v4: only the field_order code)",
                              f.parse_errors == ["field_order"] and sess.pending[1].ids == [t for t in gen if t not in set(st.eos_ids)]
                              [:len(sess.pending[1].ids)] and "repair" in rec["a"])
                else:
                    want = parse_a(r["text"], truncated=r["finish_reason"] == "length").parse_errors
                    ck.ok(f"{task} {o['step']}: repair off: no extra call, fields as generated",
                          not r["extra_records"] and f.parse_errors == want, (f.parse_errors, want))
                eng.commit(sess, o["step"], "back")
            eng.close_session(sess.session_id)
        # session-log replay of every call (incl. completion calls) + trunk prefix
        calls = [json.loads(l) for l in open(os.path.join(log_dir, "engine_calls.jsonl"), encoding="utf-8")]
        bad = []
        for c in calls:
            ev = read_session_events(os.path.join(log_dir, "sessions", c["session_id"] + ".jsonl"))
            ids = replay_prompt_ids(ev, c, st)
            t = trunk_ids_at(ev, c["trunk_version"])
            if prompt_sha256(ids) != c["prompt_sha256"] or ids[:len(t)] != t or len(t) != c["trunk_tokens"]:
                bad.append(c["call_id"])
        ck.ok(f"[{mode}] session-log replay reproduces every call ({len(calls)}) and the trunk is its prefix", not bad,
              bad[:5])
        summary[mode] = {"calls": len(calls), "rows": rows}
    # the 'Action k:' cut on a synthetic case where the leak comes after a Status line
    eng2 = AbEngine.tokenizer_only(EngineConfig(backend="fake", warmup=False, log_dir=None))
    ids = eng2.st.enc("### Argument ###\nnone\n### Status ###\ncontinue\nAction 3: click \"x\"")
    kept, n = eng2._trim_leak(ids)
    ck.ok("leak after Status: cut before '\\nAction 3:'", eng2.st.decode(kept).endswith("continue") and n > 0,
          repr(eng2.st.decode(kept)[-30:]))
    write_json("../integration/repair_cpu.json", {"checks": ck.summary(), "summary": summary})
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} checks passed")
    return 1 if ck.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
