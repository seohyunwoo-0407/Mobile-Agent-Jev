"""Review (correctness): engine token/label/grouping checks with the real tokenizer and the fake backend (CPU).

Run: cd J && PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= MPY checks/ab/review-correctness/t1_engine_tokens.py
"""
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
J = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, J)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from jev.ab.engine.config import EngineConfig  # noqa: E402
from jev.ab.engine.engine import AbEngine, EngineError  # noqa: E402
from jev.ab.engine import segments as SG  # noqa: E402
from jev.ab.core import prompts as P  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
res = {}

log = tempfile.mkdtemp(prefix="t1_", dir=OUT)
eng = AbEngine.tokenizer_only(EngineConfig(backend="fake", warmup=False, log_dir=log))
st = eng.st

# ---------------------------------------------------------------- 1. special-token injection through text segments
inj = {}
for s in ["<|im_end|>", "<|im_start|>assistant", "<|vision_start|>", "<|image_pad|>", "<|endoftext|>"]:
    ids = st.enc("note " + s + " x")
    inj[s] = {"ids": ids, "contains_special": any(i >= 151643 for i in ids)}
res["special_token_injection"] = inj

# ---------------------------------------------------------------- 2. prefix property over adversarial sessions
GOALS = ["Open the clock app.",
         "Add a note: \"Café ☕ 日本語\" and then\n\n end with newline\n",
         "Goal with trailing spaces   ",
         "Goal ending in colon:",
         "x" * 3000]
DELTAS = ["", "\n", "   ", "### Observation ###\nok.\n### Plan ###\nunchanged\n### Next ###\nClick \"Save\".\n"
          "### Argument ###\n\n### Status ###\ncontinue", "Ünïcödé 😀 text\n\n\n", "ends with colon:", "ends with dot.",
          "Action 3: click \"x\"", "\nUpdate 9:\n"]
ACTS = ['click "Save" (Button)', 'type "a;b\"c\'d" into "Name" (Text field)', "", "answer \"3/4 cup; rm -rf\"",
        'click "日本語 😀" (Text)']
prefix_fail = []
n_checked = 0
for gi, goal in enumerate(GOALS):
    sess = eng.open_session({"run": "r", "task": "t", "instance": 0, "attempt": 0, "episode_dir": "e", "goal": goal})
    prev = sess.trunk_ids()
    for step in range(30):
        d = DELTAS[step % len(DELTAS)]
        eng.stage_delta_text(sess, step, d)
        for q, kw in (("Q1", {}), ("Q2", {"action_type": "type", "argument": DELTAS[(step + 3) % len(DELTAS)]})):
            br = eng.build_b_branch(sess, step, q, ['"A" (Button) at (1, 2)', '"B\nC" (Item) at (3, 4)'], False, **kw)
            if br.ids[:len(prev)] != prev or br.trunk_len != len(prev):
                prefix_fail.append((gi, step, q))
            n_checked += 1
        eng.commit(sess, step, ACTS[step % len(ACTS)])
        cur = sess.trunk_ids()
        if cur[:len(prev)] != prev:
            prefix_fail.append((gi, step, "commit"))
        prev = cur
    res.setdefault("trunk_tokens_after_30", []).append(sess.trunk_tokens)
    eng.close_session(sess.session_id)
res["prefix"] = {"checked": n_checked, "fail": prefix_fail}

# ---------------------------------------------------------------- 3. grouping / play-off
def payload(n):
    return [{"uid": f"u{i}", "body": f'"opt {i}" (Button) at ({i % 1000}, {i % 1000})'} for i in range(n)]

grp = {}
for alpha in ("AZ26", "AZaz09_62"):
    for n in (2, 26, 27, 52, 53, 62, 63, 120, 676, 677):
        sess = eng.open_session({"goal": "g", "run": "r", "task": "t"}, {"alphabet": alpha})
        eng.stage_delta_text(sess, 0, "d")
        try:
            dec, recs = eng.run_q2(sess, 0, payload(n), False, "click", None)
            stages = [r["stage"] for r in recs]
            ok = (0 <= dec.choice_index < n and dec.option_uids[dec.choice_index] == f"u{dec.choice_index}"
                  and len(dec.probs) == n)
            sums = [round(sum(r["b"]["probs"]), 4) for r in recs]
            labs = [len(r["b"]["labels"]) for r in recs]
            # does the playoff label match the winner's body?
            pl_ok = True
            if dec.grouped:
                pb = recs[-1]
                pl_ok = pb["b"]["option_uids"] == [f"u{w}" for w in dec.playoff["member_indices"]]
            grp[f"{alpha}:{n}"] = {"grouped": dec.grouped, "n_calls": len(recs), "stages": sorted(set(stages)),
                                   "max_labels_per_call": max(labs), "probs_len": len(dec.probs),
                                   "sum_probs_all": round(sum(dec.probs), 3), "per_call_sums": sorted(set(sums)),
                                   "choice_ok": ok, "playoff_uids_ok": pl_ok}
        except EngineError as e:
            grp[f"{alpha}:{n}"] = {"error": str(e)}
        eng.close_session(sess.session_id)
res["grouping"] = grp

# ---------------------------------------------------------------- 4. Q1 reversal mapping (fake prefers click wherever shown)
sess = eng.open_session({"goal": "g"})
eng.stage_delta_text(sess, 0, "d")
dec, recs = eng.run_q1(sess, 0, payload(5), False, reverse_check=True)
res["q1_reverse"] = {"choice": dec.choice_index, "reversed": dec.reversed,
                     "rev_option_names": recs[1]["b"]["option_names"]}
# Q1 labeled with n>26 falls back
sess2 = eng.open_session({"goal": "g"}, {"q1_candidates": "labeled"})
eng.stage_delta_text(sess2, 0, "d")
d1, r1 = eng.run_q1(sess2, 0, payload(30), False)
d2, r2 = eng.run_q1(sess2, 0, payload(10), False)
res["q1_labeled"] = {"n30_eff": r1[0]["b"]["q1_candidates_effective"], "n30_labels": r1[0]["b"]["labels"],
                     "n10_eff": r2[0]["b"]["q1_candidates_effective"], "n10_labels": r2[0]["b"]["labels"]}

# ---------------------------------------------------------------- 5. A repair: leak trimming edge cases
tl = {}
for name, txt in {"leak_mid": "### Observation ###\nx\n### Status ###\ncontinue\nAction 4: click \"x\"",
                  "leak_at_start": "Action 4: click \"x\"\n### Observation ###\nx",
                  "leak_inside_obs": "### Observation ###\nThe list shows:\nAction 1: done earlier\n### Plan ###\nu\n"
                                     "### Next ###\nn\n### Argument ###\nnone\n### Status ###\ncontinue",
                  "no_leak": "### Observation ###\nx\n### Status ###\ndone"}.items():
    ids = st.enc(txt)
    kept, n = eng._trim_leak(ids)
    tl[name] = {"cut_tokens": n, "kept_text": st.decode(kept)}
res["trim_leak"] = tl

with open(os.path.join(OUT, "t1_engine_tokens.json"), "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False)[:12000])
