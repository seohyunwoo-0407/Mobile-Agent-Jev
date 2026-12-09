"""ENGINE HTTP test (contract 9, ENGINE 2): the server with --backend fake (CPU, no GPU) started by
scripts/ab_start_engine.sh, every endpoint exercised with jev.ab.engine.client under the
AndroidWorld python (APY: stdlib client, no torch), error codes and log schemas checked, then
scripts/ab_stop_engine.sh.

    PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
        jev/ab/tests/engine/test_engine_http.py [--backend fake] [--gpu N]

With `--backend recompute --gpu N` the same round trip runs against the real model (a few calls).
Writes J/checks/ab/engine/http_<backend>.json; run dir J/checks/ab/engine/http_<backend>/.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

from jev.ab.engine.client import EngineClient, EngineClientError  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="fake", choices=["fake", "recompute"])
    ap.add_argument("--gpu", default="")
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args()
    ck = C.Checks()
    run_dir = os.path.join(C.OUT, f"http_{args.backend}")
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    port = args.port or free_port()
    start = [os.path.join(C.J, "scripts", "ab_start_engine.sh"), "--port", str(port), "--run-dir", run_dir,
             "--backend", args.backend, "--wait", "900"]
    if args.gpu:
        start += ["--gpu", args.gpu]
    t0 = time.time()
    p = subprocess.run(start, capture_output=True, text=True)
    print(p.stdout[-3000:], p.stderr[-3000:])
    ck.ok("ab_start_engine.sh started the engine", p.returncode == 0, f"{time.time() - t0:.1f}s")
    if p.returncode != 0:
        return 1
    out = {"start_stdout": p.stdout[-4000:]}
    sid = None
    try:
        c = EngineClient(f"http://127.0.0.1:{port}", timeout=600)
        h = c.health()
        ck.ok("health", h["status"] == "ok" and h["server"] == "jev.ab.engine" and h["backend"] == args.backend
              and h["prompt_version"] == "ab-prompts-v8" and h["extractor_version_expected"] == "r4f-v2", h)
        out["health"] = h
        meta = {"run": "http_test", "task": "MarkorCreateNote", "instance": 0, "attempt": 0,
                "episode_dir": "MarkorCreateNote_0", "goal": C.MARKOR_GOAL}
        o = c.open_session(meta, {"reverse_check": True})
        sid = o["session_id"]
        ck.ok("open session", o["trunk_version"] == 0 and o["config"]["reverse_check"] is True
              and o["trunk_tokens"] > 800, o)
        # candidates: precomputed by the MPY side would need CORE extract; CORE is stdlib-only, so run it here
        forest = C.load_forests({"crawl_MarkorCreateNote_01"})["crawl_MarkorCreateNote_01"]
        sc, cands = C.screen_candidates(forest)
        img = C.screen("crawl_MarkorCreateNote_01")
        a = c.a(sid, 0, img)
        ck.ok("A", a["finish_reason"] in ("stop", "length") and isinstance(a["fields"], dict)
              and a["record"]["vision_tokens"] == 2550 and a["record"]["agent"] == "A", a["fields"])
        out["a"] = {k: a[k] for k in ("text", "fields", "output_tokens", "finish_reason", "delta_tokens")}
        out["a_timing"] = {k: a["record"][k] for k in ("prefill_s", "decode_s", "total_s", "preprocess_s")}
        q1 = c.b(sid, 0, "Q1", cands, sc.keyboard_visible, extractor_version="r4f-v2")
        d = q1["decision"]
        ck.ok("B Q1 (+ reversed via the session override)", d["question"] == "Q1" and len(d["probs"]) == 12
              and len(q1["records"]) == 2 and d["reversed"]["call_id"] == q1["records"][1]["call_id"]
              and q1["records"][0]["extractor_version"] == "r4f-v2", {k: d[k] for k in ("choice_index", "confidence",
                                                                                         "label_mass", "reversed")})
        q2 = c.b(sid, 0, "Q2", cands, sc.keyboard_visible, action_type="click", reverse_check=False,
                 option_list="all", extractor_version="r4f-v2")
        d2 = q2["decision"]
        ck.ok("B Q2", d2["n_options"] == len(cands) and d2["option_uids"] == [x["uid"] for x in cands]
              and len(q2["records"]) == 1 and d2["reversed"] is None, {k: d2[k] for k in ("choice_index",
                                                                                          "confidence")})
        q2g = c.b(sid, 0, "Q2", C.synthetic_candidates(40), False, action_type="long_press")
        ck.ok("B Q2 grouped (40 -> 20+20 + play-off)", q2g["decision"]["grouped"]
              and [g["size"] for g in q2g["decision"]["groups"]] == [20, 20] and len(q2g["records"]) == 3)
        op = c.operator(sid, 0, img, "click")
        ck.ok("operator", "parsed" in op and set(op["parsed"]) == {"ok", "x_1000", "y_1000", "error"}, op["parsed"])
        cm = c.commit(sid, 0, 'click "Create a new file or folder" (Icon button)')
        ck.ok("commit", cm["trunk_version"] == 1 and cm["committed_tokens"] > 0
              and cm["trunk_tokens"] == o["trunk_tokens"] + cm["committed_tokens"], cm)
        tr = c.trunk(sid)
        ck.ok("trunk", [s["kind"] for s in tr["segments"]] == ["system", "task", "update_head", "delta",
                                                               "update_tail", "action"]
              and tr["segments"][-1]["text"].startswith("Action 1: click"), [s["kind"] for s in tr["segments"]])
        # error codes
        errs = {}

        def expect(name, fn, status, code):
            try:
                fn()
                ck.ok(f"error {name}", False, "no error")
            except EngineClientError as e:
                errs[name] = [e.status, e.code]
                ck.ok(f"error {name} -> {status} {code}", e.status == status and e.code == code, [e.status, e.code])
        expect("unknown session", lambda: c.a("sdeadbeef0000", 0, img), 404, "unknown_session")
        expect("a with wrong step", lambda: c.a(sid, 5, img), 409, "bad_step_order")
        expect("b without pending", lambda: c.b(sid, 1, "Q1", cands, False), 409, "no_pending_delta")
        expect("commit without pending", lambda: c.commit(sid, 1, "x"), 409, "no_pending_delta")
        expect("relative image path", lambda: c.a(sid, 1, "screen.png"), 400, "path_not_allowed")
        expect("image outside J", lambda: c.a(sid, 1, "/etc/hostname"), 400, "path_not_allowed")
        expect("missing image", lambda: c.a(sid, 1, os.path.join(C.J, "nope.png")), 400, "image_not_found")
        expect("bad question", lambda: c._request("POST", f"/v1/ab/sessions/{sid}/b",
                                                  {"step": 1, "question": "Q3", "candidates": [],
                                                   "keyboard_visible": False}), 400, "bad_request")
        expect("missing field", lambda: c._request("POST", f"/v1/ab/sessions/{sid}/commit", {"step": 1}),
               400, "bad_request")
        expect("meta without goal", lambda: c.open_session({"run": "x"}), 400, "bad_request")
        # second step, then close with a pending delta
        a1 = c.a(sid, 1, img)
        ck.ok("A step 1 after commit", a1["record"]["trunk_version"] == 1 and a1["record"]["step"] == 1)
        cl = c.close(sid)
        ck.ok("close", cl["closed"] is True and cl["n_calls"] >= 8, cl)
        expect("closed session", lambda: c.trunk(sid), 404, "unknown_session")
        out["errors"] = errs
        h2 = c.health()
        out["health_after"] = h2
    finally:
        sp = subprocess.run([os.path.join(C.J, "scripts", "ab_stop_engine.sh"), run_dir], capture_output=True,
                            text=True)
        print(sp.stdout, sp.stderr)
        ck.ok("ab_stop_engine.sh stopped the engine (and released the GPU if any)", sp.returncode == 0,
              sp.stdout.strip().splitlines()[-1:] if sp.stdout else sp.stderr)
        out["stop_stdout"] = sp.stdout
    # log schemas
    eng_dir = os.path.join(run_dir, "engine")
    calls = [json.loads(l) for l in open(os.path.join(eng_dir, "engine_calls.jsonl"), encoding="utf-8")]
    keys = {"format", "call_id", "seq", "session_id", "agent", "question", "stage", "order", "prompt_tokens",
            "vision_tokens", "text_tokens", "trunk_tokens", "shared_tokens", "branch_segments", "prompt_sha256",
            "prefill_s", "decode_s", "readout_s", "total_s", "lock_wait_s", "a", "b", "op", "kv", "error", "warmup"}
    ck.ok("engine_calls.jsonl lines carry the contract keys", all(keys <= set(r) for r in calls),
          f"{len(calls)} lines ({sum(r['warmup'] for r in calls)} warm-up)")
    evs = [json.loads(l)["event"] for l in open(os.path.join(eng_dir, "sessions", f"{sid}.jsonl"), encoding="utf-8")]
    ck.ok("session log events", evs[0] == "open" and evs[-1] == "close" and "commit" in evs and "unstage" in evs,
          evs)
    ck.ok("engine_launch.json written", os.path.isfile(os.path.join(eng_dir, "engine_launch.json")))
    out["calls"] = [{k: r.get(k) for k in ("call_id", "warmup", "agent", "question", "stage", "order", "step",
                                           "prompt_tokens", "vision_tokens", "output_tokens", "prefill_s",
                                           "decode_s", "total_s")} for r in calls]
    out["checks"] = ck.summary()
    print("wrote", C.write_json(f"http_{args.backend}.json", out))
    print(f"{len(ck.rows) - ck.n_fail}/{len(ck.rows)} checks passed")
    return 1 if ck.n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
