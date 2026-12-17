"""FastAPI server around AbEngine (contract 5.6). Model env (MPY) only.

Sync handlers (FastAPI runs them in its thread pool) and ONE global lock: model requests are
served strictly one at a time; /health never takes the lock. Host 127.0.0.1 only.

  CUDA_VISIBLE_DEVICES=<gpu> PYTHONDONTWRITEBYTECODE=1 MPY -m jev.ab.engine.server --port 8021 \
      --log-dir <run_dir>/engine [--backend recompute|fake] [--alphabet AZ26] [--q1-candidates unlabeled] \
      [--a-max-new-tokens 120] [--a-max-new-tokens-first 120] [--op-max-new-tokens 64] [--warmup on|off]

Normally started through scripts/ab_start_engine.sh (GPU rule, pid file, health wait).

Errors: HTTP 400/404/409/500 with {"detail": {"code": str, "message": str}}.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python jev/ab/engine/server.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.dont_write_bytecode = True

from jev.ab.engine.config import J_ROOT, EngineConfig  # noqa: E402

HOST = "127.0.0.1"


class _Req:
    """Small typed accessor for request bodies (raises EngineError('bad_request'))."""

    def __init__(self, body):
        from jev.ab.engine.engine import EngineError

        if not isinstance(body, dict):
            raise EngineError("bad_request", "request body must be a JSON object")
        self.b = body
        self.E = EngineError

    def get(self, key, types, required=True, default=None, allow_none=False):
        if key not in self.b or (self.b[key] is None and not required):
            if required:
                raise self.E("bad_request", f"missing field {key!r}")
            return default
        v = self.b[key]
        if v is None and allow_none:
            return None
        if isinstance(v, bool) and bool not in (types if isinstance(types, tuple) else (types,)):
            raise self.E("bad_request", f"field {key!r} has the wrong type")
        if not isinstance(v, types):
            raise self.E("bad_request", f"field {key!r} has the wrong type ({type(v).__name__})")
        return v


class EngineServer:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()

    def call(self, fn, *a, **kw):
        """Run fn under the global lock; returns its result. Maps errors to (status, detail)."""
        from jev.ab.engine.engine import EngineError

        t_arrive = time.perf_counter()
        with self.lock:
            self.engine.set_lock_wait(time.perf_counter() - t_arrive)
            try:
                return fn(*a, **kw)
            except EngineError:
                raise
            except RuntimeError as exc:
                if str(exc) == "tokenizer_only":
                    raise EngineError("model_error", "engine was started without a model (tokenizer_only)") from exc
                raise EngineError("model_error", f"{type(exc).__name__}: {exc}") from exc
            except Exception as exc:  # noqa: BLE001
                raise EngineError("model_error", f"{type(exc).__name__}: {exc}") from exc
            finally:
                self.engine.set_lock_wait(None)

    def health(self):
        h = self.engine.health()
        h["busy"] = self.lock.locked()
        return h


def create_app(engine):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import JSONResponse

    from jev.ab.core import prompts as P
    from jev.ab.engine.engine import EngineError

    srv = EngineServer(engine)
    app = FastAPI(title="jev.ab.engine")
    app.state.engine_server = srv

    @app.exception_handler(EngineError)
    def _engine_error(request, exc: EngineError):
        return JSONResponse(status_code=exc.http_status, content={"detail": {"code": exc.code,
                                                                              "message": exc.message}})

    @app.get("/health")
    def health():
        return srv.health()

    @app.post("/v1/ab/sessions")
    def open_session(body: dict = Body(...)):
        r = _Req(body)
        meta = r.get("meta", dict)
        overrides = r.get("overrides", dict, required=False, default=None)

        def f():
            s = engine.open_session(meta, overrides)
            return {"session_id": s.session_id, "trunk_tokens": s.trunk_tokens, "trunk_version": s.trunk_version,
                    "prompt_version": P.PROMPT_VERSION, "config": s.config.to_dict()}
        return srv.call(f)

    @app.post("/v1/ab/sessions/{sid}/a")
    def run_a(sid: str, body: dict = Body(...)):
        r = _Req(body)
        step = r.get("step", int)
        image_path = r.get("image_path", str)
        ev = r.get("extractor_version", str, required=False)
        cands = r.get("candidates", list, required=False)
        kb = r.get("keyboard_visible", bool, required=False)
        note = r.get("note", list, required=False)     # v9: code-written note lines after A's instruction
        goals = r.get("goals", list, required=False)   # v4: sub-goal status lines after the note
        purpose = r.get("purpose", str, required=False)

        def f():
            out = engine.run_a(engine.get_session(sid), step, image_path, extractor_version=ev,
                               candidates=cands, keyboard_visible=bool(kb), note=note, goals=goals, purpose=purpose)
            return dict(out, fields=out["fields"].to_dict())
        return srv.call(f)

    @app.post("/v1/ab/sessions/{sid}/verify")
    def run_verify(sid: str, body: dict = Body(...)):
        # v4: a V question (A/B/C) on the prefix P of the step (trunk, screen, screen elements)
        r = _Req(body)
        step = r.get("step", int)
        image_path = r.get("image_path", str)
        q = r.get("question", str)
        cands = r.get("candidates", list, required=False)
        kb = r.get("keyboard_visible", bool, required=False)
        facts = r.get("facts", list, required=False)
        params = r.get("params", dict, required=False)
        ev = r.get("extractor_version", str, required=False)
        event = r.get("event", str, required=False)
        conditions = r.get("conditions", list, required=False)   # v5 questions only
        return srv.call(lambda: engine.run_verify(engine.get_session(sid), step, image_path, q, candidates=cands,
                                                  keyboard_visible=bool(kb), facts=facts, params=params,
                                                  extractor_version=ev, event=event, conditions=conditions))

    @app.post("/v1/ab/sessions/{sid}/recover")
    def run_recover(sid: str, body: dict = Body(...)):
        # v5 F2: the recovery call on the prefix P of the step (replaces the staged Update when it parses)
        r = _Req(body)
        step = r.get("step", int)
        image_path = r.get("image_path", str)
        mode = r.get("mode", str)
        reason = r.get("reason", str)
        cands = r.get("candidates", list, required=False)
        kb = r.get("keyboard_visible", bool, required=False)
        evidence = r.get("evidence", list, required=False)
        rejected = r.get("rejected", str, required=False)
        failed = r.get("failed", list, required=False)
        plan = r.get("plan", str, required=False)
        last_action = r.get("last_action", str, required=False)
        note = r.get("note", list, required=False)
        ev = r.get("extractor_version", str, required=False)
        return srv.call(lambda: engine.run_recovery(engine.get_session(sid), step, image_path, mode, reason,
                                                    candidates=cands, keyboard_visible=bool(kb), evidence=evidence,
                                                    rejected=rejected, failed=failed, plan=plan,
                                                    last_action=last_action, note=note, extractor_version=ev))

    @app.post("/v1/ab/sessions/{sid}/arg")
    def run_arg(sid: str, body: dict = Body(...)):
        # v9: A's Next is a type action without an Argument -> ask A's turn for only the text to type
        r = _Req(body)
        step = r.get("step", int)
        ev = r.get("extractor_version", str, required=False)
        return srv.call(lambda: engine.run_arg(engine.get_session(sid), step, extractor_version=ev))

    @app.post("/v1/ab/sessions/{sid}/b")
    def run_b(sid: str, body: dict = Body(...)):
        r = _Req(body)
        step = r.get("step", int)
        q = r.get("question", str)
        cands = r.get("candidates", list)
        kb = r.get("keyboard_visible", bool)
        at = r.get("action_type", str, required=False)
        arg = r.get("argument", str, required=False)
        rc = r.get("reverse_check", bool, required=False)
        ol = r.get("option_list", str, required=False)
        ev = r.get("extractor_version", str, required=False)

        def f():
            s = engine.get_session(sid)
            if q == "Q1":
                dec, recs = engine.run_q1(s, step, cands, kb, reverse_check=rc, extractor_version=ev)
            elif q == "Q2":
                if at is None:
                    raise EngineError("bad_request", "Q2 needs action_type")
                dec, recs = engine.run_q2(s, step, cands, kb, at, arg, reverse_check=rc, option_list=ol or "all",
                                          extractor_version=ev)
            else:
                raise EngineError("bad_request", f"question must be Q1 or Q2, got {q!r}")
            return {"decision": dec.to_dict(), "records": recs}
        return srv.call(f)

    @app.post("/v1/ab/sessions/{sid}/operator")
    def run_operator(sid: str, body: dict = Body(...)):
        r = _Req(body)
        step = r.get("step", int)
        image_path = r.get("image_path", str)
        at = r.get("action_type", str)
        ev = r.get("extractor_version", str, required=False)
        return srv.call(lambda: engine.run_operator(engine.get_session(sid), step, image_path, at,
                                                    extractor_version=ev))

    @app.post("/v1/ab/sessions/{sid}/stage")
    def stage(sid: str, body: dict = Body(...)):
        # v5: a code-written Update (replan policy: the planner was skipped at this step)
        r = _Req(body)
        step = r.get("step", int)
        text = r.get("delta_text", str)

        def f():
            n = engine.stage_delta_text(engine.get_session(sid), step, text)
            return {"staged_tokens": n}
        return srv.call(f)

    @app.post("/v1/ab/sessions/{sid}/commit")
    def commit(sid: str, body: dict = Body(...)):
        r = _Req(body)
        step = r.get("step", int)
        desc = r.get("action_desc", str)
        return srv.call(lambda: engine.commit(engine.get_session(sid), step, desc))

    @app.get("/v1/ab/sessions/{sid}/trunk")
    def trunk(sid: str):
        return srv.call(lambda: engine.trunk_info(sid))

    @app.delete("/v1/ab/sessions/{sid}")
    def close(sid: str):
        return srv.call(lambda: engine.close_session(sid))

    _ = HTTPException  # (errors go through the EngineError handler)
    return app


def build_config(args) -> EngineConfig:
    cfg = EngineConfig(
        model_path=args.model_path, qwen_source=args.qwen_source, backend=args.backend, alphabet=args.alphabet,
        q1_candidates=args.q1_candidates, a_max_new_tokens=args.a_max_new_tokens,
        a_max_new_tokens_first=args.a_max_new_tokens_first, op_max_new_tokens=args.op_max_new_tokens,
        image_preproc=args.image_preproc, warmup=args.warmup == "on", log_dir=args.log_dir or None,
        allowed_image_root=args.allowed_image_root, fake_done_step=args.fake_done_step,
        a_trim_leaks=args.a_trim_leaks == "on", a_status_completion=args.a_status_completion == "on",
        a_status_max_new_tokens=args.a_status_max_new_tokens, q2_none=args.q2_none == "on",
        b_context=args.b_context, q2_group_none=args.q2_group_none == "on")
    cfg.validate()
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = EngineConfig()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log-dir", default="", help="engine_calls.jsonl, sessions/, engine_launch.json go here")
    ap.add_argument("--backend", choices=["recompute", "fake", "a_kv"], default=d.backend)
    ap.add_argument("--alphabet", choices=["AZ26", "AZaz09_62"], default=d.alphabet)
    ap.add_argument("--q1-candidates", choices=["unlabeled", "labeled", "none"], default=d.q1_candidates)
    ap.add_argument("--a-max-new-tokens", type=int, default=d.a_max_new_tokens)
    ap.add_argument("--a-max-new-tokens-first", type=int, default=d.a_max_new_tokens_first)
    ap.add_argument("--op-max-new-tokens", type=int, default=d.op_max_new_tokens)
    ap.add_argument("--warmup", choices=["on", "off"], default="on")
    ap.add_argument("--image-preproc", choices=["ma3_client", "raw"], default=d.image_preproc)
    ap.add_argument("--model-path", default=d.model_path)
    ap.add_argument("--qwen-source", default=d.qwen_source)
    ap.add_argument("--allowed-image-root", default=str(J_ROOT))
    ap.add_argument("--fake-done-step", type=int, default=d.fake_done_step, help="fake backend only")
    ap.add_argument("--a-trim-leaks", choices=["on", "off"], default="on" if d.a_trim_leaks else "off",
                    help="cut A output at a copied trunk line (Action k: / Update k:)")
    ap.add_argument("--a-status-completion", choices=["on", "off"], default="on" if d.a_status_completion else "off",
                    help="complete a missing Status line of A with a short forced continuation")
    ap.add_argument("--a-status-max-new-tokens", type=int, default=d.a_status_max_new_tokens)
    ap.add_argument("--q2-none", choices=["on", "off"], default="on" if d.q2_none else "off",
                    help="offer B's Q2 a 'none of the elements above matches' option (v4; session override q2_none)")
    ap.add_argument("--b-context", choices=["trunk", "after_a"], default=d.b_context,
                    help="v8: ask B after the trunk (spec) or right after A's turn, screen included "
                         "(session override b_context)")
    ap.add_argument("--q2-group-none", choices=["on", "off"], default="on" if d.q2_group_none else "off",
                    help="v8: grouped Q2 offers the none option in every group (session override q2_group_none)")
    args = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from jev.ab.engine.engine import AbEngine, describe_engine

    cfg = build_config(args)
    t0 = time.perf_counter()
    eng = AbEngine.load(cfg)
    launch = describe_engine(eng)
    launch["load_and_warmup_s"] = round(time.perf_counter() - t0, 3)
    launch["host"], launch["port"] = HOST, args.port
    eng.log.write_json("engine_launch.json", launch)
    print(f"[INFO] jev.ab.engine backend={eng.backend_name} model={cfg.model_path} "
          f"gpu={eng.gpu_name} log_dir={eng.log.dir} ready in {launch['load_and_warmup_s']}s", flush=True)
    if eng.loader_info.get("model_code_path"):
        print(f"[INFO] model code path: {eng.loader_info['model_code_path']}", flush=True)
    app = create_app(eng)
    import uvicorn

    uvicorn.run(app, host=HOST, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
