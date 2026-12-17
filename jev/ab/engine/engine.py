"""AbEngine: the in-process API of the A->B engine (contract ab-contract-v4, 5.5). Used by S1, wrapped by server.py.

One engine holds the model (or a fake / tokenizer-only stand-in), the sessions (trunk +
staged delta per episode) and the call log. It builds every prompt from token-id segments
(segments.py), runs it through a Backend (backend_recompute.py in S2) and writes one
`jev.ab.call.v1` record per model call (calllog.py).

Not thread-safe: the HTTP server serialises requests with one global lock.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid

from jev.ab.core import prompts as P
from jev.ab.core.actions import Q1_NAMES
from jev.ab.core.labels import ALPHABETS, labels_for, plan_groups
from jev.ab.core.parse_a import header_of, parse_a
from jev.ab.core.types import AFields, BDecision
from jev.ab.engine.backend_base import KVStats
from jev.ab.engine.calllog import CALL_FORMAT, CallLog, now_iso
from jev.ab.engine.config import EngineConfig, SessionConfig, session_config
from jev.ab.engine.imageproc import EXPECTED_PADS_1080x2400, check_image_path, preprocess, preprocess_path
from jev.ab.core.recovery import parse_recovery
from jev.ab.engine.segments import (Q1_LETTERS_LOWER, Q1_LETTERS_UPPER, Branch, Segment, SegTokenizer, a_turn_segments,
                                    action_segment, build_a, build_b, build_op, build_r, build_v, initial_trunk,
                                    pending_segments,
                                    prompt_sha256, seg_len)
from jev.ab.engine.session import Session, new_session_id

Q2_ACTION_TYPES = ("click", "long_press", "type", "open_app", "scroll", "subgoal",
                   "none_cause")   # v8: open_app = the app question; v5: none_cause (why Q2 chose none)
# v9: scroll = the scroll-direction question after B's none (options: the directions the screen can scroll)
NO_NONE_Q2_TYPES = ("open_app", "scroll", "subgoal", "none_cause")
V_QUESTIONS = tuple(P.V_QUESTIONS)     # v4 verification questions
ARG_MAX_NEW_TOKENS = 48
OP_ACTION_TYPES = ("click", "long_press", "type")
OPTION_LISTS = ("all", "editable")
WARMUP_A_MAX_NEW_TOKENS = 16
# Forced Status header for the A status completion (integration repair, config a_status_completion).
# Same line format as the A instruction's own "### Status ###" line.
STATUS_HEAD_TEXT = "\n### Status ###\n"


def _extractor_version_expected() -> str:
    try:
        from jev.ab.core.candidates import EXTRACTOR_VERSION
        return EXTRACTOR_VERSION
    except Exception:  # noqa: BLE001  (CORE candidates may pull optional deps)
        return "r4f-v2"


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _field_absent(fields: AFields, name: str) -> bool:
    """The field has no header in the output (argument / status: their raw values)."""
    v = {"argument": fields.argument_raw, "status": fields.status_raw}.get(name, getattr(fields, name, None))
    return v is None


class EngineError(Exception):
    """code in: bad_request, unknown_session, bad_step_order, no_pending_delta, image_not_found,
    path_not_allowed, model_error (contract 5.6)."""

    HTTP_STATUS = {"bad_request": 400, "unknown_session": 404, "bad_step_order": 409, "no_pending_delta": 409,
                   "image_not_found": 400, "path_not_allowed": 400, "model_error": 500}

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    @property
    def http_status(self) -> int:
        return self.HTTP_STATUS.get(self.code, 500)


# ------------------------------------------------------------------------------------------
# operator output parsing
# ------------------------------------------------------------------------------------------
def parse_operator_output(text: str) -> dict:
    """First JSON object with "coordinate": [x, y] (0-1000), else the first two integers."""
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            obj = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            continue
        c = obj.get("coordinate") if isinstance(obj, dict) else None
        if isinstance(c, (list, tuple)) and len(c) >= 2 and all(isinstance(v, (int, float)) for v in c[:2]):
            return {"ok": True, "x_1000": int(round(c[0])), "y_1000": int(round(c[1])), "error": None,
                    "source": "json"}
    nums = re.findall(r"-?\d+(?:\.\d+)?", text or "")
    if len(nums) >= 2:
        return {"ok": True, "x_1000": int(round(float(nums[0]))), "y_1000": int(round(float(nums[1]))),
                "error": None, "source": "integers"}
    return {"ok": False, "x_1000": None, "y_1000": None, "error": "no coordinate found", "source": None}


class AbEngine:
    # ------------------------------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------------------------------
    def __init__(self, cfg: EngineConfig, processor, st: SegTokenizer, backend, *, model=None,
                 loader_info: dict | None = None, tokenizer_only: bool = False):
        cfg.validate()
        self.cfg = cfg
        self.processor = processor
        self.st = st
        self.backend = backend
        self.model = model
        self.loader_info = loader_info or {}
        self.is_tokenizer_only = tokenizer_only
        self.log = CallLog(cfg.log_dir)
        self.sessions: dict[str, Session] = {}
        self.calls_served = 0
        self.warmup_calls = 0
        self._warmup_active = False
        self._lock_wait_s: float | None = None
        self.label_ids = {cfg.alphabet: st.validate_alphabet(cfg.alphabet)}
        self.q1_ids = {Q1_LETTERS_UPPER: st.validate_letters(Q1_LETTERS_UPPER, expected=list(range(32, 44))),
                       Q1_LETTERS_LOWER: st.validate_letters(Q1_LETTERS_LOWER, expected=list(range(64, 76)))}
        if len(Q1_NAMES) != len(Q1_LETTERS_UPPER):
            raise AssertionError(f"{len(Q1_NAMES)} Q1 names but {len(Q1_LETTERS_UPPER)} Q1 letters")
        self.gpu_name = self.loader_info.get("gpu_name")
        self.cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.extractor_version_expected = _extractor_version_expected()

    @classmethod
    def load(cls, cfg: EngineConfig) -> "AbEngine":
        cfg.validate()
        if cfg.backend == "trunk_kv":
            raise NotImplementedError("backend 'trunk_kv' is S3 work (contract 5.8)")
        if cfg.backend == "fake":
            return cls.tokenizer_only(cfg)
        from jev.engine.loader import load_model_and_processor
        from jev.ab.engine.backend_recompute import AKVBackend, RecomputeBackend

        model, processor, info = load_model_and_processor(cfg.model_path, cfg.qwen_source)
        st = SegTokenizer(processor.tokenizer, model.generation_config.eos_token_id)
        backend = (AKVBackend if cfg.backend == "a_kv" else RecomputeBackend)(model, st)
        eng = cls(cfg, processor, st, backend, model=model, loader_info=info)
        if cfg.warmup:
            eng.warmup()
        return eng

    @classmethod
    def tokenizer_only(cls, cfg: EngineConfig) -> "AbEngine":
        """Processor on CPU, no weights. backend='fake' -> FakeBackend; otherwise model calls raise
        RuntimeError('tokenizer_only')."""
        cfg.validate()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from jev.engine.loader import apply_qwen3_vl_override

        apply_qwen3_vl_override(cfg.qwen_source)
        from transformers import AutoProcessor, GenerationConfig

        processor = AutoProcessor.from_pretrained(cfg.model_path, local_files_only=True)
        try:
            eos = GenerationConfig.from_pretrained(cfg.model_path, local_files_only=True).eos_token_id
        except Exception:  # noqa: BLE001
            eos = None
        st = SegTokenizer(processor.tokenizer, eos)
        info = {"model_path": cfg.model_path, "tokenizer_only": True, "gpu_name": None}
        if cfg.backend == "fake":
            from jev.ab.engine.backend_fake import FakeBackend

            eng = cls(cfg, processor, st, FakeBackend(st, cfg.fake_done_step), loader_info=info)
            if cfg.warmup:
                eng.warmup()
            return eng
        return cls(cfg, processor, st, None, loader_info=info, tokenizer_only=True)

    @property
    def backend_name(self) -> str:
        return self.backend.name if self.backend is not None else "none"

    # ------------------------------------------------------------------------------------------
    # small helpers
    # ------------------------------------------------------------------------------------------
    def set_lock_wait(self, seconds: float | None) -> None:
        """Server hook: the lock wait of the current request goes into its first call record."""
        self._lock_wait_s = seconds

    def _take_lock_wait(self) -> float:
        v = self._lock_wait_s
        self._lock_wait_s = None
        return 0.0 if v is None else float(v)

    def _model_ready(self):
        if self.backend is None:
            raise RuntimeError("tokenizer_only")

    def _alphabet_ids(self, name: str) -> list[int]:
        if name not in self.label_ids:
            self.label_ids[name] = self.st.validate_alphabet(name)
        return self.label_ids[name]

    @staticmethod
    def _check_next_step(sess: Session, step) -> int:
        if not isinstance(step, int) or isinstance(step, bool):
            raise EngineError("bad_request", f"step must be an int, got {step!r}")
        if step != sess.last_committed_step + 1:
            raise EngineError("bad_step_order",
                              f"step {step} but the last committed step is {sess.last_committed_step} "
                              f"(expected {sess.last_committed_step + 1})")
        return step

    @staticmethod
    def _check_pending(sess: Session, step) -> int:
        if not isinstance(step, int) or isinstance(step, bool):
            raise EngineError("bad_request", f"step must be an int, got {step!r}")
        if sess.pending is None:
            raise EngineError("no_pending_delta",
                              f"no staged delta (run A or stage a delta for step {step} first)")
        if sess.pending_step != step:
            raise EngineError("bad_step_order", f"step {step} but the staged delta is for step {sess.pending_step}")
        return step

    def _check_path(self, image_path) -> str:
        try:
            return str(check_image_path(image_path, self.cfg.allowed_image_root))
        except ValueError as exc:
            code, _, msg = str(exc).partition(": ")
            raise EngineError(code if code in ("path_not_allowed", "image_not_found") else "bad_request", msg) from exc

    def _image(self, image_path):
        path = self._check_path(image_path)
        try:
            return preprocess_path(self.processor, path, self.cfg.image_preproc)
        except Exception as exc:  # noqa: BLE001
            raise EngineError("bad_request", f"cannot read image {path}: {type(exc).__name__}: {exc}") from exc

    @staticmethod
    def _norm_candidates(candidates) -> tuple[list[str | None], list[str]]:
        if not isinstance(candidates, list):
            raise EngineError("bad_request", "candidates must be a list of {uid, body}")
        uids, bodies = [], []
        for c in candidates:
            if not isinstance(c, dict) or not isinstance(c.get("body"), str):
                raise EngineError("bad_request", "each candidate needs a string 'body'")
            uid = c.get("uid")
            if uid is not None and not isinstance(uid, str):
                raise EngineError("bad_request", "candidate 'uid' must be a string")
            uids.append(uid)
            bodies.append(c["body"])
        return uids, bodies

    # ------------------------------------------------------------------------------------------
    # sessions
    # ------------------------------------------------------------------------------------------
    def health(self) -> dict:
        return {
            "status": "ok", "server": "jev.ab.engine", "backend": self.backend_name, "model": self.cfg.model_path,
            "prompt_version": P.PROMPT_VERSION, "extractor_version_expected": self.extractor_version_expected,
            "alphabet": self.cfg.alphabet, "q1_candidates": self.cfg.q1_candidates,
            "gpu_name": self.gpu_name or "", "cuda_visible_devices": self.cuda_visible_devices or "",
            "busy": False, "n_sessions": len(self.sessions), "calls_served": self.calls_served,
            "log_dir": str(self.log.dir) if self.log.dir else "", "pid": os.getpid(),
            "a_repair": {"a_trim_leaks": bool(self.cfg.a_trim_leaks),
                         "a_status_completion": bool(self.cfg.a_status_completion),
                         "a_status_max_new_tokens": int(self.cfg.a_status_max_new_tokens)},
            "q2_none": bool(self.cfg.q2_none),
            "a_max_new_tokens": int(self.cfg.a_max_new_tokens),
            "a_max_new_tokens_first": int(self.cfg.a_max_new_tokens_first),
            "max_sessions": int(self.cfg.max_sessions), "session_idle_ttl_s": float(self.cfg.session_idle_ttl_s),
        }

    def open_session(self, meta: dict, overrides: dict | None = None) -> Session:
        if not isinstance(meta, dict):
            raise EngineError("bad_request", "meta must be an object")
        goal = meta.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            raise EngineError("bad_request", "meta.goal must be a non-empty string")
        if overrides is not None and not isinstance(overrides, dict):
            raise EngineError("bad_request", "overrides must be an object")
        try:
            sc = session_config(self.cfg, overrides)
            label_ids = self._alphabet_ids(sc.alphabet)
        except ValueError as exc:
            raise EngineError("bad_request", str(exc)) from exc
        self._evict_sessions()
        sess = Session(session_id=new_session_id(), meta=dict(meta), config=sc,
                       trunk=initial_trunk(self.st, goal, sc.b_context, sc.swipe_names), label_ids=label_ids)
        self.sessions[sess.session_id] = sess
        self.log.session_event(sess.session_id, "open", meta=sess.meta, config=sc.to_dict(),
                               prompt_version=P.PROMPT_VERSION, backend=self.backend_name,
                               segments=[s.log_dict() for s in sess.trunk], trunk_tokens=sess.trunk_tokens,
                               warmup=self._warmup_active)
        return sess

    def get_session(self, session_id: str) -> Session:
        sess = self.sessions.get(session_id)
        if sess is None:
            raise EngineError("unknown_session", f"no open session {session_id!r}")
        sess.last_used = time.time()
        return sess

    def _evict_sessions(self) -> list[str]:
        """Closes sessions a killed client left open (idle > session_idle_ttl_s), then the least
        recently used ones so that a new session fits under max_sessions."""
        now = time.time()
        out = []
        for sid, sess in list(self.sessions.items()):
            if now - sess.last_used > float(self.cfg.session_idle_ttl_s):
                self.close_session(sid, reason="evicted_idle")
                out.append(sid)
        while len(self.sessions) >= int(self.cfg.max_sessions):
            sid = min(self.sessions, key=lambda k: self.sessions[k].last_used)
            self.close_session(sid, reason="evicted_lru")
            out.append(sid)
        if out:
            print(f"[engine] evicted {len(out)} open session(s): {out}", flush=True)
        return out

    def _unstage(self, sess: Session, reason: str) -> KVStats | None:
        if sess.pending is None:
            return None
        th = time.perf_counter()
        kvs = self.backend.on_unstage(sess, sess.pending) if self.backend is not None else KVStats()
        hook_s = _r(time.perf_counter() - th)
        self.log.session_event(sess.session_id, "unstage", step=sess.pending_step, reason=reason,
                               segments=[{"kind": s.kind, "step": s.step, "n_tokens": len(s.ids)}
                                         for s in sess.pending],
                               discarded_tokens=seg_len(sess.pending), kv=kvs.to_dict(), hook_s=hook_s)
        sess.pending = None
        sess.pending_step = None
        sess.pending_image = None
        sess.pending_a_cands = None
        sess.pending_a_note = None
        sess.pending_a_goals = None
        return kvs

    def _stage(self, sess: Session, step: int, delta_ids: list[int], source: str, call_id: str | None = None,
               delta_text: str | None = None) -> list:
        if sess.pending is not None:
            self._unstage(sess, "replaced")
        pending = pending_segments(self.st, step, delta_ids, delta_text)
        sess.pending = pending
        sess.pending_step = step
        sess.pending_image = None      # run_a sets it after staging (v8)
        sess.pending_a_cands = None
        sess.pending_a_note = None
        sess.pending_a_goals = None
        sess.last_used = time.time()
        th = time.perf_counter()
        kvs = self.backend.on_stage(sess, pending) if self.backend is not None else KVStats()
        hook_s = _r(time.perf_counter() - th)
        self.log.session_event(sess.session_id, "stage", step=step, source=source, call_id=call_id,
                               segments=[s.log_dict() for s in pending], staged_tokens=seg_len(pending),
                               trunk_tokens=sess.trunk_tokens, trunk_version=sess.trunk_version, kv=kvs.to_dict(),
                               hook_s=hook_s)
        return pending

    def close_session(self, session_id: str, reason: str = "client") -> dict:
        sess = self.get_session(session_id)
        if sess.pending is not None:
            self._unstage(sess, "close")
        if self.backend is not None:
            self.backend.on_close(sess)
        self.log.session_event(sess.session_id, "close", n_calls=sess.n_calls, trunk_tokens=sess.trunk_tokens,
                               trunk_version=sess.trunk_version, reason=reason)
        del self.sessions[session_id]
        return {"closed": True, "n_calls": sess.n_calls, "trunk_tokens": sess.trunk_tokens}

    def trunk_info(self, session_id: str) -> dict:
        sess = self.get_session(session_id)
        return {"trunk_tokens": sess.trunk_tokens, "trunk_version": sess.trunk_version,
                "segments": [{"kind": s.kind, "step": s.step, "n_tokens": len(s.ids), "text": s.text}
                             for s in sess.trunk]}

    def stage_delta_text(self, sess: Session, step: int, text: str) -> int:
        self._check_next_step(sess, step)
        if not isinstance(text, str):
            raise EngineError("bad_request", "delta text must be a string")
        text = P.escape_specials(text)
        ids = self.st.enc(text)
        self._stage(sess, step, ids, "text", delta_text=text)
        return len(ids)

    def commit(self, sess: Session, step: int, action_desc: str) -> dict:
        if not isinstance(action_desc, str):
            raise EngineError("bad_request", "action_desc must be a string")
        self._check_pending(sess, step)
        seg = action_segment(self.st, step, action_desc)
        appended = list(sess.pending) + [seg]
        sess.trunk.extend(appended)
        sess.trunk_version += 1
        sess.last_committed_step = step
        sess.pending = None
        sess.pending_step = None
        sess.pending_image = None
        sess.pending_a_cands = None
        sess.pending_a_note = None
        sess.pending_a_goals = None
        sess.last_used = time.time()
        th = time.perf_counter()
        kvs = self.backend.on_commit(sess, appended) if self.backend is not None else KVStats()
        hook_s = _r(time.perf_counter() - th)
        n = seg_len(appended)
        self.log.session_event(sess.session_id, "commit", step=step, segments=[s.log_dict() for s in appended],
                               committed_tokens=n, trunk_tokens_after=sess.trunk_tokens,
                               trunk_version=sess.trunk_version, kv=kvs.to_dict(), hook_s=hook_s)
        return {"trunk_tokens": sess.trunk_tokens, "trunk_version": sess.trunk_version, "committed_tokens": n}

    # ------------------------------------------------------------------------------------------
    # branch builders (no model call)
    # ------------------------------------------------------------------------------------------
    def _a_cands_text(self, sess: Session, candidates, keyboard_visible) -> str | None:
        """v8 a_cands: the bulleted screen-element text A sees, or None (option off or no list sent)."""
        if not sess.config.a_cands or candidates is None:
            return None
        _uids, bodies = self._norm_candidates(candidates)
        return P.cands_segment_text(bodies, bool(keyboard_visible))

    @staticmethod
    def _a_note_text(note) -> str | None:
        """v9: the note segment text for A (a list of lines from the orchestrator), or None."""
        if note is None:
            return None
        if isinstance(note, str):
            note = [note]
        if not isinstance(note, (list, tuple)) or not all(isinstance(x, str) for x in note):
            raise EngineError("bad_request", "note must be a list of strings")
        lines = [x for x in note if x.strip()]
        return P.a_note_segment_text(lines) if lines else None

    @staticmethod
    def _a_goals_text(goals) -> str | None:
        """v4: the sub-goal status block for A (a list of lines from the orchestrator), or None."""
        if goals is None:
            return None
        if not isinstance(goals, (list, tuple)) or not all(isinstance(x, str) for x in goals):
            raise EngineError("bad_request", "goals must be a list of strings")
        lines = [x for x in goals if x.strip()]
        return P.a_goals_segment_text(lines) if lines else None

    def build_a_branch(self, sess: Session, step: int, image_path, candidates=None, keyboard_visible=False,
                       note=None, goals=None) -> Branch:
        self._check_next_step(sess, step)
        return build_a(self.st, sess.trunk, step, self._image(image_path), a_format=sess.config.a_format,
                       a_cands=self._a_cands_text(sess, candidates, keyboard_visible),
                       guard=sess.config.infeasible_guard, note_rule=sess.config.a_note,
                       a_note=self._a_note_text(note), a_goals=self._a_goals_text(goals))

    def build_v_branch(self, sess: Session, step: int, image_path, question: str, candidates=None,
                       keyboard_visible=False, facts=None, **kw) -> Branch:
        """v4 V branch on the prefix P of this step (same trunk, screen and screen-element text as A's branch)."""
        if sess.last_committed_step + 1 != step:
            raise EngineError("bad_step_order", f"V at step {step} but the next step is {sess.last_committed_step + 1}")
        if question not in V_QUESTIONS:
            raise EngineError("bad_request", f"question must be one of {V_QUESTIONS}")
        if facts is not None and (not isinstance(facts, (list, tuple)) or not all(isinstance(x, str) for x in facts)):
            raise EngineError("bad_request", "facts must be a list of strings")
        a_cands = self._a_cands_text(sess, candidates, keyboard_visible)
        conditions = kw.pop("conditions", None)
        if conditions is not None and (not isinstance(conditions, (list, tuple))
                                       or not all(isinstance(x, str) for x in conditions)):
            raise EngineError("bad_request", "conditions must be a list of strings")
        try:
            if question in P.V5_QUESTION_NAMES:     # v5: evidence sections (CPU facts, request conditions)
                text = P.v5_instruction_text(question, cands=a_cands is not None, facts=facts,
                                             conditions=conditions)
            else:
                text = P.v_instruction_text(question, cands=a_cands is not None, facts=facts, **kw)
        except (KeyError, IndexError, ValueError) as exc:
            raise EngineError("bad_request", f"V question {question!r}: {exc}") from exc
        return build_v(self.st, sess.trunk, step, self._image(image_path), text, self._v_ids(), a_cands=a_cands)

    def _v_ids(self) -> list[int]:
        if not hasattr(self, "_v_label_ids"):
            self._v_label_ids = self.st.validate_letters(P.V_LETTERS)
        return list(self._v_label_ids)

    def build_op_branch(self, sess: Session, step: int, image_path, action_type: str) -> Branch:
        self._check_pending(sess, step)
        if action_type not in OP_ACTION_TYPES:
            raise EngineError("bad_request", f"action_type must be one of {OP_ACTION_TYPES}")
        ctx = self._b_context_kw(sess, step)
        if ctx:      # v8 cascade: right after A's turn, on A's screen (image_path is the same screen)
            return build_op(self.st, sess.trunk, sess.pending, step, ctx["image"], action_type, a_turn=ctx["a_turn"])
        return build_op(self.st, sess.trunk, sess.pending, step, self._image(image_path), action_type)

    def _q1_mode(self, sess: Session, n: int) -> str:
        mode = sess.config.q1_candidates
        if mode == "labeled" and not (sess.config.alphabet == "AZ26" and n <= 26):
            return "unlabeled"
        return mode

    def build_b_branch(self, sess: Session, step: int, question: str, bodies: list[str], keyboard_visible: bool, *,
                       action_type: str | None = None, argument: str | None = None, labels: list[str] | None = None,
                       part: str | None = None, reverse: bool = False, none: bool = False) -> Branch:
        """Q1: the session's q1_candidates mode (labels, if given, force the labeled list).
        Q2: `labels` default to the session alphabet's first n labels; `none` (v4) adds the option
        "none of the elements above matches" with the next label of the alphabet, as the last option
        (run_q2 decides when: single pass and play-off, never inside a group)."""
        self._check_pending(sess, step)
        bodies = list(bodies or [])
        ctx = self._b_context_kw(sess, step)
        try:
            if question == "Q1":
                eff = "labeled" if labels is not None else self._q1_mode(sess, len(bodies))
                if ctx and sess.pending_a_cands is not None and labels is None:
                    eff = "none"      # v8 a_cands: the list already stands in A's part of B's context
                letters = Q1_LETTERS_LOWER if eff == "labeled" else Q1_LETTERS_UPPER
                cl = labels if labels is not None else (labels_for(len(bodies), "AZ26") if eff == "labeled" else None)
                return build_b(self.st, sess.trunk, sess.pending, step, "Q1", bodies, keyboard_visible, labels=cl,
                               option_letters=list(letters), q1_mode=eff, q1_letters=letters, reverse_q1=reverse,
                               meta={"q1_candidates_effective": eff}, swipe_names=sess.config.swipe_names, **ctx)
            if question == "Q2":
                if action_type not in Q2_ACTION_TYPES:
                    raise ValueError(f"action_type must be one of {Q2_ACTION_TYPES}")
                if reverse:
                    bodies = bodies[::-1]
                n = len(bodies)
                lab = list(labels) if labels is not None else labels_for(n, sess.config.alphabet)
                none_label = labels_for(n + 1, sess.config.alphabet)[n] if none else None
                return build_b(self.st, sess.trunk, sess.pending, step, "Q2", bodies, keyboard_visible, labels=lab,
                               option_letters=lab + ([none_label] if none else []), action_type=action_type,
                               argument=argument, part=part, none_label=none_label, **ctx)
            raise ValueError(f"question must be Q1 or Q2, got {question!r}")
        except ValueError as exc:
            raise EngineError("bad_request", str(exc)) from exc

    def _b_context_kw(self, sess: Session, step: int) -> dict:
        """v8: build_b keywords for the session's b_context. 'after_a' needs A's screen of this step; a delta
        staged as text (no A call, replan policy 'rules') falls back to the trunk layout."""
        if sess.config.b_context != "after_a" or sess.pending_image is None:
            return {}
        delta = next(s for s in sess.pending if s.kind == "delta")
        img = sess.pending_image
        return {"a_turn": a_turn_segments(self.st, step, img.n_pad, delta, sess.config.a_format,
                                          sess.pending_a_cands, sess.config.infeasible_guard,
                                          note_rule=sess.config.a_note, a_note=sess.pending_a_note,
                                          a_goals=sess.pending_a_goals), "image": img}

    # ------------------------------------------------------------------------------------------
    # call records
    # ------------------------------------------------------------------------------------------
    def _record(self, sess: Session, br: Branch, *, agent: str, question=None, stage=None, group_index=None,
                order="given", extractor_version=None) -> dict:
        seq = self.log.next_seq()
        ids = br.ids
        vision = br.n_vision
        m = sess.meta
        sess.last_used = time.time()
        return {
            "format": CALL_FORMAT, "call_id": f"{seq:06d}-{uuid.uuid4().hex[:8]}", "seq": seq,
            "time": now_iso(), "time_unix": round(time.time(), 3), "warmup": bool(self._warmup_active),
            "session_id": sess.session_id, "run": m.get("run"), "task": m.get("task"), "instance": m.get("instance"),
            "attempt": m.get("attempt"), "episode_dir": m.get("episode_dir"), "step": br.step,
            "agent": agent, "branch": agent, "question": question, "stage": stage, "group_index": group_index,
            "order": order, "backend": self.backend_name, "prompt_version": P.PROMPT_VERSION,
            "extractor_version": extractor_version,
            "trunk_version": sess.trunk_version, "trunk_tokens": br.trunk_len, "shared_tokens": br.shared_len,
            "prompt_tokens": len(ids), "vision_tokens": vision, "text_tokens": len(ids) - vision,
            "branch_text_tokens": len(ids) - br.trunk_len - vision,
            "computed_text_tokens": len(ids) - vision, "computed_vision_tokens": vision,
            "branch_segments": [s.log_dict(with_text=False) for s in br.branch_segments],
            "prompt_sha256": prompt_sha256(ids),
            "output_tokens": 0, "output_token_ids": None, "output_text": None, "finish_reason": None,
            "lock_wait_s": _r(self._take_lock_wait()), "preprocess_s": None, "prefill_s": None, "decode_s": None,
            "readout_s": None, "total_s": None,
            "image": None, "a": None, "b": None, "op": None,
            "kv": KVStats().to_dict(),
            "gpu_name": self.gpu_name, "cuda_visible_devices": self.cuda_visible_devices, "error": None,
            "warnings": [],
        }

    def _finish(self, sess: Session, rec: dict) -> None:
        if not rec["warnings"]:
            rec.pop("warnings")
        self.log.write_call(rec)
        sess.n_calls += 1
        if rec["warmup"]:
            self.warmup_calls += 1
        else:
            self.calls_served += 1

    def _fail(self, sess: Session, rec: dict, exc: Exception, t0: float) -> EngineError:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        rec["total_s"] = _r(time.perf_counter() - t0)
        self._finish(sess, rec)
        print(f"[engine] call {rec['call_id']} ERROR {rec['error']}", flush=True)
        return EngineError("model_error", rec["error"])

    @staticmethod
    def _image_log(img) -> dict:
        i = img.info
        return {"path": i.get("path"), "sha256": i.get("sha256"), "received_size": i.get("received_size"),
                "resized_size": i.get("resized_size"), "processed_size": i.get("processed_size"),
                "grid_thw": i.get("grid_thw")}

    # ------------------------------------------------------------------------------------------
    # A
    # ------------------------------------------------------------------------------------------
    def run_a(self, sess: Session, step: int, image_path, extractor_version: str | None = None,
              candidates=None, keyboard_visible: bool = False, note=None, goals=None, purpose: str | None = None
              ) -> dict:
        """`goals` (v4 sub-goal tracking): status lines A sees after the note. `purpose` (v4): logged only
        ('repair:<reason>' for a re-planning call on the same screen; it replaces the staged Update)."""
        t0 = time.perf_counter()
        self._check_next_step(sess, step)
        self._model_ready()
        a_note = self._a_note_text(note)
        a_goals = self._a_goals_text(goals)
        img = self._image(image_path)
        return self._run_a_inputs(sess, step, img, t0, extractor_version=extractor_version,
                                  a_cands=self._a_cands_text(sess, candidates, keyboard_visible), a_note=a_note,
                                  a_goals=a_goals, purpose=purpose)

    def _run_a_inputs(self, sess: Session, step: int, img, t0: float, extractor_version=None,
                      max_new_tokens: int | None = None, a_cands: str | None = None,
                      a_note: str | None = None, a_goals: str | None = None, purpose: str | None = None) -> dict:
        br = build_a(self.st, sess.trunk, step, img, a_format=sess.config.a_format, a_cands=a_cands,
                     guard=sess.config.infeasible_guard, note_rule=sess.config.a_note, a_note=a_note,
                     a_goals=a_goals)
        order = P.a_field_order(sess.config.a_format)
        rec = self._record(sess, br, agent="A", extractor_version=extractor_version)
        rec["image"] = self._image_log(img)
        if purpose is not None:
            rec["purpose"] = purpose
        if img.n_pad != EXPECTED_PADS_1080x2400:
            rec["warnings"].append(f"n_pad {img.n_pad} != {EXPECTED_PADS_1080x2400}")
        if max_new_tokens is None:
            max_new_tokens = self.cfg.a_max_new_tokens_first if step == 0 else self.cfg.a_max_new_tokens
        t_ready = time.perf_counter()
        rec["preprocess_s"] = _r(t_ready - t0)
        keep_state = bool(self.cfg.a_status_completion and getattr(self.backend, "supports_branch_state", False))
        # v5 prefix_mode 'shared': the step prefix P is built first (its own cost, p_build_s), A continues it
        rec["p_build_s"] = 0.0
        rec["p_len"] = br.meta.get("p_len")
        if sess.config.prefix_mode == "shared" and hasattr(self.backend, "build_prefix"):
            try:
                rec["p_build_s"] = _r(self.backend.build_prefix(sess, br))
            except Exception as exc:  # noqa: BLE001
                raise self._fail(sess, rec, exc, t0) from exc
        try:
            if keep_state:
                out = self.backend.generate(sess, br, max_new_tokens, keep_state=True)
            else:
                out = self.backend.generate(sess, br, max_new_tokens)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(sess, rec, exc, t0) from exc
        gen = list(out.ids)
        eos = set(self.st.eos_ids)
        if gen and gen[-1] in eos:
            finish = "stop"
        elif len(gen) >= max_new_tokens:
            finish = "length"
        else:
            finish = "stop"
        delta = list(gen)
        while delta and delta[-1] in eos:
            delta.pop()
        n_ws = 0
        while delta and self.st.decode([delta[-1]]).strip() == "":
            delta.pop()
            n_ws += 1
        text = self.st.decode(gen, skip_special_tokens=True)
        truncated = finish == "length"
        fields: AFields = parse_a(text, truncated=truncated, order_fields=order)
        content_tokens = 0
        for v in (fields.observation, fields.plan, fields.next,
                  fields.argument_raw if fields.argument_raw is not None else fields.argument, fields.status_raw):
            if v:
                content_tokens += len(self.st.enc(v))
        # fields absent because of the cut (v4: Plan is optional, so it is listed here, not as missing:plan)
        missing = [f for f in fields.cut_fields if _field_absent(fields, f)] if truncated else []
        if out.hook_calls is not None and out.hook_calls != len(gen):
            rec["warnings"].append(f"timing hook calls {out.hook_calls} != generated tokens {len(gen)}")
        # Integration repair of A's format (config a_trim_leaks / a_status_completion).
        gen_kept = len(delta)
        n_leak = 0
        if self.cfg.a_trim_leaks:
            delta, n_leak = self._trim_leak(delta, order)
            gen_kept = len(delta)
        repair = {"leak_trimmed_tokens": n_leak, "gen_kept_tokens": gen_kept, "status_completion": None}
        final_fields = parse_a(self.st.decode(delta, skip_special_tokens=True), truncated=truncated,
                               order_fields=order) \
            if n_leak else fields
        rec.update({
            "output_tokens": len(gen), "output_token_ids": gen, "output_text": text, "finish_reason": finish,
            "prefill_s": _r(out.prefill_s), "decode_s": _r(out.decode_s), "kv": out.kv.to_dict(),
            "a": {"fields": fields.to_dict(), "delta_tokens": len(delta), "delta_ws_stripped": n_ws,
                  "delta_over_80": bool(len(delta) > 80 and step > 0), "content_tokens": content_tokens,
                  "max_new_tokens": int(max_new_tokens), "truncated": truncated, "truncated_missing": missing,
                  "cut_fields": list(fields.cut_fields), "plan_state": fields.plan_state,
                  "blank_lines": int(fields.blank_lines), "status_missing": "missing:status" in fields.parse_errors,
                  "repair": repair},
        })
        rec["total_s"] = _r(time.perf_counter() - t0)
        extra = []
        state = out.branch_state
        if (self.cfg.a_status_completion and not truncated
                and "missing:status" in final_fields.parse_errors and delta):
            comp = self._status_completion(sess, br, step, delta, extractor_version, state)
            state = None
            extra.append(comp["record"])
            repair["status_completion"] = {"call_id": comp["record"]["call_id"], "forced_ids": comp["forced_ids"],
                                           "completion_ids": comp["completion_ids"], "status": comp["status"]}
            delta = delta + comp["forced_ids"] + comp["completion_ids"]
            final_fields = parse_a(self.st.decode(delta, skip_special_tokens=True), truncated=False,
                                   order_fields=order)
        if n_leak:
            final_fields.parse_errors.append("leak_trimmed")
        if repair["status_completion"] is not None:
            final_fields.parse_errors.append("status_completed")
        if n_leak or repair["status_completion"] is not None:
            final_fields.well_formed = False
            rec["a"]["final_fields"] = final_fields.to_dict()
            rec["a"]["delta_tokens"] = len(delta)
            rec["a"]["delta_over_80"] = bool(len(delta) > 80 and step > 0)
        # v4: Status still missing after any repair -> the parser's 'continue' is used (no extra A call by
        # default); flagged per step, counted by summarize_ab.
        rec["a"]["status_missing_final"] = "missing:status" in final_fields.parse_errors
        if state is not None and hasattr(self.backend, "drop_state"):
            self.backend.drop_state(state)
        self._finish(sess, rec)
        self._stage(sess, step, delta, "A", call_id=rec["call_id"])
        sess.pending_image = img
        sess.pending_a_cands = a_cands
        sess.pending_a_note = a_note
        sess.pending_a_goals = a_goals
        rec["a"]["note"] = a_note
        rec["a"]["goals"] = a_goals
        return {"call_id": rec["call_id"], "text": text, "fields": final_fields, "output_tokens": len(gen),
                "finish_reason": finish, "delta_tokens": len(delta), "record": rec, "extra_records": extra}

    _LEAK_RE = re.compile(r"\n(?:Action \d+:|Update \d+:|### Your turn)")

    @staticmethod
    def _leak_search_start(text: str, order: tuple = P.A_FIELD_ORDER) -> int | None:
        """Where a copied trunk line starts to count as a leak, or None (no field header).

        v4 (field order Status, Next, Argument, Observation, Plan): the first header of the latest field
        of that order present in the text (canonical '### X ###' headers if there are any, else any
        style) marks the last real field, normally the Plan. Its first value line (the header line
        itself if the value starts on it) is protected; the search starts at the line break that ends
        it, so a '\\nAction k:' / '\\nUpdate k:' / '\\n### Your turn' line after it is a leak (also a
        copied next update 'Update k:' followed by its own headers), while anything before it (e.g. an
        Observation that quotes 'Action k: ...') is kept."""
        lines = text.splitlines(keepends=True)
        heads = {"canonical": {}, "other": {}}
        pos = 0
        for i, line in enumerate(lines):
            h = header_of(line.rstrip("\r\n"))
            if h is not None and h[0] in order:
                heads["canonical" if h[1] == "canonical" else "other"].setdefault(h[0], (i, pos, h[2]))
            pos += len(line)
        found = heads["canonical"] or heads["other"]
        if not found:
            return None
        last = max(found, key=order.index)
        i, pos, rest = found[last]
        if not rest.strip():                       # value starts on a later line: protect its first line
            j = i + 1
            pos += len(lines[i])
            while j < len(lines) and not lines[j].strip():
                pos += len(lines[j])
                j += 1
            if j >= len(lines):
                return None
            i = j
        return pos + len(lines[i].rstrip("\r\n"))   # pos = start of the protected line i

    def _trim_leak(self, delta: list[int], order: tuple = P.A_FIELD_ORDER) -> tuple[list[int], int]:
        """Cuts `delta` before the first copy of a trunk line format after the first value line of the
        last real field (v4: normally the Plan; see _leak_search_start). No re-tokenisation."""
        text = self.st.decode(delta, skip_special_tokens=True)
        start = self._leak_search_start(text, order)
        if start is None:
            return delta, 0
        m = self._LEAK_RE.search(text, start)
        if m is None:
            return delta, 0
        j = len(delta)
        while j > 0 and len(self.st.decode(delta[:j], skip_special_tokens=True)) > m.start():
            j -= 1
        kept = list(delta[:j])
        while kept and self.st.decode([kept[-1]]).strip() == "":
            kept.pop()
        return kept, len(delta) - len(kept)

    def _status_completion(self, sess: Session, br: Branch, step: int, delta: list[int],
                           extractor_version, state=None) -> dict:
        """A's output stopped without a Status line: continue it after a forced Status header."""
        t0 = time.perf_counter()
        forced = self.st.enc(STATUS_HEAD_TEXT)
        segs = list(br.segments) + [
            Segment(kind="a_partial", step=step, ids=list(delta), text=self.st.decode(delta)),
            Segment(kind="status_head", step=step, ids=list(forced), text=STATUS_HEAD_TEXT)]
        br2 = Branch(kind="A", step=step, segments=segs, trunk_len=br.trunk_len, shared_len=br.shared_len,
                     image=br.image, labels=None, label_ids=None, n_trunk_segments=br.n_trunk_segments,
                     meta={"question": None, "stage": "status_completion"})
        rec = self._record(sess, br2, agent="A", stage="status_completion", extractor_version=extractor_version)
        rec["image"] = self._image_log(br.image) if br.image is not None else None
        n_max = int(self.cfg.a_status_max_new_tokens)
        rec["preprocess_s"] = _r(time.perf_counter() - t0)
        try:
            cont = getattr(self.backend, "continue_generate", None)
            if cont is not None:
                out = cont(sess, br2, state, n_max)        # S3: continues the A branch cache
            else:
                out = self.backend.generate(sess, br2, n_max)   # S2: full recompute
        except Exception as exc:  # noqa: BLE001
            raise self._fail(sess, rec, exc, t0) from exc
        gen = list(out.ids)
        eos = set(self.st.eos_ids)
        kept: list[int] = []
        for t in gen:                      # the status word: stop at eos or at a line break
            if t in eos or "\n" in self.st.decode([t]):
                break
            kept.append(t)
        while kept and self.st.decode([kept[-1]]).strip() == "":
            kept.pop()
        text = self.st.decode(gen, skip_special_tokens=True)
        status = self.st.decode(kept).strip()
        finish = "stop" if (gen and (gen[-1] in eos or len(kept) < len(gen))) else "length"
        rec.update({
            "output_tokens": len(gen), "output_token_ids": gen, "output_text": text, "finish_reason": finish,
            "prefill_s": _r(out.prefill_s), "decode_s": _r(out.decode_s), "kv": out.kv.to_dict(),
            "a": {"completion_of_step": step, "forced_ids": forced, "completion_ids": kept, "status_text": status,
                  "max_new_tokens": n_max},
        })
        rec["total_s"] = _r(time.perf_counter() - t0)
        self._finish(sess, rec)
        return {"record": rec, "forced_ids": forced, "completion_ids": kept, "status": status}

    # ------------------------------------------------------------------------------------------
    # B
    # ------------------------------------------------------------------------------------------
    def _readout_call(self, sess: Session, br: Branch, *, question: str, stage: str, group_index, order: str,
                      extractor_version, alphabet: str, option_uids, option_names, option_list, q1_eff,
                      action_type=None, argument=None, t0: float | None = None) -> tuple[dict, dict]:
        from jev.ab.engine.readout import label_readout

        t0 = time.perf_counter() if t0 is None else t0
        rec = self._record(sess, br, agent="B", question=question, stage=stage, group_index=group_index, order=order,
                           extractor_version=extractor_version)
        rec["preprocess_s"] = _r(time.perf_counter() - t0)
        try:
            out = self.backend.readout(sess, br)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(sess, rec, exc, t0) from exc
        t_r = time.perf_counter()
        r = label_readout(out.last_logits, br.label_ids, self.st)
        readout_s = time.perf_counter() - t_r
        b = {"n_options": len(br.label_ids), "alphabet": alphabet, "labels": list(br.labels),
             "label_ids": list(br.label_ids), "option_uids": option_uids, "option_list": option_list}
        if question == "Q1":
            b["option_names"] = option_names
            b["q1_candidates_effective"] = q1_eff
        b.update({k: r[k] for k in ("label_logits", "probs", "choice_index")})
        b["choice_label"] = br.labels[r["choice_index"]]
        b.update({k: r[k] for k in ("confidence", "margin", "label_mass", "top_nonlabel", "top5")})
        b["action_type"] = action_type if question == "Q2" else None
        b["argument"] = argument if question == "Q2" else None
        if br.meta.get("part"):
            b["part"] = br.meta["part"]
        ni = br.meta.get("none_index")
        if question == "Q2":
            # v4: the none option, if offered, is the last label (n_options counts it, option_uids not)
            b["none_index"] = ni
            b["none_label"] = br.labels[ni] if ni is not None else None
            b["none_prob"] = r["probs"][ni] if ni is not None else None
            b["chose_none"] = bool(ni is not None and r["choice_index"] == ni)
        rec.update({"prefill_s": _r(out.prefill_s), "decode_s": 0.0, "readout_s": _r(readout_s),
                    "kv": out.kv.to_dict(), "b": b})
        rec["total_s"] = _r(time.perf_counter() - t0)
        self._finish(sess, rec)
        return r, rec

    def run_q1(self, sess: Session, step: int, candidates: list[dict], keyboard_visible: bool,
               reverse_check: bool | None = None, extractor_version: str | None = None
               ) -> tuple[BDecision, list[dict]]:
        t0 = time.perf_counter()
        self._check_pending(sess, step)
        self._model_ready()
        _uids, bodies = self._norm_candidates(candidates)
        rc = sess.config.reverse_check if reverse_check is None else bool(reverse_check)
        eff = self._q1_mode(sess, len(bodies))
        alphabet = "az" if eff == "labeled" else "AZ26"
        names = list(Q1_NAMES)
        br = self.build_b_branch(sess, step, "Q1", bodies, bool(keyboard_visible),
                                 labels=labels_for(len(bodies), "AZ26") if eff == "labeled" else None)
        kw = dict(question="Q1", extractor_version=extractor_version, alphabet=alphabet, option_uids=None,
                  option_list=None, q1_eff=eff)
        r, rec = self._readout_call(sess, br, stage="single", group_index=None, order="given",
                                    option_names=names, t0=t0, **kw)
        records = [rec]
        reversed_info = None
        mass_min = r["label_mass"]
        if rc:
            brr = self.build_b_branch(sess, step, "Q1", bodies, bool(keyboard_visible), reverse=True,
                                      labels=labels_for(len(bodies), "AZ26") if eff == "labeled" else None)
            order = brr.meta["reversed_order"]
            r2, rec2 = self._readout_call(sess, brr, stage="single", group_index=None, order="reversed",
                                          option_names=[names[i] for i in order], **kw)
            records.append(rec2)
            reversed_info = self._reversed_info(r2, order, r["choice_index"], rec2["call_id"])
            mass_min = min(mass_min, r2["label_mass"])
        dec = BDecision(
            question="Q1", n_options=len(names), option_names=names, option_uids=None, probs=r["probs"],
            choice_index=r["choice_index"], confidence=r["confidence"], confidence_joint=r["confidence"],
            margin=r["margin"], label_mass=r["label_mass"], label_mass_min=mass_min, top_nonlabel=r["top_nonlabel"],
            grouped=False, groups=[], playoff=None, reversed=reversed_info, call_ids=[x["call_id"] for x in records],
            alphabet=alphabet, skipped_reason=None, option_list=None)
        return dec, records

    @staticmethod
    def _reversed_info(r2: dict, order: list[int], choice_index: int, call_id: str, none: bool = False) -> dict:
        """Maps the reversed call back to the original option order. With the Q2 none option (v4,
        always the last label in both orders) a reversed none choice maps to -1 and its prob is
        reported as 'none_prob'."""
        n = len(order)
        mapped = [0.0] * n
        for j, orig in enumerate(order):
            mapped[orig] = r2["probs"][j]
        c2 = r2["choice_index"]
        rchoice = order[c2] if c2 < n else -1
        out = {"call_id": call_id, "probs_mapped": mapped, "choice_index": rchoice,
               "agree": bool(rchoice == choice_index)}
        if none:
            out["none_prob"] = r2["probs"][n]
        return out

    def q2_layout(self, sess: Session, n: int, none: bool | None = None) -> dict:
        """How run_q2 asks over n options (v4; also used by S1 --dry-run):
        {'mode': 'skip'|'single'|'grouped', 'skipped_reason', 'none' (offered), 'cap', 'groups'}.
        none option on (session q2_none): single pass needs n + 1 <= cap labels; otherwise groups of
        <= cap WITHOUT the none option and the play-off over the G winners + none (G + 1 <= alphabet).
        A single candidate is then asked too (candidate vs none); without the option it is auto-picked."""
        alphabet = sess.config.alphabet
        size = len(ALPHABETS[alphabet])
        cap = min(size, int(self.cfg.max_group_size)) if self.cfg.max_group_size else size
        if none is None:
            none = bool(getattr(sess.config, "q2_none", False))
        group_none = bool(none and getattr(sess.config, "q2_group_none", False))
        if n == 0:
            return {"mode": "skip", "skipped_reason": "no_options", "none": False, "cap": cap, "groups": []}
        if n == 1 and not none:
            return {"mode": "skip", "skipped_reason": "single_option", "none": False, "cap": cap, "groups": []}
        if n + (1 if none else 0) <= cap:
            return {"mode": "single", "skipped_reason": None, "none": none, "cap": cap, "groups": []}
        if group_none:
            # v8: every group holds the none option too, so a group has at most cap - 1 candidates
            plan = plan_groups(n, cap - 1)
            if len(plan) > size:
                raise EngineError("bad_request", f"{n} candidates need {len(plan)} groups, more than the {size} "
                                                 f"labels of alphabet {alphabet} allow in the play-off")
            return {"mode": "grouped", "skipped_reason": None, "none": True, "group_none": True, "cap": cap,
                    "groups": plan}
        plan = plan_groups(n, cap)
        if len(plan) + (1 if none else 0) > size:
            raise EngineError("bad_request", f"{n} candidates need {len(plan)} groups, more than the {size} labels "
                                             f"of alphabet {alphabet} allow in the play-off")
        return {"mode": "grouped", "skipped_reason": None, "none": none, "group_none": False, "cap": cap,
                "groups": plan}

    def run_q2(self, sess: Session, step: int, candidates: list[dict], keyboard_visible: bool, action_type: str,
               argument: str | None, reverse_check: bool | None = None, option_list: str = "all",
               extractor_version: str | None = None) -> tuple[BDecision, list[dict]]:
        t0 = time.perf_counter()
        self._check_pending(sess, step)
        if action_type not in Q2_ACTION_TYPES:
            raise EngineError("bad_request", f"action_type must be one of {Q2_ACTION_TYPES}, got {action_type!r}")
        option_list = option_list or "all"
        if option_list not in OPTION_LISTS:
            raise EngineError("bad_request", f"option_list must be one of {OPTION_LISTS}")
        if argument is not None and not isinstance(argument, str):
            raise EngineError("bad_request", "argument must be a string or null")
        uids, bodies = self._norm_candidates(candidates)
        n = len(bodies)
        alphabet = sess.config.alphabet
        rc = sess.config.reverse_check if reverse_check is None else bool(reverse_check)
        # v8: the app question (open_app without an Argument) never offers the none option
        lay = self.q2_layout(sess, n, none=False if action_type in NO_NONE_Q2_TYPES else None)
        none = lay["none"]
        base = dict(question="Q2", n_options=n, option_names=None, option_uids=uids, grouped=False, groups=[],
                    playoff=None, alphabet=alphabet, option_list=option_list, none_offered=none)
        if lay["mode"] == "skip":
            one = lay["skipped_reason"] == "single_option"
            return BDecision(probs=[1.0] if one else [], choice_index=0 if one else -1,
                             confidence=1.0 if one else 0.0, confidence_joint=1.0 if one else 0.0,
                             margin=1.0 if one else 0.0, label_mass=None, label_mass_min=None, top_nonlabel=None,
                             reversed=None, call_ids=[], skipped_reason=lay["skipped_reason"],
                             best_index=0 if one else None, **base), []
        self._model_ready()
        kb = bool(keyboard_visible)
        kw = dict(question="Q2", extractor_version=extractor_version, alphabet=alphabet, option_names=None,
                  option_list=option_list, q1_eff=None, action_type=action_type, argument=argument)

        def split(r, m):
            """(candidate probs, none prob, best candidate index) of a readout over m candidates (+ none)."""
            cp = list(r["probs"][:m])
            best = max(range(m), key=lambda i: (cp[i], -i))
            return cp, (r["probs"][m] if none else None), best

        if lay["mode"] == "single":
            br = self.build_b_branch(sess, step, "Q2", bodies, kb, action_type=action_type, argument=argument,
                                     none=none)
            r, rec = self._readout_call(sess, br, stage="single", group_index=None, order="given",
                                        option_uids=uids, t0=t0, **kw)
            records = [rec]
            mass_min = r["label_mass"]
            cp, none_p, best = split(r, n)
            chose_none = bool(none and r["choice_index"] == n)
            choice = -1 if chose_none else r["choice_index"]
            reversed_info = None
            if rc:
                brr = self.build_b_branch(sess, step, "Q2", bodies, kb, action_type=action_type, argument=argument,
                                          reverse=True, none=none)
                order = list(range(n))[::-1]
                r2, rec2 = self._readout_call(sess, brr, stage="single", group_index=None, order="reversed",
                                              option_uids=[uids[i] for i in order], **kw)
                records.append(rec2)
                reversed_info = self._reversed_info(r2, order, choice, rec2["call_id"], none=none)
                mass_min = min(mass_min, r2["label_mass"])
            dec = BDecision(probs=cp, choice_index=choice, confidence=r["confidence"],
                            confidence_joint=r["confidence"], margin=r["margin"], label_mass=r["label_mass"],
                            label_mass_min=mass_min, top_nonlabel=r["top_nonlabel"], reversed=reversed_info,
                            call_ids=[x["call_id"] for x in records], skipped_reason=None, none_prob=none_p,
                            chose_none=chose_none, best_index=best, **base)
            return dec, records
        # ---- grouped: balanced groups of <= cap (no none option inside a group), then a play-off
        # over the group winners + the none option (v4). A group that does not hold the target would
        # rightly answer "none", so per-group none probabilities cannot tell "not in this part" from
        # "not on the screen"; only the play-off sees the best contender of every part. ----
        plan = lay["groups"]
        G = len(plan)
        if lay.get("group_none"):
            return self._run_q2_group_none(sess, step, bodies, uids, kb, action_type, argument, plan, base, kw, t0, rc)
        records, groups, probs, winners, wprobs = [], [], [], [], []
        for g, (off, ln) in enumerate(plan):
            gb = bodies[off:off + ln]
            br = self.build_b_branch(sess, step, "Q2", gb, kb, action_type=action_type, argument=argument,
                                     part=f"part {g + 1} of {G}")
            r, rec = self._readout_call(sess, br, stage="group", group_index=g, order="given",
                                        option_uids=uids[off:off + ln], t0=t0 if g == 0 else None, **kw)
            records.append(rec)
            probs.extend(r["probs"])
            w = off + r["choice_index"]
            winners.append(w)
            wprobs.append(r["confidence"])
            groups.append({"offset": off, "size": ln, "call_id": rec["call_id"], "winner_index": w,
                           "winner_prob": r["confidence"]})
        brp = self.build_b_branch(sess, step, "Q2", [bodies[w] for w in winners], kb, action_type=action_type,
                                  argument=argument, part="best of each part", none=none)
        rp, recp = self._readout_call(sess, brp, stage="playoff", group_index=None, order="given",
                                      option_uids=[uids[w] for w in winners], **kw)
        records.append(recp)
        pc = rp["choice_index"]
        pp, none_p, pbest = split(rp, G)
        chose_none = bool(none and pc == G)
        choice = -1 if chose_none else winners[pc]
        conf_joint = rp["confidence"] if chose_none else _r(wprobs[pc] * rp["confidence"])
        dec = BDecision(probs=probs, choice_index=choice, confidence=rp["confidence"],
                        confidence_joint=conf_joint, margin=rp["margin"],
                        label_mass=rp["label_mass"],
                        label_mass_min=min(x["b"]["label_mass"] for x in records), top_nonlabel=rp["top_nonlabel"],
                        reversed={"skipped": "grouped"} if rc else None,
                        call_ids=[x["call_id"] for x in records], skipped_reason=None, none_prob=none_p,
                        chose_none=chose_none, best_index=winners[pbest],
                        **dict(base, grouped=True, groups=groups,
                               playoff={"call_id": recp["call_id"], "member_indices": winners,
                                        "probs": pp, "none_prob": none_p}))
        return dec, records

    def _run_q2_group_none(self, sess, step, bodies, uids, kb, action_type, argument, plan, base, kw, t0, rc):
        """v8 grouped Q2 (session q2_group_none): every group offers the none option ("none of the elements
        above matches" = none in this part). The groups that chose a real element go on: one such group ->
        its winner is the choice; several -> a play-off over their winners WITHOUT the none option. Every
        group chose none -> none. (v4 asked none only in the play-off; with two short options and no
        screen, B then often chose none over a group winner of 0.96, S2 CameraTakePhoto.)"""
        G = len(plan)
        records, groups, probs, winners, wprobs, none_ps = [], [], [], [], [], []
        for g, (off, ln) in enumerate(plan):
            gb = bodies[off:off + ln]
            br = self.build_b_branch(sess, step, "Q2", gb, kb, action_type=action_type, argument=argument,
                                     part=f"part {g + 1} of {G}", none=True)
            r, rec = self._readout_call(sess, br, stage="group", group_index=g, order="given",
                                        option_uids=uids[off:off + ln], t0=t0 if g == 0 else None, **kw)
            records.append(rec)
            probs.extend(r["probs"][:ln])
            none_ps.append(r["probs"][ln])
            chose_none = r["choice_index"] == ln
            best = max(range(ln), key=lambda i: (r["probs"][i], -i))
            groups.append({"offset": off, "size": ln, "call_id": rec["call_id"],
                           "winner_index": None if chose_none else off + r["choice_index"],
                           "winner_prob": None if chose_none else r["confidence"],
                           "best_index": off + best, "best_prob": r["probs"][best],
                           "none_prob": r["probs"][ln], "chose_none": chose_none})
            if not chose_none:
                winners.append(off + r["choice_index"])
                wprobs.append(r["confidence"])
        mass_min = min(x["b"]["label_mass"] for x in records)
        common = dict(base, grouped=True, groups=groups)
        if not winners:
            best_g = max(range(G), key=lambda g: (groups[g]["best_prob"], -g))
            return BDecision(probs=probs, choice_index=-1, confidence=min(none_ps), confidence_joint=min(none_ps),
                             margin=0.0, label_mass=records[-1]["b"]["label_mass"], label_mass_min=mass_min,
                             top_nonlabel=records[-1]["b"]["top_nonlabel"],
                             reversed={"skipped": "grouped"} if rc else None,
                             call_ids=[x["call_id"] for x in records], skipped_reason=None, none_prob=min(none_ps),
                             chose_none=True, best_index=groups[best_g]["best_index"],
                             **dict(common, playoff=None)), records
        if len(winners) == 1:
            gi = next(i for i, g in enumerate(groups) if not g["chose_none"])
            rec = records[gi]
            return BDecision(probs=probs, choice_index=winners[0], confidence=wprobs[0], confidence_joint=wprobs[0],
                             margin=rec["b"]["margin"], label_mass=rec["b"]["label_mass"], label_mass_min=mass_min,
                             top_nonlabel=rec["b"]["top_nonlabel"],
                             reversed={"skipped": "grouped"} if rc else None,
                             call_ids=[x["call_id"] for x in records], skipped_reason=None, none_prob=min(none_ps),
                             chose_none=False, best_index=winners[0], **dict(common, playoff=None)), records
        brp = self.build_b_branch(sess, step, "Q2", [bodies[w] for w in winners], kb, action_type=action_type,
                                  argument=argument, part="best of each part", none=False)
        rp, recp = self._readout_call(sess, brp, stage="playoff", group_index=None, order="given",
                                      option_uids=[uids[w] for w in winners], **kw)
        records.append(recp)
        pc = rp["choice_index"]
        return BDecision(probs=probs, choice_index=winners[pc], confidence=rp["confidence"],
                         confidence_joint=_r(wprobs[pc] * rp["confidence"]), margin=rp["margin"],
                         label_mass=rp["label_mass"], label_mass_min=min(mass_min, rp["label_mass"]),
                         top_nonlabel=rp["top_nonlabel"], reversed={"skipped": "grouped"} if rc else None,
                         call_ids=[x["call_id"] for x in records], skipped_reason=None, none_prob=min(none_ps),
                         chose_none=False, best_index=winners[pc],
                         **dict(common, playoff={"call_id": recp["call_id"], "member_indices": winners,
                                                 "probs": list(rp["probs"]), "none_prob": None})), records

    # ------------------------------------------------------------------------------------------
    # fallback operator
    # ------------------------------------------------------------------------------------------
    def run_operator(self, sess: Session, step: int, image_path, action_type: str,
                     extractor_version: str | None = None) -> dict:
        t0 = time.perf_counter()
        self._check_pending(sess, step)
        self._model_ready()
        br = self.build_op_branch(sess, step, image_path, action_type)
        rec = self._record(sess, br, agent="OP", extractor_version=extractor_version)
        rec["image"] = self._image_log(br.image)
        rec["preprocess_s"] = _r(time.perf_counter() - t0)
        max_new = self.cfg.op_max_new_tokens
        try:
            out = self.backend.generate(sess, br, max_new)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(sess, rec, exc, t0) from exc
        gen = list(out.ids)
        eos = set(self.st.eos_ids)
        finish = "stop" if (gen and gen[-1] in eos) or len(gen) < max_new else "length"
        text = self.st.decode(gen, skip_special_tokens=True)
        parsed = parse_operator_output(text)
        rec.update({"output_tokens": len(gen), "output_token_ids": gen, "output_text": text,
                    "finish_reason": finish, "prefill_s": _r(out.prefill_s), "decode_s": _r(out.decode_s),
                    "kv": out.kv.to_dict(), "op": {"parsed": parsed, "action_type": action_type,
                                                   "max_new_tokens": max_new}})
        rec["total_s"] = _r(time.perf_counter() - t0)
        self._finish(sess, rec)
        return {"call_id": rec["call_id"], "text": text,
                "parsed": {k: parsed[k] for k in ("ok", "x_1000", "y_1000", "error")}, "record": rec}

    def run_verify(self, sess: Session, step: int, image_path, question: str, candidates=None,
                   keyboard_visible: bool = False, facts=None, params: dict | None = None,
                   extractor_version: str | None = None, event: str | None = None, conditions=None) -> dict:
        """v4 Feature 1: one V question (labels A, B, C) on the prefix P of this step (before or after A's call; never
        sees the current A's output). With backend a_kv the KV of P is computed once per step and shared with A."""
        from jev.ab.engine.readout import label_readout

        t0 = time.perf_counter()
        self._model_ready()
        params = dict(params or {})
        if not all(isinstance(v, str) for v in params.values()):
            raise EngineError("bad_request", "params must map to strings")
        kw = dict(params)
        if conditions is not None:
            kw["conditions"] = conditions
        br = self.build_v_branch(sess, step, image_path, question, candidates=candidates,
                                 keyboard_visible=keyboard_visible, facts=facts, **kw)
        rec = self._record(sess, br, agent="V", question=question, extractor_version=extractor_version)
        rec["image"] = self._image_log(br.image)
        rec["preprocess_s"] = _r(time.perf_counter() - t0)
        try:
            out = self.backend.readout(sess, br)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(sess, rec, exc, t0) from exc
        r = label_readout(out.last_logits, br.label_ids, self.st)
        choice = br.labels[r["choice_index"]]
        rec.update({"prefill_s": _r(out.prefill_s), "decode_s": 0.0, "kv": out.kv.to_dict(),
                    "p_build_s": _r(getattr(out, "p_build_s", 0.0) or 0.0),
                    "v": {"question": question, "event": event,
                          "version": P.V5_PROMPT_VERSION if question in P.V5_QUESTION_NAMES else P.V4_PROMPT_VERSION,
                          "labels": list(br.labels), "probs": r["probs"], "choice": choice,
                          "label_logits": r["label_logits"],
                          "confidence": r["confidence"], "margin": r["margin"], "label_mass": r["label_mass"],
                          "p_len": br.meta.get("p_len"), "facts": list(facts or []), "params": params,
                          "conditions": list(conditions or []),
                          "v_text": next(x.text for x in br.segments if x.kind == "v_instr")}})
        rec["total_s"] = _r(time.perf_counter() - t0)
        self._finish(sess, rec)
        return {"call_id": rec["call_id"], "choice": choice, "probs": r["probs"], "confidence": r["confidence"],
                "margin": r["margin"], "label_mass": r["label_mass"], "label_logits": r["label_logits"],
                "p_len": br.meta.get("p_len"), "reused_tokens": out.kv.reused_tokens, "prefill_s": _r(out.prefill_s),
                "p_build_s": rec["p_build_s"], "record": rec}

    def run_arg(self, sess: Session, step: int, extractor_version: str | None = None) -> dict:
        """v9 (user, 2026-12-14): A's Next is a type action but its Argument is none: ask, right after A's turn (on
        A's KV with backend a_kv), for only the text to type (greedy, <= ARG_MAX_NEW_TOKENS). Needs b_context
        'after_a' and A's screen of this step. Returns the first non-empty line as 'argument' (None if empty)."""
        t0 = time.perf_counter()
        self._check_pending(sess, step)
        self._model_ready()
        ctx = self._b_context_kw(sess, step)
        if not ctx:
            raise EngineError("bad_request", "the argument question needs b_context 'after_a' after an A call")
        br = build_op(self.st, sess.trunk, sess.pending, step, ctx["image"], "type", a_turn=ctx["a_turn"],
                      instr_text=P.arg_instruction_text(step + 1))
        rec = self._record(sess, br, agent="ARG", extractor_version=extractor_version)
        rec["image"] = self._image_log(br.image)
        rec["preprocess_s"] = _r(time.perf_counter() - t0)
        try:
            out = self.backend.generate(sess, br, ARG_MAX_NEW_TOKENS)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(sess, rec, exc, t0) from exc
        gen = list(out.ids)
        eos = set(self.st.eos_ids)
        finish = "stop" if (gen and gen[-1] in eos) or len(gen) < ARG_MAX_NEW_TOKENS else "length"
        text = self.st.decode(gen, skip_special_tokens=True)
        line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        rec.update({"output_tokens": len(gen), "output_token_ids": gen, "output_text": text,
                    "finish_reason": finish, "prefill_s": _r(out.prefill_s), "decode_s": _r(out.decode_s),
                    "kv": out.kv.to_dict(), "op": {"kind": "argument", "line": line,
                                                   "max_new_tokens": ARG_MAX_NEW_TOKENS}})
        rec["total_s"] = _r(time.perf_counter() - t0)
        self._finish(sess, rec)
        return {"call_id": rec["call_id"], "text": text, "line": line or None, "record": rec}

    # ------------------------------------------------------------------------------------------
    # v5 recovery (brief section 5): a separate call on the step prefix P
    # ------------------------------------------------------------------------------------------
    def run_recovery(self, sess: Session, step: int, image_path, mode: str, reason: str, candidates=None,
                     keyboard_visible: bool = False, evidence=None, rejected: str | None = None, failed=None,
                     plan: str | None = None, last_action: str | None = None, note=None,
                     extractor_version: str | None = None) -> dict:
        """v5 F2 slow path. Branch = trunk, screen, [screen elements] (the prefix P of A's branch), the recovery
        instruction, tail; generated on P (backend a_kv: the KV of P is shared with A and V of the step). mode
        'reasoning': '### Recovery Analysis ###' then the planner's five sections; mode 'manager': the S0 Manager's
        Thought / Historical Operations / Plan (its first plan item is the action to do now). The analysis / thought
        stays in this call record; the planner-format Update (re-encoded text) REPLACES the staged Update of the
        step, so B reads it after A's usual instruction and it is what gets committed. Returns the parsed fields."""
        t0 = time.perf_counter()
        self._check_next_step(sess, step)
        self._model_ready()
        if mode not in ("reasoning", "manager"):
            raise EngineError("bad_request", "mode must be 'reasoning' or 'manager'")
        for name, v in (("evidence", evidence), ("failed", failed)):
            if v is not None and (not isinstance(v, (list, tuple)) or not all(isinstance(x, str) for x in v)):
                raise EngineError("bad_request", f"{name} must be a list of strings")
        a_note = self._a_note_text(note)
        img = self._image(image_path)
        a_cands = self._a_cands_text(sess, candidates, keyboard_visible)
        cands = a_cands is not None
        if mode == "reasoning":
            r_text = P.recovery_instruction_text(step + 1, reason, cands=cands, evidence=evidence, rejected=rejected,
                                                 failed=failed)
            max_new = int(getattr(self.cfg, "recovery_max_new_tokens", 0) or 320)
        else:
            r_text = P.manager_instruction_text(step + 1, reason, cands=cands, evidence=evidence, rejected=rejected,
                                                failed=failed, plan=plan, last_action=last_action)
            max_new = int(getattr(self.cfg, "manager_max_new_tokens", 0) or 384)
        br = build_r(self.st, sess.trunk, step, img, r_text, a_cands=a_cands)
        rec = self._record(sess, br, agent="R", stage=mode, extractor_version=extractor_version)
        rec["image"] = self._image_log(img)
        rec["preprocess_s"] = _r(time.perf_counter() - t0)
        rec["p_build_s"] = 0.0
        try:
            if hasattr(self.backend, "build_prefix"):
                rec["p_build_s"] = _r(self.backend.build_prefix(sess, br))
            out = self.backend.generate(sess, br, max_new)
        except Exception as exc:  # noqa: BLE001
            raise self._fail(sess, rec, exc, t0) from exc
        gen = list(out.ids)
        eos = set(self.st.eos_ids)
        finish = "stop" if (gen and gen[-1] in eos) or len(gen) < max_new else "length"
        text = self.st.decode(gen, skip_special_tokens=True)
        parsed = parse_recovery(text, mode)
        staged = None
        if parsed["ok"]:
            staged = P.update_text_long(parsed["observation"], parsed["status"], parsed["next"],
                                        parsed["argument"], parsed["plan"])
        rec.update({"output_tokens": len(gen), "output_token_ids": gen, "output_text": text,
                    "finish_reason": finish, "prefill_s": _r(out.prefill_s), "decode_s": _r(out.decode_s),
                    "kv": out.kv.to_dict(),
                    "r": {"mode": mode, "reason": reason, "evidence": list(evidence or []), "rejected": rejected,
                          "note": a_note, "replaced_a": sess.pending_image is None,
                          "failed": list(failed or []), "parsed": parsed, "staged_text": staged,
                          "max_new_tokens": max_new, "p_len": br.meta.get("p_len"),
                          "version": P.V5_PROMPT_VERSION,
                          "r_text": next(x.text for x in br.segments if x.kind == "r_instr")}})
        rec["total_s"] = _r(time.perf_counter() - t0)
        self._finish(sess, rec)
        n_staged = None
        if staged is not None:
            # the Update the planner would have written: A's screen, screen elements, note and goals (pending_*)
            # stay as they were, so B reads A's usual instruction followed by this Update
            keep = (sess.pending_image, sess.pending_a_cands, sess.pending_a_note, sess.pending_a_goals)
            if keep[0] is None:          # no A call this step (the recovery replaces A): B reads A's usual
                keep = (img, a_cands, a_note, None)   # instruction with this note, then this Update
            ids = self.st.enc(staged)
            self._stage(sess, step, ids, "R", call_id=rec["call_id"], delta_text=staged)
            sess.pending_image, sess.pending_a_cands, sess.pending_a_note, sess.pending_a_goals = keep
            n_staged = len(ids)
        return {"call_id": rec["call_id"], "text": text, "parsed": parsed, "staged": staged is not None,
                "staged_tokens": n_staged, "record": rec}

    # ------------------------------------------------------------------------------------------
    # warm-up
    # ------------------------------------------------------------------------------------------
    def warmup(self) -> dict:
        """One A-shaped call (black 1080x2400 screen, 16 new tokens) and one B-shaped call, flagged
        "warmup": true in the log (excluded from statistics)."""
        from PIL import Image

        self._warmup_active = True
        t0 = time.perf_counter()
        try:
            sess = self.open_session({"run": "warmup", "task": "warmup", "instance": 0, "attempt": 0,
                                      "episode_dir": "warmup", "goal": "Open the clock app.", "warmup": True})
            img = preprocess(self.processor, Image.new("RGB", (1080, 2400)), self.cfg.image_preproc,
                             {"path": None, "sha256": None})
            self._run_a_inputs(sess, 0, img, time.perf_counter(), max_new_tokens=WARMUP_A_MAX_NEW_TOKENS)
            self.run_q1(sess, 0, [{"uid": "warmup:1", "body": '"Clock" (Icon) at (500, 500)'},
                                  {"uid": "warmup:2", "body": '"Settings" (Icon) at (500, 600)'}],
                        False, reverse_check=False)
            self.close_session(sess.session_id)
        finally:
            self._warmup_active = False
        return {"warmup_s": round(time.perf_counter() - t0, 3)}


def describe_engine(eng: AbEngine) -> dict:
    """engine_launch.json content (config, loader info, argv)."""
    return {"time": now_iso(), "pid": os.getpid(), "argv": sys.argv, "config": eng.cfg.to_dict(),
            "backend": eng.backend_name, "prompt_version": P.PROMPT_VERSION,
            "extractor_version_expected": eng.extractor_version_expected, "loader_info": eng.loader_info,
            "label_ids": eng.label_ids, "tail_ids": eng.st.tail_ids, "eos_ids": eng.st.eos_ids,
            "cuda_visible_devices": eng.cuda_visible_devices}


__all__ = ["AbEngine", "EngineError", "EngineConfig", "SessionConfig", "parse_operator_output", "describe_engine"]
