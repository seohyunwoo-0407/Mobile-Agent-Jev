"""Engine and per-session configuration (contract ab-contract-v4, section 5.1).

Pure stdlib: importable under both pythons (the HTTP client and the orchestrator never
need it, but tests may read the defaults).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

J_ROOT = Path(__file__).resolve().parents[3]

BACKENDS = ("recompute", "fake", "trunk_kv", "a_kv")   # v8: a_kv = B reuses A's KV
Q1_CANDIDATE_MODES = ("unlabeled", "labeled", "none")
IMAGE_PREPROC_MODES = ("ma3_client", "raw")
# v8 (user, 2026-12-09): where B's question is asked. 'trunk' (spec 3.2): trunk + Update + cands + question,
# no screen. 'after_a': right after A's own turn (trunk + screen + A instruction + A output), so B sees the
# screen; in S3 the screen KV that A computed is reused, so only the cands + question are new.
B_CONTEXTS = ("trunk", "after_a")
A_FORMATS = ("short", "long")      # v8 (2026-12-10); same as prompts.A_FORMATS
SWIPE_NAME_MODES = ("finger", "content", "finger_v5")   # v9 (2026-12-14); v5: finger names, clearer text
# v5 (user, 2026-12-14, "v5" section 1.2): 'legacy' = the KV of the step prefix P (trunk, screen, screen elements) is
# built only when a V call comes first in the step (v4); 'shared' = P is built first at every step (A's call), so A,
# V and the recovery call of the step all continue the same P whatever other option is on.
PREFIX_MODES = ("legacy", "shared")


@dataclass
class EngineConfig:
    model_path: str = "mPLUG/GUI-Owl-1.5-8B-Instruct"
    qwen_source: str = str(J_ROOT / "qwen3_vl")
    backend: str = "recompute"            # 'recompute' (S2) | 'fake' (tests) | 'trunk_kv' (S3, NotImplementedError now)
    alphabet: str = "AZ26"                # 'AZ26' (spec) | 'AZaz09_62'
    q1_candidates: str = "unlabeled"      # 'unlabeled' | 'labeled' (Q1 letters a-l) | 'none'
    reverse_check: bool = False           # default per call; S1 passes True
    # v4 (user decision 2): 120 at every step. A writes Status, Next, Argument, Observation, Plan in this
    # order, so a cut at the cap loses only (part of) the Plan, which then counts as unchanged.
    # v5 (user, 2026-12-09: A's length no longer matters; cutting the Plan costs accuracy): 200, room for
    # the added Then section. The order Status, Next, Argument, Then, Observation, Plan still loses only
    # the tail at a cut.
    a_max_new_tokens_first: int = 200     # step 0
    a_max_new_tokens: int = 200           # later steps
    op_max_new_tokens: int = 64
    image_preproc: str = "ma3_client"     # 'ma3_client' (S0-identical) | 'raw'
    warmup: bool = True
    log_dir: str | None = None            # engine_calls.jsonl + sessions/ go here
    allowed_image_root: str = str(J_ROOT)  # image_path must resolve under it
    # --- additions (not in the contract table; defaults keep contract behaviour) ---
    # Largest Q2 group. None = the alphabet size (contract). A smaller value forces the
    # group + play-off path on short lists (GPU smoke test / ablation only).
    max_group_size: int | None = None
    # Fake backend only: the A output says Status done from this step index on.
    fake_done_step: int = 3
    # --- integration additions (A output format repair; see engine._run_a_inputs) ---
    # Device check (2 tasks): 6 of 11 A outputs ended (eos) after the Argument value without a
    # Status line, and 2 of 11 continued with a copy of the trunk's own "Action k:" line before
    # eos. a_trim_leaks cuts the generated ids at the first leaked trunk line ("\nAction k:",
    # "\nUpdate k:", "\n### Your turn"); a_status_completion then, if Status is still missing
    # and the output was not truncated, appends the ids of STATUS_HEAD_TEXT and greedily
    # generates at most a_status_max_new_tokens more tokens (one extra, logged A call,
    # stage 'status_completion'). Both are recorded as parse codes ('leak_trimmed',
    # 'status_completed'), so well_formed stays False for such outputs.
    # v3: a_trim_leaks cut only after the Argument (or Status) header. v4 (new field order): it cuts
    # only after the first value line of the LAST field present (normally Plan), so a real
    # Observation / Plan is never cut.
    # v4 (user decision 4): a missing Status is NOT repaired by a second A call any more; the parser
    # treats it as 'continue' and the step is flagged (a.status_missing) and counted. The completion
    # code path stays behind this flag, default off. The leak trim (cuts ids, no extra call) stays on;
    a_trim_leaks: bool = True
    a_status_completion: bool = False
    a_status_max_new_tokens: int = 4
    # v4 (user decision 6): Q2 offers "none of the elements above matches" after the candidates
    # (single pass: one more label; grouped: in the play-off only). Session override 'q2_none'.
    q2_none: bool = True
    # v8: where B is asked (B_CONTEXTS). Session override 'b_context'.
    b_context: str = "trunk"
    # v8: grouped Q2 (> alphabet candidates): every group also offers the none option; the groups that
    # picked a real element go to a play-off WITHOUT the none option (one such group: its winner is
    # taken); none only if every group chose none. Off = v4 (none only in the play-off).
    # Session override 'q2_group_none'.
    q2_group_none: bool = False
    # v8 (user, 2026-12-10): A's section text. 'short' = v8 (length limits, Status first); 'long' = no
    # length limits, Observation first (prompts.a_instruction_text_long). Session override 'a_format'.
    a_format: str = "short"
    # v8 (user, 2026-12-10): A also sees the screen-element list (between the image and its instruction),
    # so its Next can name a listed element; B's Q1 then does not repeat the list. Session override 'a_cands'.
    a_cands: bool = False
    # v8 (user, 2026-12-10): A's Status line says a missing app / element is no reason for infeasible (the
    # orchestrator's infeasible guard is the code side). Session override 'infeasible_guard'.
    infeasible_guard: bool = False
    # v9 (user, 2026-12-14): 'content' = the vertical swipes are named show_below / show_above (what comes into view)
    # in the system text, A's action words and B's Q1 options; 'finger' = v8 names. Session override 'swipe_names'.
    swipe_names: str = "finger"
    # v9 (user, 2026-12-14): A's instruction says how to read the code-written note about the previous action (sent
    # with run_a; it stands after the instruction, so the trunk is unchanged). Session override 'a_note'.
    a_note: bool = False
    # v5 (user, 2026-12-14): PREFIX_MODES. Session override 'prefix_mode'.
    prefix_mode: str = "legacy"
    # --- open sessions left behind by a killed client (review fix; matters for S3, where each open
    # session holds its trunk KV): on every open_session, sessions idle longer than
    # session_idle_ttl_s are closed, then the least recently used ones beyond max_sessions - 1.
    # Closed this way = a 'close' session event with reason 'evicted_idle' / 'evicted_lru'.
    max_sessions: int = 64
    session_idle_ttl_s: float = 3600.0

    def validate(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        if self.q1_candidates not in Q1_CANDIDATE_MODES:
            raise ValueError(f"q1_candidates must be one of {Q1_CANDIDATE_MODES}, got {self.q1_candidates!r}")
        if self.image_preproc not in IMAGE_PREPROC_MODES:
            raise ValueError(f"image_preproc must be one of {IMAGE_PREPROC_MODES}, got {self.image_preproc!r}")
        for k in ("a_max_new_tokens_first", "a_max_new_tokens", "op_max_new_tokens"):
            if int(getattr(self, k)) < 1:
                raise ValueError(f"{k} must be >= 1")
        if self.max_group_size is not None and int(self.max_group_size) < 2:
            raise ValueError("max_group_size must be >= 2 (or None)")
        if self.b_context not in B_CONTEXTS:
            raise ValueError(f"b_context must be one of {B_CONTEXTS}, got {self.b_context!r}")
        if self.a_format not in A_FORMATS:
            raise ValueError(f"a_format must be one of {A_FORMATS}, got {self.a_format!r}")
        if self.swipe_names not in SWIPE_NAME_MODES:
            raise ValueError(f"swipe_names must be one of {SWIPE_NAME_MODES}, got {self.swipe_names!r}")
        if self.a_note and self.a_format != "long":
            raise ValueError("a_note needs a_format 'long'")
        if self.prefix_mode not in PREFIX_MODES:
            raise ValueError(f"prefix_mode must be one of {PREFIX_MODES}, got {self.prefix_mode!r}")
        if int(self.max_sessions) < 1:
            raise ValueError("max_sessions must be >= 1")
        if float(self.session_idle_ttl_s) <= 0:
            raise ValueError("session_idle_ttl_s must be > 0")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class SessionConfig:                     # per-session overrides of alphabet / q1_candidates / reverse_check / q2_none
    alphabet: str
    q1_candidates: str
    reverse_check: bool
    q2_none: bool = True                 # v4
    b_context: str = "trunk"             # v8
    q2_group_none: bool = False          # v8
    a_format: str = "short"              # v8 (2026-12-10)
    a_cands: bool = False                # v8 (2026-12-10)
    infeasible_guard: bool = False       # v8 (2026-12-10)
    swipe_names: str = "finger"          # v9 (2026-12-14)
    a_note: bool = False                 # v9 (2026-12-14)
    prefix_mode: str = "legacy"          # v5 (2026-12-14)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "SessionConfig":
        return SessionConfig(alphabet=d["alphabet"], q1_candidates=d["q1_candidates"],
                             reverse_check=bool(d["reverse_check"]), q2_none=bool(d.get("q2_none", True)),
                             b_context=str(d.get("b_context", "trunk")),
                             q2_group_none=bool(d.get("q2_group_none", False)),
                             a_format=str(d.get("a_format", "short")),
                             a_cands=bool(d.get("a_cands", False)),
                             infeasible_guard=bool(d.get("infeasible_guard", False)),
                             swipe_names=str(d.get("swipe_names", "finger")), a_note=bool(d.get("a_note", False)),
                             prefix_mode=str(d.get("prefix_mode", "legacy")))


OVERRIDE_KEYS = ("alphabet", "q1_candidates", "reverse_check", "q2_none", "b_context", "q2_group_none", "a_format", "a_cands", "infeasible_guard",
                 "swipe_names", "a_note", "prefix_mode")


def session_config(cfg: EngineConfig, overrides: dict | None) -> SessionConfig:
    """Engine defaults + overrides. Unknown keys or bad values raise ValueError."""
    ov = dict(overrides or {})
    bad = sorted(set(ov) - set(OVERRIDE_KEYS))
    if bad:
        raise ValueError(f"unknown session override(s): {bad}; allowed: {list(OVERRIDE_KEYS)}")
    sc = SessionConfig(alphabet=cfg.alphabet, q1_candidates=cfg.q1_candidates, reverse_check=cfg.reverse_check,
                       q2_none=bool(cfg.q2_none), b_context=str(cfg.b_context),
                       q2_group_none=bool(cfg.q2_group_none), a_format=str(cfg.a_format), a_cands=bool(cfg.a_cands),
                       infeasible_guard=bool(cfg.infeasible_guard), swipe_names=str(cfg.swipe_names),
                       a_note=bool(cfg.a_note), prefix_mode=str(cfg.prefix_mode))
    if ov.get("alphabet") is not None:
        sc.alphabet = str(ov["alphabet"])
    if ov.get("q1_candidates") is not None:
        if ov["q1_candidates"] not in Q1_CANDIDATE_MODES:
            raise ValueError(f"q1_candidates must be one of {Q1_CANDIDATE_MODES}")
        sc.q1_candidates = str(ov["q1_candidates"])
    if ov.get("reverse_check") is not None:
        if not isinstance(ov["reverse_check"], bool):
            raise ValueError("reverse_check must be a boolean")
        sc.reverse_check = ov["reverse_check"]
    if ov.get("q2_none") is not None:
        if not isinstance(ov["q2_none"], bool):
            raise ValueError("q2_none must be a boolean")
        sc.q2_none = ov["q2_none"]
    if ov.get("b_context") is not None:
        if ov["b_context"] not in B_CONTEXTS:
            raise ValueError(f"b_context must be one of {B_CONTEXTS}")
        sc.b_context = str(ov["b_context"])
    if ov.get("q2_group_none") is not None:
        if not isinstance(ov["q2_group_none"], bool):
            raise ValueError("q2_group_none must be a boolean")
        sc.q2_group_none = ov["q2_group_none"]
    if ov.get("a_format") is not None:
        if ov["a_format"] not in A_FORMATS:
            raise ValueError(f"a_format must be one of {A_FORMATS}")
        sc.a_format = str(ov["a_format"])
    if ov.get("a_cands") is not None:
        if not isinstance(ov["a_cands"], bool):
            raise ValueError("a_cands must be a boolean")
        sc.a_cands = ov["a_cands"]
    if ov.get("infeasible_guard") is not None:
        if not isinstance(ov["infeasible_guard"], bool):
            raise ValueError("infeasible_guard must be a boolean")
        sc.infeasible_guard = ov["infeasible_guard"]
    if ov.get("swipe_names") is not None:
        if ov["swipe_names"] not in SWIPE_NAME_MODES:
            raise ValueError(f"swipe_names must be one of {SWIPE_NAME_MODES}")
        sc.swipe_names = str(ov["swipe_names"])
    if ov.get("a_note") is not None:
        if not isinstance(ov["a_note"], bool):
            raise ValueError("a_note must be a boolean")
        sc.a_note = ov["a_note"]
    if ov.get("prefix_mode") is not None:
        if ov["prefix_mode"] not in PREFIX_MODES:
            raise ValueError(f"prefix_mode must be one of {PREFIX_MODES}")
        sc.prefix_mode = str(ov["prefix_mode"])
    if sc.a_note and sc.a_format != "long":
        raise ValueError("a_note needs a_format 'long' (the note rule is a sentence of the long A text)")
    return sc


__all__ = ["EngineConfig", "SessionConfig", "session_config", "J_ROOT", "BACKENDS",
           "Q1_CANDIDATE_MODES", "IMAGE_PREPROC_MODES", "OVERRIDE_KEYS", "B_CONTEXTS", "A_FORMATS",
           "SWIPE_NAME_MODES", "PREFIX_MODES"]
