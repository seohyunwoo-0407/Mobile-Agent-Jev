"""Backend protocol (contract section 5.8).

A backend turns a Branch (token-id segments + optional image tensors) into either
generated ids (A, OP) or the logits at the last position (B). The engine owns
sessions, prompts, logging and readout; a backend owns only model execution and,
from S3 on, the trunk KV cache kept in `Session.kv`.

S2 (`backend_recompute`) recomputes every call from scratch; its stage / unstage /
commit hooks are no-ops returning all-null KVStats. The S3 `trunk_kv` backend will
fill these hooks (prefill the delta / action on the trunk cache, crop a discarded
delta) without any change to the engine API or the log format: only the `kv` block
of each call record gets numbers.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class KVStats:
    reused_tokens: int | None = None
    saved_tokens: int | None = None
    discarded_tokens: int | None = None
    cache_len_before: int | None = None
    cache_len_after: int | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def null_kv() -> KVStats:
    return KVStats()


@dataclass
class GenOut:
    ids: list[int]           # generated ids exactly as produced (eos included if generated)
    prefill_s: float | None  # tensors ready -> first logits available (cuda-synced)
    decode_s: float | None   # the rest of generate()
    kv: KVStats
    hook_calls: int | None = None   # timing-hook calls (== number of generated tokens when consistent)
    generate_s: float | None = None
    # S3 only: handle of the branch cache after generation (asked for with keep_state=True by a
    # backend whose `supports_branch_state` is True). The engine passes it back exactly once, to
    # continue_generate() or to drop_state(). Always None in S2.
    branch_state: Any = None


@dataclass
class ReadoutOut:
    last_logits: Any         # torch.Tensor [vocab] float32 on CPU
    prefill_s: float
    kv: KVStats
    p_build_s: float = 0.0   # v5: time spent building the step prefix P first (a_kv; not part of prefill_s)


class Backend(Protocol):
    name: str
    # Optional (S3): supports_branch_state = True means generate() accepts keep_state=True and
    # returns GenOut.branch_state, and continue_generate() / drop_state() exist.

    def generate(self, sess, br, max_new_tokens: int) -> GenOut: ...      # A and OP

    # Optional. Continue an A branch: `br` = the earlier A branch + the kept generated ids + forced
    # ids (segments 'a_partial', 'status_head'); `state` = that call's GenOut.branch_state or None.
    # S3: crop the branch cache to the shared prefix and prefill only the rest. Without this method
    # (S2) the engine calls generate(sess, br, max_new_tokens): a full recompute.
    # def continue_generate(self, sess, br, state, max_new_tokens: int) -> GenOut: ...
    # def drop_state(self, state) -> None: ...

    # Hook rule (S3): on_stage / on_unstage / on_commit must not run model forwards. Prefill of the
    # staged delta and of the action line happens lazily inside the next A / B call, so its time is
    # in that call's prefill_s and its tokens in that call's kv block (spec 8: every model call is a
    # call record). The engine logs each hook's wall time as hook_s in the session event.

    def readout(self, sess, br) -> ReadoutOut: ...                         # B

    def on_stage(self, sess, pending: list) -> KVStats: ...                # after run_a / stage_delta_text

    def on_unstage(self, sess, discarded: list) -> KVStats: ...            # pending replaced / closed with pending

    def on_commit(self, sess, appended: list) -> KVStats: ...

    def on_close(self, sess) -> None: ...


class NoKVHooks:
    """Mixin: the S2 behaviour of the four session hooks (no KV kept anywhere)."""

    def on_stage(self, sess, pending):
        return null_kv()

    def on_unstage(self, sess, discarded):
        return null_kv()

    def on_commit(self, sess, appended):
        return null_kv()

    def on_close(self, sess):
        return None
