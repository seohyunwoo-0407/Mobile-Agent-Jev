"""Session state (contract 5.3): the trunk (text-only, append-only), the staged delta and the S3 KV slot.

Ordering rules enforced by the engine (violations -> EngineError('bad_step_order'), HTTP 409):
  run_a(step) / stage_delta_text(step): step == last_committed_step + 1 (replaces a pending delta
      of the same step; the backend's on_unstage is called first)
  run_q1 / run_q2 / run_operator(step): pending_step == step
  commit(step): pending_step == step; appends pending + [action segment], clears pending
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from jev.ab.engine.config import SessionConfig
from jev.ab.engine.segments import Segment, seg_len


def new_session_id() -> str:
    return "s" + uuid.uuid4().hex[:12]


@dataclass
class Session:
    session_id: str                    # 's' + 12 hex
    meta: dict                         # run, task, instance, attempt, episode_dir, goal
    config: SessionConfig
    trunk: list[Segment]               # starts as [system, task]
    trunk_version: int = 0             # number of commits (0 after open)
    last_committed_step: int = -1      # -1 after open
    pending_step: int | None = None
    pending: list[Segment] | None = None   # [update_head k, delta k, update_tail]
    pending_image: object | None = None    # v8: A's ImageInputs of the pending step (b_context 'after_a');
                                           # None if the pending delta was staged as text
    pending_a_cands: str | None = None     # v8 a_cands: the screen-element text A saw at the pending step
    pending_a_note: str | None = None      # v9: the note segment text A saw at the pending step
    pending_a_goals: str | None = None     # v4: the sub-goal status block A saw at the pending step
    n_calls: int = 0
    kv: object | None = None           # S3 slot (trunk DynamicCache + cache_len); always None in S2
    label_ids: list[int] = field(default_factory=list)   # validated ids of config.alphabet
    last_used: float = field(default_factory=time.time)  # wall clock of the last call / stage / commit

    @property
    def trunk_tokens(self) -> int:
        return seg_len(self.trunk)

    def trunk_ids(self) -> list[int]:
        out: list[int] = []
        for s in self.trunk:
            out.extend(s.ids)
        return out
