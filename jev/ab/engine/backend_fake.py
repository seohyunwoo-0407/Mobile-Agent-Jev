"""Deterministic CPU backend for tests (no weights, no GPU).

A:  a well-formed update in A's format, ending with the eos id (Status 'done' from
    EngineConfig.fake_done_step on, 'continue' before).
OP: '{"action": "<type>", "coordinate": [500, 500]}' + eos.
B:  a [vocab] logit vector that is 0 everywhere except the label ids: Q1 strongly prefers
    option A (click); Q2 label logits come from a hash of the prompt ids (so every distinct
    prompt, e.g. a reversed one, gets reproducible but different numbers). Label mass is
    close to 1 (label logits >= 19). v4: the Q2 none option (Branch.meta['none_index']) gets logit
    19.0, below every candidate label, so the fake never chooses it (tests that need a none choice
    use NoneFakeBackend).
Timings are measured wall-clock of this trivial work (tiny, but not zero).
"""
from __future__ import annotations

import hashlib
import time

from jev.ab.engine.backend_base import GenOut, NoKVHooks, ReadoutOut, null_kv


class FakeBackend(NoKVHooks):
    name = "fake"

    def __init__(self, st, done_step: int = 3):
        self.st = st
        self.done_step = int(done_step)

    def a_text(self, step: int) -> str:
        status = "done" if step >= self.done_step else "continue"
        plan = "1. Look at the screen. 2. Finish." if step == 0 else "unchanged"
        return (f"### Status ###\n{status}\n### Next ###\nClick the first element.\n### Argument ###\nnone\n"
                f"### Observation ###\nFake observation for step {step}.\n### Plan ###\n{plan}")

    def generate(self, sess, br, max_new_tokens: int) -> GenOut:
        t0 = time.perf_counter()
        if br.kind == "OP":
            text = '{"action": "%s", "coordinate": [500, 500]}' % br.meta.get("action_type", "click")
        elif br.meta.get("stage") == "status_completion":
            text = "done" if br.step >= self.done_step else "continue"
        else:
            text = self.a_text(br.step)
        ids = self.st.enc(text) + [self.st.im_end]
        ids = ids[: int(max_new_tokens)]
        t1 = time.perf_counter()
        return GenOut(ids=ids, prefill_s=t1 - t0, decode_s=0.0, kv=null_kv(), hook_calls=len(ids),
                      generate_s=t1 - t0)

    def readout(self, sess, br) -> ReadoutOut:
        import torch

        t0 = time.perf_counter()
        v = torch.zeros(self.st.vocab_size, dtype=torch.float32)
        h = hashlib.sha256(",".join(map(str, br.ids)).encode()).digest()
        n = len(br.label_ids)
        for i, lid in enumerate(br.label_ids):
            v[lid] = 20.0 + (h[i % len(h)] / 255.0) * 3.0
        ni = br.meta.get("none_index")
        if ni is not None:
            v[br.label_ids[ni]] = 19.0
        if br.meta.get("question") == "Q1" and n:
            order = br.meta.get("reversed_order")
            pos_click = order.index(0) if order else 0       # where option 0 (click) is shown
            v[br.label_ids[pos_click]] = 30.0
        return ReadoutOut(last_logits=v, prefill_s=time.perf_counter() - t0, kv=null_kv())


class NoneFakeBackend(FakeBackend):
    """FakeBackend whose Q2 readout always prefers the none option when it is offered (tests)."""
    name = "fake"

    def readout(self, sess, br) -> ReadoutOut:
        out = super().readout(sess, br)
        ni = br.meta.get("none_index")
        if ni is not None:
            out.last_logits[br.label_ids[ni]] = 40.0
        return out
