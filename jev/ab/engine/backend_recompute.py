"""S2 backend: every call recomputes the whole prompt (no KV kept between calls).

A / OP: stock `model.generate` on the full branch ids (valid because nothing is cached, kv
reports), greedy, with a timestamp-only LogitsProcessor: prefill_s = tensors ready -> first
logits available (cuda-synced), decode_s = the rest. Same idea as
jev/server/dense_server._make_timing_hook (reimplemented, not imported).

B: one forward, `use_cache=False`, `logits_to_keep=1`, attention_mask of ones and EXPLICIT
multi-axis positions from `model.model.get_rope_index` on the full ids (D23; for text-only
prompts this equals arange on all three axes). Only the last position's logits come back.
"""
from __future__ import annotations

import time

from jev.ab.engine.backend_base import GenOut, KVStats, NoKVHooks, ReadoutOut, null_kv


def _make_timing_hook():
    import torch
    from transformers import LogitsProcessor

    class TimingHook(LogitsProcessor):
        """Records when the logits of each new token are available; returns scores untouched."""

        def __init__(self):
            self.t_first = None
            self.n_calls = 0

        def __call__(self, input_ids, scores):
            if self.n_calls == 0:
                if scores.is_cuda:
                    torch.cuda.synchronize(scores.device)
                self.t_first = time.perf_counter()
            self.n_calls += 1
            return scores

    return TimingHook()


class RecomputeBackend(NoKVHooks):
    name = "recompute"

    def __init__(self, model, st):
        self.model = model
        self.st = st
        self.device = model.device

    def _tensors(self, br):
        import torch

        x = torch.tensor([br.ids], dtype=torch.long, device=self.device)
        am = torch.ones_like(x)
        mm = {}
        if br.image is not None:
            mm["pixel_values"] = br.image.pixel_values.to(self.device)
            mm["image_grid_thw"] = br.image.image_grid_thw.to(self.device)
        return x, am, mm

    def generate(self, sess, br, max_new_tokens: int) -> GenOut:
        import torch
        from transformers import LogitsProcessorList

        x, am, mm = self._tensors(br)
        hook = _make_timing_hook()
        with torch.inference_mode():
            torch.cuda.synchronize()
            t_ready = time.perf_counter()
            out = self.model.generate(input_ids=x, attention_mask=am, **mm, max_new_tokens=int(max_new_tokens),
                                      do_sample=False, temperature=None,
                                      logits_processor=LogitsProcessorList([hook]))
            torch.cuda.synchronize()
            t_end = time.perf_counter()
        ids = [int(t) for t in out[0, x.shape[1]:].tolist()]
        prefill = decode = None
        if hook.t_first is not None:
            prefill = hook.t_first - t_ready
            decode = t_end - hook.t_first
        return GenOut(ids=ids, prefill_s=prefill, decode_s=decode, kv=null_kv(), hook_calls=hook.n_calls,
                      generate_s=t_end - t_ready)

    def positions(self, x, am, grid=None):
        """Explicit mRoPE positions [3, 1, L] for the full ids (text-only: arange)."""
        pos, _delta = self.model.model.get_rope_index(x, grid, None, attention_mask=am)
        return pos

    def readout(self, sess, br) -> ReadoutOut:
        import torch

        x, am, mm = self._tensors(br)
        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pos = self.positions(x, am, mm.get("image_grid_thw"))
            out = self.model(input_ids=x, attention_mask=am, position_ids=pos, use_cache=False, logits_to_keep=1,
                             **mm)
            last = out.logits[0, -1].float()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            last = last.cpu()
        return ReadoutOut(last_logits=last, prefill_s=dt, kv=null_kv())


def _lcp(a: list, b: list) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class AKVBackend(RecomputeBackend):
    """v8 (user, 2026-12-09): B continues on A's KV (backend 'a_kv'; used with b_context 'after_a').

    A: as RecomputeBackend.generate, but the DynamicCache that generate() built is KEPT per session
       (prompt ids + generated ids except the last one, whose KV generate never computes).
    B: if the branch starts with those ids (longest common prefix L, after which no image token
       follows), the cache is cropped to L and only br.ids[L:] (b_turn, cands, question, tail) is
       prefilled, with the explicit mRoPE positions of the full ids sliced at L; afterwards the cache
       is cropped back to L, so every B call of the step reuses the same prefix. Otherwise: a full
       recompute (as S2). The screen's vision tokens are never recomputed by B.
    The kept cache is dropped at commit / close and replaced by the next A call.
    OP (v8 cascade, 2026-12-10): same prefix reuse as B, then a greedy decode on the cache (text positions
    continue by +1 on all three mRoPE axes), then the cache is cropped back to L. Otherwise: full recompute.
    Call record kv: reused_tokens = L (B), saved_tokens = cached tokens (A).
    """

    name = "a_kv"

    def __init__(self, model, st):
        super().__init__(model, st)
        self._a: dict[str, dict] = {}

    def _drop(self, sess) -> None:
        self._a.pop(getattr(sess, "session_id", None), None)

    def _prefix(self, sess, br):
        """(entry, L) when br continues the kept A prefix (no image token after L), else None."""
        ent = self._a.get(sess.session_id)
        ids = br.ids
        if ent is None or br.image is None:
            return None
        L = _lcp(ent["ids"], ids)
        if L == 0 or L >= len(ids) or self.st.image_pad in ids[L:] or self.st.vision_end in ids[L:]:
            return None
        return ent, L

    def _build_p(self, sess, br) -> float:
        """v4: compute and keep the KV of the step prefix P = br.ids[:p_len] (trunk, screen, screen elements) when the
        kept entry does not already cover it; V and A of the same step then branch from it. Returns seconds spent."""
        import torch
        from transformers import DynamicCache

        p_len = int(br.meta.get("p_len") or 0)
        ent = self._a.get(sess.session_id)
        if p_len <= 0 or br.image is None:
            return 0.0
        if ent is not None and _lcp(ent["ids"], br.ids) >= p_len:
            return 0.0
        self._drop(sess)
        ids = br.ids[:p_len]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        am = torch.ones_like(x)
        grid = br.image.image_grid_thw.to(self.device)
        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pos = self.positions(x, am, grid)
            cache = DynamicCache()
            self.model(input_ids=x, attention_mask=am, position_ids=pos, past_key_values=cache, use_cache=True,
                       logits_to_keep=1, pixel_values=br.image.pixel_values.to(self.device), image_grid_thw=grid)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        self._a[sess.session_id] = {"cache": cache, "ids": list(ids), "step": br.step, "built": "P"}
        return dt

    @staticmethod
    def _cap_at_p(sess, br, L: int) -> int:
        """v5 prefix_mode 'shared': V and the recovery call branch from P exactly (the tokens after P that they share
        with A's instruction are recomputed, a few tokens), so their result does not depend on whether A ran first
        on this step (otherwise those tokens come from A's prefill: same ids and positions, other bf16 rounding)."""
        cfg = getattr(sess, "config", None)
        p_len = int(br.meta.get("p_len") or 0)
        if getattr(cfg, "prefix_mode", "legacy") == "shared" and p_len > 0 \
                and (br.kind == "V" or br.meta.get("stage") == "recovery"):
            return min(L, p_len)
        return L

    def build_prefix(self, sess, br) -> float:
        """v5 prefix_mode 'shared': build (or keep) the KV of the step prefix P of `br` before A's call. Seconds spent
        (0.0 if the kept entry already covers P)."""
        return self._build_p(sess, br)

    def _generate_on_prefix(self, br, ent, L, max_new_tokens: int, keep: bool = False) -> GenOut:
        import torch

        ids = br.ids
        cache = ent["cache"]
        before = int(cache.get_seq_length())
        eos = set(self.st.eos_ids)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        am = torch.ones_like(x)
        gen = []
        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if before > L:
                cache.crop(L)
                ent["ids"] = ent["ids"][:L]
            pos = self.positions(x, am, br.image.image_grid_thw.to(self.device))
            out = self.model(input_ids=x[:, L:], attention_mask=am, position_ids=pos[:, :, L:],
                             past_key_values=cache, use_cache=True, logits_to_keep=1)
            tok = int(out.logits[0, -1].argmax())
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            gen.append(tok)
            nxt = pos[:, :, -1:] + 1
            while tok not in eos and len(gen) < int(max_new_tokens):
                am = torch.cat([am, torch.ones((1, 1), dtype=am.dtype, device=am.device)], dim=1)
                out = self.model(input_ids=torch.tensor([[tok]], device=self.device), attention_mask=am,
                                 position_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                tok = int(out.logits[0, -1].argmax())
                gen.append(tok)
                nxt = nxt + 1
            if keep:     # v4: an A call on the kept prefix keeps its own KV (prompt + output) for B
                ent["ids"] = list(ids) + gen[:-1]
            else:
                cache.crop(L)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
        after = int(cache.get_seq_length())
        return GenOut(ids=gen, prefill_s=t1 - t0, decode_s=t2 - t1,
                      kv=KVStats(reused_tokens=L, cache_len_before=before, cache_len_after=after,
                                 saved_tokens=after if keep else 0), hook_calls=len(gen),
                      generate_s=t2 - t0)

    def generate(self, sess, br, max_new_tokens: int) -> GenOut:
        if br.kind == "OP":
            p = self._prefix(sess, br)
            if p is not None:
                return self._generate_on_prefix(br, p[0], p[1], max_new_tokens)
            return super().generate(sess, br, max_new_tokens)
        if br.kind != "A":
            return super().generate(sess, br, max_new_tokens)
        # v4: A on the kept prefix P of this step (built by a V call, or a previous A call of the step: a repair)
        p_len = int(br.meta.get("p_len") or 0)
        ent = self._a.get(sess.session_id)
        if p_len > 0 and ent is not None and ent.get("step") == br.step:
            L = self._cap_at_p(sess, br, _lcp(ent["ids"], br.ids))
            if L >= p_len and L < len(br.ids) and self.st.image_pad not in br.ids[L:] \
                    and self.st.vision_end not in br.ids[L:]:
                return self._generate_on_prefix(br, ent, L, max_new_tokens, keep=True)
        import torch
        from transformers import LogitsProcessorList

        self._drop(sess)
        x, am, mm = self._tensors(br)
        hook = _make_timing_hook()
        with torch.inference_mode():
            torch.cuda.synchronize()
            t_ready = time.perf_counter()
            out = self.model.generate(input_ids=x, attention_mask=am, **mm, max_new_tokens=int(max_new_tokens),
                                      do_sample=False, temperature=None, use_cache=True,
                                      return_dict_in_generate=True,
                                      logits_processor=LogitsProcessorList([hook]))
            torch.cuda.synchronize()
            t_end = time.perf_counter()
        seq = [int(t) for t in out.sequences[0].tolist()]
        ids = seq[x.shape[1]:]
        cache = out.past_key_values
        n = int(cache.get_seq_length())
        self._a[sess.session_id] = {"cache": cache, "ids": seq[:n], "step": br.step}
        prefill = decode = None
        if hook.t_first is not None:
            prefill = hook.t_first - t_ready
            decode = t_end - hook.t_first
        return GenOut(ids=ids, prefill_s=prefill, decode_s=decode,
                      kv=KVStats(saved_tokens=n, cache_len_after=n), hook_calls=hook.n_calls,
                      generate_s=t_end - t_ready)

    def readout(self, sess, br) -> ReadoutOut:
        import torch

        p_s = self._build_p(sess, br) if br.kind == "V" else 0.0
        ent = self._a.get(sess.session_id)
        ids = br.ids
        if ent is None or br.image is None:
            return super().readout(sess, br)
        L = self._cap_at_p(sess, br, _lcp(ent["ids"], ids))
        if L == 0 or L >= len(ids) or self.st.image_pad in ids[L:] or self.st.vision_end in ids[L:]:
            return super().readout(sess, br)
        cache = ent["cache"]
        before = int(cache.get_seq_length())
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        am = torch.ones_like(x)
        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if before > L:
                cache.crop(L)
                ent["ids"] = ent["ids"][:L]
            pos = self.positions(x, am, br.image.image_grid_thw.to(self.device))
            out = self.model(input_ids=x[:, L:], attention_mask=am, position_ids=pos[:, :, L:],
                             past_key_values=cache, use_cache=True, logits_to_keep=1)
            last = out.logits[0, -1].float()
            cache.crop(L)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            last = last.cpu()
        # v5: the P build is reported apart (p_build_s); prefill_s is the V suffix only
        return ReadoutOut(last_logits=last, prefill_s=dt, p_build_s=p_s,
                          kv=KVStats(reused_tokens=L, cache_len_before=before, cache_len_after=L,
                                     saved_tokens=L if p_s else 0))

    def on_commit(self, sess, appended):
        self._drop(sess)
        return null_kv()

    def on_close(self, sess):
        self._drop(sess)
        return None


class TrunkKVBackend(NoKVHooks):
    """S3 placeholder (contract 5.8): trunk DynamicCache in sess.kv, zero-copy forks per branch."""

    name = "trunk_kv"

    def __init__(self, *a, **kw):
        raise NotImplementedError("the trunk_kv backend is S3 work (contract 5.8); use backend='recompute'")
