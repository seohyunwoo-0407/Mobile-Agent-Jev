"""Label readout math (contract section 5.4).

Reimplementation of the single-position readout of so1 (J/third_party/open-alternative-jev,
package so1, Apache-2.0): log-softmax over the full vocabulary at the last prompt position,
then a softmax restricted to the offered label ids. so1 hard-codes use_cache=False, a
single-turn layout and 26 options; here the logits come from any backend and the label set
is given by the caller.
"""
from __future__ import annotations


def _r(x, nd):
    return None if x is None else round(float(x), nd)


def label_readout(last_logits, label_ids: list[int], tok) -> dict:
    """last_logits: torch.Tensor [vocab] (any dtype/device; converted to float32 CPU).

    tok: anything with decode(list[int]) -> str (a SegTokenizer or HF tokenizer).
    Returns plain python values (rounded as the contract asks: probs 6, logits 4).
    """
    import torch

    if not label_ids:
        raise ValueError("label_readout needs at least one label id")
    x = last_logits.detach().to("cpu", torch.float32).reshape(-1)
    idx = torch.tensor(list(label_ids), dtype=torch.long)
    logp = torch.log_softmax(x, dim=-1)
    p_full = logp.exp()
    label_logits = x[idx]
    probs = torch.softmax(label_logits, dim=-1)
    pl = probs.tolist()
    best = max(pl)
    choice = next(i for i, p in enumerate(pl) if p == best)   # ties -> lowest index
    srt = sorted(pl, reverse=True)
    margin = 1.0 if len(pl) == 1 else srt[0] - srt[1]
    label_mass = float(p_full[idx].sum())
    masked = p_full.clone()
    masked[idx] = -1.0
    tn = int(masked.argmax())
    top5_p, top5_i = torch.topk(p_full, 5)

    def text(i):
        try:
            return tok.decode([int(i)])
        except Exception:  # noqa: BLE001
            return None

    return {
        "label_ids": [int(i) for i in label_ids],
        "label_logits": [_r(v, 4) for v in label_logits.tolist()],
        "probs": [_r(v, 6) for v in pl],
        "probs_raw": pl,                       # unrounded (engine-internal; not logged)
        "choice_index": choice,
        "confidence": _r(pl[choice], 6),
        "margin": _r(margin, 6),
        "label_mass": _r(label_mass, 6),
        "top_nonlabel": {"id": tn, "text": text(tn), "prob": _r(p_full[tn], 6)},
        "top5": [{"id": int(i), "text": text(i), "prob": _r(p, 6)}
                 for p, i in zip(top5_p.tolist(), top5_i.tolist())],
    }
