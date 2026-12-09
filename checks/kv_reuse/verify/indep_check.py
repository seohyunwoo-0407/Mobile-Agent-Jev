#!/usr/bin/env python
"""Independent re-check of the kv-finish report (verifier's own model-call logic).

Only the prompt TEXT builders are imported from check_kv_reuse.py (so that the report's
"prompt 2" text case can be reproduced); every model call, position construction, cache
handling, decode loop and comparison below is written independently.

One process, one GPU. bf16 first, then the same weights converted to float32 for a short tail.
Writes only verify/indep_check.json and verify/indep_check.log.
"""
import copy, glob, json, os, sys, time, traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
KV = os.path.dirname(HERE)
sys.path.insert(0, KV)
sys.dont_write_bytecode = True
import check_kv_reuse as C  # noqa: E402  (patches transformers.models.qwen3_vl.__path__, asserts module origin)
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402
import transformers.models.qwen3_vl.modeling_qwen3_vl as qmod  # noqa: E402

assert os.path.realpath(qmod.__file__).startswith(os.path.realpath(C.QSRC) + os.sep)

OUT = os.path.join(HERE, "indep_check.json")
LOG = open(os.path.join(HERE, "indep_check.log"), "w")
R = {"modeling_file": qmod.__file__}


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


def save():
    json.dump(R, open(OUT, "w"), indent=1)


SHOT_DIR = os.path.join(C.OLD, "result/vision_overlap/vision_overlap_fixed_prefill_layer1_alltasks_vision_prefill_l1_20261028_v1/screenshots")
shots = sorted(glob.glob(os.path.join(SHOT_DIR, "*.png")))
assert len(shots) > 800
their = set(os.path.basename(p) for p in sorted(glob.glob(os.path.join(C.SHOT_DIR, "*.png")))[::37][:32])
picks = [p for p in (shots[211], shots[733], shots[1017]) if os.path.basename(p) not in their]
R["screenshots"] = [os.path.basename(p) for p in picks]

proc = AutoProcessor.from_pretrained(C.MODEL_PATH)
tk = proc.tokenizer
VS = tk.convert_tokens_to_ids("<|vision_start|>")
VE = tk.convert_tokens_to_ids("<|vision_end|>")
IPAD = tk.convert_tokens_to_ids("<|image_pad|>")
LET = [tk.encode(ch, add_special_tokens=False) for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
assert all(len(x) == 1 for x in LET)
LET = [x[0] for x in LET]
R["letter_ids"] = LET
low = [tk.encode(ch, add_special_tokens=False) for ch in "abcdefghijklmnopqrstuvwxyz"]
dig = [tk.encode(ch, add_special_tokens=False) for ch in "0123456789"]
R["lowercase_single_token"] = all(len(x) == 1 for x in low)
R["digits_single_token"] = all(len(x) == 1 for x in dig)
R["lowercase_ids"] = [x[0] for x in low]
R["digit_ids"] = [x[0] for x in dig]
R["all_62_labels_distinct_ids"] = len(set(LET + [x[0] for x in low] + [x[0] for x in dig])) == 62

assert torch.cuda.is_available()
free, total = torch.cuda.mem_get_info(0)
assert total - free < 1 * 2**30, "GPU not idle"
dev = torch.device("cuda:0")
t0 = time.time()
model = Qwen3VLForConditionalGeneration.from_pretrained(C.MODEL_PATH, torch_dtype="auto", device_map={"": 0}).eval()
core = model.model
EOS = model.generation_config.eos_token_id
EOS = list(EOS) if isinstance(EOS, (list, tuple)) else [EOS]
R["load_s"] = time.time() - t0
R["gen_config"] = model.generation_config.to_dict()
log("loaded", model.dtype, R["load_s"])


def ten(ids):
    return torch.tensor([ids], device=dev)


def seqpos(a, b):
    return torch.arange(a, b, device=dev)[None, None, :].repeat(3, 1, 1)


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@torch.no_grad()
def run(ids, cache=None, pos=None, am=None, pv=None, grid=None):
    o = model(input_ids=ten(ids), past_key_values=cache, position_ids=pos, attention_mask=am,
              pixel_values=pv, image_grid_thw=grid, use_cache=True)
    return o.logits[0].float(), o.past_key_values


def kv_equal(c, snap, n):
    return all(torch.equal(l.keys[..., :n, :], k) and torch.equal(l.values[..., :n, :], v)
               for l, (k, v) in zip(c.layers, snap))


def stats(a, b):
    d = (a - b).abs()
    pm = d.max(-1).values
    return {"n": int(a.shape[0]), "max": float(d.max()), "last": float(d[-1].max()),
            "median_pos_max": float(pm.median()), "argmax_mismatch": int((a.argmax(-1) != b.argmax(-1)).sum()),
            "last_argmax_equal": bool(a[-1].argmax() == b[-1].argmax()), "worst_pos_from_end": int(a.shape[0] - 1 - int(pm.argmax()))}


def letters(a_last, b_last):
    la, lb = a_last[LET], b_last[LET]
    pa, pb = la.softmax(-1), lb.softmax(-1)
    s = lb.sort(descending=True).values
    return {"logit_max_diff": float((la - lb).abs().max()), "prob_max_diff": float((pa - pb).abs().max()),
            "argmax_reuse": int(la.argmax()), "argmax_full": int(lb.argmax()), "full_margin": float(s[0] - s[1])}


@torch.no_grad()
def my_greedy(cache, last_logits, start_pos, max_new):
    out, margins = [], []
    lg = last_logits
    for i in range(max_new):
        t2 = lg.float().topk(2).values
        margins.append(float(t2[0] - t2[1]))
        nxt = int(lg.argmax())
        out.append(nxt)
        if nxt in EOS or len(out) == max_new:
            break
        o = model(input_ids=ten([nxt]), past_key_values=cache, use_cache=True,
                  position_ids=torch.full((3, 1, 1), start_pos + i, device=dev, dtype=torch.long))
        lg = o.logits[0, -1]
    return out, margins


@torch.no_grad()
def stock_generate(ids, max_new, **kw):
    x = ten(ids)
    o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                       temperature=None, top_p=None, top_k=None, **kw)
    return o[0, len(ids):].tolist()


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def text_case(i, tag):
    """Report's text prompt i (agent-B prompt): ref / explicit-4D-mask / reuse, PAIRWISE."""
    r = {}
    tr_text = C.trunk_text(i)
    full = proc.apply_chat_template(C.conv_text(tr_text + C.suffix_B(i)), tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
    other = proc.apply_chat_template(C.conv_text(tr_text + C.suffix_summary(i)), tokenize=True, add_generation_prompt=True,
                                     return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
    L = len(full)
    T = lcp(full, other)            # shared trunk = longest common token prefix of two different continuations
    K = L - T
    r.update(L=L, T=T, K=K)
    ones = torch.ones(1, L, dtype=torch.long, device=dev)
    ref, _ = run(full, am=ones)
    ref2, _ = run(full, am=ones)
    r["ref_repeat_bit_exact"] = bool(torch.equal(ref, ref2)); del ref2
    m4 = torch.ones(L, L, dtype=torch.bool, device=dev).tril()[None, None]
    msk, _ = run(full, pos=seqpos(0, L), am=m4)
    _, trunk = run(full[:T], pos=seqpos(0, T))
    snap = [(l.keys.clone(), l.values.clone()) for l in trunk.layers]
    assert trunk.get_seq_length() == T
    reu, c2 = run(full[T:], cache=trunk, pos=seqpos(T, L))
    r["same_cache_object"] = c2 is trunk
    r["cache_len_after"] = trunk.get_seq_length()
    assert reu.shape[0] == K
    a, b, c = ref[-K:], msk[-K:], reu
    r["reuse_vs_ref"] = stats(c, a)
    r["mask4d_vs_ref"] = stats(b, a)
    r["reuse_vs_mask4d"] = stats(c, b)
    # the worst position of reuse-vs-ref: is the reference the odd one out?
    w = int((c - a).abs().max(-1).values.argmax())
    r["worst_pos"] = {"from_end": K - 1 - w, "reuse_vs_ref": float((c[w] - a[w]).abs().max()),
                      "mask4d_vs_ref": float((b[w] - a[w]).abs().max()), "reuse_vs_mask4d": float((c[w] - b[w]).abs().max()),
                      "ref_top1": float(a[w].max()), "ref_margin": float(a[w].topk(2).values[0] - a[w].topk(2).values[1]),
                      "rank_in_ref_of_worst_token": int((a[w] > a[w][(c[w] - a[w]).abs().argmax()]).sum()),
                      "prob_max_diff_reuse_vs_ref": float((c[w].softmax(-1) - a[w].softmax(-1)).abs().max()),
                      "token_at_pos": tk.decode([full[T + w]]), "ref_top1_token": tk.decode([int(a[w].argmax())])}
    # softmax-level view over all compared positions
    r["prob_max_diff_all_positions_reuse_vs_ref"] = float((c.softmax(-1) - a.softmax(-1)).abs().max())
    r["letters_reuse_vs_ref"] = letters(c[-1], a[-1])
    # crop back, check bit-identity, run again -> deterministic?
    trunk.crop(T)
    r["crop_bit_identical"] = kv_equal(trunk, snap, T) and trunk.get_seq_length() == T
    reu2, _ = run(full[T:], cache=copy.deepcopy(trunk), pos=seqpos(T, L))
    r["reuse_repeat_bit_exact"] = bool(torch.equal(reu2, reu))
    r["trunk_len_after_deepcopy_branch"] = trunk.get_seq_length()
    # negative control: same cached call without position_ids
    core.rope_deltas = None
    bad, _ = run(full[T:], cache=copy.deepcopy(trunk))
    r["neg_no_position_ids_vs_ref"] = stats(bad, a)
    core.rope_deltas = None
    R[tag] = r
    log(tag, json.dumps(r))
    save()


def image_case(path, i_trunk, tag, max_new=64, extras=True, do_B=True):
    r = {"screenshot": os.path.basename(path)}
    img = Image.open(path).convert("RGB")
    r["image_size"] = list(img.size)
    tr_text = C.trunk_text(i_trunk)
    enc = proc.apply_chat_template(C.conv_image(tr_text, img, C.A_INSTR), tokenize=True, add_generation_prompt=True,
                                   return_dict=True, return_tensors="pt").to(dev)
    ids = enc["input_ids"][0].tolist()
    pv, grid = enc["pixel_values"], enc["image_grid_thw"]
    L = len(ids)
    T = ids.index(VS)
    n_img = ids.count(IPAD)
    tail = L - ids.index(VE)
    r.update(L=L, T=T, n_img=n_img, tail=tail, grid=grid[0].tolist())
    P, delta = core.get_rope_index(enc["input_ids"], grid, None, attention_mask=enc["attention_mask"])
    r["rope_delta"] = int(delta.flatten()[0]); r["P_max"] = int(P.max())
    r["trunk_pos_is_arange"] = bool(torch.equal(P[..., :T], seqpos(0, T)))
    ref, _ = run(ids, am=enc["attention_mask"], pv=pv, grid=grid)
    ref = ref[-tail:].clone()
    _, trunk = run(ids[:T], pos=seqpos(0, T))
    snap = [(l.keys.clone(), l.values.clone()) for l in trunk.layers]
    br = copy.deepcopy(trunk)
    t = time.perf_counter()
    reu, _ = run(ids[T:], cache=br, pos=P[..., T:], pv=pv, grid=grid)
    torch.cuda.synchronize(); r["reuse_prefill_s"] = time.perf_counter() - t
    reu = reu[-tail:].clone()
    r["reuse_vs_ref_tail"] = stats(reu, ref)
    r["trunk_untouched"] = kv_equal(trunk, snap, T) and trunk.get_seq_length() == T
    r["branch_len"] = br.get_seq_length()
    # generation: stock generate on the full prompt vs own loop on the reused cache
    core.rope_deltas = None
    t = time.perf_counter()
    g_ref = stock_generate(ids, max_new, pixel_values=pv, image_grid_thw=grid)
    r["stock_generate_s"] = time.perf_counter() - t
    core.rope_deltas = None
    t = time.perf_counter()
    g_reu, margins = my_greedy(br, reu[-1], int(P.max()) + 1, max_new)
    torch.cuda.synchronize(); r["reuse_decode_s"] = time.perf_counter() - t
    fd = first_diff(g_reu, g_ref)
    r["gen"] = {"len_ref": len(g_ref), "len_reuse": len(g_reu), "identical": g_reu == g_ref, "first_diff": fd,
                "reuse_margin_at_first_diff": (margins[fd] if fd is not None and fd < len(margins) else None),
                "min_reuse_margin": min(margins), "ref_text": tk.decode(g_ref)[:240], "reuse_text": tk.decode(g_reu)[:240]}
    del br
    if extras:
        # wrong positions (token index instead of M-RoPE index) must show up
        bad, _ = run(ids[T:], cache=copy.deepcopy(trunk), pos=seqpos(T, L), pv=pv, grid=grid)
        r["neg_sequential_positions"] = stats(bad[-tail:], ref)
        # stock generate handed the trunk cache with the image in the continuation
        try:
            core.rope_deltas = None
            x = ten(ids)
            with torch.no_grad():
                model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=4, do_sample=False,
                               temperature=None, top_p=None, top_k=None, past_key_values=copy.deepcopy(trunk),
                               pixel_values=pv, image_grid_thw=grid)
            r["stock_generate_with_trunk_cache"] = "ran without error"
        except Exception as e:  # noqa: BLE001
            r["stock_generate_with_trunk_cache"] = repr(e)[:200]
        core.rope_deltas = None
        # image split across two forward calls (report: read, not run)
        try:
            cut = T + 1 + n_img // 2
            c = copy.deepcopy(trunk)
            run(ids[T:cut], cache=c, pos=P[..., T:cut], pv=pv, grid=grid)
            r["image_split_across_calls"] = "ran without error"
        except Exception as e:  # noqa: BLE001
            r["image_split_across_calls"] = repr(e)[:200]
    if do_B:
        # agent-B branch on the same trunk, letters only
        fullb = proc.apply_chat_template(C.conv_text(tr_text + C.suffix_B(i_trunk)), tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
        r["B_trunk_is_prefix"] = fullb[:T] == ids[:T]
        Lb = len(fullb)
        refb, _ = run(fullb, am=torch.ones(1, Lb, dtype=torch.long, device=dev))
        reub, _ = run(fullb[T:], cache=copy.deepcopy(trunk), pos=seqpos(T, Lb))
        r["B_letters"] = letters(reub[-1], refb[-1])
        r["B_last_full_vocab_max_diff"] = float((reub[-1] - refb[-1]).abs().max())
        r["B_suffix_tokens"] = Lb - T
    core.rope_deltas = None
    R[tag] = r
    log(tag, json.dumps(r))
    save()
    del trunk, snap
    torch.cuda.empty_cache()


try:
    t_all = time.time()
    # ---------------- bf16
    text_case(2, "bf16_text_prompt2")
    text_case(4, "bf16_text_prompt4")
    image_case(picks[0], 1, "bf16_image_0")
    image_case(picks[1], 3, "bf16_image_1", extras=False)
    image_case(picks[2], 2, "bf16_image_2", extras=False)
    R["bf16_seconds"] = time.time() - t_all
    R["bf16_peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
    log("bf16 done", R["bf16_seconds"])
    # ---------------- float32 tail (same weights, upcast)
    t_f = time.time()
    model.float()
    torch.cuda.empty_cache()
    assert model.dtype == torch.float32
    text_case(2, "fp32_text_prompt2")
    image_case(picks[1], 3, "fp32_image_1", extras=False, do_B=True)
    R["fp32_seconds"] = time.time() - t_f
    R["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
    R["total_seconds"] = time.time() - t_all
    log("done", R["total_seconds"])
    save()
except Exception:
    R["error"] = traceback.format_exc()
    log(R["error"])
    save()
    raise
