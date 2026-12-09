"""Independent re-check of the jev-so1 report's GPU claims. Read-only w.r.t. everything but this directory."""
import os, sys, time, copy, json, traceback
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.dont_write_bytecode = True
J = "/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev"
sys.path.insert(0, J + "/third_party/open-alternative-jev")
import torch
import transformers.models.qwen3_vl as pkg
pkg.__path__ = [J + "/qwen3_vl"]
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import transformers.models.qwen3_vl.modeling_qwen3_vl as M
assert M.__file__.startswith(J + "/qwen3_vl"), M.__file__
print("modeling file:", M.__file__, flush=True)
import so1
from so1 import Decider, Choice, PromptBuilder
from so1.backends.hf import HFBackend
assert so1.__file__.startswith(J + "/third_party"), so1.__file__

R = {}
t0 = time.time()
MODEL = "mPLUG/GUI-Owl-1.5-8B-Instruct"
model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL)
tok = processor.tokenizer
print("load s", round(time.time() - t0, 1), "dtype", next(model.parameters()).dtype, "class", type(model).__name__, flush=True)
dev = next(model.parameters()).device

STATE = ("Task: Create a new note in Markor named 'groceries' with the text 'milk, eggs'.\n"
         "Update 1: Observation: Markor file list is open. Plan: tap the plus button, fill the name, confirm. Next: open the new-file dialog. Argument: none. Status: in progress\n"
         "Action 1: click \"Create a new file or folder\" (ImageButton)\n"
         "Update 2: Observation: The New file dialog is open with an empty Name field, a Type dropdown, Cancel and OK buttons. "
         "Plan: enter the file name, press OK, then type the text. Next: enter the file name into the Name field. Argument: groceries. Status: in progress")
ACTIONS = ["click", "long_press", "type", "swipe up", "swipe down", "swipe left", "swipe right", "back", "home", "open_app", "answer", "wait"]
ELEMS = ['"New file" (TextView)', '"Name" (EditText)', '"Type" (Spinner)', '"Markdown" (TextView)', '"Template" (Spinner)', '"Empty file" (TextView)',
         '"Extension" (EditText)', '"Folder" (Button)', '"Cancel" (Button)', '"OK" (Button)', '"Encrypt" (CheckBox)', '"Quicknote" (TextView)',
         '"To-Do" (TextView)', '"More" (ImageView)', '"Search" (ImageButton)', '"Navigate up" (ImageButton)']
Q1 = Choice("Which action type should be executed next?", ACTIONS, name="q1")
Q2 = Choice("Which element should the action target?", ELEMS, name="q2")
assert Q1.n == 12 and Q2.n == 16


def sec(name):
    print("\n==== " + name + " ====", flush=True)


def sync():
    torch.cuda.synchronize()


try:
    sec("T1 so1 unmodified")
    be = HFBackend(model, tok, batch_size=1)
    dec = Decider(be)
    out = {}
    for mode in ("packed", "separate"):
        sync(); t = time.perf_counter(); ds = dec.decide(STATE, [Q1, Q2], mode=mode); sync(); cold = time.perf_counter() - t
        sync(); t = time.perf_counter(); ds = dec.decide(STATE, [Q1, Q2], mode=mode); sync(); warm = time.perf_counter() - t
        out[mode] = ds
        for d in ds:
            print(f"[{mode}] {d.question.name}: choice={d.choice!r} idx={d.index} conf={d.confidence:.4f} sum={sum(d.probabilities):.6f}")
        print(f"[{mode}] first call {cold:.3f}s second call {warm:.3f}s")
        R[f"so1_{mode}"] = [dict(choice=d.choice, conf=d.confidence) for d in ds]
        R[f"so1_{mode}_time"] = [cold, warm]
    print("supports_logits_to_keep:", be._supports_logits_to_keep)
    R["logits_to_keep"] = be._supports_logits_to_keep
    # permutations / reversed
    d2 = dec.decide(STATE, [Q1, Q2], mode="separate", permutations=2)
    print("permutations=2:", [(d.choice, round(d.confidence, 4)) for d in d2])
    rev = dec.decide(STATE, [Choice(Q1.question, ACTIONS[::-1]), Choice(Q2.question, ELEMS[::-1])], mode="separate")
    print("reversed order:", [(d.choice, d.index, round(d.confidence, 4)) for d in rev])
    R["perm2"] = [(d.choice, d.confidence) for d in d2]; R["reversed"] = [(d.choice, d.index, d.confidence) for d in rev]
    # batch padding: batch_size 8 in separate mode pads q1 with q2
    be8 = HFBackend(model, tok, batch_size=8)
    d8 = Decider(be8).decide(STATE, [Q1, Q2], mode="separate")
    pd = [max(abs(a - b) for a, b in zip(x.probabilities, y.probabilities)) for x, y in zip(d8, out["separate"])]
    print("separate batch_size=8 (right-padded) vs batch_size=1 max|dprob|:", pd, [d.choice for d in d8])
    R["pad_batch_dprob"] = pd

    sec("T1b independent readout check (does so1 read the last position?)")
    pb = PromptBuilder(tok)
    lab26 = list(pb.label_ids(26))
    with torch.inference_mode():
        for q, dsep in zip((Q1, Q2), out["separate"]):
            p = pb.separate(STATE, [q])[0]
            ids = torch.tensor([p.ids], device=dev)
            full = model(input_ids=ids, use_cache=False).logits[0].float()
            mine = full[-1, lab26[:q.n]].cpu().tolist()
            diff = max(abs(a - b) for a, b in zip(mine, dsep.raw_scores))
            diff_first = max(abs(a - b) for a, b in zip(full[0, lab26[:q.n]].cpu().tolist(), dsep.raw_scores))
            print(f"{q.name}: len={len(p.ids)} pos={p.positions} max|so1 raw - my last-pos logits|={diff:.4f} (vs position 0: {diff_first:.2f})")
            R[f"readout_diff_{q.name}"] = diff
            pr = torch.softmax(full[-1], -1)
            mass = pr[lab26[:q.n]].sum().item(); mass26 = pr[lab26].sum().item()
            sp = [tok.encode(" " + c, add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:q.n]]
            top = torch.topk(pr, 6)
            print(f"{q.name}: full-vocab mass on {q.n} labels={mass:.5f} on all 26 letters={mass26:.5f} on ' X' variants={pr[sp].sum().item():.2e}")
            print("   top6:", [(tok.decode([i]), round(v, 5)) for v, i in zip(top.values.tolist(), top.indices.tolist())])
            R[f"mass_{q.name}"] = mass
        pk = pb.packed(STATE, [Q1, Q2])
        full = model(input_ids=torch.tensor([pk.ids], device=dev), use_cache=False).logits[0].float()
        for j, q in enumerate((Q1, Q2)):
            mine = full[pk.positions[j], lab26[:q.n]].cpu().tolist()
            print(f"packed {q.name}: max|so1 raw - my logits at pos {pk.positions[j]}|=", round(max(abs(a - b) for a, b in zip(mine, out['packed'][j].raw_scores)), 4))
except Exception:
    traceback.print_exc()


def kvlen(c):
    return c.get_seq_length()


def kv0(c, i):
    if hasattr(c, "layers"):
        return c.layers[i].keys, c.layers[i].values
    return c.key_cache[i], c.value_cache[i]


def kv_suite(tag):
    """prefix cached (60 %), suffix forwarded with past_key_values under different position arguments."""
    res = {}
    pb = PromptBuilder(tok)
    lab26 = list(pb.label_ids(26))
    with torch.inference_mode():
        for q in (Q1, Q2):
            p = pb.separate(STATE, [q])[0]
            ids = torch.tensor([p.ids], device=dev); L = ids.shape[1]; k = int(0.6 * L)
            ref = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            ref2 = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            refp = torch.softmax(ref[lab26[:q.n]], -1)
            pre = model(input_ids=ids[:, :k], use_cache=True)
            pkv = pre.past_key_values
            assert kvlen(pkv) == k
            k0 = kv0(pkv, 0)[0].clone(); k35 = kv0(pkv, 35)[1].clone()
            pos = torch.arange(k, L, device=dev)
            variants = {
                "none": {},
                "position_ids[3,1,S]": {"position_ids": pos.view(1, 1, -1).expand(3, 1, -1)},
                "position_ids[1,S]": {"position_ids": pos.view(1, -1)},
                "cache_position": {"cache_position": pos},
                "position_ids+attn_mask[1,L]": {"position_ids": pos.view(1, 1, -1).expand(3, 1, -1), "attention_mask": torch.ones(1, L, dtype=torch.long, device=dev)},
            }
            print(f"-- {tag} {q.name}: L={L} prefix={k} suffix={L-k} rope_deltas(before)={getattr(model.model, 'rope_deltas', None)}  repeat-full max|dlogit|={(ref-ref2).abs().max().item():.4f}")
            for name, kw in variants.items():
                c = copy.deepcopy(pkv)
                try:
                    o = model(input_ids=ids[:, k:], past_key_values=c, use_cache=True, **kw)
                    lg = o.logits[0, -1].float()
                    dl = (lg - ref).abs().max().item()
                    dp = (torch.softmax(lg[lab26[:q.n]], -1) - refp).abs().max().item()
                    same = int(lg[lab26[:q.n]].argmax()) == int(ref[lab26[:q.n]].argmax())
                    print(f"   {name:30s} max|dlogit|={dl:8.4f} max|dprob(labels)|={dp:.5f} same_argmax={same} cache_len_after={kvlen(c)} same_obj={o.past_key_values is c}")
                    res[f"{q.name}/{name}"] = dict(dlogit=dl, dprob=dp, same=same)
                except Exception as e:
                    print(f"   {name:30s} ERROR {type(e).__name__}: {str(e)[:200]}")
                    res[f"{q.name}/{name}"] = "ERROR " + str(e)[:200]
            # original cache untouched by deepcopy runs?
            print("   original cache len still", kvlen(pkv), "keys unchanged:", torch.equal(kv0(pkv, 0)[0], k0), torch.equal(kv0(pkv, 35)[1], k35))
            # in-place growth + crop
            o = model(input_ids=ids[:, k:], past_key_values=pkv, use_cache=True, position_ids=pos.view(1, 1, -1).expand(3, 1, -1))
            lg_a = o.logits[0, -1].float()
            grown = kvlen(pkv)
            try:
                pkv.crop(k)
                ok = kvlen(pkv) == k and torch.equal(kv0(pkv, 0)[0], k0) and torch.equal(kv0(pkv, 35)[1], k35)
                o2 = model(input_ids=ids[:, k:], past_key_values=pkv, use_cache=True, position_ids=pos.view(1, 1, -1).expand(3, 1, -1))
                d = (o2.logits[0, -1].float() - lg_a).abs().max().item()
                print(f"   in-place: grown to {grown}; crop({k}) restores len+tensors exactly: {ok}; rerun after crop max|dlogit| vs first={d:.4f}")
                res[f"{q.name}/crop"] = dict(grown=grown, restored=ok, rerun_dlogit=d)
            except Exception as e:
                print("   crop ERROR", type(e).__name__, str(e)[:200])
    return res


try:
    sec("T3 KV prefix reuse, text only (rope_deltas from text prefill)")
    R["kv_text"] = kv_suite("text")
except Exception:
    traceback.print_exc()

try:
    sec("T4 stale rope_deltas: full prefill WITH an image first, then the same text-only KV suite")
    from PIL import Image
    import numpy as np
    img = Image.fromarray((np.random.RandomState(0).rand(448, 448, 3) * 255).astype("uint8"))
    text = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the screen."}]}],
                                         add_generation_prompt=True, tokenize=False)
    inp = processor(text=[text], images=[img], return_tensors="pt").to(dev)
    with torch.inference_mode():
        o = model(**inp, use_cache=False)
    print("image prefill: tokens", inp["input_ids"].shape[1], "rope_deltas now:", model.model.rope_deltas)
    R["rope_deltas_after_image"] = model.model.rope_deltas.tolist()
    # NOTE: kv_suite's own reference/prefix forwards are prefill calls and RESET rope_deltas (text -> 0).
    # So emulate the agent order explicitly: prefix (trunk) -> image call (A, full prefill) -> suffix (B).
    pb = PromptBuilder(tok); lab26 = list(pb.label_ids(26))
    with torch.inference_mode():
        for q in (Q1, Q2):
            p = pb.separate(STATE, [q])[0]
            ids = torch.tensor([p.ids], device=dev); L = ids.shape[1]; k = int(0.6 * L)
            ref = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            refp = torch.softmax(ref[lab26[:q.n]], -1)
            pkv = model(input_ids=ids[:, :k], use_cache=True).past_key_values
            model(**inp, use_cache=False)  # an image prefill in between (like a non-cached A call / baseline call)
            rd = model.model.rope_deltas
            pos = torch.arange(k, L, device=dev)
            for name, kw in {"cache_position": {"cache_position": pos}, "position_ids[3,1,S]": {"position_ids": pos.view(1, 1, -1).expand(3, 1, -1)}, "none": {}}.items():
                lg = model(input_ids=ids[:, k:], past_key_values=copy.deepcopy(pkv), use_cache=True, **kw).logits[0, -1].float()
                dl = (lg - ref).abs().max().item(); dp = (torch.softmax(lg[lab26[:q.n]], -1) - refp).abs().max().item()
                print(f"   {q.name} after image prefill (rope_deltas={rd.tolist()}): {name:22s} max|dlogit|={dl:8.4f} max|dprob|={dp:.5f}")
                R[f"stale/{q.name}/{name}"] = dict(dlogit=dl, dprob=dp)
except Exception:
    traceback.print_exc()

print("\npeak GPU GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), "total s", round(time.time() - t0, 1))
json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_check_result.json"), "w"), indent=1, default=str)
print("DONE")
