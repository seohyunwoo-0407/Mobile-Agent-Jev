#!/usr/bin/env python
"""KV-cache reuse check for GUI-Owl-1.5-8B (Qwen3-VL) with HF Transformers 4.57.0.

Question (spec 6.5): can a text-only "trunk" cache be cut and extended so that two
different continuations (agent A: image + instruction; agent B: update + candidates +
instruction) reuse it and give the same result as recomputing everything?

Tests
  T1  text continuation on a trunk cache vs one full run
  T2  crop / deep copy / zero-copy fork, then a DIFFERENT continuation vs a full run
  T3  image branch after a text trunk (agent A), logits + greedy generation
  T4  long text branch (agent B), logits restricted to the letters A-Z
  T5  trunk growth over 5 simulated steps

Run (model env):
  CUDA_VISIBLE_DEVICES=<one idle gpu> /home/hyeonrae/yes/envs/qwen3-vl/bin/python \
      check_kv_reuse.py --dtype bf16 --out result.json
  --dry        tokenizer / prompt construction checks only (no model, no GPU)
  --light      fewer generation variants (used for the float32 run)

Everything is written under the directory of this file.
"""
import argparse
import copy
import gc
import glob
import json
import os
import sys
import time
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
for _k in list(os.environ):
    if _k.startswith("QUANT_") or _k.startswith("KV_"):
        raise SystemExit(f"refusing to run with {_k} set: the model code would change behaviour")

HERE = os.path.dirname(os.path.abspath(__file__))
J = "/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev"
QSRC = os.path.join(J, "qwen3_vl")
OLD = "/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828"
SHOT_DIR = os.path.join(
    OLD, "result/vision_overlap/vision_overlap_fixed_decode4_alltasks_vision_decode4_all_20261030_v1/screenshots")
MODEL_PATH = "mPLUG/GUI-Owl-1.5-8B-Instruct"

import torch  # noqa: E402
import transformers  # noqa: E402
import transformers.models.qwen3_vl as _qpkg  # noqa: E402

assert "transformers.models.qwen3_vl.modeling_qwen3_vl" not in sys.modules
_qpkg.__path__ = [QSRC]
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
import transformers.models.qwen3_vl.modeling_qwen3_vl as _qmod  # noqa: E402

assert os.path.realpath(_qmod.__file__).startswith(os.path.realpath(QSRC) + os.sep), _qmod.__file__
from PIL import Image  # noqa: E402

# --------------------------------------------------------------------------------------
# Prompt material (shaped like the new system: system, task, one update + one action line
# per step, then [image][A instruction]  or  [update][candidates][B instruction])
# --------------------------------------------------------------------------------------
SYSTEM = (
    "You are a mobile GUI agent operating an Android phone to complete the user's task.\n"
    "The work is split between two roles that alternate every step.\n"
    "Role A looks at the current screenshot together with the running history below and writes a short "
    "structured update with the fields Observation, Plan, Next, Argument and Status.\n"
    "Role B reads the history, the latest update and a list of on-screen action candidates taken from the "
    "accessibility tree, and picks exactly one candidate by its letter.\n"
    "Available action types: click, long_press, type, swipe up, swipe down, swipe left, swipe right, back, "
    "home, open_app, answer, wait.\n"
    "Text to type, the app to open and the final answer are always copied from the Argument field of the "
    "latest update.\n"
    "Be concise. Never invent UI elements that are not visible. If the task is finished set Status to done."
)

TASKS = [
    "Create a new contact for Emilia Gonzalez. Their number is +16855550123.",
    "In Simple Calendar Pro, create a calendar event on 2023-10-17 at 14h with the title 'Call with the Team' "
    "and the description 'We will prepare for the annual budget.'. The event should last for 30 mins.",
    "Add the following expenses into the Pro Expense app: Rental Income, 2023-10-12, amount 458.70, category "
    "Income, note 'Monthly rent'.",
    "Record an audio clip using Audio Recorder app and save it with the name 'meeting_notes_oct'.",
    "Open the file task.html in Downloads in the file manager; when prompted open it with Chrome. Then follow "
    "the instructions on the page and answer how many buttons are shown.",
    "Turn bluetooth off and turn wifi on, then set the screen brightness to the maximum value.",
    "In Markor, create a note named shopping_list.md with the text 'eggs, milk, bread, coffee beans'.",
]

STEP_POOL = [
    ("The home screen is shown with the app dock at the bottom; no app is open yet.",
     "1) open the target app 2) reach the creation screen 3) fill the fields 4) save.",
     "Open the app needed for the task.", "Contacts", "in_progress", 'open_app "Contacts"'),
    ("The app opened on its main list. A floating button with a plus icon is at the bottom right.",
     "1) tap the create button 2) fill the fields 3) save.",
     "Tap the plus button to start a new entry.", "none", "in_progress", 'click "Create contact" (ImageButton)'),
    ("A form is displayed with empty fields: First name, Last name, Company, Phone, Email.",
     "1) type the first name 2) type the last name 3) type the phone 4) save.",
     "Type the first name into the First name field.", "Emilia", "in_progress", 'type "Emilia" into "First name" (EditText)'),
    ("First name now shows the typed text. The Last name field is empty and focused is still on First name.",
     "1) type the last name 2) type the phone 3) save.",
     "Type the last name into the Last name field.", "Gonzalez", "in_progress", 'type "Gonzalez" into "Last name" (EditText)'),
    ("Both name fields are filled. The Phone field is partly hidden by the keyboard.",
     "1) scroll to reveal Phone 2) type the phone 3) save.",
     "Swipe up to bring the Phone field into view.", "none", "in_progress", "swipe up"),
    ("The Phone field is visible and empty. The Save button is in the top bar.",
     "1) type the phone number 2) save.",
     "Type the phone number into the Phone field.", "+16855550123", "in_progress", 'type "+16855550123" into "Phone" (EditText)'),
    ("A date picker dialog is open showing October 2023 with day 12 highlighted.",
     "1) pick the correct day 2) confirm 3) set the time 4) save.",
     "Tap the correct day in the calendar grid.", "none", "in_progress", 'click "17" (TextView)'),
    ("The dialog still shows the picker; the selected day changed. OK and Cancel are at the bottom.",
     "1) confirm the date 2) set the time 3) fill the title 4) save.",
     "Tap OK to confirm the date.", "none", "in_progress", 'click "OK" (Button)'),
    ("A permission dialog asks to allow recording audio with the options While using the app, Only this time, Don't allow.",
     "1) grant the permission 2) start recording 3) stop 4) rename and save.",
     "Tap While using the app.", "none", "in_progress", 'click "While using the app" (Button)'),
    ("The settings list is shown: Network & internet, Connected devices, Apps, Notifications, Battery, Storage, Display.",
     "1) open Connected devices 2) turn bluetooth off 3) go back 4) open Network & internet 5) turn wifi on.",
     "Tap Connected devices.", "none", "in_progress", 'click "Connected devices" (TextView)'),
    ("The previous tap did not change the screen; the same list is still shown, possibly the tap landed on a divider.",
     "1) retry opening the entry 2) continue with the remaining toggles.",
     "Tap the entry again, on its title text.", "none", "in_progress", 'click "Connection preferences" (TextView)'),
    ("A text editor is open with an empty body and the file name field at the top showing a default name.",
     "1) set the file name 2) type the body text 3) save.",
     "Type the note body into the editor.", "eggs, milk, bread, coffee beans", "in_progress",
     'type "eggs, milk, bread, coffee beans" into "Note body" (EditText)'),
    ("The keyboard covers the lower half of the screen and hides the confirmation button.",
     "1) close the keyboard 2) press the confirmation button.",
     "Press back to close the keyboard.", "none", "in_progress", "back"),
    ("A list of categories is displayed: Food, Housing, Income, Transportation, Health, Others.",
     "1) choose the category 2) fill the note 3) save the expense.",
     "Tap the Income category.", "none", "in_progress", 'click "Income" (CheckedTextView)'),
]

CANDIDATE_POOL = [
    'click "Save" (Button)', 'click "Cancel" (Button)', 'click "First name" (EditText)',
    'click "Last name" (EditText)', 'click "Phone" (EditText)', 'click "Email" (EditText)',
    'click "Company" (EditText)', 'click "More fields" (TextView)', 'click "Navigate up" (ImageButton)',
    'click "Add photo" (ImageView)', 'click "Label: Mobile" (Spinner)', 'click "Device" (TextView)',
    'long_press "Phone" (EditText)', 'type into "Phone" (EditText)', 'type into "Email" (EditText)',
    'click "OK" (Button)', 'click "17" (TextView)', 'click "18" (TextView)', 'click "Next month" (ImageButton)',
    'click "Previous month" (ImageButton)', 'click "Search" (ImageView)', 'click "More options" (ImageView)',
    'click "Settings" (TextView)', 'click "Wi-Fi" (Switch)', 'click "Bluetooth" (Switch)',
    'click "Allow" (Button)', "swipe up", "swipe down", "back", "home", "wait",
]
N_HIST = [2, 5, 9, 13, 17]       # history steps in the trunk of prompt i
N_CAND = [12, 26, 18, 22, 15]    # number of lettered candidates for prompt i
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

A_INSTR = (
    "\n### Current screen ###\nThe image above is the current screenshot of the phone.\n\n"
    "### Instruction ###\nYou are Role A. Write the update for this step. Use exactly these five fields, "
    "one per line, and nothing else:\n"
    "Observation: what is visible on the current screen that matters for the task.\n"
    "Plan: the remaining sub-goals in order.\n"
    "Next: the single next action in words.\n"
    "Argument: the exact text to type, the app to open or the answer to give; write none if not needed.\n"
    "Status: one of in_progress, done, infeasible.\n"
)
B_INSTR = (
    "\n### Instruction ###\nYou are Role B. Choose the candidate that carries out the Next field of the "
    "latest update. Reply with only its letter.\n"
)
SUMMARY_INSTR = (
    "\n### Instruction ###\nIn three or four full sentences, summarise what has been done so far in this "
    "task, what the latest update says, and what remains to be done.\n"
)


def step_block(k, s):
    obs, plan, nxt, arg, status, action = s
    return (f"Update {k}:\nObservation: {obs}\nPlan: {plan}\nNext: {nxt}\nArgument: {arg}\nStatus: {status}\n"
            f"Action {k}: {action}\n")


def update_block(k, s):
    obs, plan, nxt, arg, status, _ = s
    return f"Update {k}:\nObservation: {obs}\nPlan: {plan}\nNext: {nxt}\nArgument: {arg}\nStatus: {status}\n"


def trunk_text(i, n_hist=None):
    n = N_HIST[i % len(N_HIST)] if n_hist is None else n_hist
    t = f"### Task ###\n{TASKS[i % len(TASKS)]}\n\n### History ###\n"
    for k in range(n):
        t += step_block(k + 1, STEP_POOL[(i * 3 + k) % len(STEP_POOL)])
    return t


def latest_update_text(i, n_hist=None):
    n = N_HIST[i % len(N_HIST)] if n_hist is None else n_hist
    return update_block(n + 1, STEP_POOL[(i * 3 + n) % len(STEP_POOL)])


def candidates_text(i):
    n = N_CAND[i % len(N_CAND)]
    lines = [f"{LETTERS[j]}. {CANDIDATE_POOL[(i * 5 + j) % len(CANDIDATE_POOL)]}" for j in range(n)]
    return "### Candidates ###\n" + "\n".join(lines) + "\n"


def suffix_summary(i):      # continuation used by T1
    return latest_update_text(i) + SUMMARY_INSTR


def suffix_B(i):            # continuation used by T2 / T4 (agent B)
    return latest_update_text(i) + candidates_text(i) + B_INSTR


def conv_text(text):
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": text}]}]


def conv_image(trunk, img, instr):
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": trunk},
                                         {"type": "image", "image": img},
                                         {"type": "text", "text": instr}]}]


# --------------------------------------------------------------------------------------
LOG_F = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG_F is not None:
        LOG_F.write(s + "\n")
        LOG_F.flush()


def main():
    global LOG_F
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "float32"])
    ap.add_argument("--out", default=os.path.join(HERE, "result.json"))
    ap.add_argument("--log", default=None)
    ap.add_argument("--tests", default="T1,T2,T3,T4,T5")
    ap.add_argument("--n_prompts", type=int, default=5)
    ap.add_argument("--gen_tokens", type=int, default=80)
    ap.add_argument("--t5_episodes", type=int, default=5)
    ap.add_argument("--t5_steps", type=int, default=5)
    ap.add_argument("--t5_max_new", type=int, default=64)
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    out_path = os.path.abspath(args.out)
    assert out_path.startswith(HERE + os.sep), "output must stay in the check directory"
    log_path = os.path.abspath(args.log) if args.log else out_path.replace(".json", ".log")
    assert log_path.startswith(HERE + os.sep)
    LOG_F = open(log_path, "w")
    tests = [t.strip() for t in args.tests.split(",") if t.strip()]

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    tk = processor.tokenizer

    def tok(text):
        return tk.encode(text, add_special_tokens=False)

    IM_END = tk.convert_tokens_to_ids("<|im_end|>")
    V_START = tk.convert_tokens_to_ids("<|vision_start|>")
    V_END = tk.convert_tokens_to_ids("<|vision_end|>")
    IMG_PAD = tk.convert_tokens_to_ids("<|image_pad|>")
    HEADER = tok("<|im_end|>\n<|im_start|>assistant\n")
    letter_ids = []
    for ch in LETTERS:
        t = tok(ch)
        assert len(t) == 1, (ch, t)
        letter_ids.append(t[0])

    shots = sorted(glob.glob(os.path.join(SHOT_DIR, "*.png")))
    assert len(shots) > 100, SHOT_DIR
    shots = shots[::37][:32]   # file names are content hashes -> an arbitrary but fixed sample

    R = {"meta": {
        "transformers": transformers.__version__, "torch": torch.__version__,
        "modeling_file": _qmod.__file__, "dtype": args.dtype, "model": MODEL_PATH,
        "python": sys.executable, "argv": sys.argv, "screenshot_dir": SHOT_DIR,
        "letter_token_ids": letter_ids, "tests": tests,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }}

    def save():
        with open(out_path, "w") as f:
            json.dump(R, f, indent=1)

    # ---------------------------------------------------------------- prompt/token builders
    def text_ids(text):
        """Token ids of system + one user turn holding `text` + assistant header (OLD/run_model.py default path)."""
        enc = processor.apply_chat_template(conv_text(text), tokenize=True, add_generation_prompt=True,
                                            return_dict=True, return_tensors="pt")
        return enc["input_ids"][0].tolist()

    def trunk_ids_of(trunk):
        """Token ids of everything up to and including the trunk text (no <|im_end|>)."""
        rendered = processor.apply_chat_template(conv_text(trunk), tokenize=False, add_generation_prompt=False)
        tail = "<|im_end|>\n"
        assert rendered.endswith(trunk + tail), rendered[-80:]
        return tok(rendered[: -len(tail)])

    # ---------------------------------------------------------------- tokenizer-only checks
    tkchk = {"per_prompt": []}
    for i in range(args.n_prompts):
        tr = trunk_text(i)
        t_ids = trunk_ids_of(tr)
        full_b = text_ids(tr + suffix_B(i))
        full_s = text_ids(tr + suffix_summary(i))
        ok_b = full_b[: len(t_ids)] == t_ids
        ok_s = full_s[: len(t_ids)] == t_ids
        # segment-wise tokenisation == whole-string tokenisation ?
        seg_b = t_ids + tok(suffix_B(i)) + HEADER
        seg_s = t_ids + tok(suffix_summary(i)) + HEADER
        tkchk["per_prompt"].append({
            "prompt": i, "trunk_tokens": len(t_ids), "B_total_tokens": len(full_b),
            "summary_total_tokens": len(full_s), "trunk_is_prefix_of_B": ok_b, "trunk_is_prefix_of_summary": ok_s,
            "segmentwise_equals_template_B": seg_b == full_b, "segmentwise_equals_template_summary": seg_s == full_s})
        assert ok_b and ok_s, f"trunk is not a token prefix for prompt {i}"
    # pitfall demo: a continuation that starts with a newline merges with the trunk's trailing newline
    tr = trunk_text(0)
    t_ids = trunk_ids_of(tr)
    bad = text_ids(tr + "\n" + suffix_B(0))
    tkchk["pitfall_newline_boundary"] = {
        "continuation_starts_with": "\\n", "trunk_tokens": len(t_ids),
        "trunk_is_prefix": bad[: len(t_ids)] == t_ids,
        "first_mismatch_index": next((j for j, (a, b) in enumerate(zip(bad, t_ids)) if a != b), None),
        "trunk_last_token": repr(tk.decode(t_ids[-1:])),
        "full_token_at_that_index": repr(tk.decode(bad[len(t_ids) - 1: len(t_ids)])),
    }
    R["tokenizer_checks"] = tkchk
    log("[tokenizer checks]", json.dumps(tkchk, indent=1))
    save()
    if args.dry:
        img = Image.open(shots[0]).convert("RGB")
        enc = processor.apply_chat_template(conv_image(trunk_text(0), img, A_INSTR), tokenize=True,
                                            add_generation_prompt=True, return_dict=True, return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        T = ids.index(V_START)
        ip = processor.image_processor(images=[img], return_tensors="pt")
        n_img = int(ip["image_grid_thw"][0].prod()) // 4
        seg = trunk_ids_of(trunk_text(0)) + [V_START] + [IMG_PAD] * n_img + [V_END] + tok(A_INSTR) + HEADER
        log("dry: image prompt tokens", len(ids), "T", T, "n_img", n_img, "grid", ip["image_grid_thw"].tolist(),
            "pixel_values", tuple(enc["pixel_values"].shape), "segmentwise==template", seg == ids,
            "pixel equal", bool(torch.equal(ip["pixel_values"], enc["pixel_values"])))
        log("dry: keys", list(enc.keys()))
        return

    # ---------------------------------------------------------------- model
    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    used = torch.cuda.mem_get_info(0)
    log(f"[gpu] {torch.cuda.get_device_name(0)} free={used[0] / 2**30:.1f}GiB total={used[1] / 2**30:.1f}GiB")
    assert used[1] - used[0] < 2 * 2**30, "selected GPU is not idle"
    t0 = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=("auto" if args.dtype == "bf16" else torch.float32), device_map={"": 0})
    model.eval()
    torch.cuda.synchronize()
    R["meta"].update({
        "load_seconds": time.perf_counter() - t0, "model_dtype": str(model.dtype),
        "attn_implementation": model.config.text_config._attn_implementation
        if hasattr(model.config.text_config, "_attn_implementation") else None,
        "gpu": torch.cuda.get_device_name(0), "model_bytes_gpu": torch.cuda.memory_allocated(),
        "eos_token_id": model.generation_config.eos_token_id,
        "n_layers": len(model.model.language_model.layers),
    })
    log("[meta]", json.dumps(R["meta"], indent=1))
    if args.dtype == "bf16":
        assert model.dtype == torch.bfloat16
    EOS = model.generation_config.eos_token_id
    EOS = list(EOS) if isinstance(EOS, (list, tuple)) else [EOS]
    core = model.model
    CALLS = []   # per model call: label, new tokens, cached tokens, seconds

    def sync():
        torch.cuda.synchronize()

    def T_(ids):
        return torch.tensor([ids], dtype=torch.long, device=dev)

    def arange_pos(lo, hi):
        return torch.arange(lo, hi, device=dev).view(1, 1, -1).expand(3, 1, -1)

    @torch.no_grad()
    def fwd(ids, cache=None, pos=None, pv=None, grid=None, attn=None, keep=0, label="", **extra):
        """One forward of the conditional-generation model. Returns (logits[0] float32, cache, seconds)."""
        x = T_(ids) if not torch.is_tensor(ids) else ids
        cached = 0 if cache is None else cache.get_seq_length()
        sync()
        t = time.perf_counter()
        out = model(input_ids=x, past_key_values=cache, position_ids=pos, pixel_values=pv, image_grid_thw=grid,
                    attention_mask=attn, use_cache=True, logits_to_keep=keep, **extra)
        sync()
        dt = time.perf_counter() - t
        CALLS.append({"label": label, "new_tokens": int(x.shape[1]), "cached_tokens": int(cached), "seconds": dt,
                      "image": pv is not None})
        return out.logits[0].float(), out.past_key_values, dt

    def full_text(ids, keep=0, label="full_text"):
        """Reference: everything recomputed in one call, called the way generate() would (attention_mask of ones)."""
        return fwd(ids, attn=torch.ones(1, len(ids), dtype=torch.long, device=dev), keep=keep, label=label)

    def fork(cache, upto=None):
        """Zero-copy branch: a new DynamicCache whose layers point at the same K/V tensors.
        Safe because DynamicLayer.update() never writes in place (torch.cat allocates a new tensor)."""
        new = DynamicCache(config=model.config)
        srcs = cache if isinstance(cache, list) else [(l.keys, l.values) for l in cache.layers]
        assert len(new.layers) == len(srcs)
        for (k, v), dst in zip(srcs, new.layers):
            if upto is not None:
                k, v = k[..., :upto, :], v[..., :upto, :]
            dst.keys, dst.values = k, v
            dst.dtype, dst.device, dst.is_initialized = k.dtype, k.device, True
        return new

    def snapshot(cache):
        return [(l.keys.clone(), l.values.clone()) for l in cache.layers]

    def kv(c, i):
        if isinstance(c, list):
            return c[i]
        return c.layers[i].keys, c.layers[i].values

    def nlayers(c):
        return len(c) if isinstance(c, list) else len(c.layers)

    def cache_bytes(c):
        return sum(kv(c, i)[0].numel() * kv(c, i)[0].element_size() + kv(c, i)[1].numel() * kv(c, i)[1].element_size()
                   for i in range(nlayers(c)))

    def cmp_cache(a, b, lo, hi, per_layer=False):
        """Compare K/V of token range [lo, hi) between two caches (b is the reference)."""
        kmax, vmax, kd2, vd2, kr2, vr2, kref, vref, exact = [], [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True
        for i in range(nlayers(a)):
            ka, va = kv(a, i)
            kb, vb = kv(b, i)
            ka, va, kb, vb = ka[..., lo:hi, :], va[..., lo:hi, :], kb[..., lo:hi, :], vb[..., lo:hi, :]
            assert ka.shape == kb.shape, (ka.shape, kb.shape)
            exact = exact and bool(torch.equal(ka, kb)) and bool(torch.equal(va, vb))
            dk, dv = (ka.float() - kb.float()), (va.float() - vb.float())
            kmax.append(float(dk.abs().max())); vmax.append(float(dv.abs().max()))
            kd2 += float(dk.double().pow(2).sum()); vd2 += float(dv.double().pow(2).sum())
            kr2 += float(kb.double().pow(2).sum()); vr2 += float(vb.double().pow(2).sum())
            kref = max(kref, float(kb.float().abs().max())); vref = max(vref, float(vb.float().abs().max()))
        r = {"tokens": hi - lo, "bit_exact": exact, "k_max_abs_diff": max(kmax), "v_max_abs_diff": max(vmax),
             "k_rel_l2": (kd2 / max(kr2, 1e-30)) ** 0.5, "v_rel_l2": (vd2 / max(vr2, 1e-30)) ** 0.5,
             "k_ref_max_abs": kref, "v_ref_max_abs": vref}
        if per_layer:
            r["k_max_abs_diff_layers0to5"] = kmax[:6]
            r["v_max_abs_diff_layers0to5"] = vmax[:6]
        return r

    def cmp_logits(a, b):
        """a, b: (n, vocab) float32 on GPU; b is the reference."""
        a, b = a.float(), b.float()
        assert a.shape == b.shape, (a.shape, b.shape)
        d = (a - b).abs()
        am_a, am_b = a.argmax(-1), b.argmax(-1)
        top2 = b.topk(2, dim=-1).values
        return {"n_positions": int(a.shape[0]), "bit_exact": bool(torch.equal(a, b)),
                "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                "last_pos_max_abs_diff": float(d[-1].max()),
                "argmax_equal_all": bool(torch.equal(am_a, am_b)),
                "argmax_mismatch_positions": int((am_a != am_b).sum()),
                "last_pos_argmax_equal": bool(am_a[-1] == am_b[-1]),
                "ref_min_top1_top2_margin": float((top2[:, 0] - top2[:, 1]).min()),
                "ref_last_pos_top1_top2_margin": float(top2[-1, 0] - top2[-1, 1]),
                "ref_max_abs_logit": float(b.abs().max())}

    def cmp_letters(a_last, b_last):
        idx = torch.tensor(letter_ids, device=a_last.device)
        la, lb = a_last.float()[idx], b_last.float()[idx]
        pa, pb = torch.softmax(la, -1), torch.softmax(lb, -1)
        s = torch.sort(lb, descending=True).values
        return {"max_abs_logit_diff_26": float((la - lb).abs().max()), "bit_exact_26": bool(torch.equal(la, lb)),
                "argmax_letter_reuse": LETTERS[int(la.argmax())], "argmax_letter_full": LETTERS[int(lb.argmax())],
                "argmax_equal_26": bool(la.argmax() == lb.argmax()),
                "max_abs_prob_diff_26": float((pa - pb).abs().max()),
                "full_top1_prob": float(pb.max()), "full_top1_top2_logit_margin": float(s[0] - s[1])}

    @torch.no_grad()
    def greedy(cache, first_logits, next_pos, max_new, min_new=0, label="decode"):
        """Greedy decoding with explicit positions on an existing cache (extends `cache` in place).
        Mirrors generate(do_sample=False, min_new_tokens=..., max_new_tokens=...)."""
        toks, margins, natural_eos = [], [], None
        logits = first_logits
        sync()
        t = time.perf_counter()
        for i in range(max_new):
            l = logits.float().clone()
            if natural_eos is None and int(l.argmax()) in EOS:
                natural_eos = i
            if i < min_new:
                l[EOS] = float("-inf")
            top2 = l.topk(2).values
            margins.append(float(top2[0] - top2[1]))
            nxt = int(l.argmax())
            toks.append(nxt)
            if nxt in EOS or i == max_new - 1:
                break
            out = model(input_ids=T_([nxt]), past_key_values=cache, use_cache=True,
                        position_ids=torch.full((3, 1, 1), int(next_pos) + i, dtype=torch.long, device=dev))
            logits = out.logits[0, -1]
        sync()
        dt = time.perf_counter() - t
        CALLS.append({"label": label, "new_tokens": len(toks), "seconds": dt, "decode": True})
        return toks, margins, natural_eos, dt

    @torch.no_grad()
    def hf_generate(ids, max_new, min_new, cache=None, label="hf_generate", **mm):
        x = T_(ids)
        sync()
        t = time.perf_counter()
        kw = dict(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, min_new_tokens=min_new,
                  do_sample=False, temperature=None, top_p=None, top_k=None, **mm)
        if cache is not None:
            kw["past_key_values"] = cache
        out = model.generate(**kw)
        sync()
        dt = time.perf_counter() - t
        toks = out[0, len(ids):].tolist()
        CALLS.append({"label": label, "prompt_tokens": len(ids), "new_tokens": len(toks), "seconds": dt})
        return toks, dt

    def cmp_tokens(a, b, margins_b=None):
        n = min(len(a), len(b))
        first = next((j for j in range(n) if a[j] != b[j]), None)
        r = {"len_a": len(a), "len_b": len(b), "identical": a == b, "first_mismatch": first,
             "matching_prefix": n if first is None else first}
        if first is not None and margins_b is not None and first < len(margins_b):
            r["ref_margin_at_first_mismatch"] = margins_b[first]
        return r

    def image_inputs(img):
        ip = processor.image_processor(images=[img], return_tensors="pt")
        pv = ip["pixel_values"].to(dev)
        grid = ip["image_grid_thw"].to(dev)
        n = int(grid[0].prod()) // (core.config.vision_config.spatial_merge_size ** 2)
        return pv, grid, n

    def image_cont_ids(n_img, instr):
        return [V_START] + [IMG_PAD] * n_img + [V_END] + tok(instr) + HEADER

    def rope(ids, grid=None):
        x = T_(ids)
        pos, delta = core.get_rope_index(x, grid, None, attention_mask=torch.ones_like(x))
        return pos, delta

    def cont_pos(cont_ids, grid, start):
        """Positions for a continuation that follows `start` text-only tokens: rope index of the continuation
        alone, shifted by `start` (valid because a text-only trunk has position == index)."""
        pos, _ = rope(cont_ids, grid)
        return pos + start

    def mem():
        return torch.cuda.memory_allocated()

    def begin_test():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def end_test(d):
        d["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        d["peak_gpu_GiB"] = d["peak_gpu_bytes"] / 2**30

    def agg(rows, key, fn=max):
        vals = [r[key] for r in rows if r is not None and key in r]
        return fn(vals) if vals else None

    # warm-up (cuDNN / kernel selection) so that timings below are steady state
    w_ids = text_ids(trunk_text(0) + suffix_B(0))
    for _ in range(2):
        full_text(w_ids, keep=1, label="warmup")
    img0 = Image.open(shots[0]).convert("RGB")
    pv0, grid0, n0 = image_inputs(img0)
    w2 = trunk_ids_of(trunk_text(0)) + image_cont_ids(n0, A_INSTR)
    fwd(w2, attn=torch.ones(1, len(w2), dtype=torch.long, device=dev), pv=pv0, grid=grid0, keep=1, label="warmup")
    core.rope_deltas = None

    # per-token KV size
    _, c, _ = full_text(w_ids[:64], keep=1, label="warmup")
    R["meta"]["kv_bytes_per_token"] = cache_bytes(c) // 64
    R["meta"]["kv_layer_key_shape_64tok"] = list(c.layers[0].keys.shape)
    R["meta"]["kv_dtype"] = str(c.layers[0].keys.dtype)
    del c
    log("[meta] kv bytes/token", R["meta"]["kv_bytes_per_token"], R["meta"]["kv_layer_key_shape_64tok"])

    G = args.gen_tokens

    # ================================================================== T1 / T2 / T4 (text)
    if any(t in tests for t in ("T1", "T2", "T4")):
        T1 = {"per_prompt": []}
        T2 = {"per_prompt": []}
        T4 = {"per_prompt": []}
        begin_test()
        for i in range(args.n_prompts):
            trunk = trunk_ids_of(trunk_text(i))
            Tn = len(trunk)
            ids_s = text_ids(trunk_text(i) + suffix_summary(i))   # continuation 1
            ids_b = text_ids(trunk_text(i) + suffix_B(i))         # continuation 2 (agent B)
            assert ids_s[:Tn] == trunk and ids_b[:Tn] == trunk
            cont_s, cont_b = ids_s[Tn:], ids_b[Tn:]
            qs, qb = len(cont_s), len(cont_b)
            row1 = {"prompt": i, "trunk_tokens": Tn, "cont_tokens": qs, "total_tokens": len(ids_s)}

            # ---- reference full runs
            ref_s_logits, ref_s_cache, t_full_s = full_text(ids_s, keep=qs, label="T1.full")
            ref_b_logits, ref_b_cache, t_full_b = full_text(ids_b, keep=qb, label="T4.full")
            if i == 0:   # determinism of the reference itself
                again, again_cache, _ = full_text(ids_s, keep=qs, label="T1.full_repeat")
                row1["full_run_repeat_bit_exact_logits"] = bool(torch.equal(again, ref_s_logits))
                row1["full_run_repeat_bit_exact_kv"] = cmp_cache(again_cache, ref_s_cache, 0, len(ids_s))["bit_exact"]
                del again, again_cache

            # ---- trunk cache
            _, trunk_cache, t_trunk = full_text(trunk, keep=1, label="trunk")
            # same call but exactly as the reuse path would issue it later (no attention mask, explicit positions)
            _, trunk_cache2, _ = fwd(trunk, pos=arange_pos(0, Tn), keep=1, label="trunk_explicit_pos")
            row1["trunk_kv_explicit_pos_vs_default_bit_exact"] = cmp_cache(trunk_cache2, trunk_cache, 0, Tn)["bit_exact"]
            del trunk_cache2
            snap = snapshot(trunk_cache)
            row1["trunk_kv_bytes"] = cache_bytes(trunk_cache)
            row1["trunk_kv_vs_full_run_prefix"] = cmp_cache(trunk_cache, ref_s_cache, 0, Tn)

            # ---- T1: continuation on the cache (extends trunk_cache IN PLACE)
            if "T1" in tests or "T2" in tests:
                logits1, c1, t_cont_s = fwd(cont_s, cache=trunk_cache, pos=arange_pos(Tn, Tn + qs), keep=qs,
                                            label="T1.reuse_cont")
                row1["forward_returns_same_cache_object"] = c1 is trunk_cache
                row1["cache_len_after_cont"] = trunk_cache.get_seq_length()
                row1["logits_cont_positions"] = cmp_logits(logits1, ref_s_logits)
                row1["cont_kv_vs_full"] = cmp_cache(trunk_cache, ref_s_cache, Tn, Tn + qs)
                row1["seconds"] = {"full_prefill": t_full_s, "trunk_prefill_once": t_trunk, "reuse_cont_prefill": t_cont_s}

            if "T1" in tests:
                # generation: stock generate on the full prompt (reference) vs custom loop on the reused cache
                ref_toks, t_ref_gen = hf_generate(ids_s, G, G, label="T1.ref_generate")
                # margins of the reference path, via full prefill + custom loop
                if not args.light:
                    lg, cfull, _ = full_text(ids_s, keep=1, label="T1.full_prefill_for_custom")
                    fc_toks, fc_margins, fc_eos, _ = greedy(cfull, lg[-1], len(ids_s), G, G, label="T1.full_custom_decode")
                    row1["gen_fullprefill_customloop_vs_hf_generate"] = cmp_tokens(fc_toks, ref_toks)
                    row1["ref_natural_eos_step"] = fc_eos
                    row1["ref_min_margin_over_generation"] = min(fc_margins)
                    del cfull
                else:
                    fc_margins = None
                br = fork(trunk_cache, upto=Tn)
                lg, _, t_p = fwd(cont_s, cache=br, pos=arange_pos(Tn, Tn + qs), keep=1, label="T1.reuse_cont_for_gen")
                ru_toks, ru_margins, ru_eos, t_dec = greedy(br, lg[-1], Tn + qs, G, G, label="T1.reuse_custom_decode")
                row1["gen_reuse_customloop_vs_hf_generate"] = cmp_tokens(ru_toks, ref_toks, fc_margins)
                row1["gen_seconds"] = {"hf_generate_full": t_ref_gen, "reuse_prefill": t_p, "reuse_decode": t_dec}
                row1["gen_text_ref"] = tk.decode(ref_toks)[:300]
                del br
                # stock generate() fed the trunk cache (text continuation): works only if model.model.rope_deltas == 0
                if not args.light:
                    variants = {}
                    for name, rd in (("rope_deltas_zero", torch.zeros(1, 1, dtype=torch.long, device=dev)),
                                     ("rope_deltas_stale_from_image", torch.tensor([[-2440]], device=dev)),
                                     ("rope_deltas_None", None)):
                        if name != "rope_deltas_zero" and i != 0:
                            continue
                        core.rope_deltas = rd
                        try:
                            br = fork(trunk_cache, upto=Tn)
                            toks, t_g = hf_generate(ids_s, G, G, cache=br, label="T1.hf_generate_with_trunk_cache")
                            variants[name] = dict(cmp_tokens(toks, ref_toks, fc_margins), seconds=t_g,
                                                  cache_len_after=br.get_seq_length())
                        except Exception as e:  # noqa: BLE001
                            variants[name] = {"error": repr(e)[:400]}
                        finally:
                            del br
                    core.rope_deltas = None
                    row1["hf_generate_with_trunk_cache"] = variants

                # API pitfall probes (prompt 0 only): what happens without explicit position_ids
                if i == 0:
                    probes = {}

                    def probe(name, rd, **kw):
                        core.rope_deltas = rd
                        try:
                            br_ = fork(trunk_cache, upto=Tn)
                            lg_, _, _ = fwd(cont_s, cache=br_, keep=qs, label="T1.probe", **kw)
                            probes[name] = {k: v for k, v in cmp_logits(lg_, ref_s_logits).items()
                                            if k in ("max_abs_diff", "argmax_equal_all", "argmax_mismatch_positions",
                                                     "last_pos_argmax_equal", "bit_exact")}
                        except Exception as e:  # noqa: BLE001
                            probes[name] = {"error": repr(e)[:400]}
                    z = torch.zeros(1, 1, dtype=torch.long, device=dev)
                    cp = torch.arange(Tn, Tn + qs, device=dev)
                    probe("no_position_ids__no_cache_position__rope_deltas_None", None)
                    probe("no_position_ids__no_cache_position__rope_deltas_zero", z)
                    probe("no_position_ids__cache_position__rope_deltas_zero", z, cache_position=cp)
                    probe("no_position_ids__cache_position__rope_deltas_stale(-2440)",
                          torch.tensor([[-2440]], device=dev), cache_position=cp)
                    probe("no_position_ids__cache_position__rope_deltas_None", None, cache_position=cp)
                    probe("explicit_position_ids_2d", None, pos=torch.arange(Tn, Tn + qs, device=dev).view(1, -1))
                    probe("explicit_position_ids__plus_full_attention_mask", None, pos=arange_pos(Tn, Tn + qs),
                          attn=torch.ones(1, Tn + qs, dtype=torch.long, device=dev))
                    core.rope_deltas = None
                    row1["api_probes"] = probes
                T1["per_prompt"].append(row1)
                log("[T1]", json.dumps(row1))

            # ---- T2: get back to the trunk, run a different continuation
            if "T2" in tests:
                row2 = {"prompt": i, "trunk_tokens": Tn, "first_cont_tokens": qs, "second_cont_tokens": qb}
                assert trunk_cache.get_seq_length() == Tn + qs
                m_ext = mem()
                # (a) crop in place
                sync(); t = time.perf_counter(); trunk_cache.crop(Tn); sync(); t_crop = time.perf_counter() - t
                m_crop = mem()
                row2["crop"] = {
                    "seconds": t_crop, "len_after": trunk_cache.get_seq_length(),
                    "gpu_bytes_before": m_ext, "gpu_bytes_after": m_crop, "bytes_freed_by_crop": m_ext - m_crop,
                    "is_view_of_extended_tensor": trunk_cache.layers[0].keys._base is not None,
                    "cropped_bit_equal_to_original_trunk": cmp_cache(trunk_cache, snap, 0, Tn)["bit_exact"]}
                lg_a, _, t_a = fwd(cont_b, cache=trunk_cache, pos=arange_pos(Tn, Tn + qb), keep=qb, label="T2.crop_then_cont")
                row2["crop"]["logits_vs_full"] = cmp_logits(lg_a, ref_b_logits)
                row2["crop"]["letters_vs_full"] = cmp_letters(lg_a[-1], ref_b_logits[-1])
                row2["crop"]["cont_seconds"] = t_a
                row2["crop"]["gpu_bytes_after_next_forward"] = mem()
                trunk_cache.crop(Tn)
                # compacting crop: clone the slices so the extended tensors can be freed
                m0 = mem(); sync(); t = time.perf_counter()
                for l in trunk_cache.layers:
                    l.keys, l.values = l.keys.clone(), l.values.clone()
                sync(); t_compact = time.perf_counter() - t
                gc.collect()
                row2["crop"]["compact_clone_seconds"] = t_compact
                row2["crop"]["bytes_freed_by_compact_clone"] = m0 - mem()
                # (b) deep copy of the trunk, continue on the copy
                m0 = mem(); sync(); t = time.perf_counter(); dc = copy.deepcopy(trunk_cache); sync()
                t_dc = time.perf_counter() - t
                row2["deepcopy"] = {"seconds": t_dc, "extra_gpu_bytes": mem() - m0,
                                    "copy_bit_equal": cmp_cache(dc, snap, 0, Tn)["bit_exact"],
                                    "shares_storage": dc.layers[0].keys.data_ptr() == trunk_cache.layers[0].keys.data_ptr()}
                lg_b, _, t_b = fwd(cont_b, cache=dc, pos=arange_pos(Tn, Tn + qb), keep=qb, label="T2.deepcopy_then_cont")
                row2["deepcopy"]["logits_vs_full"] = cmp_logits(lg_b, ref_b_logits)
                row2["deepcopy"]["cont_seconds"] = t_b
                row2["deepcopy"]["original_untouched_len"] = trunk_cache.get_seq_length()
                row2["deepcopy"]["bit_equal_to_crop_path"] = bool(torch.equal(lg_b, lg_a))
                # (c) zero-copy fork
                m0 = mem(); sync(); t = time.perf_counter(); fk = fork(trunk_cache); sync(); t_fk = time.perf_counter() - t
                row2["fork"] = {"seconds": t_fk, "extra_gpu_bytes": mem() - m0}
                lg_c, _, t_c = fwd(cont_b, cache=fk, pos=arange_pos(Tn, Tn + qb), keep=qb, label="T2.fork_then_cont")
                row2["fork"]["logits_vs_full"] = cmp_logits(lg_c, ref_b_logits)
                row2["fork"]["cont_seconds"] = t_c
                row2["fork"]["original_untouched_len"] = trunk_cache.get_seq_length()
                row2["fork"]["original_bit_equal_after_branch"] = cmp_cache(trunk_cache, snap, 0, Tn)["bit_exact"]
                row2["fork"]["bit_equal_to_deepcopy_path"] = bool(torch.equal(lg_c, lg_b))
                row2["second_cont_kv_vs_full"] = cmp_cache(fk, ref_b_cache, Tn, Tn + qb)
                row2["seconds_full_prefill"] = t_full_b
                del dc, fk, lg_a, lg_b, lg_c
                T2["per_prompt"].append(row2)
                log("[T2]", json.dumps(row2))

            # ---- T4: agent B branch, letters only
            if "T4" in tests:
                br = fork(snap)
                lg, _, t_r = fwd(cont_b, cache=br, pos=arange_pos(Tn, Tn + qb), keep=1, label="T4.reuse")
                row4 = {"prompt": i, "trunk_tokens": Tn, "suffix_tokens": qb, "total_tokens": len(ids_b),
                        "n_candidates": N_CAND[i % len(N_CAND)],
                        "letters": cmp_letters(lg[-1], ref_b_logits[-1]),
                        "last_pos_full_vocab": cmp_logits(lg[-1:], ref_b_logits[-1:]),
                        "seconds": {"full_prefill": t_full_b, "reuse_suffix_prefill": t_r}}
                T4["per_prompt"].append(row4)
                log("[T4]", json.dumps(row4))
                del br, lg
            del trunk_cache, snap, ref_s_cache, ref_b_cache, ref_s_logits, ref_b_logits
            gc.collect()

        if "T1" in tests:
            pp = T1["per_prompt"]
            T1["summary"] = {
                "max_abs_logit_diff": max(r["logits_cont_positions"]["max_abs_diff"] for r in pp),
                "any_bit_exact_logits": any(r["logits_cont_positions"]["bit_exact"] for r in pp),
                "all_bit_exact_logits": all(r["logits_cont_positions"]["bit_exact"] for r in pp),
                "argmax_equal_all_positions_all_prompts": all(r["logits_cont_positions"]["argmax_equal_all"] for r in pp),
                "argmax_mismatch_positions_total": sum(r["logits_cont_positions"]["argmax_mismatch_positions"] for r in pp),
                "positions_total": sum(r["logits_cont_positions"]["n_positions"] for r in pp),
                "trunk_kv_bit_exact_vs_full_prefix_all": all(r["trunk_kv_vs_full_run_prefix"]["bit_exact"] for r in pp),
                "trunk_kv_max_abs_diff_vs_full_prefix": max(max(r["trunk_kv_vs_full_run_prefix"]["k_max_abs_diff"],
                                                                r["trunk_kv_vs_full_run_prefix"]["v_max_abs_diff"]) for r in pp),
                "gen_identical_prompts": sum(r["gen_reuse_customloop_vs_hf_generate"]["identical"] for r in pp),
                "gen_matching_prefix_per_prompt": [r["gen_reuse_customloop_vs_hf_generate"]["matching_prefix"] for r in pp],
                "n_prompts": len(pp), "gen_tokens": G,
                "mean_seconds_full_prefill": sum(r["seconds"]["full_prefill"] for r in pp) / len(pp),
                "mean_seconds_reuse_cont_prefill": sum(r["seconds"]["reuse_cont_prefill"] for r in pp) / len(pp),
            }
            end_test(T1)
            R["T1"] = T1
            log("[T1 summary]", json.dumps(T1["summary"], indent=1))
        if "T2" in tests:
            pp = T2["per_prompt"]
            T2["summary"] = {m: {
                "max_abs_logit_diff": max(r[m]["logits_vs_full"]["max_abs_diff"] for r in pp),
                "argmax_equal_all_positions_all_prompts": all(r[m]["logits_vs_full"]["argmax_equal_all"] for r in pp),
                "argmax_mismatch_positions_total": sum(r[m]["logits_vs_full"]["argmax_mismatch_positions"] for r in pp),
                "mean_seconds_op": sum(r[m]["seconds"] for r in pp) / len(pp),
                "mean_seconds_cont": sum(r[m]["cont_seconds"] for r in pp) / len(pp),
            } for m in ("crop", "deepcopy", "fork")}
            T2["summary"]["crop_restores_trunk_bit_exact_all"] = all(r["crop"]["cropped_bit_equal_to_original_trunk"] for r in pp)
            T2["summary"]["fork_path_bit_equal_to_deepcopy_path_all"] = all(r["fork"]["bit_equal_to_deepcopy_path"] for r in pp)
            T2["summary"]["mean_seconds_full_prefill"] = sum(r["seconds_full_prefill"] for r in pp) / len(pp)
            end_test(T2)
            R["T2"] = T2
            log("[T2 summary]", json.dumps(T2["summary"], indent=1))
        if "T4" in tests:
            pp = T4["per_prompt"]
            T4["summary"] = {
                "max_abs_logit_diff_26": max(r["letters"]["max_abs_logit_diff_26"] for r in pp),
                "max_abs_prob_diff_26": max(r["letters"]["max_abs_prob_diff_26"] for r in pp),
                "argmax_equal_26_all": all(r["letters"]["argmax_equal_26"] for r in pp),
                "bit_exact_26_all": all(r["letters"]["bit_exact_26"] for r in pp),
                "mean_seconds_full_prefill": sum(r["seconds"]["full_prefill"] for r in pp) / len(pp),
                "mean_seconds_reuse_suffix_prefill": sum(r["seconds"]["reuse_suffix_prefill"] for r in pp) / len(pp),
                "n_prompts": len(pp)}
            end_test(T4)
            R["T4"] = T4
            log("[T4 summary]", json.dumps(T4["summary"], indent=1))
        save()

    # ================================================================== T3 (image branch = agent A)
    if "T3" in tests:
        T3 = {"per_prompt": []}
        begin_test()
        for i in range(args.n_prompts):
            img = Image.open(shots[i]).convert("RGB")
            enc = processor.apply_chat_template(conv_image(trunk_text(i), img, A_INSTR), tokenize=True,
                                                add_generation_prompt=True, return_dict=True, return_tensors="pt").to(dev)
            ids = enc["input_ids"][0].tolist()
            L = len(ids)
            Tn = ids.index(V_START)
            trunk = trunk_ids_of(trunk_text(i))
            assert ids[:Tn] == trunk, "image prompt does not start with the shared trunk tokens"
            img_lo = Tn + 1
            img_hi = ids.index(V_END)
            n_img = img_hi - img_lo
            tail = L - img_hi           # <|vision_end|> + instruction + assistant header
            cont = ids[Tn:]
            pv, grid = enc["pixel_values"], enc["image_grid_thw"]
            row = {"prompt": i, "screenshot": os.path.basename(shots[i]), "image_size": list(img.size),
                   "grid_thw": grid[0].tolist(), "trunk_tokens": Tn, "image_tokens": n_img,
                   "post_image_tokens": tail, "total_tokens": L}
            # positions
            pos_full, delta = core.get_rope_index(enc["input_ids"], grid, None, attention_mask=enc["attention_mask"])
            pos_c = cont_pos(cont, grid, Tn)
            row["positions"] = {
                "trunk_positions_equal_index": bool(torch.equal(pos_full[..., :Tn], arange_pos(0, Tn))),
                "cont_positions_equal_shifted_local_rope_index": bool(torch.equal(pos_full[..., Tn:], pos_c)),
                "rope_delta": int(delta[0, 0]), "max_position": int(pos_full.max()), "next_decode_position": int(pos_full.max()) + 1,
                "last_token_index": L - 1}
            # also check the token-level construction used by T5
            pv2, grid2, n2 = image_inputs(img)
            row["segmentwise_ids_equal_template"] = (trunk + image_cont_ids(n2, A_INSTR)) == ids
            row["image_processor_pixels_equal_template"] = bool(torch.equal(pv2, pv)) and bool(torch.equal(grid2, grid))

            # ---- reference: one full call
            ref_logits, ref_cache, t_full = fwd(enc["input_ids"], attn=enc["attention_mask"], pv=pv, grid=grid,
                                                keep=tail, label="T3.full")
            # ---- reuse: trunk cache, then [image + instruction + header] with explicit positions
            _, trunk_cache, t_trunk = fwd(trunk, pos=arange_pos(0, Tn), keep=1, label="T3.trunk")
            snap = snapshot(trunk_cache)
            br = fork(trunk_cache)
            lg, _, t_cont = fwd(cont, cache=br, pos=pos_c, pv=pv, grid=grid, keep=tail, label="T3.reuse_image_cont")
            row["logits_post_image_positions"] = cmp_logits(lg, ref_logits)
            row["kv_trunk_vs_full"] = cmp_cache(br, ref_cache, 0, Tn)
            row["kv_image_tokens_vs_full"] = cmp_cache(br, ref_cache, img_lo, img_hi, per_layer=True)
            row["kv_post_image_vs_full"] = cmp_cache(br, ref_cache, img_hi, L)
            row["trunk_untouched_after_branch"] = cmp_cache(trunk_cache, snap, 0, Tn)["bit_exact"] and trunk_cache.get_seq_length() == Tn
            # ViT alone (context for the timings)
            sync(); t = time.perf_counter()
            with torch.no_grad():
                img_embeds, deep = core.get_image_features(pv, grid)
            sync(); t_vit = time.perf_counter() - t
            row["seconds"] = {"full_prefill_incl_vit": t_full, "trunk_prefill_once": t_trunk,
                              "reuse_cont_prefill_incl_vit": t_cont, "vit_only": t_vit}
            row["deepstack_levels"] = len(deep)

            # ---- manual path: ViT run separately, LLM called with inputs_embeds + DeepStack args
            with torch.no_grad():
                emb = model.get_input_embeddings()(T_(cont))
                ie = torch.cat(img_embeds, dim=0).to(emb.dtype)
                vmask = (T_(cont) == IMG_PAD)
                emb = emb.masked_scatter(vmask.unsqueeze(-1).expand_as(emb), ie)

                def lm_branch(deepstack, pos, lab):
                    b_ = fork(trunk_cache)
                    sync(); t_ = time.perf_counter()
                    o = core.language_model(inputs_embeds=emb.clone(), position_ids=pos, past_key_values=b_, use_cache=True,
                                            visual_pos_masks=vmask if deepstack else None,
                                            deepstack_visual_embeds=deep if deepstack else None)
                    lgs = model.lm_head(o.last_hidden_state[:, -tail:, :])[0].float()
                    sync()
                    CALLS.append({"label": lab, "new_tokens": len(cont), "cached_tokens": Tn,
                                  "seconds": time.perf_counter() - t_})
                    return lgs, b_, time.perf_counter() - t_
                lg_m, b_m, t_m = lm_branch(True, pos_c, "T3.manual_llm_only")
            row["manual_path_vs_full"] = cmp_logits(lg_m, ref_logits)
            row["manual_path_bit_equal_to_model_forward_path"] = bool(torch.equal(lg_m, lg))
            row["seconds"]["manual_llm_only_cont_prefill"] = t_m
            del b_m, lg_m

            # ---- negative controls (prompt 0): show the comparison is sensitive
            if i == 0:
                neg = {}
                with torch.no_grad():
                    lg_n, b_n, _ = lm_branch(False, pos_c, "T3.neg_no_deepstack")
                neg["no_deepstack"] = {**{k: v for k, v in cmp_logits(lg_n, ref_logits).items()
                                          if k in ("max_abs_diff", "argmax_mismatch_positions", "last_pos_argmax_equal")},
                                       "kv_image_tokens": cmp_cache(b_n, ref_cache, img_lo, img_hi, per_layer=True)}
                del b_n
                with torch.no_grad():
                    lg_n, b_n, _ = lm_branch(True, arange_pos(Tn, L), "T3.neg_sequential_positions")
                neg["sequential_positions_instead_of_mrope"] = {
                    k: v for k, v in cmp_logits(lg_n, ref_logits).items()
                    if k in ("max_abs_diff", "argmax_mismatch_positions", "last_pos_argmax_equal")}
                del b_n
                for name, rd in (("default_api_no_position_ids_rope_deltas_None", None),
                                 ("default_api_no_position_ids_rope_deltas_from_full_prompt", delta.clone())):
                    core.rope_deltas = rd
                    try:
                        b_n = fork(trunk_cache)
                        lg_n, _, _ = fwd(cont, cache=b_n, pv=pv, grid=grid, keep=tail, label="T3.neg_default_api")
                        neg[name] = {k: v for k, v in cmp_logits(lg_n, ref_logits).items()
                                     if k in ("max_abs_diff", "argmax_mismatch_positions", "last_pos_argmax_equal")}
                    except Exception as e:  # noqa: BLE001
                        neg[name] = {"error": repr(e)[:400]}
                core.rope_deltas = None
                # full prompt, no attention mask, with / without use_cache (packed-sequence detection in masking_utils)
                for name, uc in (("full_no_attention_mask_use_cache_True", True),
                                 ("full_no_attention_mask_use_cache_False", False)):
                    try:
                        with torch.no_grad():
                            o = model(input_ids=enc["input_ids"], pixel_values=pv, image_grid_thw=grid, use_cache=uc,
                                      logits_to_keep=tail)
                        neg[name] = {k: v for k, v in cmp_logits(o.logits[0].float(), ref_logits).items()
                                     if k in ("max_abs_diff", "argmax_mismatch_positions", "last_pos_argmax_equal", "bit_exact")}
                        del o
                    except Exception as e:  # noqa: BLE001
                        neg[name] = {"error": repr(e)[:400]}
                core.rope_deltas = None
                row["negative_controls"] = neg
                del lg_n

            # ---- generation
            ref_toks, t_ref_gen = hf_generate(ids, G, G, label="T3.ref_generate", pixel_values=pv, image_grid_thw=grid)
            fc_margins = None
            if not args.light:
                lgf, cfull, _ = fwd(enc["input_ids"], attn=enc["attention_mask"], pv=pv, grid=grid, keep=1,
                                    label="T3.full_prefill_for_custom")
                fc_toks, fc_margins, fc_eos, _ = greedy(cfull, lgf[-1], int(pos_full.max()) + 1, G, G,
                                                        label="T3.full_custom_decode")
                row["gen_fullprefill_customloop_vs_hf_generate"] = cmp_tokens(fc_toks, ref_toks)
                row["ref_natural_eos_step"] = fc_eos
                row["ref_min_margin_over_generation"] = min(fc_margins)
                del cfull, lgf
            ru_toks, ru_margins, ru_eos, t_dec = greedy(br, lg[-1], int(pos_c.max()) + 1, G, G, label="T3.reuse_custom_decode")
            row["gen_reuse_customloop_vs_hf_generate"] = cmp_tokens(ru_toks, ref_toks, fc_margins)
            row["reuse_natural_eos_step"] = ru_eos
            row["gen_seconds"] = {"hf_generate_full_incl_prefill": t_ref_gen, "reuse_decode_only": t_dec}
            row["gen_text_ref"] = tk.decode(ref_toks)[:400]
            row["gen_text_reuse"] = tk.decode(ru_toks)[:400]
            row["branch_cache_len_after_decode"] = br.get_seq_length()
            del br
            if not args.light:
                # (i) stock generate() handed the trunk cache + the full image prompt
                try:
                    core.rope_deltas = None
                    b_g = fork(trunk_cache)
                    toks, t_g = hf_generate(ids, G, G, cache=b_g, label="T3.hf_generate_with_trunk_cache",
                                            pixel_values=pv, image_grid_thw=grid)
                    row["hf_generate_with_trunk_cache"] = dict(cmp_tokens(toks, ref_toks, fc_margins), seconds=t_g,
                                                               text=tk.decode(toks)[:200])
                    del b_g
                except Exception as e:  # noqa: BLE001
                    row["hf_generate_with_trunk_cache"] = {"error": repr(e)[:400]}
                # (ii) hybrid: manual prefill of all but the last prompt token, set rope_deltas, then stock generate()
                try:
                    b_h = fork(trunk_cache)
                    fwd(cont[:-1], cache=b_h, pos=pos_c[..., :-1], pv=pv, grid=grid, keep=1, label="T3.hybrid_prefill")
                    core.rope_deltas = delta.clone()
                    toks, t_g = hf_generate(ids, G, G, cache=b_h, label="T3.hybrid_generate")
                    row["hybrid_manual_prefill_then_hf_generate"] = dict(cmp_tokens(toks, ref_toks, fc_margins), seconds=t_g)
                    del b_h
                except Exception as e:  # noqa: BLE001
                    row["hybrid_manual_prefill_then_hf_generate"] = {"error": repr(e)[:400]}
                core.rope_deltas = None
            T3["per_prompt"].append(row)
            log("[T3]", json.dumps(row))
            del trunk_cache, snap, ref_cache, ref_logits, lg, img_embeds, deep, emb
            gc.collect()
        pp = T3["per_prompt"]
        T3["summary"] = {
            "max_abs_logit_diff_post_image": max(r["logits_post_image_positions"]["max_abs_diff"] for r in pp),
            "max_abs_logit_diff_last_pos": max(r["logits_post_image_positions"]["last_pos_max_abs_diff"] for r in pp),
            "all_bit_exact_logits": all(r["logits_post_image_positions"]["bit_exact"] for r in pp),
            "argmax_equal_all_positions_all_prompts": all(r["logits_post_image_positions"]["argmax_equal_all"] for r in pp),
            "argmax_mismatch_positions_total": sum(r["logits_post_image_positions"]["argmax_mismatch_positions"] for r in pp),
            "last_pos_argmax_equal_all": all(r["logits_post_image_positions"]["last_pos_argmax_equal"] for r in pp),
            "positions_match_all": all(r["positions"]["cont_positions_equal_shifted_local_rope_index"] and
                                       r["positions"]["trunk_positions_equal_index"] for r in pp),
            "kv_image_max_abs_diff": max(max(r["kv_image_tokens_vs_full"]["k_max_abs_diff"],
                                             r["kv_image_tokens_vs_full"]["v_max_abs_diff"]) for r in pp),
            "kv_image_rel_l2_max": max(max(r["kv_image_tokens_vs_full"]["k_rel_l2"],
                                           r["kv_image_tokens_vs_full"]["v_rel_l2"]) for r in pp),
            "gen_identical_prompts": sum(r["gen_reuse_customloop_vs_hf_generate"]["identical"] for r in pp),
            "gen_matching_prefix_per_prompt": [r["gen_reuse_customloop_vs_hf_generate"]["matching_prefix"] for r in pp],
            "n_prompts": len(pp), "gen_tokens": G,
            "mean_seconds_full_prefill_incl_vit": sum(r["seconds"]["full_prefill_incl_vit"] for r in pp) / len(pp),
            "mean_seconds_reuse_cont_prefill_incl_vit": sum(r["seconds"]["reuse_cont_prefill_incl_vit"] for r in pp) / len(pp),
            "mean_seconds_vit_only": sum(r["seconds"]["vit_only"] for r in pp) / len(pp),
        }
        end_test(T3)
        R["T3"] = T3
        log("[T3 summary]", json.dumps(T3["summary"], indent=1))
        save()

    # ================================================================== T5 (trunk growth)
    if "T5" in tests:
        T5 = {"episodes": []}
        begin_test()
        actions = [s[5] for s in STEP_POOL]
        for e in range(args.t5_episodes):
            n_hist0 = [0, 1, 2, 3, 4][e % 5]
            trunk = trunk_ids_of(trunk_text(e, n_hist=n_hist0))
            Tn = len(trunk)
            _, cache, _ = fwd(trunk, pos=arange_pos(0, Tn), keep=1, label="T5.trunk_init")
            used_pos = [arange_pos(0, Tn)]
            ep = {"episode": e, "initial_trunk_tokens": Tn, "steps": []}
            for s in range(args.t5_steps):
                img = Image.open(shots[5 + e * args.t5_steps + s]).convert("RGB")
                pv, grid, n_img = image_inputs(img)
                cont = image_cont_ids(n_img, A_INSTR)
                full = trunk + cont
                L = len(full)
                if s == 0:   # the token-level construction equals the processor's chat template output
                    enc = processor.apply_chat_template(
                        conv_image(trunk_text(e, n_hist=n_hist0), img, A_INSTR), tokenize=True,
                        add_generation_prompt=True, return_dict=True, return_tensors="pt")
                    ep["step0_ids_equal_chat_template"] = enc["input_ids"][0].tolist() == full
                pos_full, delta = rope(full, grid)
                pos_c = cont_pos(cont, grid, Tn)
                st = {"step": s, "trunk_tokens_before": Tn, "branch_tokens": len(cont), "image_tokens": n_img,
                      "screenshot": os.path.basename(shots[5 + e * args.t5_steps + s]),
                      "branch_positions_equal_full": bool(torch.equal(pos_full[..., Tn:], pos_c)),
                      "trunk_positions_equal_full": bool(torch.equal(pos_full[..., :Tn], torch.cat(used_pos, dim=-1)))}
                # full recompute of the A prompt (reference for the branch)
                ref_lg, ref_c, t_full = fwd(full, attn=torch.ones(1, L, dtype=torch.long, device=dev), pv=pv, grid=grid,
                                            keep=1, label="T5.A_full")
                # A branch on the trunk cache, in place
                snap = snapshot(cache)
                lg, _, t_br = fwd(cont, cache=cache, pos=pos_c, pv=pv, grid=grid, keep=1, label="T5.A_reuse")
                st["A_last_logits_vs_full"] = {k: v for k, v in cmp_logits(lg, ref_lg).items()
                                               if k in ("max_abs_diff", "last_pos_argmax_equal", "bit_exact",
                                                        "ref_last_pos_top1_top2_margin")}
                st["A_branch_kv_vs_full"] = {k: v for k, v in cmp_cache(cache, ref_c, Tn, L).items()
                                             if k in ("k_max_abs_diff", "v_max_abs_diff", "k_rel_l2", "v_rel_l2")}
                st["trunk_kv_vs_A_full_prefix"] = {k: v for k, v in cmp_cache(cache, ref_c, 0, Tn).items()
                                                   if k in ("k_max_abs_diff", "v_max_abs_diff", "k_rel_l2", "v_rel_l2", "bit_exact")}
                del ref_c
                toks, margins, _, t_dec = greedy(cache, lg[-1], int(pos_c.max()) + 1, args.t5_max_new, 0, label="T5.A_decode")
                st["seconds"] = {"A_full_prefill": t_full, "A_reuse_prefill": t_br, "A_decode": t_dec}
                st["generated_tokens"] = len(toks)
                st["ended_with_eos"] = toks[-1] in EOS
                st["cache_len_after_branch"] = cache.get_seq_length()
                # discard the image branch
                cache.crop(Tn)
                st["crop_restores_trunk_bit_exact"] = cmp_cache(cache, snap, 0, Tn)["bit_exact"]
                del snap
                # append update (generated ids as-is, EOS dropped) + one action line; run ONLY the new tokens
                upd = [t for t in toks if t not in EOS]
                txt = tk.decode(upd)
                st["update_text"] = txt[:300]
                st["update_retokenize_roundtrip_equal"] = tok(txt) == upd
                act = tok(f"\nAction {n_hist0 + s + 1}: {actions[(e * 3 + s) % len(actions)]}\n")
                new = upd + act
                p_new = arange_pos(Tn, Tn + len(new))
                _, _, t_app = fwd(new, cache=cache, pos=p_new, keep=1, label="T5.trunk_append")
                used_pos.append(p_new)
                trunk = trunk + new
                Tn = len(trunk)
                st["appended_tokens"] = len(new)
                st["trunk_tokens_after"] = Tn
                st["seconds"]["trunk_append"] = t_app
                assert cache.get_seq_length() == Tn
                # from-scratch cache of the same token sequence
                sc_lg, sc_c, t_sc = full_text(trunk, keep=1, label="T5.trunk_scratch")
                st["seconds"]["trunk_from_scratch"] = t_sc
                st["trunk_kv_vs_scratch"] = cmp_cache(cache, sc_c, 0, Tn)
                pos_sc, _ = rope(trunk)
                st["trunk_positions_equal_scratch"] = bool(torch.equal(torch.cat(used_pos, dim=-1), pos_sc))
                del sc_c, sc_lg, lg, ref_lg
                ep["steps"].append(st)
                log("[T5]", e, json.dumps(st))
            # after the last step: agent-B branch on the grown trunk vs full recompute
            suffix = tok(candidates_text(e) + B_INSTR) + HEADER
            fullb = trunk + suffix
            ref_lg, _, t_fb = full_text(fullb, keep=1, label="T5.B_full")
            br = fork(cache)
            lg, _, t_rb = fwd(suffix, cache=br, pos=arange_pos(Tn, Tn + len(suffix)), keep=1, label="T5.B_reuse")
            ep["final_B_branch"] = {"trunk_tokens": Tn, "suffix_tokens": len(suffix),
                                    "letters": cmp_letters(lg[-1], ref_lg[-1]),
                                    "seconds": {"full": t_fb, "reuse": t_rb}}
            log("[T5] final B", e, json.dumps(ep["final_B_branch"]))
            T5["episodes"].append(ep)
            del cache, br, lg, ref_lg
            gc.collect()
        steps = [st for ep in T5["episodes"] for st in ep["steps"]]
        by_step = {}
        for st in steps:
            by_step.setdefault(st["step"], []).append(st)
        T5["summary"] = {
            "episodes": len(T5["episodes"]), "steps_total": len(steps),
            "trunk_kv_bit_exact_vs_scratch_any": any(st["trunk_kv_vs_scratch"]["bit_exact"] for st in steps),
            "trunk_kv_max_abs_diff_vs_scratch": max(max(st["trunk_kv_vs_scratch"]["k_max_abs_diff"],
                                                        st["trunk_kv_vs_scratch"]["v_max_abs_diff"]) for st in steps),
            "trunk_kv_rel_l2_max": max(max(st["trunk_kv_vs_scratch"]["k_rel_l2"], st["trunk_kv_vs_scratch"]["v_rel_l2"]) for st in steps),
            "trunk_kv_rel_l2_max_by_step": {k: max(max(st["trunk_kv_vs_scratch"]["k_rel_l2"],
                                                       st["trunk_kv_vs_scratch"]["v_rel_l2"]) for st in v)
                                            for k, v in sorted(by_step.items())},
            "trunk_kv_max_abs_diff_by_step": {k: max(max(st["trunk_kv_vs_scratch"]["k_max_abs_diff"],
                                                         st["trunk_kv_vs_scratch"]["v_max_abs_diff"]) for st in v)
                                              for k, v in sorted(by_step.items())},
            "positions_equal_all": all(st["trunk_positions_equal_scratch"] and st["branch_positions_equal_full"]
                                       and st["trunk_positions_equal_full"] for st in steps),
            "crop_restores_trunk_bit_exact_all": all(st["crop_restores_trunk_bit_exact"] for st in steps),
            "A_last_logits_max_abs_diff": max(st["A_last_logits_vs_full"]["max_abs_diff"] for st in steps),
            "A_first_token_argmax_equal_all": all(st["A_last_logits_vs_full"]["last_pos_argmax_equal"] for st in steps),
            "A_first_token_argmax_mismatches": sum(not st["A_last_logits_vs_full"]["last_pos_argmax_equal"] for st in steps),
            "update_retokenize_roundtrip_equal_all": all(st["update_retokenize_roundtrip_equal"] for st in steps),
            "final_B_letters_argmax_equal_all": all(ep["final_B_branch"]["letters"]["argmax_equal_26"] for ep in T5["episodes"]),
            "final_B_letters_max_abs_logit_diff": max(ep["final_B_branch"]["letters"]["max_abs_logit_diff_26"] for ep in T5["episodes"]),
            "mean_seconds": {k: sum(st["seconds"][k] for st in steps) / len(steps)
                             for k in ("A_full_prefill", "A_reuse_prefill", "A_decode", "trunk_append", "trunk_from_scratch")},
            "mean_generated_tokens": sum(st["generated_tokens"] for st in steps) / len(steps),
        }
        end_test(T5)
        R["T5"] = T5
        log("[T5 summary]", json.dumps(T5["summary"], indent=1))
        save()

    R["calls"] = CALLS
    R["meta"]["total_model_calls_logged"] = len(CALLS)
    R["meta"]["peak_gpu_GiB_whole_run"] = max(R[t].get("peak_gpu_GiB", 0) for t in ("T1", "T2", "T3", "T4", "T5") if t in R)
    save()
    log("[done] wrote", out_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        if LOG_F is not None:
            LOG_F.write(traceback.format_exc())
            LOG_F.flush()
        raise
