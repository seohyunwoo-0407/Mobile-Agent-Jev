#!/usr/bin/env python
"""Spec question 6.4: are the option labels single tokens at the first assistant position?

Tokenizer / processor only. No model weights are loaded and no GPU is used.

Run:
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
      /home/hyeonrae/yes/envs/qwen3-vl/bin/python check_label_tokens.py

Outputs (next to this file): result.json, run.log
"""
import os
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into J/qwen3_vl or third_party
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # tokenizer only

import importlib.util
import json
import string
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
J = HERE.parents[1]
QWEN_SRC = str((J / "qwen3_vl").resolve(strict=True))
SO1_ROOT = str((J / "third_party" / "open-alternative-jev").resolve(strict=True))
MODEL = "mPLUG/GUI-Owl-1.5-8B-Instruct"

LOG_LINES = []


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG_LINES.append(s)
    print(s, flush=True)


# ---------------------------------------------------------------------------------------------
# Load processor + tokenizer through the project copy of qwen3_vl (same override as OLD/run_model.py)
# ---------------------------------------------------------------------------------------------
import transformers
import transformers.models.qwen3_vl as _pkg

assert "transformers.models.qwen3_vl.processing_qwen3_vl" not in sys.modules
_pkg.__path__ = [QWEN_SRC]
from transformers import AutoProcessor, AutoTokenizer  # noqa: E402

processor = AutoProcessor.from_pretrained(MODEL)
tok = processor.tokenizer
_proc_mod = sys.modules[type(processor).__module__]
assert _proc_mod.__file__.startswith(QWEN_SRC), _proc_mod.__file__
# The modeling module is NOT imported (no weights needed); only check where it WOULD resolve.
_spec = importlib.util.find_spec("transformers.models.qwen3_vl.modeling_qwen3_vl")
assert _spec.origin.startswith(QWEN_SRC), _spec.origin
assert "transformers.models.qwen3_vl.modeling_qwen3_vl" not in sys.modules
assert "torch" not in sys.modules or True

auto_tok = AutoTokenizer.from_pretrained(MODEL)

R = {
    "meta": {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.executable,
        "transformers": transformers.__version__,
        "model": MODEL,
        "processor_class": type(processor).__name__,
        "processor_module_file": _proc_mod.__file__,
        "modeling_module_would_resolve_to": _spec.origin,
        "modeling_module_imported": "transformers.models.qwen3_vl.modeling_qwen3_vl" in sys.modules,
        "tokenizer_class": type(tok).__name__,
        "tokenizer_is_fast": bool(getattr(tok, "is_fast", False)),
        "len_tokenizer": len(tok),
        "vocab_size_attr": tok.vocab_size,
        "auto_tokenizer_class": type(auto_tok).__name__,
        "name_or_path": tok.name_or_path,
    }
}
log("meta:", json.dumps(R["meta"], indent=1))


def enc(s):
    return list(tok.encode(s, add_special_tokens=False))


def enc_many(strs):
    if not strs:
        return []
    return [list(x) for x in tok(list(strs), add_special_tokens=False)["input_ids"]]


def toks(ids):
    return tok.convert_ids_to_tokens(list(ids))


# ---------------------------------------------------------------------------------------------
# 1. Chat template
# ---------------------------------------------------------------------------------------------
SYS = "You are a GUI agent. Pick exactly one option."
USR = "Question: Which action type?\nA. click\nB. long_press\nC. type\nReply with only the letter."

conv_sys_user = [{"role": "system", "content": SYS}, {"role": "user", "content": USR}]
conv_user_only = [{"role": "user", "content": USR}]
conv_struct = [
    {"role": "system", "content": [{"type": "text", "text": SYS}]},
    {"role": "user", "content": [{"type": "text", "text": "Task: open settings\n"},
                                 {"type": "image", "image": "dummy.png"},
                                 {"type": "text", "text": USR}]},
]


def render(apply, conv, **kw):
    return apply(conv, tokenize=False, add_generation_prompt=True, **kw)


tmpl = {}
tmpl["tokenizer_sys_user"] = render(tok.apply_chat_template, conv_sys_user)
tmpl["processor_sys_user"] = render(processor.apply_chat_template, conv_sys_user)
tmpl["tokenizer_user_only"] = render(tok.apply_chat_template, conv_user_only)
tmpl["processor_user_only"] = render(processor.apply_chat_template, conv_user_only)
tmpl["processor_struct_image"] = render(processor.apply_chat_template, conv_struct)
tmpl["tokenizer_struct_image"] = render(tok.apply_chat_template, conv_struct)
tmpl["tokenizer_user_only_enable_thinking_false"] = render(tok.apply_chat_template, conv_user_only,
                                                           enable_thinking=False)
tmpl["tokenizer_user_only_enable_thinking_true"] = render(tok.apply_chat_template, conv_user_only,
                                                          enable_thinking=True)

ids_direct = tok.apply_chat_template(conv_sys_user, tokenize=True, add_generation_prompt=True)
if hasattr(ids_direct, "keys"):
    ids_direct = ids_direct["input_ids"]
ids_direct = list(ids_direct)
ids_via_str = enc(tmpl["tokenizer_sys_user"])
ids_auto = list(auto_tok.encode(tmpl["tokenizer_sys_user"], add_special_tokens=False))
ids_default_special = list(tok.encode(tmpl["tokenizer_sys_user"]))  # add_special_tokens=True (default)

GEN_TAIL = "<|im_start|>assistant\n"
sec1 = {
    "rendered": tmpl,
    "sys_user_ids": ids_via_str,
    "sys_user_tokens": toks(ids_via_str),
    "tokenize_true_equals_encode_of_string": ids_direct == ids_via_str,
    "auto_tokenizer_same_ids": ids_auto == ids_via_str,
    "add_special_tokens_true_changes_ids": ids_default_special != ids_via_str,
    "tokenizer_and_processor_render_identically": tmpl["tokenizer_sys_user"] == tmpl["processor_sys_user"]
    and tmpl["tokenizer_user_only"] == tmpl["processor_user_only"]
    and tmpl["tokenizer_struct_image"] == tmpl["processor_struct_image"],
    "tail_string": tmpl["tokenizer_sys_user"][-len("<|im_end|>\n" + GEN_TAIL):],
    "all_end_with_generation_tail": all(v.endswith("<|im_end|>\n" + GEN_TAIL) for v in tmpl.values()),
    "tail_ids_last5": ids_via_str[-5:],
    "tail_tokens_last5": toks(ids_via_str[-5:]),
    "generation_prompt_ids": enc(GEN_TAIL),
    "generation_prompt_tokens": toks(enc(GEN_TAIL)),
    "default_system_message_inserted_when_none_given": tmpl["tokenizer_user_only"].startswith("<|im_start|>system"),
    "user_only_head": tmpl["tokenizer_user_only"][:40],
    "enable_thinking_kwarg_changes_render": not (
        tmpl["tokenizer_user_only"] == tmpl["tokenizer_user_only_enable_thinking_false"]
        == tmpl["tokenizer_user_only_enable_thinking_true"]),
    "contains_think_tag": any("<think>" in v for v in tmpl.values()),
    "special_ids": {s: enc(s) for s in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>",
                                        "<|image_pad|>", "<|vision_end|>", "assistant", "user", "system", "\n",
                                        "\n\n"]},
    "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id,
    "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id,
    "bos_token": tok.bos_token,
}
R["1_chat_template"] = sec1
log("\n== 1. chat template ==")
for k, v in tmpl.items():
    log(f"[{k}] {v!r}")
for k in ["tokenize_true_equals_encode_of_string", "auto_tokenizer_same_ids", "add_special_tokens_true_changes_ids",
          "tokenizer_and_processor_render_identically", "tail_string", "all_end_with_generation_tail",
          "tail_ids_last5", "tail_tokens_last5", "generation_prompt_ids", "generation_prompt_tokens",
          "default_system_message_inserted_when_none_given", "enable_thinking_kwarg_changes_render",
          "contains_think_tag", "special_ids", "eos_token", "eos_token_id", "pad_token", "pad_token_id", "bos_token"]:
    log(f"  {k}: {sec1[k]!r}")

# Contexts in which a label is appended at the first assistant position.
CONTEXTS = {
    "sys_user_text": tmpl["tokenizer_sys_user"],
    "user_only_text": tmpl["tokenizer_user_only"],
    "struct_with_image_placeholder": tmpl["processor_struct_image"],
    "bare_generation_prompt": GEN_TAIL,
}
CTX_IDS = {k: enc(v) for k, v in CONTEXTS.items()}
# What may follow the label in the model's own continuation (teacher-forcing / decode-check view).
SUFFIXES = {"none": "", "im_end": "<|im_end|>", "newline": "\n", "dot": ".", "dot_space_word": ". click",
            "paren": ")", "colon_space": ": click"}
# How a label is written in the option list of the prompt (label at line start unless noted).
LIST_PREFIX = "Question: Which element?\n"
LIST_FORMATS = {
    "L. text": "{L}. Save (Button)\n",
    "L) text": "{L}) Save (Button)\n",
    "L: text": "{L}: Save (Button)\n",
    "[L] text": "[{L}] Save (Button)\n",
    "(L) text": "({L}) Save (Button)\n",
    "- L. text": "- {L}. Save (Button)\n",
    " L. text (indented)": " {L}. Save (Button)\n",
    "<L> text": "<{L}> Save (Button)\n",
}
LIST_PREFIX_IDS = enc(LIST_PREFIX)


# ---------------------------------------------------------------------------------------------
# Generic family evaluation
# ---------------------------------------------------------------------------------------------
def eval_family(name, labels, keep_per_label=True, max_fail_examples=4):
    labels = list(labels)
    assert len(set(labels)) == len(labels), f"duplicate label strings in {name}"
    standalone = enc_many(labels)
    single = [len(t) == 1 for t in standalone]
    first_id = [t[0] if t else None for t in standalone]

    # context dependence: prompt + label (+ suffix)
    ctx_ok = [True] * len(labels)
    ctx_fail = defaultdict(list)
    for cname, cstr in CONTEXTS.items():
        cids = CTX_IDS[cname]
        for sname, suf in SUFFIXES.items():
            suf_ids_alone = None
            full = enc_many([cstr + lab + suf for lab in labels])
            for i, ids in enumerate(full):
                prefix_same = ids[:len(cids)] == cids
                rest = ids[len(cids):]
                if suf == "":
                    ok = prefix_same and len(rest) == 1 and single[i] and rest[0] == first_id[i]
                else:
                    # the label must still be exactly its own token, immediately at the readout slot,
                    # and must not be merged with what follows
                    ok = (prefix_same and single[i] and len(rest) >= 2 and rest[0] == first_id[i]
                          and tok.decode(rest[1:]) == suf)
                if not ok:
                    ctx_ok[i] = False
                    if len(ctx_fail[f"{cname}|{sname}"]) < max_fail_examples:
                        ctx_fail[f"{cname}|{sname}"].append({"label": labels[i], "appended_ids": rest,
                                                             "appended_tokens": toks(rest),
                                                             "prefix_unchanged": prefix_same})

    # option-list formats: is the label the same token in the prompt listing as at the readout?
    list_fmt = {}
    for fname, fmt in LIST_FORMATS.items():
        full = enc_many([LIST_PREFIX + fmt.format(L=lab) for lab in labels])
        n_same, examples = 0, []
        for i, ids in enumerate(full):
            rest = ids[len(LIST_PREFIX_IDS):]
            same = ids[:len(LIST_PREFIX_IDS)] == LIST_PREFIX_IDS and single[i] and first_id[i] in rest[:3]
            n_same += bool(same)
            if len(examples) < 3 or (not same and len(examples) < 6):
                examples.append({"label": labels[i], "tokens": toks(rest[:6]), "ids": rest[:6], "label_token_present": bool(same)})
        list_fmt[fname] = {"n_label_token_identical_to_readout_token": n_same, "n": len(labels), "examples": examples}

    # decode round trip
    roundtrip = [single[i] and tok.decode(standalone[i]) == labels[i] for i in range(len(labels))]

    # collisions at the readout position: labels whose FIRST token id is the same
    by_first = defaultdict(list)
    for lab, fid in zip(labels, first_id):
        by_first[fid].append(lab)
    first_token_collisions = {str(fid): labs for fid, labs in by_first.items() if len(labs) > 1}
    # proper token-prefix: tokenisation of x is a proper prefix of tokenisation of y
    tokmap = {lab: tuple(t) for lab, t in zip(labels, standalone)}
    proper_prefix_pairs = []
    by_tuple_first = defaultdict(list)
    for lab, t in tokmap.items():
        by_tuple_first[t[0]].append(lab)
    for labs in by_tuple_first.values():
        for x in labs:
            for y in labs:
                if x != y and len(tokmap[x]) < len(tokmap[y]) and tokmap[y][:len(tokmap[x])] == tokmap[x]:
                    proper_prefix_pairs.append([x, y])
    # string-level prefix (informational; harmless for a single-position readout if ids differ)
    labset = set(labels)
    string_prefix_pairs = [[lab[:k], lab] for lab in labels for k in range(1, len(lab)) if lab[:k] in labset]

    usable = [labels[i] for i in range(len(labels)) if single[i] and ctx_ok[i] and roundtrip[i]]
    res = {
        "n": len(labels),
        "n_single_token_standalone": sum(single),
        "n_single_and_context_stable": sum(1 for i in range(len(labels)) if single[i] and ctx_ok[i]),
        "n_usable": len(usable),
        "all_usable": len(usable) == len(labels),
        "n_distinct_first_token_ids": len(by_first),
        "n_labels_in_first_token_collisions": sum(len(v) for v in first_token_collisions.values()),
        "first_token_collision_examples": dict(list(first_token_collisions.items())[:12]),
        "n_proper_token_prefix_pairs": len(proper_prefix_pairs),
        "proper_token_prefix_pair_examples": proper_prefix_pairs[:20],
        "n_string_prefix_pairs": len(string_prefix_pairs),
        "string_prefix_pair_examples": string_prefix_pairs[:10],
        "not_single_examples": [{"label": labels[i], "ids": standalone[i], "tokens": toks(standalone[i])}
                                for i in range(len(labels)) if not single[i]][:8],
        "context_failures": dict(ctx_fail),
        "list_format_token_identity": list_fmt,
        "usable_labels": usable,
    }
    if keep_per_label:
        res["per_label"] = {labels[i]: {"ids": standalone[i], "tokens": toks(standalone[i]), "single": single[i],
                                        "context_stable": ctx_ok[i]} for i in range(len(labels))}
    log(f"\n-- family {name}: n={res['n']} single_standalone={res['n_single_token_standalone']} "
        f"single+context_stable={res['n_single_and_context_stable']} usable={res['n_usable']} "
        f"distinct_first_ids={res['n_distinct_first_token_ids']} "
        f"labels_in_first_token_collisions={res['n_labels_in_first_token_collisions']} "
        f"proper_token_prefix_pairs={res['n_proper_token_prefix_pairs']}")
    if res["not_single_examples"]:
        log("   not single (examples):", [(d["label"], d["tokens"]) for d in res["not_single_examples"][:8]])
    if res["context_failures"]:
        log(f"   context failures in {len(res['context_failures'])} of {len(CONTEXTS) * len(SUFFIXES)} "
            f"(context,suffix) combinations; first examples:")
        for k, v in list(res["context_failures"].items())[:2]:
            log(f"     {k}: {[(d['label'], d['appended_tokens']) for d in v[:4]]}")
    log("   list formats (labels whose listing token == readout token): " +
        ", ".join(f"{k!r}:{v['n_label_token_identical_to_readout_token']}/{v['n']}" for k, v in list_fmt.items()))
    return res


UP = string.ascii_uppercase
LO = string.ascii_lowercase
DG = string.digits

# ---------------------------------------------------------------------------------------------
# 2. A-Z
# ---------------------------------------------------------------------------------------------
log("\n== 2. A-Z ==")
sec2 = {"family": eval_family("A-Z", UP)}
letter_id = {L: enc(L) for L in UP}
log("A-Z standalone ids:", {L: v for L, v in letter_id.items()})

# explicit per-letter in-context table for the main context
table = {}
cids = CTX_IDS["sys_user_text"]
for L in UP:
    ids = enc(CONTEXTS["sys_user_text"] + L)
    rest = ids[len(cids):]
    table[L] = {"standalone_ids": letter_id[L], "standalone_len": len(letter_id[L]),
                "in_context_appended_ids": rest, "prefix_unchanged": ids[:len(cids)] == cids,
                "exactly_one_token_same_id": ids[:len(cids)] == cids and rest == letter_id[L] and len(rest) == 1,
                "decode": tok.decode(letter_id[L])}
sec2["per_letter_in_context_sys_user_text"] = table
sec2["all_26_one_token_same_id_in_context"] = all(v["exactly_one_token_same_id"] for v in table.values())
log("all 26 exactly one token with same id in context (sys_user_text):", sec2["all_26_one_token_same_id_in_context"])

# neighbour variants: what else the model could emit at the first position instead of the bare letter
VARIANTS = {
    "leading_space": " {L}", "dot": "{L}.", "rparen": "{L})", "lparen": "({L}", "paren_both": "({L})",
    "newline_after": "{L}\n", "newline_before": "\n{L}", "colon": "{L}:", "comma": "{L},", "bold": "**{L}**",
    "bracket": "[{L}]", "dquote": "\"{L}\"", "squote": "'{L}'", "backtick": "`{L}`", "option_word": "Option {L}",
    "answer_colon": "Answer: {L}", "the_answer_is": "The answer is {L}", "lowercase": None, "fullwidth": None,
}
variants = {}
first_token_of_variant = defaultdict(dict)
for vname, fmt in VARIANTS.items():
    per = {}
    for L in UP:
        if vname == "lowercase":
            s = L.lower()
        elif vname == "fullwidth":
            s = chr(ord(L) - ord("A") + 0xFF21)
        else:
            s = fmt.format(L=L)
        alone = enc(s)
        full_ids = enc(CONTEXTS["sys_user_text"] + s)
        lcp = 0
        while lcp < min(len(full_ids), len(cids)) and full_ids[lcp] == cids[lcp]:
            lcp += 1
        prefix_unchanged = lcp == len(cids)  # False when the variant re-tokenises the end of the prompt
        inctx = full_ids[lcp:]
        per[L] = {"string": s, "ids_standalone": alone, "tokens_standalone": toks(alone), "ids_in_context": inctx,
                  "tokens_in_context": toks(inctx), "prompt_prefix_unchanged": prefix_unchanged,
                  "same_in_context": prefix_unchanged and alone == inctx, "first_id_in_context": inctx[0],
                  "first_token_is_bare_letter_token": prefix_unchanged and inctx[0] == letter_id[L][0],
                  "contains_bare_letter_token": letter_id[L][0] in inctx,
                  "single_token_standalone": len(alone) == 1}
        first_token_of_variant[vname][L] = inctx[0]
    variants[vname] = {
        "per_letter": per,
        "n_first_token_is_bare_letter_token": sum(v["first_token_is_bare_letter_token"] for v in per.values()),
        "n_contains_bare_letter_token": sum(v["contains_bare_letter_token"] for v in per.values()),
        "n_standalone_equals_in_context": sum(v["same_in_context"] for v in per.values()),
        "n_prompt_prefix_unchanged": sum(v["prompt_prefix_unchanged"] for v in per.values()),
        "n_single_token_standalone": sum(v["single_token_standalone"] for v in per.values()),
        "first_ids_in_context": {L: per[L]["first_id_in_context"] for L in UP},
    }
    ex = per["A"]
    log(f"  variant {vname:16s} e.g. {ex['string']!r:20} alone {ex['tokens_standalone']} {ex['ids_standalone']} "
        f"| in ctx {ex['tokens_in_context']} {ex['ids_in_context']} prefix_unchanged={ex['prompt_prefix_unchanged']} "
        f"| over A-Z: single-token {variants[vname]['n_single_token_standalone']}/26, "
        f"first token == bare letter {variants[vname]['n_first_token_is_bare_letter_token']}/26, "
        f"contains bare letter token {variants[vname]['n_contains_bare_letter_token']}/26")
sec2["variants"] = variants

# neighbours to watch = first tokens of variants that are NOT the bare-letter token
watch = {}
for L in UP:
    w = {}
    for vname in VARIANTS:
        fid = first_token_of_variant[vname][L]
        if fid != letter_id[L][0]:
            w[vname] = {"id": fid, "token": toks([fid])[0], "decoded": tok.decode([fid])}
    watch[L] = w
sec2["neighbour_first_tokens_not_equal_to_label"] = watch
log("  neighbours for 'A' (first token differs from bare 'A'):",
    {k: (v["id"], v["decoded"]) for k, v in watch["A"].items()})

# full vocabulary alias scan: every token id whose decoded text, stripped of whitespace, equals a label
log("\n  scanning full vocabulary for alias tokens ...")
N = len(tok)
decoded_all = tok.batch_decode([[i] for i in range(N)], skip_special_tokens=False)
by_exact = defaultdict(list)
by_strip = defaultdict(list)
for i, s in enumerate(decoded_all):
    by_exact[s].append(i)
    st = s.strip()
    if st and st != s:
        by_strip[st].append(i)
alias = {}
for L in UP:
    alias[L] = {
        "ids_decoding_exactly_to_label": by_exact.get(L, []),
        "ids_decoding_to_label_with_whitespace": [{"id": i, "decoded": decoded_all[i]} for i in by_strip.get(L, [])],
        "ids_fullwidth": by_exact.get(chr(ord(L) - ord("A") + 0xFF21), []),
    }
sec2["vocab_alias_scan"] = alias
sec2["all_letters_have_unique_exact_token"] = all(len(a["ids_decoding_exactly_to_label"]) == 1 for a in alias.values())
log("  every A-Z has exactly one token id decoding exactly to it:", sec2["all_letters_have_unique_exact_token"])
log("  alias for 'A':", alias["A"])
log("  alias for 'Z':", alias["Z"])
R["2_letters_A_Z"] = sec2

# ---------------------------------------------------------------------------------------------
# 3. Alternatives for > 26 options
# ---------------------------------------------------------------------------------------------
log("\n== 3. alternative families ==")
greek_lo = [chr(c) for c in range(0x3B1, 0x3CA) if c != 0x3C2]
greek_up = [chr(c) for c in range(0x391, 0x3AA) if c != 0x3A2]
families = {
    "lower_a-z": list(LO),
    "digits_0-9": list(DG),
    "numbers_10-99": [str(i) for i in range(10, 100)],
    "numbers_1-99": [str(i) for i in range(1, 100)],
    "numbers_00-99_zero_padded": [f"{i:02d}" for i in range(100)],
    "numbers_100-120": [str(i) for i in range(100, 121)],
    "AA-AZ": ["A" + c for c in UP],
    "upper_pairs_AA-ZZ": [a + b for a in UP for b in UP],
    "doubled_AA_BB_.._ZZ": [c + c for c in UP],
    "title_pairs_Aa-Zz": [a + b for a in UP for b in LO],
    "lower_pairs_aa-zz": [a + b for a in LO for b in LO],
    "letter_digit_A0-Z9": [a + d for a in UP for d in DG],
    "digit_letter_0A-9Z": [d + a for d in DG for a in UP],
    "lower_digit_a0-z9": [a + d for a in LO for d in DG],
    "greek_lower": greek_lo,
    "greek_upper": greek_up,
    "circled_1-20": [chr(c) for c in range(0x2460, 0x2474)],
    "circled_A-Z": [chr(c) for c in range(0x24B6, 0x24D0)],
    "fullwidth_A-Z": [chr(c) for c in range(0xFF21, 0xFF3B)],
    "fullwidth_0-9": [chr(c) for c in range(0xFF10, 0xFF1A)],
    "roman_I-XX": ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV",
                   "XVI", "XVII", "XVIII", "XIX", "XX"],
    "ascii_punct": [c for c in string.punctuation],
    "space_upper_ A- Z (only valid after a prefill, not at the bare first position)": [" " + c for c in UP],
    "upper+lower_52": list(UP) + list(LO),
    "upper+lower+digits_62": list(UP) + list(LO) + list(DG),
    "upper+digits_36": list(UP) + list(DG),
    "upper_triples_AAA-ZZZ": [a + b + c for a in UP for b in UP for c in UP],
}
sec3 = {}
for fname, labs in families.items():
    sec3[fname] = eval_family(fname, labs, keep_per_label=len(labs) <= 110)
R["3_alternative_families"] = sec3
log("  a-z ids:", {c: enc(c) for c in LO})
log("  0-9 ids:", {c: enc(c) for c in DG})
log("  AA-AZ ids:", {"A" + c: enc("A" + c) for c in UP})
lower_alias = {c: {"exact": by_exact.get(c, []), "with_ws": [(i, decoded_all[i]) for i in by_strip.get(c, [])]} for c in LO}
R["3b_lower_alias_scan"] = lower_alias

# vocabulary scan: all tokens that decode to short pure-ASCII-alphanumeric strings (what exists at all)
scan = defaultdict(list)
for i, s in enumerate(decoded_all):
    if not s or not s.isascii():
        continue
    if s.isalnum():
        kind = ("upper" if s.isupper() and s.isalpha() else "lower" if s.islower() and s.isalpha()
                else "digits" if s.isdigit() else "mixedalpha" if s.isalpha() else "alnum_mixed")
        scan[f"{kind}_len{len(s)}"].append(s)
vs = {k: {"count": len(v), "examples": sorted(v)[:30]} for k, v in sorted(scan.items()) if int(k.split("len")[1]) <= 3}
R["3b_vocab_scan_ascii_alnum_tokens"] = vs
log("\n  vocab scan (tokens decoding exactly to ASCII alnum strings, by kind/length):")
for k, v in vs.items():
    log(f"    {k}: {v['count']}  e.g. {v['examples'][:12]}")
multi_digit_tokens = [s for i, s in enumerate(decoded_all) if s.strip().isdigit() and len(s.strip()) >= 2 and s.isascii()]
R["3b_multi_digit_ascii_tokens_in_vocab"] = {"count": len(multi_digit_tokens), "examples": multi_digit_tokens[:20]}
log("  multi-digit ASCII number tokens present in vocab:", len(multi_digit_tokens), multi_digit_tokens[:20])
digit_alias = {d: {"exact": by_exact.get(d, []), "with_ws": [(i, decoded_all[i]) for i in by_strip.get(d, [])]} for d in DG}
R["3b_digit_alias_scan"] = digit_alias
log("  digit alias scan:", digit_alias)

# ---------------------------------------------------------------------------------------------
# Recommended alphabets (tokenizer-level validity only; model-level discriminability is NOT measured here)
# ---------------------------------------------------------------------------------------------
log("\n== recommended alphabets ==")
pair_usable = sec3["upper_pairs_AA-ZZ"]["usable_labels"]
pair_usable_set = set(pair_usable)
# rows of the AA..ZZ grid (fixed first letter) that are complete, i.e. all 26 second letters usable
complete_rows = [a for a in UP if all((a + b) in pair_usable_set for b in UP)]
complete_cols = [b for b in UP if all((a + b) in pair_usable_set for a in UP)]
row_counts = {a: sum((a + b) in pair_usable_set for b in UP) for a in UP}
# English words / very common abbreviations that have a strong prior of their own as a first reply token
STOP = {"OK", "NO", "ON", "IN", "IT", "IS", "IF", "AT", "AS", "AN", "AM", "PM", "BE", "BY", "DO", "GO", "HE", "ME",
        "MY", "OF", "OR", "SO", "TO", "UP", "US", "WE", "ID", "TV", "PC", "AI", "UI", "OS", "NA", "HI", "OH", "AH"}
pair_clean = [p for p in pair_usable if p not in STOP]

rec = {}
rec["size_26"] = list(UP)
rec["size_52_upper_then_lower"] = list(UP) + list(LO)
rec["size_62_upper_lower_digits"] = list(UP) + list(LO) + list(DG)
rec["two_letter_grid"] = {
    "n_usable_pairs_of_676": len(pair_usable), "complete_rows_first_letter": complete_rows,
    "complete_cols_second_letter": complete_cols, "row_counts": row_counts,
    "unusable_pairs": [p for p in families["upper_pairs_AA-ZZ"] if p not in pair_usable_set],
    "n_usable_after_stoplist": len(pair_clean), "stoplist": sorted(STOP),
}
# >=100, uniform width (all labels two upper-case letters), lexicographic order, stop-listed words removed
rec["size_100_two_letter_uniform"] = pair_clean[:100]
rec["size_200_two_letter_uniform"] = pair_clean[:200]
# >=100, mixed width: the 62 single characters followed by two-letter tokens
rec["size_100_mixed_62_plus_pairs"] = rec["size_62_upper_lower_digits"] + pair_clean[:38]
rec["max_two_letter_uniform_size"] = len(pair_clean)
# alternative ordering: the 100 two-letter tokens with the LOWEST token ids (earliest BPE merges), shown sorted
_pid = {p: enc(p)[0] for p in pair_clean}
rec["size_100_two_letter_lowest_ids_sorted"] = sorted(sorted(pair_clean, key=_pid.get)[:100])
rec["two_letter_id_stats"] = {
    "lexicographic_first100_max_id": max(_pid[p] for p in pair_clean[:100]),
    "lowest_ids_100_max_id": max(_pid[p] for p in rec["size_100_two_letter_lowest_ids_sorted"]),
    "all_usable_pairs_max_id": max(_pid.values()),
}
# largest single-CHARACTER alphabet that passes: A-Z, a-z, 0-9, Greek lower (no Latin look-alike filtering)
rec["size_86_single_char_with_greek_lower"] = rec["size_62_upper_lower_digits"] + greek_lo
R["recommended_raw"] = rec
log("  usable upper-case pairs:", len(pair_usable), "of 676; complete rows:", complete_rows, "complete cols:", complete_cols)
log("  unusable pairs:", rec["two_letter_grid"]["unusable_pairs"])
log("  row counts (first letter -> number of usable second letters):", row_counts)
log("  usable pairs after stoplist:", len(pair_clean), "| id stats:", rec["two_letter_id_stats"])
log("  size_100_two_letter_uniform:", rec["size_100_two_letter_uniform"])
log("  size_100_two_letter_lowest_ids_sorted:", rec["size_100_two_letter_lowest_ids_sorted"])

final = {}
for key in ["size_26", "size_52_upper_then_lower", "size_62_upper_lower_digits", "size_100_two_letter_uniform",
            "size_200_two_letter_uniform", "size_100_mixed_62_plus_pairs",
            "size_100_two_letter_lowest_ids_sorted", "size_86_single_char_with_greek_lower"]:
    final[key] = eval_family("RECOMMENDED " + key, rec[key], keep_per_label=False)
    final[key]["labels"] = rec[key]
    final[key]["label_ids"] = [t[0] for t in enc_many(rec[key])]
    final[key]["all_ids_distinct"] = len(set(final[key]["label_ids"])) == len(rec[key])
    log(f"   {key}: all_usable={final[key]['all_usable']} ids_distinct={final[key]['all_ids_distinct']} "
        f"string_prefix_pairs={final[key]['n_string_prefix_pairs']}")
R["recommended_validated"] = final

# ---------------------------------------------------------------------------------------------
# 4. Prefix problems (summary across families) -- details are inside each family entry
# ---------------------------------------------------------------------------------------------
log("\n== 4. prefix problems ==")
sec4 = {}
for fname, r in list(sec3.items()) + [("A-Z", sec2["family"])] + [("REC " + k, v) for k, v in final.items()]:
    sec4[fname] = {
        "n": r["n"], "n_distinct_first_token_ids": r["n_distinct_first_token_ids"],
        "n_labels_in_first_token_collisions": r["n_labels_in_first_token_collisions"],
        "n_proper_token_prefix_pairs": r["n_proper_token_prefix_pairs"],
        "n_string_prefix_pairs": r["n_string_prefix_pairs"],
        "readout_unambiguous": r["n_distinct_first_token_ids"] == r["n"] and r["n_proper_token_prefix_pairs"] == 0
        and r["all_usable"],
    }
    log(f"  {fname:32s} n={r['n']:5d} distinct_first_ids={r['n_distinct_first_token_ids']:5d} "
        f"in_collision={r['n_labels_in_first_token_collisions']:5d} proper_tok_prefix_pairs={r['n_proper_token_prefix_pairs']:5d} "
        f"string_prefix_pairs={r['n_string_prefix_pairs']:5d} readout_unambiguous={sec4[fname]['readout_unambiguous']}")
# mixed single digits + two-digit numbers, explicitly
mixed = eval_family("digits_0-9 + numbers_10-99 (mixed)", [str(i) for i in range(100)], keep_per_label=False)
sec4["numbers_0-99_mixed"] = {k: mixed[k] for k in ["n", "n_distinct_first_token_ids", "n_labels_in_first_token_collisions",
                                                    "n_proper_token_prefix_pairs", "proper_token_prefix_pair_examples",
                                                    "first_token_collision_examples"]}
R["4_prefix_problems"] = sec4

# ---------------------------------------------------------------------------------------------
# 5. so1 cross-check: run so1's own PromptBuilder / Choice against this tokenizer
# ---------------------------------------------------------------------------------------------
log("\n== 5. so1 cross-check ==")
sec5 = {}
sys.path.insert(0, SO1_ROOT)
try:
    import so1
    from so1 import Choice, PromptBuilder
    from so1.schema import LETTERS, MAX_OPTIONS
    sec5["so1_file"] = so1.__file__
    assert so1.__file__.startswith(SO1_ROOT), so1.__file__
    sec5["so1_version"] = so1.__version__
    sec5["LETTERS"] = LETTERS
    sec5["MAX_OPTIONS"] = MAX_OPTIONS
    pb = PromptBuilder(tok)
    sec5["user_turn_start_ids"] = pb._user_start
    sec5["user_turn_start_tokens"] = toks(pb._user_start)
    sec5["separator_ids"] = pb._separator
    sec5["separator_tokens"] = toks(pb._separator)
    try:
        lid = pb.label_ids(26)
        sec5["label_ids_26_accepted"] = True
        sec5["label_ids_26"] = list(lid)
        sec5["label_ids_26_equal_to_section2_ids"] = list(lid) == [letter_id[L][0] for L in UP]
    except Exception as e:  # noqa: BLE001
        sec5["label_ids_26_accepted"] = False
        sec5["label_ids_26_error"] = repr(e)
    try:
        pb.label_ids(27)
        sec5["label_ids_27"] = "returned without error"
    except Exception as e:  # noqa: BLE001
        sec5["label_ids_27"] = "raised " + repr(e)
    sec5["label_ids_27_silent_truncation"] = len(PromptBuilder(tok).label_ids(27)) if sec5["label_ids_27"].startswith("returned") else None
    try:
        Choice("q", [f"opt{i}" for i in range(27)])
        sec5["choice_27_options"] = "accepted"
    except Exception as e:  # noqa: BLE001
        sec5["choice_27_options"] = "raised " + repr(e)
    try:
        Choice("q", [f"opt{i}" for i in range(26)])
        sec5["choice_26_options"] = "accepted"
    except Exception as e:  # noqa: BLE001
        sec5["choice_26_options"] = "raised " + repr(e)

    q1 = Choice("Which action type?", ["click", "long_press", "type", "swipe up", "swipe down", "swipe left",
                                       "swipe right", "back", "home", "open_app", "answer", "wait"], name="q1")
    q2 = Choice("Which element?", [f"element {i}" for i in range(26)], name="q2")
    packed = pb.packed("Task: open settings", [q1, q2])
    sec5["packed_len"] = len(packed)
    sec5["packed_positions"] = packed.positions
    sec5["packed_text"] = tok.decode(packed.ids)
    sec5["packed_readout_tokens"] = [toks(packed.ids[max(0, p - 2):p + 1]) for p in packed.positions]
    gen_ids = enc(GEN_TAIL)
    sec5["packed_readouts_are_generation_prompt_tail"] = all(
        packed.ids[p - len(gen_ids) + 1:p + 1] == gen_ids for p in packed.positions)
    sec5["packed_last_position_is_last_token"] = packed.positions[-1] == len(packed.ids) - 1
    single = pb.packed("Task: open settings", [q1])
    sec5["single_turn_text"] = tok.decode(single.ids)
    sec5["single_turn_has_think_tag"] = "<think>" in sec5["single_turn_text"]
    sec5["single_turn_starts_with_system"] = sec5["single_turn_text"].startswith("<|im_start|>system")
    # so1 lists options as "A. option" at line start: is the letter in the listing the same token as the readout id?
    lst_ids = single.ids
    sec5["listing_contains_label_token_for_each_option"] = all(lid[i] in lst_ids for i in range(q1.n))
    sec5["render_turn_example"] = so1.prompting.render_turn(q1, "Task: open settings", first=True)
    sec5["import_ok"] = True
except Exception as e:  # noqa: BLE001
    import traceback
    sec5["import_ok"] = False
    sec5["error"] = traceback.format_exc()
R["5_so1_cross_check"] = sec5
for k, v in sec5.items():
    log(f"  {k}: {v!r}")

# ---------------------------------------------------------------------------------------------
# 6. Segment-boundary re-tokenisation (matters for KV-cache reuse and for where the readout slot is)
#    Is enc(a + b) == enc(a) + enc(b)?  If not, a cached prefix cannot be extended by re-tokenising strings.
# ---------------------------------------------------------------------------------------------
log("\n== 6. segment boundary checks ==")
BOUNDARIES = {
    "gen_prompt + letter": (GEN_TAIL, "A"),
    "gen_prompt + newline-led text": (GEN_TAIL, "\nA"),
    "line + line (a ends with \\n)": ("Action 3: click \"Save\" (Button).\n", "Action 4: back.\n"),
    "line + blank-line-led text": ("Observation: x\n", "\nPlan: y"),
    "text without trailing newline + newline-led": ("Observation: x", "\nPlan: y"),
    "im_end newline + im_start": ("<|im_end|>\n", "<|im_start|>user\n"),
    "text + vision_start": ("Task: open settings\n", "<|vision_start|><|image_pad|><|vision_end|>"),
    "vision_end + text": ("<|vision_start|><|image_pad|><|vision_end|>", "Question: which?"),
    "vision_end + newline-led text": ("<|vision_start|><|image_pad|><|vision_end|>", "\nQuestion: which?"),
    "colon + space-letter": ("Answer:", " A"),
    "colon-space + letter": ("Answer: ", "A"),
    "word + word": ("Candidates", ":\nA. Save"),
    "space end + word": ("Next: click ", "Save"),
    "punct + newline": ("(Button)", "\n"),
    "double newline end + text": ("Status: ok\n\n", "Candidates:"),
    "newline + double newline": ("Status: ok\n", "\n\nCandidates:"),
}
sec6 = {}
for name, (a, b) in BOUNDARIES.items():
    ea, eb, eab = enc(a), enc(b), enc(a + b)
    sec6[name] = {"a": a, "b": b, "concat_equals_joint": ea + eb == eab, "enc_a_tail": toks(ea[-3:]),
                  "enc_b_head": toks(eb[:3]), "joint_around_boundary": toks(eab[max(0, len(ea) - 3):len(ea) + 3])}
    log(f"  {name:45s} enc(a)+enc(b)==enc(a+b): {sec6[name]['concat_equals_joint']}  "
        f"a_tail={sec6[name]['enc_a_tail']} b_head={sec6[name]['enc_b_head']} joint={sec6[name]['joint_around_boundary']}")
R["6_segment_boundaries"] = sec6

# so1 leaves no bytecode behind
R["meta"]["so1_pycache_exists_after_run"] = os.path.isdir(os.path.join(SO1_ROOT, "so1", "__pycache__"))
R["meta"]["torch_imported"] = "torch" in sys.modules
R["meta"]["modeling_module_imported_at_end"] = "transformers.models.qwen3_vl.modeling_qwen3_vl" in sys.modules
log("\nmeta at end:", {k: R["meta"][k] for k in ["so1_pycache_exists_after_run", "torch_imported", "modeling_module_imported_at_end"]})

# ---------------------------------------------------------------------------------------------
# Summary (every value below is computed above in this run)
# ---------------------------------------------------------------------------------------------
fam = sec3
R["summary"] = {
    "generation_prompt_tail": {"string": GEN_TAIL, "ids": enc(GEN_TAIL), "tokens": toks(enc(GEN_TAIL))},
    "default_system_message": sec1["default_system_message_inserted_when_none_given"],
    "A_Z_all_single_token_and_context_stable": sec2["family"]["all_usable"],
    "A_Z_ids": [letter_id[L][0] for L in UP],
    "a_z_all_usable": fam["lower_a-z"]["all_usable"], "a_z_ids": [enc(c)[0] for c in LO],
    "digits_0_9_all_usable": fam["digits_0-9"]["all_usable"], "digit_ids": [enc(c)[0] for c in DG],
    "two_digit_numbers_single_token_count": fam["numbers_10-99"]["n_single_token_standalone"],
    "multi_digit_number_tokens_in_vocab": len(multi_digit_tokens),
    "AA_AZ_all_usable": fam["AA-AZ"]["all_usable"],
    "upper_pairs_usable_of_676": fam["upper_pairs_AA-ZZ"]["n_usable"],
    "lower_pairs_usable_of_676": fam["lower_pairs_aa-zz"]["n_usable"],
    "letter_digit_pairs_usable_of_260": fam["letter_digit_A0-Z9"]["n_usable"],
    "upper_triples_usable_of_17576": fam["upper_triples_AAA-ZZZ"]["n_usable"],
    "recommended": {k: {"n": v["n"], "all_usable": v["all_usable"], "all_ids_distinct": v["all_ids_distinct"],
                        "n_string_prefix_pairs": v["n_string_prefix_pairs"], "labels": v["labels"],
                        "label_ids": v["label_ids"]} for k, v in final.items()},
    "so1": {k: sec5.get(k) for k in ["label_ids_26_accepted", "label_ids_26_equal_to_section2_ids", "label_ids_27",
                                     "label_ids_27_silent_truncation", "choice_27_options", "MAX_OPTIONS",
                                     "packed_readouts_are_generation_prompt_tail", "single_turn_has_think_tag"]},
    "caveat": "tokenizer-level facts only; no model weights were loaded, so how much probability mass the model "
              "puts on these label tokens (versus neighbours such as ' A' or '(A') was NOT measured here",
}


def dumps(o, ind=0):
    """JSON with one-line lists of scalars (keeps the file small and still readable)."""
    pad = " " * ind
    if isinstance(o, dict):
        if not o:
            return "{}"
        items = [f"{pad} {json.dumps(str(k), ensure_ascii=False)}: {dumps(v, ind + 1)}" for k, v in o.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(o, (list, tuple)):
        if all(not isinstance(x, (dict, list, tuple)) for x in o) or all(
                isinstance(x, (list, tuple)) and all(not isinstance(y, (dict, list, tuple)) for y in x) for x in o):
            return json.dumps(o, ensure_ascii=False)
        return "[\n" + ",\n".join(pad + " " + dumps(x, ind + 1) for x in o) + "\n" + pad + "]"
    return json.dumps(o, ensure_ascii=False)


_txt = dumps(R)
json.loads(_txt)  # must be valid JSON
(HERE / "result.json").write_text(_txt)
(HERE / "run.log").write_text("\n".join(LOG_LINES) + "\n")
print("wrote", HERE / "result.json", "and", HERE / "run.log")
