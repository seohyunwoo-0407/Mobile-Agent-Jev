"""CORE token-boundary check with the real GUI-Owl tokenizer (MPY only; CPU; no weights, no GPU).

- every prompt segment is tokenised alone; branches are id concatenations; the trunk is an id prefix of
  every branch;
- the text-only B branches (Q1, Q2) and the trunk: segment-wise ids == whole-string tokenisation (contract
  4.2 requires it for Q2); every other adjacent-segment boundary that differs is reported;
- every option line (A-Z, a-z, 0-9, Q1 A-L / a-l) starts with exactly one label token at line start, and
  enc(TAIL_TEXT + label) == TAIL_IDS + [label id] for all 62 labels;
- the step-1 A prompt text equals the chat template output for system + user[text, image, text];
- token counts of the contract's section 4.2 example (v4 numbers are printed and checked below);
- v4: the Q2 none option line '<L>. none of the elements above matches' starts with one label token, also
  for the 26th label (Z) and in the play-off; deltas in the v4 field order.
Writes J/checks/ab/core/token_check.json.

Run: CUDA_VISIBLE_DEVICES= /home/hyeonrae/yes/envs/qwen3-vl/bin/python jev/ab/tests/core/test_tokens.py
"""
import json
import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _probe  # noqa: E402

from jev.ab.core import candidates as C  # noqa: E402
from jev.ab.core import labels as L  # noqa: E402
from jev.ab.core import prompts as P  # noqa: E402
from jev.ab.core.render import candidate_body  # noqa: E402

MODEL = "mPLUG/GUI-Owl-1.5-8B-Instruct"
GOAL = ("Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: "
        "Ignorance is bliss.")
# v4 field order (Status, Next, Argument, Observation, Plan); same field texts as the v3 example
D1 = P.delta_standin_text("The home screen is shown.",
                          "1. Open Markor. 2. Create a new file named 2023_01_26_wise_yacht.md. 3. Type "
                          "\"Ignorance is bliss.\" into the note. 4. Save the note and finish.",
                          "Open the Markor app.", "markor")
D2 = P.delta_standin_text("Markor is open and shows the list of files.", "unchanged",
                          "Click the \"Create a new file or folder\" button at the bottom right.", None)


def main():
  ck = _probe.Checker("test_tokens")
  from transformers import AutoTokenizer
  tk = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

  def enc(s):
    return tk.encode(s, add_special_tokens=False)

  report = {"tokenizer": type(tk).__name__, "model": MODEL, "prompt_version": P.PROMPT_VERSION}
  vs, ve, pad = (tk.convert_tokens_to_ids(x) for x in (P.VISION_START, P.VISION_END, P.IMAGE_PAD))
  ck.check(enc(P.TAIL_TEXT) == P.TAIL_IDS, "tail ids", enc(P.TAIL_TEXT))

  F = _probe.load_forests()
  sc = C.extract(F["crawl_MarkorCreateNote_01"], (1080, 2400))
  bodies = [candidate_body(c) for c in sc.candidates]

  # segments as (kind, text or None, ids)
  def seg(kind, text):
    return (kind, text, enc(text))
  trunk = [seg("system", P.system_segment_text()), seg("task", P.task_segment_text(GOAL)),
           seg("update_head", P.update_head_text(1)), seg("delta", D1), seg("update_tail", P.UPDATE_TAIL_TEXT),
           seg("action", P.action_segment_text(1, 'open_app "markor"'))]
  image = ("image", P.IMAGE_PRE_TEXT + P.VISION_START + P.IMAGE_PAD * 2550 + P.VISION_END + P.IMAGE_POST_TEXT,
           enc(P.IMAGE_PRE_TEXT) + [vs] + [pad] * 2550 + [ve] + enc(P.IMAGE_POST_TEXT))
  pend = [seg("update_head", P.update_head_text(2)), seg("delta", D2), seg("update_tail", P.UPDATE_TAIL_TEXT)]
  tail = seg("tail", P.TAIL_TEXT)
  az = L.labels_for(len(bodies), "AZ26")
  branches = {
      "A": trunk + [image, seg("a_instr", P.a_instruction_text(2)), tail],
      "A_step1": trunk[:2] + [image, seg("a_instr", P.a_instruction_text(1)), tail],
      "B_Q1": trunk + pend + [seg("cands", P.cands_segment_text(bodies, False)),
                              seg("b_instr", P.q1_instruction_text(2)), tail],
      "B_Q1_labeled": trunk + pend + [seg("cands", P.cands_segment_text(bodies, False, labels=az)),
                                      seg("b_instr", P.q1_instruction_text(2, "abcdefghijkl")), tail],
      "B_Q1_none": trunk + pend + [seg("b_instr", P.q1_instruction_text(2)), tail],
      "B_Q2": trunk + pend + [seg("cands", P.cands_segment_text(bodies, False, labels=az)),
                              seg("b_instr", P.q2_instruction_text(2, "click")), tail],
      "B_Q2_none": trunk + pend + [seg("cands", P.cands_segment_text(bodies, False, labels=az)),
                                   seg("b_instr", P.q2_instruction_text(2, "click", none_label=L.labels_for(
                                       len(bodies) + 1, "AZ26")[-1])), tail],
      "B_Q2_type": trunk + pend + [seg("cands", P.cands_segment_text(bodies[:1], True, labels=["A"])),
                                   seg("b_instr", P.q2_instruction_text(2, "type", "Ignorance is bliss.")), tail],
      "B_Q2_group": trunk + pend + [seg("cands", P.cands_segment_text(bodies[:6], False, labels=list("ABCDEF"),
                                                                    part=P.group_part_text(1, 2))),
                                    seg("b_instr", P.q2_instruction_text(2, "long_press")), tail],
      "B_Q2_playoff": trunk + pend + [seg("cands", P.cands_segment_text(bodies[:2], False, labels=["A", "B"],
                                                                      part=P.PLAYOFF_PART_TEXT)),
                                      seg("b_instr", P.q2_instruction_text(2, "click", none_label="C")), tail],
      "OP": trunk + pend + [image, seg("op_instr", P.op_instruction_text(2, "click")), tail],
  }
  trunk_ids = sum((s[2] for s in trunk), [])
  counts = {"system": len(trunk[0][2]), "task": len(trunk[1][2]), "trunk": len(trunk_ids),
            "delta1": len(enc(D1)), "delta2": len(enc(D2)),
            "a_instr_1": len(enc(P.a_instruction_text(1))), "a_instr_2": len(enc(P.a_instruction_text(2))),
            "cands_unlabeled": len(enc(P.cands_segment_text(bodies, False))),
            "cands_labeled": len(enc(P.cands_segment_text(bodies, False, labels=az))),
            "q1_block": len(enc(P.q1_instruction_text(2))),
            "q1_block_lower": len(enc(P.q1_instruction_text(2, "abcdefghijkl"))),
            "q2_block": len(enc(P.q2_instruction_text(2, "click"))),
            "q2_block_type": len(enc(P.q2_instruction_text(2, "type", "Ignorance is bliss."))),
            "q2_block_none": len(enc(P.q2_instruction_text(2, "click", none_label="L"))),
            "q2_block_type_none": len(enc(P.q2_instruction_text(2, "type", "Ignorance is bliss.", none_label="B"))),
            "image": len(image[2]), "headers_min": len(enc(P.delta_standin_text("", "unchanged", "", None)))}
  for name, segs in branches.items():
    ids = sum((s[2] for s in segs), [])
    counts[f"branch_{name}"] = len(ids)
    if name != "A_step1":
      ck.check(ids[:len(trunk_ids)] == trunk_ids, f"trunk is an id prefix of {name}")
  # ab-prompts-v7 (Then lines start with an action type, one example). v5 (Then section after Argument, two
  # system sentences on it) was: A 4102, a_instr 343/399. Counts ran with this test;
  # v4 was: system 933, trunk 1082, A 3957, a_instr 260/313, Q1 1467, Q2 1408, delta 87/48, headers 23, Q2+none 1429;
  # v3 was: system 913, trunk 1061, A 3906, a_instr 239/283, Q1 1446, Q2 1387, delta 86/48.
  # ab-prompts-v7 (v5 without Then; A Observation wording of v5): = v4 except a_instr_2 316 (v4 313), A 3960.
  # v6 was: system 987, trunk 1141, A 4179, a_instr 420/476, Q1 1531, Q2 1472, delta 92/53, headers 28, Q2+none 1493.
  want = {"system": 933, "trunk": 1082, "branch_A": 3960, "a_instr_1": 260, "a_instr_2": 316, "branch_B_Q1": 1467,
          "cands_unlabeled": 217, "q1_block": 110, "q1_block_lower": 110, "branch_B_Q2": 1408, "cands_labeled": 228,
          "q2_block": 40, "q2_block_type": 54, "delta1": 87, "delta2": 48, "headers_min": 23, "image": 2557,
          "q2_block_none": 61, "q2_block_type_none": 75, "branch_B_Q2_none": 1429}
  for k, v in want.items():
    ck.check(counts[k] == v, f"token count {k} == contract {v}", counts[k])
  report["counts"] = counts

  # segment-wise vs whole-string tokenisation
  equal = {}
  for name, segs in branches.items():
    ids = sum((s[2] for s in segs), [])
    whole = enc("".join(s[1] for s in segs))
    equal[name] = ids == whole
  equal["trunk"] = trunk_ids == enc("".join(s[1] for s in trunk))
  report["segmentwise_equals_whole"] = equal

  # v4: with Plan last, a delta often ends in '.', and the code-made update_tail '\n' after it is its own
  # token where whole-string tokenisation would merge '.\n'. A's ids are kept as generated (user decision
  # 3), so this boundary stays non-canonical; the trunk is still an exact id prefix (checked above). Every
  # OTHER boundary must be canonical: whole-string ids of the chunks between delta->update_tail
  # boundaries, concatenated, must equal the segment-wise ids.
  def chunked(segs):
    out, cur = [], ""
    for i, sg in enumerate(segs):
      cur += sg[1]
      if sg[0] == "delta" and i + 1 < len(segs) and segs[i + 1][0] == "update_tail":
        out.extend(enc(cur))
        cur = ""
    return out + enc(cur)
  equal_chunked = {}
  for name, segs in list(branches.items()) + [("trunk", trunk)]:
    ids = sum((s[2] for s in segs), [])
    equal_chunked[name] = ids == chunked(segs)
  report["segmentwise_equals_whole_except_delta_tail"] = equal_chunked
  for name in ("B_Q2", "B_Q1", "trunk", "B_Q2_type", "B_Q1_labeled", "B_Q1_none", "B_Q2_none", "B_Q2_playoff",
               "A", "A_step1", "OP"):
    ck.check(equal_chunked[name], f"segment-wise ids == whole-string ids except at delta->update_tail, {name}")
  report["delta_tail_canonical"] = {"D1": enc(D1) + enc(P.UPDATE_TAIL_TEXT) == enc(D1 + P.UPDATE_TAIL_TEXT),
                                     "D2": enc(D2) + enc(P.UPDATE_TAIL_TEXT) == enc(D2 + P.UPDATE_TAIL_TEXT)}
  print("delta->update_tail boundary canonical for D1:", enc(D1) + enc(P.UPDATE_TAIL_TEXT) == enc(D1 + P.UPDATE_TAIL_TEXT),
        "for D2:", enc(D2) + enc(P.UPDATE_TAIL_TEXT) == enc(D2 + P.UPDATE_TAIL_TEXT))
  # every adjacent-segment boundary over all segment kinds, with tricky deltas
  tricky_deltas = [D1, D2, "### Status ###\ncontinue.", "ends with colon:", "ends with newline\n",
                   "ends with two newlines\n\n", "", " leading space", "\n", "a"]
  kinds = {"system": P.system_segment_text(), "task": P.task_segment_text(GOAL),
           "task_notes": P.task_segment_text("Record in Audio Recorder"),
           "update_head": P.update_head_text(3), "update_tail": P.UPDATE_TAIL_TEXT,
           "action": P.action_segment_text(3, 'click "Save" (Button)'),
           "image_pre": P.IMAGE_PRE_TEXT, "image_post": P.IMAGE_POST_TEXT,
           "a_instr": P.a_instruction_text(3), "cands": P.cands_segment_text(bodies, True, labels=az),
           "cands_bullets": P.cands_segment_text(bodies, False), "q1": P.q1_instruction_text(3),
           "q2": P.q2_instruction_text(3, "click"), "op": P.op_instruction_text(3, "click"), "tail": P.TAIL_TEXT}
  pairs = [("system", "task"), ("system", "task_notes"), ("task", "update_head"), ("task_notes", "update_head"),
           ("update_head", "DELTA"), ("DELTA", "update_tail"), ("update_tail", "action"), ("action", "update_head"),
           ("task", "image_pre"), ("action", "image_pre"), ("image_post", "a_instr"), ("a_instr", "tail"),
           ("update_tail", "cands"), ("update_tail", "cands_bullets"), ("cands", "q1"), ("cands_bullets", "q1"),
           ("cands", "q2"), ("q1", "tail"), ("q2", "tail"), ("update_tail", "q1"), ("update_tail", "image_pre"),
           ("op", "tail")]
  diffs = []
  n_pairs = 0
  for a, b in pairs:
    for d in (tricky_deltas if "DELTA" in (a, b) else [None]):
      ta = d if a == "DELTA" else kinds[a]
      tb = d if b == "DELTA" else kinds[b]
      n_pairs += 1
      if enc(ta) + enc(tb) != enc(ta + tb):
        diffs.append({"left": a, "right": b, "delta": d if d is None else d[-30:],
                      "left_tail": repr(ta[-12:]), "right_head": repr(tb[:12])})
  report["boundary_pairs_checked"] = n_pairs
  report["boundary_mismatches"] = diffs
  print(f"boundaries: {n_pairs} adjacent pairs checked, {len(diffs)} where enc(a)+enc(b) != enc(a+b):")
  for d in diffs:
    print("  ", d)

  # option lines start with one label token
  def check_option_lines(text, letters, what):
    out = tk(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = out["input_ids"], out["offset_mapping"]
    starts = {o[0]: (i, o) for i, o in enumerate(offs)}
    pos = 0
    bad = []
    for line in text.split("\n"):
      for lab in letters:
        if line.startswith(lab + ". "):
          hit = starts.get(pos)
          want_id = tk.convert_tokens_to_ids(lab)
          if hit is None or ids[hit[0]] != want_id or hit[1][1] != pos + 1:
            bad.append((lab, hit and tk.convert_ids_to_tokens(ids[hit[0]])))
          break
      pos += len(line) + 1
    ck.check(not bad, f"option lines start with a single label token: {what}", bad[:5])
    return len(bad)
  az62 = L.ALPHABETS["AZaz09_62"]
  fake = [f'"Item {i}" (Item) at ({i * 10}, {i * 15})' for i in range(62)]
  check_option_lines(P.cands_segment_text(fake[:26], False, labels=L.labels_for(26, "AZ26")), az62, "AZ26 x26")
  check_option_lines(P.cands_segment_text(fake, False, labels=L.labels_for(62, "AZaz09_62")), az62, "AZaz09_62 x62")
  check_option_lines(P.cands_segment_text(bodies, True, labels=az, part="part 2 of 3"), az62, "group part")
  check_option_lines(P.cands_segment_text(["(no label) (Icon) at (5, 5)", 'id:x (Item) at (1, 1)'], False,
                                          labels=["A", "B"]), az62, "weak bodies")
  check_option_lines(P.q1_instruction_text(2), "ABCDEFGHIJKL", "Q1 A-L")
  check_option_lines(P.q1_instruction_text(2, "abcdefghijkl"), "abcdefghijkl", "Q1 a-l")
  # v4: the none option line in the Q2 instruction, for every label it can get (AZ26: B..Z; 62: up to '9')
  for lab in az62[1:]:
    q2t = P.q2_instruction_text(2, "click", none_label=lab)
    check_option_lines(q2t, lab, f"Q2 none option {lab}")
    ck.check(f"\n{lab}. none of the elements above matches\n" in q2t, f"none option line present {lab}")
  # whole Q2 block (cands + instruction) with 25 candidates + none = 26 labels (largest AZ26 single pass)
  q2_25 = (P.cands_segment_text(fake[:25], False, labels=L.labels_for(25, "AZ26"))
           + P.q2_instruction_text(2, "type", "x", none_label="Z"))
  ck.check(check_option_lines(q2_25, az62, "Q2 25 + none (Z)") == 0, "Q2 25 + none: all 26 option lines")
  # also every label as the first line of a segment (no preceding newline in the same segment)
  bad_first = [lab for lab in az62 if enc(f"{lab}. x")[0] != tk.convert_tokens_to_ids(lab)]
  ck.check(not bad_first, "label first in a segment is one token", bad_first)
  # assistant first position
  for name, ids in L.EXPECTED_IDS.items():
    letters = L.ALPHABETS[name]
    got = [tk.convert_tokens_to_ids(c) for c in letters]
    ck.check(got == ids, f"label ids {name}", got)
    ck.check(all(enc(c) == [i] for c, i in zip(letters, ids)), f"labels single tokens {name}")
    ck.check(all(enc(P.TAIL_TEXT + c) == P.TAIL_IDS + [i] for c, i in zip(letters, ids)),
             f"enc(TAIL + label) == TAIL_IDS + [id] {name}")
  ck.check([tk.convert_tokens_to_ids(c) for c in "abcdefghijkl"] == L.Q1_LETTER_IDS["lower"], "Q1 lower ids")

  # chat template: step-1 A prompt text
  conv = [{"role": "system", "content": P.SYSTEM_TEXT},
          {"role": "user", "content": [
              {"type": "text", "text": P.task_segment_text(GOAL)[len("<|im_start|>user\n"):] + P.IMAGE_PRE_TEXT},
              {"type": "image"},
              {"type": "text", "text": P.IMAGE_POST_TEXT + P.a_instruction_text(1)}]}]
  try:
    templ = tk.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    mode = "structured content"
  except Exception as e:  # pylint: disable=broad-except
    templ, mode = None, f"structured content failed: {type(e).__name__}"
  mine = (P.system_segment_text() + P.task_segment_text(GOAL) + P.image_segment_text(1)
          + P.a_instruction_text(1) + P.TAIL_TEXT)
  if templ is None or templ != mine:
    conv2 = [{"role": "system", "content": P.SYSTEM_TEXT},
             {"role": "user", "content": P.task_segment_text(GOAL)[len("<|im_start|>user\n"):] + P.IMAGE_PRE_TEXT
              + "@@IMG@@" + P.IMAGE_POST_TEXT + P.a_instruction_text(1)}]
    templ2 = tk.apply_chat_template(conv2, tokenize=False, add_generation_prompt=True)
    mine2 = mine.replace(P.VISION_START + P.IMAGE_PAD + P.VISION_END, "@@IMG@@")
    print(f"chat template ({mode}) differs; placeholder comparison:", templ2 == mine2)
    if templ is not None:
      i = next((k for k in range(min(len(templ), len(mine))) if templ[k] != mine[k]), None)
      print("  first difference at", i, repr(templ[i - 20:i + 40]) if i is not None else "", "|",
            repr(mine[i - 20:i + 40]) if i is not None else "")
    ck.check(templ2 == mine2, "A step-1 text == chat template (placeholder)")
    report["chat_template"] = {"structured_equal": False, "placeholder_equal": templ2 == mine2, "mode": mode}
  else:
    ck.check(True, "A step-1 text == chat template (structured)")
    report["chat_template"] = {"structured_equal": True, "mode": mode}
  print("counts:", json.dumps(counts))
  print("segment-wise == whole:", json.dumps(equal))
  with open(os.path.join(_probe.OUT, "token_check.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, ensure_ascii=False, indent=1)
  ck.done()


if __name__ == "__main__":
  main()
