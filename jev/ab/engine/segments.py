"""Token-id segments, the trunk / branch layout and the branch builders (contract 4.1, 5.2, 5.3).

Every prompt is a list of token-id segments. Each segment's text is tokenised ON ITS OWN
(`encode(text, add_special_tokens=False)`) and the ids are concatenated; generated ids are
appended as ids. Text is never re-tokenised after concatenation (enc(a)+enc(b) != enc(a+b)
at some boundaries, label-tokens.json). Hence the trunk ids are an exact prefix of every
branch built on it, and an S3 backend can keep the trunk KV and fork branches from it.

Layout (binding, contract 4.1):
    trunk     = system, task, {update_head k, delta k, update_tail, action k} per committed step
    A  branch = trunk, image, a_instr(k), tail
    B  branch = trunk, update_head k, delta k, update_tail, cands, b_instr, tail
    B  branch (v8, b_context 'after_a')
              = trunk, image, a_instr(k), tail, delta k, b_turn, cands, b_instr, tail
                (= A's branch + A's output, then a new user turn; B sees the screen)
    OP branch = trunk, update_head k, delta k, update_tail, image, op_instr, tail
    commit k  : trunk += update_head k, delta k, update_tail, action k
(k = step + 1 in every text the model sees.)

All prompt TEXTS come from jev.ab.core.prompts (CORE); nothing here writes prompt wording,
except the option reordering for the order-reversal check (`reverse_option_lines`), which
only permutes lines CORE produced.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from jev.ab.core import prompts as P
from jev.ab.core.labels import ALPHABETS, EXPECTED_IDS

TAIL_IDS_EXPECTED = [151645, 198, 151644, 77091, 198]
IM_END_ID = 151645
ENDOFTEXT_ID = 151643
Q1_LETTERS_UPPER = "ABCDEFGHIJKL"
Q1_LETTERS_LOWER = "abcdefghijkl"


class SegTokenizer:
    """Segment-wise tokenisation and the special ids the engine needs."""

    _CACHE_MAX = 4096

    def __init__(self, tokenizer, generation_eos=None):
        self.tok = tokenizer
        conv = tokenizer.convert_tokens_to_ids
        self.vision_start = int(conv("<|vision_start|>"))
        self.vision_end = int(conv("<|vision_end|>"))
        self.image_pad = int(conv("<|image_pad|>"))
        self.im_end = IM_END_ID
        eos = generation_eos
        if eos is None:
            eos = []
        elif isinstance(eos, int):
            eos = [eos]
        self.eos_ids = sorted({int(e) for e in eos} | {IM_END_ID, ENDOFTEXT_ID})
        self._cache: dict[str, list[int]] = {}
        self.tail_ids = self.enc(P.TAIL_TEXT)
        if self.tail_ids != TAIL_IDS_EXPECTED:
            raise AssertionError(f"tail ids {self.tail_ids} != {TAIL_IDS_EXPECTED}")
        self.vocab_size = len(tokenizer)

    def enc(self, text: str) -> list[int]:
        hit = self._cache.get(text)
        if hit is not None:
            return list(hit)
        ids = [int(i) for i in self.tok.encode(text, add_special_tokens=False)]
        if len(self._cache) < self._CACHE_MAX:
            self._cache[text] = ids
        return list(ids)

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def validate_alphabet(self, name: str) -> list[int]:
        """Each label one token, ids distinct, ids == EXPECTED_IDS[name], and the label is
        one token also right after the tail (first assistant position). Raises on failure."""
        if name not in ALPHABETS:
            raise ValueError(f"unknown alphabet {name!r}; known: {sorted(ALPHABETS)}")
        return self.validate_letters(ALPHABETS[name], expected=EXPECTED_IDS[name])

    def validate_letters(self, letters: str, expected: list[int] | None = None) -> list[int]:
        ids = []
        for ch in letters:
            e = self.enc(ch)
            if len(e) != 1:
                raise ValueError(f"label {ch!r} is not a single token: {e}")
            if self.enc(P.TAIL_TEXT + ch) != self.tail_ids + e:
                raise ValueError(f"label {ch!r} does not stay one token after the tail")
            ids.append(e[0])
        if len(set(ids)) != len(ids):
            raise ValueError(f"label ids not distinct: {ids}")
        if expected is not None and ids != list(expected):
            raise ValueError(f"label ids {ids} != expected {list(expected)}")
        return ids


@dataclass
class Segment:
    kind: str          # system | task | update_head | delta | update_tail | action | image | a_instr | cands |
                       # b_instr | op_instr | tail
    step: int | None
    ids: list[int]
    text: str | None   # source text; for 'delta' the decoded ids; for 'image' a placeholder
    n_vision: int = 0  # image_pad count (image segment only)

    def log_dict(self, with_text: bool = True) -> dict:
        """Session/call log form: ids for text segments, n_vision instead of ids for the image."""
        d: dict[str, Any] = {"kind": self.kind, "step": self.step, "n_tokens": len(self.ids)}
        if self.kind == "image":
            d["n_vision"] = self.n_vision
        else:
            d["ids"] = list(self.ids)
        if with_text:
            d["text"] = self.text
        return d


@dataclass
class ImageInputs:
    pixel_values: Any                  # torch.Tensor
    image_grid_thw: Any                # torch.Tensor [1, 3]
    n_pad: int                         # = image_grid_thw.prod() // merge_size**2
    info: dict                         # path, sha256, received_size, resized_size, processed_size, grid_thw


@dataclass
class Branch:
    kind: str                          # 'A' | 'B_Q1' | 'B_Q2' | 'OP'
    step: int
    segments: list[Segment]            # trunk segments (shared objects) first, then branch segments
    trunk_len: int                     # T = committed trunk tokens
    shared_len: int                    # A: T; B/OP: T + len(update_head + delta + update_tail)
    image: ImageInputs | None
    labels: list[str] | None           # B only, in option order
    label_ids: list[int] | None
    n_trunk_segments: int = 0          # how many leading segments are the trunk
    meta: dict = field(default_factory=dict)   # question, stage, group_index, order, part ...

    @property
    def ids(self) -> list[int]:
        out: list[int] = []
        for s in self.segments:
            out.extend(s.ids)
        return out

    @property
    def n_vision(self) -> int:
        return sum(s.n_vision for s in self.segments)

    @property
    def branch_segments(self) -> list[Segment]:
        return self.segments[self.n_trunk_segments:]


def prompt_sha256(ids: list[int]) -> str:
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode("ascii")).hexdigest()


# ------------------------------------------------------------------------------------------
# segment constructors
# ------------------------------------------------------------------------------------------
def text_segment(st: SegTokenizer, kind: str, step: int | None, text: str) -> Segment:
    return Segment(kind=kind, step=step, ids=st.enc(text), text=text)


def image_segment(st: SegTokenizer, n_pad: int, step: int | None = None) -> Segment:
    ids = (st.enc(P.IMAGE_PRE_TEXT) + [st.vision_start] + [st.image_pad] * int(n_pad) + [st.vision_end]
           + st.enc(P.IMAGE_POST_TEXT))
    text = P.IMAGE_PRE_TEXT + f"<|vision_start|><|image_pad|> x {int(n_pad)}<|vision_end|>" + P.IMAGE_POST_TEXT
    return Segment(kind="image", step=step, ids=ids, text=text, n_vision=int(n_pad))


def initial_trunk(st: SegTokenizer, goal: str, b_context: str = "trunk", swipe_names: str = "finger") -> list[Segment]:
    return [text_segment(st, "system", None, P.system_segment_text(b_context, swipe_names)),
            text_segment(st, "task", None, P.task_segment_text(goal))]


def pending_segments(st: SegTokenizer, step: int, delta_ids: list[int], delta_text: str | None = None
                     ) -> list[Segment]:
    k = step + 1
    if delta_text is None:
        delta_text = st.decode(delta_ids)
    return [text_segment(st, "update_head", step, P.update_head_text(k)),
            Segment(kind="delta", step=step, ids=[int(i) for i in delta_ids], text=delta_text),
            text_segment(st, "update_tail", step, P.UPDATE_TAIL_TEXT)]


def action_segment(st: SegTokenizer, step: int, action_desc: str) -> Segment:
    return text_segment(st, "action", step, P.action_segment_text(step + 1, action_desc))


def a_turn_segments(st: SegTokenizer, step: int, n_pad: int, delta: Segment, a_format: str = "short",
                    a_cands: str | None = None, guard: bool = False, note_rule: bool = False,
                    a_note: str | None = None, a_goals: str | None = None) -> list[Segment]:
    """v8 (b_context 'after_a'): A's branch after the trunk (image, a_instr, tail), A's output ids (the
    staged delta segment), and B_TURN_TEXT, which closes A's turn and opens B's user turn.
    v9: `a_note` (the note segment text A saw after its instruction) and `note_rule` (session a_note)."""
    return [image_segment(st, n_pad, step)] + _a_cands_segs(st, step, a_cands) + [
            text_segment(st, "a_instr", step, P.a_instruction_text(step + 1, a_format, cands=a_cands is not None,
                                                                  guard=guard, note=note_rule))] + \
        _a_note_segs(st, step, a_note) + _a_goals_segs(st, step, a_goals) + [
            tail_segment(st, step),
            Segment(kind="a_output", step=step, ids=list(delta.ids), text=delta.text),
            text_segment(st, "b_turn", step, P.B_TURN_TEXT)]


def _a_cands_segs(st: SegTokenizer, step: int, a_cands: str | None) -> list[Segment]:
    """v8 a_cands: the screen-element list A sees (between the image and its instruction)."""
    return [] if a_cands is None else [text_segment(st, "a_cands", step, a_cands)]


def _a_note_segs(st: SegTokenizer, step: int, a_note: str | None) -> list[Segment]:
    """v9: the code-written note A sees after its instruction (end of A's input; the trunk is unchanged)."""
    return [] if a_note is None else [text_segment(st, "a_note", step, a_note)]


def _a_goals_segs(st: SegTokenizer, step: int, a_goals: str | None) -> list[Segment]:
    """v4 sub-goal tracking: the sub-goal status block A sees after the note (end of A's input)."""
    return [] if a_goals is None else [text_segment(st, "a_goals", step, a_goals)]


def tail_segment(st: SegTokenizer, step: int | None) -> Segment:
    return Segment(kind="tail", step=step, ids=list(st.tail_ids), text=P.TAIL_TEXT)


def seg_len(segs: list[Segment]) -> int:
    return sum(len(s.ids) for s in segs)


# ------------------------------------------------------------------------------------------
# option-order reversal for Q1 (only permutes CORE's lines)
# ------------------------------------------------------------------------------------------
def reverse_option_lines(text: str, letters: str, n: int) -> tuple[str, list[int]]:
    """In CORE's Q1 text, the n option lines '<letters[i]>. <body>' are consecutive.
    Returns the text with the bodies in reversed order, relabelled from letters[0], and the
    permutation `order` (order[j] = original option index shown at position j)."""
    lines = text.split("\n")
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith(f"{letters[0]}. "):
            if all(i + j < len(lines) and lines[i + j].startswith(f"{letters[j]}. ") for j in range(n)):
                start = i
                break
    if start is None:
        raise ValueError("option lines not found in the instruction text")
    bodies = [lines[start + j][len(letters[j]) + 2:] for j in range(n)]
    order = list(range(n))[::-1]
    for j in range(n):
        lines[start + j] = f"{letters[j]}. {bodies[order[j]]}"
    return "\n".join(lines), order


# ------------------------------------------------------------------------------------------
# branch builders (no model call)
# ------------------------------------------------------------------------------------------
def build_a(st: SegTokenizer, trunk: list[Segment], step: int, image: ImageInputs | None, n_pad: int | None = None,
            a_format: str = "short", a_cands: str | None = None, guard: bool = False, note_rule: bool = False,
            a_note: str | None = None, a_goals: str | None = None) -> Branch:
    n = image.n_pad if image is not None else int(n_pad or 0)
    T = seg_len(trunk)
    segs = list(trunk) + [image_segment(st, n, step)] + _a_cands_segs(st, step, a_cands) + [
        text_segment(st, "a_instr", step, P.a_instruction_text(step + 1, a_format, cands=a_cands is not None,
                                                              guard=guard, note=note_rule))] + \
        _a_note_segs(st, step, a_note) + _a_goals_segs(st, step, a_goals) + [tail_segment(st, step)]
    p_len = T + seg_len(segs[len(trunk):len(trunk) + 1 + (1 if a_cands is not None else 0)])
    return Branch(kind="A", step=step, segments=segs, trunk_len=T, shared_len=T, image=image, labels=None,
                  label_ids=None, n_trunk_segments=len(trunk), meta={"question": None, "p_len": p_len})


def build_v(st: SegTokenizer, trunk: list[Segment], step: int, image: ImageInputs, v_text: str, label_ids: list[int],
            a_cands: str | None = None) -> Branch:
    """v4 V branch = trunk, image, [a_cands], v_instr, tail. Its prefix P (trunk, image, a_cands) is exactly A's
    branch up to A's instruction, so the current A's conclusion is not in V's input and the backend can share the
    KV of P between V, A (and a repair A call) of the same step."""
    T = seg_len(trunk)
    p = [image_segment(st, image.n_pad, step)] + _a_cands_segs(st, step, a_cands)
    segs = list(trunk) + p + [text_segment(st, "v_instr", step, v_text), tail_segment(st, step)]
    return Branch(kind="V", step=step, segments=segs, trunk_len=T, shared_len=T + seg_len(p), image=image,
                  labels=list(P.V_LETTERS), label_ids=list(label_ids), n_trunk_segments=len(trunk),
                  meta={"question": "V", "p_len": T + seg_len(p)})


def build_r(st: SegTokenizer, trunk: list[Segment], step: int, image: ImageInputs, r_text: str,
            a_cands: str | None = None) -> Branch:
    """v5 recovery branch = trunk, image, [a_cands], r_instr, tail: the prefix P of A's branch then the recovery
    instruction (the rejected A output is not in its input; it is quoted in r_text when useful). Kind 'A' so a
    backend generates it like A on the kept P of the step."""
    T = seg_len(trunk)
    p = [image_segment(st, image.n_pad, step)] + _a_cands_segs(st, step, a_cands)
    segs = list(trunk) + p + [text_segment(st, "r_instr", step, r_text), tail_segment(st, step)]
    return Branch(kind="A", step=step, segments=segs, trunk_len=T, shared_len=T + seg_len(p), image=image,
                  labels=None, label_ids=None, n_trunk_segments=len(trunk),
                  meta={"question": None, "stage": "recovery", "p_len": T + seg_len(p)})


def build_op(st: SegTokenizer, trunk: list[Segment], pending: list[Segment], step: int, image: ImageInputs | None,
             action_type: str, n_pad: int | None = None, a_turn: list[Segment] | None = None,
             instr_text: str | None = None) -> Branch:
    """Operator branch. v8 (cascade, 2026-12-10): with `a_turn` (b_context 'after_a') the operator is asked right
    after A's turn, like B (A's prompt + output are its prefix, so backend a_kv reuses A's KV); `image` is then A's
    screen and no second image segment is added."""
    n = image.n_pad if image is not None else int(n_pad or 0)
    T = seg_len(trunk)
    if a_turn is not None:
        prefix = list(a_turn)
        segs = list(trunk) + prefix + [
            text_segment(st, "op_instr", step, instr_text or P.op_instruction_text(step + 1, action_type)),
            tail_segment(st, step)]
    else:
        prefix = list(pending)
        segs = list(trunk) + prefix + [
            image_segment(st, n, step),
            text_segment(st, "op_instr", step, P.op_instruction_text(step + 1, action_type)),
            tail_segment(st, step)]
    return Branch(kind="OP", step=step, segments=segs, trunk_len=T, shared_len=T + seg_len(prefix), image=image,
                  labels=None, label_ids=None, n_trunk_segments=len(trunk),
                  meta={"question": None, "action_type": action_type})


def build_b(st: SegTokenizer, trunk: list[Segment], pending: list[Segment], step: int, question: str,
            bodies: list[str] | None, keyboard_visible: bool, *, labels: list[str] | None,
            option_letters: list[str], action_type: str | None = None, argument: str | None = None,
            part: str | None = None, q1_mode: str = "unlabeled", q1_letters: str = Q1_LETTERS_UPPER,
            reverse_q1: bool = False, meta: dict | None = None, none_label: str | None = None,
            a_turn: list[Segment] | None = None, image: ImageInputs | None = None,
            swipe_names: str = "finger") -> Branch:
    """B branch.

    Q1: `bodies` is the candidate list shown as context (`q1_mode` 'unlabeled' -> bullets,
        'labeled' -> `labels` (A..), 'none' -> no cands segment); the options are the 12 action
        types with `q1_letters`; `option_letters` == list(q1_letters) (or the reversed-order
        relabelling, which uses the same letters).
    Q2: `bodies` are the options, shown with `labels`; `option_letters` == labels (+ [none_label]).
        v4: with `none_label` the b_instr segment adds the option line "<none_label>. none of the
        elements above matches"; it is the LAST option (index len(bodies)), also in a reversed call.
    The readout label ids are the ids of `option_letters` in option order.
    v8: `a_turn` (a_turn_segments, with `image` the screen) replaces `pending`: B is asked right after
    A's own turn and sees the screen; the questions then say so (SCREEN_SENTENCE). Q2 with action_type
    'open_app' shows the app list (apps_segment_text) instead of the screen elements.
    """
    k = step + 1
    T = seg_len(trunk)
    screen = a_turn is not None
    prefix = list(a_turn) if screen else list(pending)
    segs = list(trunk) + prefix
    order = None
    if question == "Q1":
        if q1_mode == "unlabeled":
            segs.append(text_segment(st, "cands", step, P.cands_segment_text(bodies or [], keyboard_visible)))
        elif q1_mode == "labeled":
            segs.append(text_segment(st, "cands", step,
                                     P.cands_segment_text(bodies or [], keyboard_visible, labels=labels)))
        elif q1_mode != "none":
            raise ValueError(f"bad q1 mode {q1_mode!r}")
        instr = P.q1_instruction_text(k, letters=q1_letters, screen=screen, swipe_names=swipe_names)
        if reverse_q1:
            instr, order = reverse_option_lines(instr, q1_letters, len(option_letters))
        segs.append(text_segment(st, "b_instr", step, instr))
    elif question == "Q2":
        if not bodies:
            raise ValueError("Q2 needs at least one option")
        if labels is None or len(labels) != len(bodies):
            raise ValueError("Q2 needs one label per option")
        want = list(labels) + ([none_label] if none_label is not None else [])
        if list(option_letters) != want:
            raise ValueError("Q2 option letters must be the labels (+ the none label last)")
        if none_label is not None and none_label in labels:
            raise ValueError("the none label must differ from the candidate labels")
        if action_type == "open_app":
            segs.append(text_segment(st, "cands", step, P.apps_segment_text(labels)))
        elif action_type == "scroll":
            segs.append(text_segment(st, "cands", step, P.scroll_dirs_segment_text(labels, bodies)))
        elif action_type == "subgoal":      # v4 sub-goal tracking
            segs.append(text_segment(st, "cands", step, P.subgoals_segment_text(labels, bodies)))
        elif action_type == "none_cause":   # v5 section 3.4
            segs.append(text_segment(st, "cands", step, P.none_causes_segment_text(labels, bodies)))
        else:
            segs.append(text_segment(st, "cands", step,
                                     P.cands_segment_text(bodies, keyboard_visible, labels=labels, part=part)))
        segs.append(text_segment(st, "b_instr", step,
                                 P.q2_instruction_text(k, action_type, argument, none_label=none_label,
                                                       screen=screen)))
    else:
        raise ValueError(f"question must be Q1 or Q2, got {question!r}")
    segs.append(tail_segment(st, step))
    label_ids = []
    for ch in option_letters:
        e = st.enc(ch)
        if len(e) != 1:
            raise ValueError(f"label {ch!r} is not one token")
        label_ids.append(e[0])
    m = {"question": question, "part": part, "q1_mode": q1_mode if question == "Q1" else None,
         "none_index": (len(bodies) if (question == "Q2" and none_label is not None) else None)}
    if order is not None:
        m["reversed_order"] = order
    m.update(meta or {})
    m["b_context"] = "after_a" if screen else "trunk"
    return Branch(kind=f"B_{question}", step=step, segments=segs, trunk_len=T, shared_len=T + seg_len(prefix),
                  image=image if screen else None, labels=list(option_letters), label_ids=label_ids,
                  n_trunk_segments=len(trunk), meta=m)
