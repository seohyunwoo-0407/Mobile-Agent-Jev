"""Parse the old dense-baseline server log (read-only) into per-call records.

OLD/result/terminal_logs/text_exp1_baseline/server_20261010_184555.log prints, for every
request, the decoded input prompt (image pads collapsed to '<|image_pad|> x N') and the
output text. Together with OLD/result/traj/text_exp1_baseline/<Task>/screenshot_<k>.png
this allows some old requests to be rebuilt exactly (see select_old_calls.py).
Standard library only.
"""
import re

OLD = "/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828"
LOG = OLD + "/result/terminal_logs/text_exp1_baseline/server_20261010_184555.log"
TRAJ = OLD + "/result/traj/text_exp1_baseline"

SEP = "#" * 80
BAR = "-" * 80
HEAD = re.compile(r"\[DEBUG\] Inference Input Stats  \(task=(.*?)  task_step=(\d+)  global_step=(\d+)\)")
ROLE_KEYS = [
    ("manager", "Your goal is to track progress and devise high-level plans"),
    ("operator", "Your goal is to decide the next action to perform"),
    ("reflector", "Your goal is to verify whether the last action produced the expected behavior"),
    ("notetaker", "Your goal is to take notes of important content"),
]
USER_OPEN = "<|im_start|>user\n"
VISION = re.compile(r"<\|vision_start\|><\|image_pad\|> x (\d+)<\|vision_end\|>")
TAIL = "<|im_end|>\n<|im_start|>assistant\n"


def role_of(text):
    for role, key in ROLE_KEYS:
        if key in text[:400]:
            return role
    return "unknown"


def parse(path=LOG):
    raw = open(path, encoding="utf-8", errors="replace").read()
    calls = []
    pos = 0
    while True:
        m = HEAD.search(raw, pos)
        if not m:
            break
        i_in = raw.index("  [INPUT PROMPT ]\n" + BAR + "\n", m.end()) + len("  [INPUT PROMPT ]\n" + BAR + "\n")
        j_in = raw.index("\n" + BAR + "\n  [OUTPUT TOKENS] ", i_in)
        k = j_in + len("\n" + BAR + "\n  [OUTPUT TOKENS] ")
        nl = raw.index("\n", k)
        out_tokens = int(raw[k:nl])
        i_out = raw.index("  [OUTPUT PROMPT]\n" + BAR + "\n", nl) + len("  [OUTPUT PROMPT]\n" + BAR + "\n")
        j_out = raw.index("\n" + SEP + "\n", i_out)
        stats = raw[m.end():i_in]
        prompt = raw[i_in:j_in]
        rec = {
            "task": m.group(1), "task_step": int(m.group(2)), "global_step": int(m.group(3)),
            "img_sizes": [(int(w), int(h)) for w, h in re.findall(r"PIL size\s+: W=(\d+), H=(\d+)", stats)],
            "user_txt_tokens": int(re.search(r"\[USER TXT TOKENS\] (\d+)", stats).group(1)),
            "image_tokens": int(re.search(r"\[IMAGE PATCH TOK\] (\d+)", stats).group(1)),
            "total_in": int(re.search(r"\[TOTAL IN TOKENS\] (\d+)", stats).group(1)),
            "out_tokens": out_tokens,
            "output": raw[i_out:j_out],
            "prompt_decoded": prompt,
        }
        # user text = everything between the user header and the first vision block
        ok = prompt.startswith(USER_OPEN) and prompt.endswith(TAIL)
        vm = list(VISION.finditer(prompt))
        if ok and vm:
            rec["text"] = prompt[len(USER_OPEN):vm[0].start()]
            rec["n_images"] = len(vm)
            # nothing but vision blocks may sit between the text and the end of the turn
            rest = VISION.sub("", prompt[vm[0].start():-len(TAIL)])
            rec["clean"] = rest == ""
        else:
            rec["text"] = None
            rec["n_images"] = 0
            rec["clean"] = False
        rec["role"] = role_of(rec["text"] or prompt)
        calls.append(rec)
        pos = j_out
    return calls


def episodes(calls):
    """Split the call list into runs of consecutive calls with the same task name."""
    eps = []
    for c in calls:
        if not eps or eps[-1][0]["task"] != c["task"] or c["task_step"] == 1:
            eps.append([])
        eps[-1].append(c)
    return eps


def annotate_steps(ep):
    """Agent step index (= len(action_history) when the call was made) for every call."""
    n_op = 0
    for c in ep:
        if c["role"] in ("manager",):
            c["step_idx"] = n_op
        elif c["role"] == "operator":
            c["step_idx"] = n_op
            n_op += 1
        else:  # reflector / notetaker belong to the step whose operator call came last
            c["step_idx"] = n_op - 1
    return ep
