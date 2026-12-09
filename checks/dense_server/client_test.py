#!/usr/bin/env python
"""Send realistic baseline requests to the dense server through the real UP client class.

android_world env:
  PYTHONDONTWRITEBYTECODE=1 /home/hyunwoo/miniconda3/envs/android_world/bin/python \
      checks/dense_server/client_test.py --base-url http://127.0.0.1:<port>/v1 --out <file.json>

Three groups of requests (all go through infer_ma3.GUIOwlWrapper.predict_mm, i.e. the
client-side smart_resize + PNG data URI + OpenAI SDK path of the baseline):

  old_exact    requests of the 2026-10-10 baseline that can be rebuilt bit-exactly:
               prompt text from the old server log, image = the traj screenshot the old
               client read. Only two kinds qualify, because every other traj screenshot
               was later overwritten with a 'before' label burnt in:
                 - the last Manager call of an episode that the Manager finished;
                 - the Notetaker call of an episode whose last call was the Notetaker.
               The old output text is the reference -> must be identical.
  old_inexact  Operator / Reflector calls with the old prompt text but screenshots that
               carry the 150x30 'before' label the model did not see. Token counts must
               still match; text equality is reported but is not a pass/fail criterion.
  up_chain     one agent step built with the UP prompt code (Manager -> Operator ->
               Reflector -> Notetaker) on screenshots from checks/a11y_probe/screens.

Every request carries jev_meta through the OpenAI SDK's extra_body, except one repeat of
the first request that is sent without it (the server must answer identically).
"""
import argparse
import copy
import json
import os
import re
import sys
import time

J = "/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev"
UP = J + "/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5"
sys.path.insert(0, UP)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))

import android_world  # noqa: E402

_aw = os.path.realpath(getattr(android_world, "__file__", None) or list(android_world.__path__)[0])
assert _aw.startswith(os.path.realpath(UP) + os.sep), _aw

from android_world.agents import infer_ma3  # noqa: E402
from android_world.agents import mobile_agent_v3  # noqa: E402
from android_world.agents.mobile_agent_v3_agent import (  # noqa: E402
    ActionReflector, Executor, InfoPool, Manager, Notetaker)

import old_log  # noqa: E402

assert os.path.realpath(infer_ma3.__file__).startswith(os.path.realpath(UP) + os.sep), infer_ma3.__file__

PROBE_SCREENS = J + "/checks/a11y_probe/screens"
RUN_NAME = "dense_server_check"


def shots_of(task):
    d = os.path.join(old_log.TRAJ, task)
    if not os.path.isdir(d):
        return {}
    out = {}
    for f in os.listdir(d):
        m = re.match(r"screenshot_(\d+)\.png$", f)
        if m:
            out[int(m.group(1))] = os.path.join(d, f)
    return out


def select_old(n_manager, n_inexact_each):
    calls = old_log.parse()
    eps = [old_log.annotate_steps(e) for e in old_log.episodes(calls)]
    last = {}
    for e in eps:
        last[e[0]["task"]] = e          # the last episode of a task wrote the traj files
    exact_mgr, exact_note, inexact = [], [], []
    for task, e in last.items():
        shots = shots_of(task)
        if not shots:
            continue
        c = e[-1]
        if c["role"] == "manager" and max(shots) == c["step_idx"]:
            exact_mgr.append((c, [shots[c["step_idx"]]]))
        elif c["role"] == "notetaker" and max(shots) == c["step_idx"] + 1:
            exact_note.append((c, [shots[c["step_idx"] + 1]]))
    exact_mgr.sort(key=lambda x: x[0]["total_in"])
    if n_manager >= len(exact_mgr):
        picked = exact_mgr
    else:  # spread over prompt length: shortest ... longest
        idx = sorted({round(i * (len(exact_mgr) - 1) / (n_manager - 1)) for i in range(n_manager)})
        picked = [exact_mgr[i] for i in idx]
    # inexact: operator + reflector of a middle step of two different tasks
    for task in ("ContactsAddContact", "MarkorCreateNote", "ExpenseAddSingle", "FilesDeleteFile"):
        if len(inexact) >= 2 * n_inexact_each:
            break
        e = last.get(task)
        shots = shots_of(task)
        if not e or not shots:
            continue
        ops = [c for c in e if c["role"] == "operator"]
        if len(ops) < 4:
            continue
        op = ops[len(ops) // 2]
        k = op["step_idx"]
        refl = next((c for c in e if c["role"] == "reflector" and c["step_idx"] == k), None)
        if refl is None or k not in shots or k + 1 not in shots:
            continue
        inexact.append((op, [shots[k]]))
        inexact.append((refl, [shots[k], shots[k + 1]]))
    n_cand = {"exact_manager_candidates": len(exact_mgr), "exact_notetaker_candidates": len(exact_note)}
    return picked, exact_note, inexact, n_cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-manager", type=int, default=4)
    ap.add_argument("--n-inexact-each", type=int, default=2, help="number of (operator, reflector) pairs")
    args = ap.parse_args()

    wrapper = infer_ma3.GUIOwlWrapper("EMPTY", args.base_url, "GUI-Owl-1.5-8B-Instruct")
    assert wrapper.bot.timeout == 30
    wrapper.bot = wrapper.bot.with_options(timeout=1000)   # PORT 2 of the port-diff report
    wrapper.max_retry = 1                                  # fail fast in this test
    wrapper.RETRY_WAITING_SECONDS = 1

    state = {"meta": None}
    orig_create = wrapper.bot.chat.completions.create

    def create(*a, **kw):
        if state["meta"] is not None:
            kw["extra_body"] = {"jev_meta": state["meta"]}
        return orig_create(*a, **kw)

    wrapper.bot.chat.completions.create = create

    results = []
    call_index = [0]

    def send(group, role, task, step, text, image_files, ref=None, with_meta=True, note=None):
        state["meta"] = ({"run": RUN_NAME, "task": task, "step": step, "role": role,
                          "call_index": call_index[0]} if with_meta else None)
        t0 = time.time()
        out, payload, raw = wrapper.predict_mm(text, image_files)
        wall = time.time() - t0
        if raw is None:
            raise RuntimeError(f"call failed: {group} {role} {task} step {step}")
        jev = getattr(raw, "jev", None) or (raw.model_extra or {}).get("jev")
        row = {
            "client_index": call_index[0], "group": group, "role": role, "task": task, "step": step,
            "with_meta": with_meta, "note": note, "images": image_files,
            "prompt_chars": len(text), "client_wall_s": round(wall, 3),
            "prompt_tokens": raw.usage.prompt_tokens, "completion_tokens": raw.usage.completion_tokens,
            "finish_reason": raw.choices[0].finish_reason, "response_id": raw.id, "jev": jev,
            "output": out,
        }
        if ref is not None:
            row["old"] = {
                "global_step": ref["global_step"], "total_in": ref["total_in"],
                "image_tokens": ref["image_tokens"], "out_tokens": ref["out_tokens"],
                "img_sizes": ref["img_sizes"], "output": ref["output"],
            }
            row["prompt_tokens_equal_old"] = raw.usage.prompt_tokens == ref["total_in"]
            row["completion_tokens_equal_old"] = raw.usage.completion_tokens == ref["out_tokens"]
            row["text_equal_old"] = out == ref["output"]
            row["text_equal_old_rstrip"] = out.rstrip() == ref["output"].rstrip()
        results.append(row)
        j = jev or {}
        print(f"[client] #{call_index[0]:02d} {group:11s} {role:9s} {task} step={step} "
              f"in={row['prompt_tokens']} (vis {j.get('vision_tokens')} txt {j.get('text_tokens')}) "
              f"out={row['completion_tokens']} prefill={j.get('prefill_s')} decode={j.get('decode_s')}"
              + ("" if ref is None else
                 f"  | old in={ref['total_in']} out={ref['out_tokens']} text_equal={row['text_equal_old']}"),
              flush=True)
        call_index[0] += 1
        return out, row

    mgr, note, inexact, n_cand = select_old(args.n_manager, args.n_inexact_each)
    print(f"[client] old-log selection: {n_cand}; using {len(mgr)} manager + {len(note)} notetaker exact, "
          f"{len(inexact)} inexact", flush=True)

    # ---- group 1: bit-exact reconstructions of old baseline requests -------------------
    first = None
    for c, files in mgr + note:
        assert c["clean"] and c["n_images"] == len(files)
        out, row = send("old_exact", c["role"], c["task"], c["step_idx"], c["text"], files, ref=c)
        if first is None:
            first = (c, files, out)

    # ---- the first request again, without jev_meta --------------------------------------
    c, files, out_with = first
    out_without, row = send("old_exact", c["role"], c["task"], c["step_idx"], c["text"], files, ref=c,
                            with_meta=False, note="repeat of client_index 0 without jev_meta")
    row["text_equal_with_meta"] = out_without == out_with

    # ---- group 2: old prompts, screenshots with the burnt-in 'before' label -------------
    for c, files in inexact:
        assert c["clean"] and c["n_images"] == len(files)
        send("old_inexact", c["role"], c["task"], c["step_idx"], c["text"], files, ref=c,
             note="image carries the 'before' label the model did not see in the old run")

    # ---- group 3: one agent step with the UP prompt code on a11y_probe screenshots -------
    task = "ContactsAddContact"
    goal = None
    with open(J + "/checks/a11y_probe/tasks.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["task"] == task:
                goal = d["goal"]
    assert goal, "goal not found"
    before = os.path.join(PROBE_SCREENS, f"crawl_{task}_00.png")
    after = os.path.join(PROBE_SCREENS, f"crawl_{task}_01.png")
    assert os.path.isfile(before) and os.path.isfile(after)

    pool = InfoPool(additional_knowledge_manager="",
                    additional_knowledge_executor=copy.deepcopy(mobile_agent_v3.DETAILED_TIPS),
                    err_to_manager_thresh=2)
    pool.instruction = goal
    # exactly as UP mobile_agent_v3.py lines 230-231 (the trailing commas are upstream's)
    pool.additional_knowledge_manager = copy.deepcopy(""),
    pool.additional_knowledge_executor = copy.deepcopy(mobile_agent_v3.DETAILED_TIPS),
    pool.width, pool.height = 1080, 2400

    manager, executor, reflector, notetaker = Manager(), Executor(), ActionReflector(), Notetaker()
    p = manager.get_prompt(pool).replace("[add_info_start]", "").replace("[add_info_end]", "")
    out, _ = send("up_chain", "manager", task, 0, p, [before])
    parsed = manager.parse_response(out)
    pool.completed_plan, pool.plan = parsed["completed_subgoal"], parsed["plan"]

    out, row = send("up_chain", "operator", task, 0, executor.get_prompt(pool), [before])
    parsed = executor.parse_response(out)
    row["parsed_action"] = parsed["action"]
    row["parsed_description"] = parsed["description"]
    pool.last_action_thought, pool.last_summary = parsed["thought"], parsed["description"]
    try:
        pool.last_action = json.loads(parsed["action"])
    except Exception:
        pool.last_action = {"action": "invalid"}

    out, row = send("up_chain", "reflector", task, 0, reflector.get_prompt(pool), [before, after],
                    note="'after' is the next crawl screenshot, not the result of the operator's action")
    parsed = reflector.parse_response(out)
    row["parsed_outcome"] = parsed["outcome"]
    pool.action_history.append(pool.last_action)
    pool.summary_history.append(pool.last_summary)
    pool.action_outcomes.append("A")
    pool.error_descriptions.append("None")
    pool.progress_status = pool.completed_plan

    send("up_chain", "notetaker", task, 0, notetaker.get_prompt(pool), [after])

    exact = [r for r in results if r["group"] == "old_exact"]
    inex = [r for r in results if r["group"] == "old_inexact"]
    summary = {
        "n_calls": len(results),
        "selection": n_cand,
        "old_exact": {
            "n": len(exact),
            "text_identical": sum(r["text_equal_old"] for r in exact),
            "prompt_tokens_identical": sum(r["prompt_tokens_equal_old"] for r in exact),
            "completion_tokens_identical": sum(r["completion_tokens_equal_old"] for r in exact),
        },
        "old_inexact": {
            "n": len(inex),
            "text_identical": sum(r["text_equal_old"] for r in inex),
            "prompt_tokens_identical": sum(r["prompt_tokens_equal_old"] for r in inex),
        },
        "without_meta_equals_with_meta": [r["text_equal_with_meta"] for r in results if "text_equal_with_meta" in r],
    }
    print("[client] SUMMARY " + json.dumps(summary), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"base_url": args.base_url, "summary": summary, "calls": results}, f, ensure_ascii=False, indent=1)
    print(f"[client] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
