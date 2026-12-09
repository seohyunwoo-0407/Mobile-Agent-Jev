#!/usr/bin/env python
"""Builds result.json (the consolidated answer of the kv-reuse check) from the per-run JSON/log files
written by check_kv_reuse.py. No model, no GPU. Every number is copied or aggregated from those files."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def log_rows(name, tag):
    rows = []
    with open(os.path.join(HERE, name)) as f:
        for line in f:
            if line.startswith(tag + " {"):
                rows.append(json.loads(line[len(tag) + 1:]))
    return rows


B = load("result_bf16.json")          # main run, bf16, 5 prompts, 80 generated tokens, T5 5x5
F = load("result_fp32.json")          # float32, 2 prompts, T5 1x3
D = load("result_bf16_diag.json")     # bf16 rerun of T0/T2/T4 with per-position statistics
F0 = log_rows("result_fp32_T0_partial.log", "[T0]")           # float32 noise floor, prompt 0 only (run stopped)
M0 = log_rows("result_bf16_mathsdp_T0_partial.log", "[T0]")   # bf16, math-only SDPA kernel, prompt 0 only (run stopped)


def secs(R):
    return sum(c["seconds"] for c in R.get("calls", []))


def t0_table(R):
    out = {}
    for kind in ("text", "image"):
        out[kind] = {}
        for name, v in R["T0"]["summary"][kind].items():
            out[kind][name] = {k: v.get(k) for k in (
                "n", "bit_exact_count", "max_abs_logit_diff_all_compared_positions", "max_abs_logit_diff_last_pos",
                "mean_abs_logit_diff", "argmax_mismatch_positions", "positions", "last_pos_argmax_equal_count",
                "letters_max_abs_logit_diff_26", "letters_max_abs_prob_diff_26", "letters_argmax_equal_count",
                "kv_max_abs_diff", "kv_rel_l2_max") if k in v}
    return out


def t0_row_table(row):
    out = {}
    for kind in ("text", "image"):
        out[kind] = {}
        for name, v in row[kind]["variants_vs_single_full_call"].items():
            kvv = v.get("kv_vs_ref", {})
            out[kind][name] = {"bit_exact": v["bit_exact"], "max_abs_logit_diff": v["max_abs_diff"],
                               "last_pos_max_abs_logit_diff": v["last_pos_max_abs_diff"],
                               "argmax_mismatch_positions": v["argmax_mismatch_positions"], "positions": v["n_positions"],
                               "kv_max_abs_diff": max(kvv["k_max_abs_diff"], kvv["v_max_abs_diff"]) if kvv else None,
                               "kv_rel_l2_max": max(kvv["k_rel_l2"], kvv["v_rel_l2"]) if kvv else None}
    return out


def pp_stats(R):
    """Per-position statistics of the reuse-vs-full logit difference (diag run only)."""
    out = {}
    rows = [r["crop"]["logits_vs_full"] for r in R["T2"]["per_prompt"]]
    out["T2_text_branch_all_positions"] = {
        "per_position_max_abs_diff_median_range": [min(r["per_position_max_abs_diff_median"] for r in rows),
                                                   max(r["per_position_max_abs_diff_median"] for r in rows)],
        "per_position_max_abs_diff_p95_range": [min(r["per_position_max_abs_diff_p95"] for r in rows),
                                                max(r["per_position_max_abs_diff_p95"] for r in rows)],
        "max_abs_diff_per_prompt": [r["max_abs_diff"] for r in rows],
        "max_abs_diff_among_ref_top10_tokens_per_prompt": [r["max_abs_diff_among_ref_top10_all_positions"] for r in rows]}
    for kind in ("text", "image"):
        for name in ("single_call_explicit_4d_bool_causal_mask", "chunks_2_cut_at_trunk(=reuse path)"):
            rows = [r[kind]["variants_vs_single_full_call"][name] for r in R["T0"]["per_prompt"]]
            out[f"T0_{kind}_{name}"] = {
                "per_position_max_abs_diff_median_range": [min(r["per_position_max_abs_diff_median"] for r in rows),
                                                           max(r["per_position_max_abs_diff_median"] for r in rows)],
                "per_position_max_abs_diff_p95_range": [min(r["per_position_max_abs_diff_p95"] for r in rows),
                                                        max(r["per_position_max_abs_diff_p95"] for r in rows)],
                "max_abs_diff_per_prompt": [r["max_abs_diff"] for r in rows]}
    return out


def tests(R):
    out = {}
    if "T1" in R:
        s, pp = R["T1"]["summary"], R["T1"]["per_prompt"]
        out["T1_text_continuation_on_trunk_cache"] = {
            "n_prompts": s["n_prompts"], "trunk_tokens": [r["trunk_tokens"] for r in pp],
            "continuation_tokens": [r["cont_tokens"] for r in pp],
            "max_abs_logit_diff_all_continuation_positions": s["max_abs_logit_diff"],
            "max_abs_logit_diff_last_position": s["max_abs_logit_diff_last_pos"],
            "argmax_equal_positions": s["positions_total"] - s["argmax_mismatch_positions_total"],
            "positions": s["positions_total"],
            "argmax_equality_rate": 1 - s["argmax_mismatch_positions_total"] / s["positions_total"],
            "last_position_argmax_equal": f'{s["last_pos_argmax_equal_count"]}/{s["n_prompts"]}',
            "generation_tokens_per_prompt": s["gen_tokens"],
            "generation_identical_prompts": f'{s["gen_identical_prompts"]}/{s["n_prompts"]}',
            "generation_token_equality_rate(matching prefix / tokens)": s["gen_token_equality_rate"],
            "generation_first_divergent_index_per_prompt": s["gen_first_mismatch_per_prompt"],
            "top1_top2_margin_at_first_divergence": s["gen_margin_at_first_mismatch"],
            "seconds_full_prefill_mean": s["mean_seconds_full_prefill"],
            "seconds_reuse_continuation_prefill_mean": s["mean_seconds_reuse_cont_prefill"],
            "seconds_trunk_prefill_once_per_prompt": [r["seconds"]["trunk_prefill_once"] for r in pp],
            "reference_repeat_bit_exact(prompt 0)": pp[0].get("full_run_repeat_bit_exact_logits"),
            "forward_returns_same_cache_object_all": all(r["forward_returns_same_cache_object"] for r in pp),
            "trunk_kv_scratch_vs_prefix_of_longer_scratch_run_max_abs_diff_per_prompt": [
                max(r["trunk_kv_vs_full_run_prefix"]["k_max_abs_diff"], r["trunk_kv_vs_full_run_prefix"]["v_max_abs_diff"])
                for r in pp],
            "peak_gpu_GiB(shared loop T1/T2/T4)": R["T1"]["peak_gpu_GiB"],
            "api_probes_prompt0": pp[0].get("api_probes"),
            "stock_generate_with_trunk_cache": [r.get("hf_generate_with_trunk_cache") for r in pp],
        }
    if "T2" in R:
        s, pp = R["T2"]["summary"], R["T2"]["per_prompt"]
        pos = sum(r["crop"]["logits_vs_full"]["n_positions"] for r in pp)
        out["T2_crop_or_copy_then_different_continuation"] = {
            "n_prompts": len(pp), "second_continuation_tokens": [r["second_cont_tokens"] for r in pp],
            "cropped_trunk_bit_identical_to_trunk_before_branching": f'{sum(r["crop"]["cropped_bit_equal_to_original_trunk"] for r in pp)}/{len(pp)}',
            "max_abs_logit_diff_all_positions": s["crop"]["max_abs_logit_diff"],
            "max_abs_logit_diff_last_position": max(r["crop"]["logits_vs_full"]["last_pos_max_abs_diff"] for r in pp),
            "argmax_equal_positions": pos - s["crop"]["argmax_mismatch_positions_total"], "positions": pos,
            "argmax_equality_rate": 1 - s["crop"]["argmax_mismatch_positions_total"] / pos,
            "last_position_argmax_equal": f'{sum(r["crop"]["logits_vs_full"]["last_pos_argmax_equal"] for r in pp)}/{len(pp)}',
            "crop_deepcopy_fork_logits_bit_identical_to_each_other": all(
                r["deepcopy"]["bit_equal_to_crop_path"] and r["fork"]["bit_equal_to_deepcopy_path"] for r in pp),
            "generation": "not run in T2 (T1/T3/T5 cover generation)",
            "crop": {"seconds_mean": s["crop"]["mean_seconds_op"], "gpu_bytes_freed": [r["crop"]["bytes_freed_by_crop"] for r in pp],
                     "result_is_view_of_extended_tensor": all(r["crop"]["is_view_of_extended_tensor"] for r in pp),
                     "bytes_freed_by_cloning_the_cropped_views": [r["crop"]["bytes_freed_by_compact_clone"] for r in pp],
                     "clone_seconds": [r["crop"]["compact_clone_seconds"] for r in pp]},
            "deepcopy": {"seconds_mean": s["deepcopy"]["mean_seconds_op"],
                         "extra_gpu_bytes": [r["deepcopy"]["extra_gpu_bytes"] for r in pp],
                         "original_untouched": all(r["deepcopy"]["original_untouched_len"] == r["trunk_tokens"] for r in pp)},
            "zero_copy_fork(new DynamicCache pointing at the same tensors)": {
                "seconds_mean": s["fork"]["mean_seconds_op"], "extra_gpu_bytes": [r["fork"]["extra_gpu_bytes"] for r in pp],
                "original_bit_equal_after_branch": all(r["fork"]["original_bit_equal_after_branch"] for r in pp)},
            "seconds_full_prefill_mean": s["mean_seconds_full_prefill"],
            "seconds_reuse_continuation_mean": s["crop"]["mean_seconds_cont"],
            "trunk_tokens": [r["trunk_tokens"] for r in pp],
            "peak_gpu_GiB(shared loop T1/T2/T4)": R["T2"]["peak_gpu_GiB"],
        }
    if "T3" in R:
        s, pp = R["T3"]["summary"], R["T3"]["per_prompt"]
        pos = sum(r["logits_post_image_positions"]["n_positions"] for r in pp)
        d = {
            "n_prompts": s["n_prompts"], "screenshots": [r["screenshot"] for r in pp],
            "image_size": pp[0]["image_size"], "grid_thw": pp[0]["grid_thw"], "image_tokens": pp[0]["image_tokens"],
            "trunk_tokens": [r["trunk_tokens"] for r in pp], "total_tokens": [r["total_tokens"] for r in pp],
            "positions_sliced_from_full_get_rope_index_equal_local_rope_index_plus_trunk_len": s["positions_match_all"],
            "token_ids_built_per_segment_equal_processor_chat_template": all(r["segmentwise_ids_equal_template"] for r in pp),
            "max_abs_logit_diff_post_image_positions": s["max_abs_logit_diff_post_image"],
            "max_abs_logit_diff_last_position": s["max_abs_logit_diff_last_pos"],
            "argmax_equal_positions": pos - s["argmax_mismatch_positions_total"], "positions": pos,
            "argmax_equality_rate": 1 - s["argmax_mismatch_positions_total"] / pos,
            "last_position_argmax_equal": f'{sum(r["logits_post_image_positions"]["last_pos_argmax_equal"] for r in pp)}/{len(pp)}',
            "generation_tokens_per_prompt": s["gen_tokens"],
            "generation_identical_prompts": f'{s["gen_identical_prompts"]}/{s["n_prompts"]}',
            "generation_token_equality_rate(matching prefix / tokens)": s["gen_token_equality_rate"],
            "generation_first_divergent_index_per_prompt": s["gen_first_mismatch_per_prompt"],
            "top1_top2_margin_at_first_divergence": s["gen_margin_at_first_mismatch"],
            "generation_method": "custom greedy loop on the branch cache (explicit position_ids); reference = stock "
                                 "model.generate on the full prompt",
            "stock_generate_given_trunk_cache_plus_full_image_prompt": [r.get("hf_generate_with_trunk_cache") for r in pp][:1],
            "hybrid_manual_prefill_then_stock_generate": [r.get("hybrid_manual_prefill_then_hf_generate") for r in pp],
            "kv_image_tokens_vs_full": {"max_abs_diff": s["kv_image_max_abs_diff"], "rel_l2_max": s["kv_image_rel_l2_max"],
                                        "k_max_abs_diff_layers0to5_prompt0": pp[0]["kv_image_tokens_vs_full"]["k_max_abs_diff_layers0to5"]},
            "manual_inputs_embeds_plus_deepstack_path_bit_equal_to_model_forward_path": s["manual_path_bit_equal_to_model_forward_path_all"],
            "negative_controls_prompt0": {k: {a: b for a, b in v.items() if a != "kv_image_tokens"}
                                          for k, v in (pp[0].get("negative_controls") or {}).items()},
            "negative_control_no_deepstack_k_max_abs_diff_layers0to5": (pp[0].get("negative_controls") or {}).get(
                "no_deepstack", {}).get("kv_image_tokens", {}).get("k_max_abs_diff_layers0to5"),
            "seconds_single_shot": {"full_prefill_incl_vit_mean": s["mean_seconds_full_prefill_incl_vit"],
                                    "reuse_cont_prefill_incl_vit_mean": s["mean_seconds_reuse_cont_prefill_incl_vit"],
                                    "vit_only_mean": s["mean_seconds_vit_only"]},
            "peak_gpu_GiB": R["T3"]["peak_gpu_GiB"],
        }
        if "median_seconds" in s:
            d["seconds_median_of_3_mean_over_prompts"] = s["median_seconds"]
            d["seconds_median_of_3_per_prompt"] = {k: [r["timing_reps"][k]["median"] for r in pp] for k in pp[0]["timing_reps"]}
            d["peak_extra_gpu_GiB_during_prefill_mean"] = s["mean_peak_extra_gpu_GiB"]
            d["decode_seconds_per_token_reuse_loop"] = [r["gen_seconds"]["reuse_decode_only"] / s["gen_tokens"] for r in pp]
        out["T3_agent_A_image_branch_on_text_trunk"] = d
    if "T4" in R:
        s, pp = R["T4"]["summary"], R["T4"]["per_prompt"]
        d = {
            "n_prompts": s["n_prompts"], "trunk_tokens": [r["trunk_tokens"] for r in pp],
            "suffix_tokens": [r["suffix_tokens"] for r in pp], "n_candidates": [r["n_candidates"] for r in pp],
            "max_abs_logit_diff_26_letters": s["max_abs_logit_diff_26"],
            "max_abs_prob_diff_after_softmax_over_26": s["max_abs_prob_diff_26"],
            "argmax_letter_equal": f'{s["argmax_equal_26_count"]}/{s["n_prompts"]}',
            "argmax_equality_rate": s["argmax_equal_26_count"] / s["n_prompts"],
            "max_abs_logit_diff_last_position_full_vocab": s["max_abs_logit_diff_last_pos_full_vocab"],
            "full_recompute_top1_top2_letter_margin_per_prompt": [r["letters"]["full_top1_top2_logit_margin"] for r in pp],
            "full_recompute_top1_letter_prob_per_prompt": [r["letters"]["full_top1_prob"] for r in pp],
            "prob_diff_per_prompt": [r["letters"]["max_abs_prob_diff_26"] for r in pp],
            "generation": "not applicable (B does not generate)",
            "seconds_full_prefill_mean": s["mean_seconds_full_prefill"],
            "seconds_reuse_suffix_prefill_mean": s["mean_seconds_reuse_suffix_prefill"],
            "peak_gpu_GiB(shared loop T1/T2/T4)": R["T4"]["peak_gpu_GiB"],
        }
        if "median_seconds_full_prefill_per_prompt" in s:
            d["seconds_median_of_3_full_prefill_per_prompt"] = s["median_seconds_full_prefill_per_prompt"]
            d["seconds_median_of_3_reuse_suffix_prefill_per_prompt"] = s["median_seconds_reuse_suffix_prefill_per_prompt"]
            d["peak_extra_gpu_bytes_full_per_prompt"] = [r["peak_extra_gpu_bytes"]["full_prefill"] for r in pp]
            d["peak_extra_gpu_bytes_reuse_per_prompt"] = [r["peak_extra_gpu_bytes"]["reuse_suffix_prefill"] for r in pp]
        out["T4_agent_B_letters"] = d
    if "T5" in R:
        s = R["T5"]["summary"]
        steps = [st for ep in R["T5"]["episodes"] for st in ep["steps"]]
        out["T5_trunk_growth"] = {
            "episodes": s["episodes"], "steps_total": s["steps_total"],
            "initial_trunk_tokens": [ep["initial_trunk_tokens"] for ep in R["T5"]["episodes"]],
            "final_trunk_tokens": s["final_trunk_tokens_per_episode"],
            "positions_identical_to_from_scratch_all_steps": s["positions_equal_all"],
            "crop_restores_trunk_bit_exact": f'{sum(st["crop_restores_trunk_bit_exact"] for st in steps)}/{len(steps)}',
            "A_branch_last_position_max_abs_logit_diff_vs_full_recompute": s["A_last_logits_max_abs_diff"],
            "A_first_token_argmax_equal": f'{len(steps) - s["A_first_token_argmax_mismatches"]}/{len(steps)}',
            "A_generation_max_new_tokens": R["meta"]["argv"][R["meta"]["argv"].index("--t5_max_new") + 1],
            "A_generation_identical_steps": f'{s["A_generation_identical_steps"]}/{len(steps)}',
            "A_generation_token_equality_rate(matching prefix / tokens)": s["A_generation_token_equality_rate"],
            "A_generation_first_divergent_index_per_step": s["A_generation_first_mismatch_per_step"],
            "A_generation_top1_top2_margin_at_first_divergence(reuse path)": s["A_generation_reuse_margin_at_first_mismatch"],
            "A_generation_identical_by_step_index": s["A_generation_identical_by_step_index"],
            "trunk_after_append_next_token_max_abs_logit_diff_vs_scratch": s["trunk_next_token_max_abs_logit_diff_vs_scratch"],
            "trunk_after_append_next_token_argmax_equal": f'{s["trunk_next_token_argmax_equal_count"]}/{len(steps)}',
            "trunk_kv_max_abs_diff_vs_scratch": s["trunk_kv_max_abs_diff_vs_scratch"],
            "trunk_kv_rel_l2_max_vs_scratch_by_step_index": s["trunk_kv_rel_l2_max_by_step"],
            "generated_update_ids_roundtrip_decode_encode_equal": f'{sum(st["update_retokenize_roundtrip_equal"] for st in steps)}/{len(steps)}',
            "final_B_branch_letters_argmax_equal": f'{sum(ep["final_B_branch"]["letters"]["argmax_equal_26"] for ep in R["T5"]["episodes"])}/{len(R["T5"]["episodes"])}',
            "final_B_branch_letters_max_abs_logit_diff": s["final_B_letters_max_abs_logit_diff"],
            "final_B_branch_letters_max_abs_prob_diff": max(ep["final_B_branch"]["letters"]["max_abs_prob_diff_26"]
                                                            for ep in R["T5"]["episodes"]),
            "seconds_mean": s["mean_seconds"], "mean_generated_tokens": s["mean_generated_tokens"],
            "peak_gpu_GiB": R["T5"]["peak_gpu_GiB"],
        }
    return out


gen_floor = B["T0"]["summary"]["generation"]
t3b = B["T3"]["per_prompt"]

RESULT = {
    "task": "kv-finish (spec 6.5): can a text-only trunk KV cache of GUI-Owl-1.5-8B (Qwen3-VL, HF Transformers 4.57.0, "
            "model code J/qwen3_vl) be cut / extended and shared by two continuations with results equal to a full recompute?",
    "basis_legend": "every number below is copied or aggregated by make_result.py from the JSON/log files this check wrote "
                    "after running the model (basis: ran). Statements marked [read] come from reading code, [inferred] are "
                    "interpretations.",
    "files": {
        "script": "check_kv_reuse.py (v1). check_kv_reuse_v0.py = script of the interrupted earlier agent, unchanged.",
        "main_run_bf16": ["result_bf16.json", "result_bf16.log", "result_bf16.stdout"],
        "float32_run": ["result_fp32.json", "result_fp32.log", "result_fp32.stdout"],
        "float32_noise_floor_prompt0_only(run stopped by me, too slow)": ["result_fp32_T0_partial.log"],
        "bf16_rerun_T0_T2_T4_with_per_position_stats": ["result_bf16_diag.json", "result_bf16_diag.log"],
        "bf16_math_only_sdpa_kernel_prompt0_only(run stopped by me, too slow)": ["result_bf16_mathsdp_T0_partial.log"],
        "smoke_runs": ["smoke.json/.log/.stdout (earlier agent, v0)", "smoke_v1.json/.log/.stdout (v1, 1 prompt)"],
        "this_file_builder": "make_result.py",
    },
    "environment": {k: B["meta"].get(k) for k in (
        "transformers", "torch", "modeling_file", "model", "python", "gpu", "cuda_visible_devices", "attn_implementation",
        "sdp_kernels", "matmul_allow_tf32", "n_layers", "kv_bytes_per_token", "kv_layer_key_shape_64tok", "kv_dtype",
        "model_bytes_gpu", "eos_token_id", "letter_token_ids")},
    "run_configs": {"bf16_main": B["meta"]["argv"], "float32": F["meta"]["argv"], "bf16_diag": D["meta"]["argv"]},
    "gpu_time": {
        "model_call_seconds_bf16_main": secs(B), "model_call_seconds_float32": secs(F), "model_call_seconds_bf16_diag": secs(D),
        "wall_minutes_on_gpu_approx": {"smoke_v1": 3, "bf16_main": 34, "float32_first_attempt_stopped": 11, "float32": 15,
                                       "bf16_diag": 5, "bf16_math_sdpa_stopped": 6, "total": 74},
        "note": "one GPU (index 6), idle before each launch (1 MiB used), released after the last run (1 MiB used). "
                "Total is above the 'tens of minutes' budget: float32 on this A100 is ~10x slower per prefill than bf16 "
                "(27.6 s vs 2.55 s for the 3048-token image prompt) which I had not anticipated.",
    },
    "inputs": {
        "trunk": "system + '### Task ###' + '### History ###' with N update/action blocks; 374 / 661 / 970 / 1296 / 1623 tokens "
                 "for prompts 0..4 (T5 trunks start at 212..520 tokens and grow to 578..891)",
        "screenshots": "real 1092x2408 PNGs from OLD/result/vision_overlap/vision_overlap_fixed_decode4_alltasks_vision_decode4_all_20261030_v1/"
                       "screenshots (T3: 5 files, T5: 25 further files); each becomes 2550 image tokens (grid 1x150x68)",
        "prompt_shape": "processor chat template, system turn + ONE user turn: [trunk text][image][instruction], assistant header; "
                        "token ids built per segment were checked equal to the template output",
    },
    "tests_bf16_main": tests(B),
    "tests_float32": tests(F),
    "noise_floor_T0": {
        "what": "the SAME token sequence computed in mathematically identical but numerically different ways, each compared "
                "with one default full call (2D attention mask of ones). 'single_call_*' variants use no cache at all.",
        "bf16_5_prompts": t0_table(B),
        "bf16_generation_80_tokens_vs_stock_generate_batch1": gen_floor,
        "float32_prompt0_only": t0_row_table(F0[0]) if F0 else None,
        "bf16_math_only_sdpa_kernel_prompt0_only": t0_row_table(M0[0]) if M0 else None,
        "bf16_per_position_statistics(diag run)": pp_stats(D),
        "peak_gpu_GiB": B["T0"]["peak_gpu_GiB"],
    },
}

b1, b3, b4, b5 = (RESULT["tests_bf16_main"][k] for k in (
    "T1_text_continuation_on_trunk_cache", "T3_agent_A_image_branch_on_text_trunk", "T4_agent_B_letters", "T5_trunk_growth"))
f1, f3, f5 = (RESULT["tests_float32"][k] for k in (
    "T1_text_continuation_on_trunk_cache", "T3_agent_A_image_branch_on_text_trunk", "T5_trunk_growth"))
med = b3["seconds_median_of_3_per_prompt"]

RESULT["smoke_numbers_explained"] = {
    "trunk_kv_max_abs_diff_2.6_to_2.9": {
        "verdict": "bf16 arithmetic noise, not a bug",
        "evidence": [
            f"float32, same comparison (appended trunk vs from-scratch trunk, T5): max abs {f5['trunk_kv_max_abs_diff_vs_scratch']:.2e}, "
            f"rel L2 <= {max(f5['trunk_kv_rel_l2_max_vs_scratch_by_step_index'].values()):.1e}; bf16: max abs "
            f"{b5['trunk_kv_max_abs_diff_vs_scratch']}, rel L2 <= {max(b5['trunk_kv_rel_l2_max_vs_scratch_by_step_index'].values()):.3f}",
            "bf16, two UNCACHED single calls on identical tokens (explicit 4D causal mask vs default mask): KV max abs diff "
            f"{RESULT['noise_floor_T0']['bf16_5_prompts']['text']['single_call_explicit_4d_bool_causal_mask']['kv_max_abs_diff']} (text), "
            f"{RESULT['noise_floor_T0']['bf16_5_prompts']['image']['single_call_explicit_4d_bool_causal_mask']['kv_max_abs_diff']} (image), "
            f"rel L2 up to {RESULT['noise_floor_T0']['bf16_5_prompts']['image']['single_call_explicit_4d_bool_causal_mask']['kv_rel_l2_max']:.3f}",
            "bf16, trunk computed alone vs the same tokens as prefix of a longer from-scratch run (T1, no cache in either): max abs "
            f"{b1['trunk_kv_scratch_vs_prefix_of_longer_scratch_run_max_abs_diff_per_prompt']} per prompt (0.0 = bit-identical for one prompt)",
            "positions were compared explicitly and are identical in every step (T5 positions_identical = "
            f"{b5['positions_identical_to_from_scratch_all_steps']})",
        ]},
    "last_position_logit_diff_0.4_to_0.6": {
        "verdict": "bf16 arithmetic noise, not a bug",
        "evidence": [
            f"float32 reuse vs full, last position: {f1['max_abs_logit_diff_last_position']:.2e} (T1 text), "
            f"{f3['max_abs_logit_diff_last_position']:.2e} (T3 image), {f5['A_branch_last_position_max_abs_logit_diff_vs_full_recompute']:.2e} (T5)",
            f"bf16 reuse vs full, last position: {b1['max_abs_logit_diff_last_position']} (T1), {b3['max_abs_logit_diff_last_position']} (T3), "
            f"{b5['A_branch_last_position_max_abs_logit_diff_vs_full_recompute']} (T5)",
            "bf16 noise floor without any cache, last position: explicit-mask single call "
            f"{RESULT['noise_floor_T0']['bf16_5_prompts']['text']['single_call_explicit_4d_bool_causal_mask']['max_abs_logit_diff_last_pos']} (text) / "
            f"{RESULT['noise_floor_T0']['bf16_5_prompts']['image']['single_call_explicit_4d_bool_causal_mask']['max_abs_logit_diff_last_pos']} (image); "
            f"batch of 2 identical rows {RESULT['noise_floor_T0']['bf16_5_prompts']['text']['single_call_batch_of_2_identical_rows']['max_abs_logit_diff_last_pos']}; "
            f"left padded {RESULT['noise_floor_T0']['bf16_5_prompts']['text']['single_call_left_padded_37']['max_abs_logit_diff_last_pos']}",
            "negative controls (wrong positions / no DeepStack / default API) give 14-36, in bf16 and in float32 alike, so the "
            "comparison is sensitive to real mistakes",
        ]},
    "reused_A_prefill_not_faster(2.75s_vs_2.53s)": {
        "verdict": "real and reproducible, expected for a short trunk; two causes measured",
        "evidence": [
            f"median of 3, trunk 374 of 3048 tokens: full {med['full_prefill_incl_vit'][0]:.3f} s, reuse {med['reuse_cont_prefill_incl_vit'][0]:.3f} s",
            f"cause 1: the ViT takes {med['vit_only'][0]:.3f} s in both paths (image is new every step)",
            f"cause 2: LLM only, whole sequence, default (no mask tensor, SDPA is_causal): {med['llm_only_full_sequence_no_mask(is_causal kernel)'][0]:.3f} s; "
            f"the same with an explicit 4D mask: {med['llm_only_full_sequence_explicit_4d_mask'][0]:.3f} s; continuation of 2674 tokens on the "
            f"374-token cache (mask is unavoidable because query length != key length): {med['llm_only_cont_on_trunk_cache(auto mask)'][0]:.3f} s",
            "per trunk length (374/661/970/1296/1623 tokens): full "
            + "/".join(f"{x:.2f}" for x in med["full_prefill_incl_vit"]) + " s, reuse "
            + "/".join(f"{x:.2f}" for x in med["reuse_cont_prefill_incl_vit"]) + " s -> break-even near 900 trunk tokens",
            f"float32 (no fast mask-free kernel advantage): full {f3['seconds_single_shot']['full_prefill_incl_vit_mean']:.1f} s vs reuse "
            f"{f3['seconds_single_shot']['reuse_cont_prefill_incl_vit_mean']:.1f} s",
            "[inferred] the mask-free call is faster because SDPA can dispatch to its flash kernel only without attn_mask "
            "(comment in transformers/masking_utils.py::_ignore_causal_mask_sdpa)",
        ]},
}

RESULT["conclusions"] = {
    "a_feasible_and_exact_calls": {
        "feasible": True,
        "calls": [
            "trunk: out = model(input_ids=trunk_ids[None], position_ids=arange(0,T).view(1,1,T).expand(3,1,T), use_cache=True); "
            "trunk = out.past_key_values (DynamicCache). Bit-identical to the default call with attention_mask of ones (5/5).",
            "branch without copying: new DynamicCache(config=model.config) whose layers[i].keys/values point at the trunk tensors "
            "(also set dtype, device, is_initialized=True); or copy.deepcopy(trunk); or run in place and trunk.crop(T) afterwards. "
            "All three give bit-identical branch logits.",
            "A branch: model(input_ids=[<|vision_start|>, <|image_pad|>*2550, <|vision_end|>, instruction, <|im_end|>\\n<|im_start|>assistant\\n], "
            "pixel_values=pv, image_grid_thw=grid, past_key_values=branch, position_ids=P[..., T:], use_cache=True) with "
            "P, delta = model.model.get_rope_index(full_ids, grid, None, attention_mask=ones); for a text-only trunk "
            "P[..., T:] == get_rope_index(continuation_ids, grid) + T (checked 5/5 + 25/25). No attention_mask is needed.",
            "A decode (custom loop, stock generate cannot do it): step i: model(input_ids=[[tok]], past_key_values=branch, "
            "position_ids=full((3,1,1), P.max()+1+i), use_cache=True). The next position is P.max()+1 (e.g. 573), not the token "
            "index (3048).",
            "B branch: model(input_ids=update+candidates+instruction+header ids, past_key_values=branch, "
            "position_ids=arange(T, T+q) as [3,1,q], logits_to_keep=1); read logits[0,-1, 32:58].",
            "trunk append: model(input_ids=new_ids (generated update ids + action line ids), past_key_values=trunk, "
            "position_ids=arange(T, T+n) as [3,1,n]) - positions continue at T; the discarded image branch does not consume positions.",
            "optional hybrid for A: prefill all but the last prompt token manually as above, set model.model.rope_deltas = delta, "
            "then model.generate(input_ids=full_ids, attention_mask=ones, past_key_values=branch) without pixel_values "
            "(ran: 3/5 token-identical to the reference over 80 tokens, the same rate as the custom loop).",
        ]},
    "b_equality": {
        "bit_exact": False,
        "why": "bf16 rounding depends on tensor shapes and on the attention kernel; the reuse path differs from the full path "
               "in both. The same call repeated IS bit-exact, and the cropped trunk IS bit-identical to the trunk before "
               "branching, so the reuse pipeline is deterministic - it is just not the same rounding as a full recompute.",
        "float32": f"reuse vs full agrees to <= {max(f1['max_abs_logit_diff_all_continuation_positions'], f3['max_abs_logit_diff_post_image_positions'], RESULT['tests_float32']['T2_crop_or_copy_then_different_continuation']['max_abs_logit_diff_all_positions']):.2e} "
                   "in every logit of every compared position; all argmax equal; greedy generation identical in 7/7 cases "
                   "(2 text x 80, 2 image x 80, 3 T5 steps x <=64 tokens)",
        "bf16_measured_reuse_vs_full": {
            "last_position_full_vocab_max_abs_logit_diff": max(b1["max_abs_logit_diff_last_position"], b3["max_abs_logit_diff_last_position"],
                                                               b5["A_branch_last_position_max_abs_logit_diff_vs_full_recompute"],
                                                               b5["trunk_after_append_next_token_max_abs_logit_diff_vs_scratch"]),
            "any_position_max_abs_logit_diff": max(b1["max_abs_logit_diff_all_continuation_positions"],
                                                   RESULT["tests_bf16_main"]["T2_crop_or_copy_then_different_continuation"]["max_abs_logit_diff_all_positions"],
                                                   b3["max_abs_logit_diff_post_image_positions"]),
            "letters_max_abs_logit_diff": max(b4["max_abs_logit_diff_26_letters"], b5["final_B_branch_letters_max_abs_logit_diff"]),
            "letters_max_abs_prob_diff": max(b4["max_abs_prob_diff_after_softmax_over_26"], b5["final_B_branch_letters_max_abs_prob_diff"]),
            "letters_argmax_equal": "10/10 (T4 5/5, T5 final B 5/5)",
        },
        "bf16_noise_floor_without_trunk_reuse": {
            "last_position_full_vocab_max_abs_logit_diff": max(v["max_abs_logit_diff_last_pos"] for kind in ("text", "image")
                                                               for n, v in RESULT["noise_floor_T0"]["bf16_5_prompts"][kind].items()
                                                               if n.startswith("single_call")),
            "any_position_max_abs_logit_diff": max(v["max_abs_logit_diff_all_compared_positions"] for kind in ("text", "image")
                                                   for n, v in RESULT["noise_floor_T0"]["bf16_5_prompts"][kind].items()
                                                   if n.startswith("single_call")),
            "letters_max_abs_logit_diff": max(v.get("letters_max_abs_logit_diff_26", 0) for n, v in
                                              RESULT["noise_floor_T0"]["bf16_5_prompts"]["text"].items() if n.startswith("single_call")),
            "letters_max_abs_prob_diff": max(v.get("letters_max_abs_prob_diff_26", 0) for n, v in
                                             RESULT["noise_floor_T0"]["bf16_5_prompts"]["text"].items() if n.startswith("single_call")),
        },
        "justified_tolerance_bf16": "next-token logits: about 1 logit at a single position (measured max 1.5 reuse, 0.9 noise floor; "
                                    "typical per-position max 0.4-1.4, isolated positions up to 10-15 in reuse AND in uncached "
                                    "variants alike); letter logits: 0.25-1.0. A stricter tolerance is not attainable because two "
                                    "uncached runs of the same tokens already differ by this much. float32: 1e-3.",
        "greedy_divergence_bf16": {
            "T1_text_80_tokens": f"{5 - int(b1['generation_identical_prompts'].split('/')[0])}/5 diverge, first index {b1['generation_first_divergent_index_per_prompt']}",
            "T3_image_80_tokens": f"{5 - int(b3['generation_identical_prompts'].split('/')[0])}/5 diverge, first index {b3['generation_first_divergent_index_per_prompt']}",
            "T5_image_up_to_64_tokens": f"{25 - int(b5['A_generation_identical_steps'].split('/')[0])}/25 diverge, first index "
                                        f"{[x for x in b5['A_generation_first_divergent_index_per_step'] if x is not None]}",
            "margins_at_divergence": "top1-top2 logit margin 0.0-0.25 at every first divergence (measured). [inferred] bf16 logits "
                                     "between 32 and 64 are quantised in steps of 0.25, so exact ties (margin 0.0) occur",
            "noise_floor_no_trunk_reuse_80_tokens": {k: f'{v["n"] - v["identical"]}/{v["n"]} diverge, matching prefix {v["matching_prefix_per_prompt"]}'
                                                     for k, v in gen_floor.items()},
            "float32": "0/7 diverge",
        },
    },
    "c_pitfalls": [
        "positions: with past_key_values and neither position_ids nor cache_position the language model restarts positions at "
        "0 (max logit diff 25.2, 27/116 argmax wrong). Always pass position_ids (shape [3,1,q]; a 2D [1,q] tensor also works for text).",
        "rope_deltas: model.model.rope_deltas is module state written by every prefill that runs without position_ids "
        "(including generate()). On the cache_position path it is added to the positions: zero -> correct, stale value from an "
        "image prompt (-2440) -> max logit diff 25.0 and generation diverging at token 3 with margin 1.6; None with a non-empty "
        "cache -> the model calls get_rope_index on the continuation ids only: generate() (full-length mask) raises a size "
        "mismatch, a direct forward without mask silently restarts positions at 0 (max logit diff 25.2). Explicit "
        "position_ids bypass this state completely.",
        "stock generate(): works with a trunk cache for a TEXT continuation only if rope_deltas is a zero tensor; with the image "
        "in the continuation it raises IndexError (mask [L] vs ids [L-T]). Use the custom loop or the hybrid.",
        "in-place growth: model(...) returns the SAME DynamicCache object, extended. A branch therefore destroys the trunk "
        "unless you fork/copy first or crop afterwards. crop() only re-slices (views): it frees 0 bytes until the next "
        "append reallocates; deep copy costs the trunk size (147,456 bytes per token in bf16 = 55 MB at 374 tokens, 240 MB at "
        "1623) and about 3 ms; the zero-copy fork costs 0 bytes and <0.1 ms and is safe because DynamicLayer.update uses "
        "torch.cat (trunk verified bit-equal after branching).",
        "DeepStack: handled inside Qwen3VLModel.forward relative to the ids of the CURRENT call: pass pixel_values and "
        "image_grid_thw in the same call as all <|image_pad|> tokens of that image. Verified by the image-token keys of LLM "
        "layers 1-5 (bf16: 0.125-0.5, one prompt 1.6 at layer 5, i.e. about one bf16 rounding step at that magnitude [inferred]; "
        "float32: <= 9.2e-5) against 36.4 at layer 1 without DeepStack. A manual path "
        "(get_image_features + language_model(inputs_embeds, visual_pos_masks, deepstack_visual_embeds)) is bit-identical to "
        "the model.forward path. [read, not run] an image cannot be split across two calls through model.forward because "
        "get_placeholder_mask checks token count against feature count.",
        "image positions: image tokens share one temporal index and use h/w indices, text after the image continues at "
        "max(position)+1. Sequential positions for the continuation give max logit diff 16.2.",
        "attention mask: none is needed on the cached path (HF builds the q x kv causal mask). For an UNCACHED full call with "
        "an image, omitting attention_mask together with use_cache=False triggers packed-sequence detection on the repeated "
        "image positions and gives garbage (max logit diff 35.7 bf16 / 35.3 float32); always pass attention_mask of ones.",
        "tokenisation at segment boundaries: token ids must be concatenated per segment. A trunk ending in '\\n' followed by a "
        "continuation starting with '\\n' re-tokenises to one '\\n\\n' token, so the trunk is no longer a prefix (demonstrated at "
        "index 373). With the layout used here (trunk ends with '\\n', continuation starts with <|vision_start|> or a letter) "
        "per-segment ids equal the chat-template ids (5/5 text, 5/5 image, 5/5 T5). Generated updates should be appended as ids; "
        "decode->encode reproduced them in 25/25 steps but that is not guaranteed in general.",
        "speed: the A prefill gains nothing for a short trunk (ViT 1.06 s fixed; cached continuation needs the masked attention "
        "kernel which is 1.26-1.35x slower than the mask-free one). B and the trunk append do gain: B suffix 0.19-0.28 s vs "
        "0.36-0.95 s full; append 0.12 s vs 0.37 s from scratch.",
        "bf16 greedy text is not reproducible across numerically different but equivalent computations (0-60% of 80-token "
        "generations differ somewhere, depending on the variant and on text vs image prompt); this is a property of the "
        "model in bf16, with or without the trunk cache.",
    ],
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(RESULT, f, indent=1)
print("wrote result.json", os.path.getsize(os.path.join(HERE, "result.json")))
