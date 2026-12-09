import json
d=json.load(open('result_bf16.json'))
print("== T3 per prompt")
for r in d['T3']['per_prompt']:
    lc=r['logits_post_image_positions']
    print(r['prompt'], r['screenshot'], r['image_size'], r['grid_thw'], 'T',r['trunk_tokens'],'img',r['image_tokens'],'tail',r['post_image_tokens'],'L',r['total_tokens'])
    print('   pos', r['positions'], 'seg==tmpl', r['segmentwise_ids_equal_template'], r['image_processor_pixels_equal_template'])
    print('   logits max',lc['max_abs_diff'],'last',lc['last_pos_max_abs_diff'],'mism',lc['argmax_mismatch_positions'],'/',lc['n_positions'],'lasteq',lc['last_pos_argmax_equal'],'ref last margin',lc['ref_last_pos_top1_top2_margin'], 'ref min margin', lc['ref_min_top1_top2_margin'])
    print('   kv img', {k:(v if not isinstance(v,float) else round(v,4)) for k,v in r['kv_image_tokens_vs_full'].items()})
    print('   kv trunk', r['kv_trunk_vs_full']['bit_exact'], r['kv_trunk_vs_full']['k_max_abs_diff'], r['kv_trunk_vs_full']['v_max_abs_diff'], 'untouched', r['trunk_untouched_after_branch'])
    print('   manual bit eq', r['manual_path_bit_equal_to_model_forward_path'], 'deep levels', r['deepstack_levels'])
    print('   seconds', r['seconds'])
    print('   timing', {k:round(v['median'],4) for k,v in r['timing_reps'].items()}, {k:(v/2**30 if isinstance(v,int) else v) for k,v in r['peak_extra_gpu_bytes'].items()})
    print('   gen', r['gen_reuse_customloop_vs_hf_generate'], 'fc', r.get('gen_fullprefill_customloop_vs_hf_generate'), 'refminmargin', r.get('ref_min_margin_over_generation'), 'eos', r.get('ref_natural_eos_step'), r.get('reuse_natural_eos_step'), 'branchlen', r['branch_cache_len_after_decode'])
    print('   gen secs', r['gen_seconds'])
    print('   hfgen cache', r.get('hf_generate_with_trunk_cache'))
    print('   hybrid', r.get('hybrid_manual_prefill_then_hf_generate'))
    print('   ref text:', repr(r['gen_text_ref'][:200]))
    if 'negative_controls' in r: print('   neg', json.dumps(r['negative_controls'], indent=1)[:3000])
