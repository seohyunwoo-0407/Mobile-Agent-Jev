import json, statistics as st
d=json.load(open('result_bf16.json'))
print("== T1 per prompt")
for r in d['T1']['per_prompt']:
    lc=r['logits_cont_positions']
    g=r['gen_reuse_customloop_vs_hf_generate']
    print(r['prompt'], 'T',r['trunk_tokens'],'q',r['cont_tokens'],'same_obj',r['forward_returns_same_cache_object'],'len_after',r['cache_len_after_cont'],
          'max',lc.get('max_abs_diff'),'last',lc.get('last_pos_max_abs_diff'),'mism',lc.get('argmax_mismatch_positions'),'/',lc.get('n_positions'),'lastargeq',lc.get('last_pos_argmax_equal'),'ref_last_margin',lc.get('ref_last_pos_top1_top2_margin'),
          'top10max',lc.get('max_abs_diff_among_ref_top10_all_positions'),'p95',lc.get('per_position_max_abs_diff_p95'),'med',lc.get('per_position_max_abs_diff_median'),'worst_from_end',lc.get('worst_position_index_from_end'), 'worst_ref_logit',lc.get('worst_position_ref_logit_of_worst_token'),'worst top1',lc.get('worst_position_ref_top1_logit'))
    print('   gen',g, 'fc_vs_hf', r.get('gen_fullprefill_customloop_vs_hf_generate'), 'refminmargin', r.get('ref_min_margin_over_generation'))
    print('   trunkkv', {k:r['trunk_kv_vs_full_run_prefix'][k] for k in ('bit_exact','k_max_abs_diff','v_max_abs_diff','k_rel_l2','v_rel_l2','k_ref_max_abs','v_ref_max_abs')})
    print('   seconds', r['seconds'], 'trunk_expl_vs_default_bitexact', r['trunk_kv_explicit_pos_vs_default_bit_exact'])
    print('   hfgen_cache', r.get('hf_generate_with_trunk_cache'))
    if 'api_probes' in r: print('   probes', json.dumps(r['api_probes'],indent=1))
    if 'full_run_repeat_bit_exact_logits' in r: print('   repeat', r['full_run_repeat_bit_exact_logits'], r['full_run_repeat_bit_exact_kv'])
pp=d['T1']['per_prompt']
print('T1 agg: maxdiff',max(r['logits_cont_positions']['max_abs_diff'] for r in pp),'mism',sum(r['logits_cont_positions']['argmax_mismatch_positions'] for r in pp),'/',sum(r['logits_cont_positions']['n_positions'] for r in pp))
print("== T2 per prompt")
for r in d['T2']['per_prompt']:
    for m in ('crop','deepcopy','fork'):
        x=r[m]; lv=x['logits_vs_full']
        print(r['prompt'],m,'sec',x['seconds'],'cont',x['cont_seconds'],'max',lv.get('max_abs_diff'),'last',lv.get('last_pos_max_abs_diff'),'mism',lv.get('argmax_mismatch_positions'),'/',lv.get('n_positions'),'lasteq',lv.get('last_pos_argmax_equal'),'top10',lv.get('max_abs_diff_among_ref_top10_all_positions'), {k:v for k,v in x.items() if k not in ('logits_vs_full','letters_vs_full','seconds','cont_seconds')})
    print('   full', r['seconds_full_prefill'])
pp=d['T2']['per_prompt']
print('T2 agg mism', sum(r['crop']['logits_vs_full']['argmax_mismatch_positions'] for r in pp), sum(r['crop']['logits_vs_full']['n_positions'] for r in pp), 'max last', max(r['crop']['logits_vs_full']['last_pos_max_abs_diff'] for r in pp))
print("== T4 per prompt")
for r in d['T4']['per_prompt']:
    print(r['prompt'], r['n_candidates'], r['letters'], 'lastfull', r['last_pos_full_vocab']['max_abs_diff'], r['timing_reps'], r['peak_extra_gpu_bytes'])
