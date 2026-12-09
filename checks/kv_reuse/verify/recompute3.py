import json,sys
fn=sys.argv[1]
d=json.load(open(fn))
print(d['meta']['argv'], d['meta'].get('peak_gpu_GiB_whole_run'))
if 'T5' in d:
    print("== T5")
    steps=[]
    for ep in d['T5']['episodes']:
        print('episode',ep['episode'],'init',ep['initial_trunk_tokens'],'step0 ids==tmpl',ep.get('step0_ids_equal_chat_template'))
        for s in ep['steps']:
            steps.append(s)
            g=s['A_generation_vs_full_recompute_hf_generate']
            kv=s['trunk_kv_vs_scratch']
            print('  s',s['step'],'T',s['trunk_tokens_before'],'->',s['trunk_tokens_after'],'app',s['appended_tokens'],'gen',s['generated_tokens'],'eos',s['ended_with_eos'],
                  'A last diff',s['A_last_logits_vs_full']['max_abs_diff'],s['A_last_logits_vs_full']['last_pos_argmax_equal'],
                  'gen ident',g['identical'],g['first_mismatch'],g.get('reuse_margin_at_first_mismatch'),'len',g['len_a'],g['len_b'],
                  'crop',s['crop_restores_trunk_bit_exact'],'kv',round(max(kv['k_max_abs_diff'],kv['v_max_abs_diff']),3),round(max(kv['k_rel_l2'],kv['v_rel_l2']),4),kv['bit_exact'],
                  'next',s['trunk_next_token_logits_vs_scratch']['max_abs_diff'],s['trunk_next_token_logits_vs_scratch']['last_pos_argmax_equal'],
                  'pos',s['branch_positions_equal_full'],s['trunk_positions_equal_full'],s['trunk_positions_equal_scratch'],'rt',s['update_retokenize_roundtrip_equal'],
                  'sec',{k:round(v,3) for k,v in s['seconds'].items()}, 'shot', s['screenshot'][:8], 'cachelen', s['cache_len_after_branch'])
        print('  finalB', ep['final_B_branch'])
    n=len(steps)
    print('steps',n,'ident',sum(s['A_generation_vs_full_recompute_hf_generate']['identical'] for s in steps),
      'tok eq rate',sum(s['A_generation_vs_full_recompute_hf_generate']['matching_prefix'] for s in steps)/sum(s['A_generation_vs_full_recompute_hf_generate']['len_b'] for s in steps),
      'A last max',max(s['A_last_logits_vs_full']['max_abs_diff'] for s in steps),
      'next max',max(s['trunk_next_token_logits_vs_scratch']['max_abs_diff'] for s in steps),
      'mean gen',sum(s['generated_tokens'] for s in steps)/n,'eos ended',sum(s['ended_with_eos'] for s in steps),
      'mean app',sum(s['appended_tokens'] for s in steps)/n,
      'uniq shots',len(set(s['screenshot'] for s in steps)),
      'append s',sum(s['seconds']['trunk_append'] for s in steps)/n,'scratch s',sum(s['seconds']['trunk_from_scratch'] for s in steps)/n)
    print(' update text ex:', repr(steps[0]['update_text'][:300]))
    print(' update text ex:', repr(steps[7]['update_text'][:300]) if n>7 else '')
if 'T0' in d and 'summary' in d['T0']:
    print('== T0 gen summary'); print(json.dumps(d['T0']['summary'].get('generation'),indent=1))
    for kind in ('text','image'):
        for k,v in d['T0']['summary'][kind].items():
            print(kind,k,{kk:(round(vv,4) if isinstance(vv,float) else vv) for kk,vv in v.items()})
    for r in d['T0']['per_prompt']:
        print(r['prompt'], 'b2 rows eq', r.get('text_batch2_row0_bit_equal_row1'), r.get('image_batch2_row0_bit_equal_row1'))
