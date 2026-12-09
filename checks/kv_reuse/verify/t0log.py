import json,sys,re
for fn in sys.argv[1:]:
    print('#####',fn)
    for line in open(fn):
        if line.startswith('[T0] '):
            row=json.loads(line[5:])
            for kind in ('text','image'):
                if kind not in row: continue
                for k,v in row[kind]['variants_vs_single_full_call'].items():
                    if 'error' in v: print(kind,k,v); continue
                    kvv=v.get('kv_vs_ref',{})
                    print(kind,k,'max',v['max_abs_diff'],'last',v['last_pos_max_abs_diff'],'mism',v['argmax_mismatch_positions'],'/',v['n_positions'],'bit',v['bit_exact'],'kv',kvv.get('bit_exact'),kvv.get('k_max_abs_diff'),kvv.get('v_max_abs_diff'),kvv.get('k_rel_l2'),kvv.get('v_rel_l2'), 'top10', v.get('max_abs_diff_among_ref_top10_all_positions'), 'p95', v.get('per_position_max_abs_diff_p95'), 'worst_from_end', v.get('worst_position_index_from_end'), 'wref', v.get('worst_position_ref_logit_of_worst_token'), 'wtop1', v.get('worst_position_ref_top1_logit'))
            print('gen', json.dumps(row.get('generation'))[:1500])
        elif '"sdp_kernels"' in line or '"dtype"' in line or 'argv' in line: print(line.strip()[:300])
    print(open(fn).read()[-600:])
