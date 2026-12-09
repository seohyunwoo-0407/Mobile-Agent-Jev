import json, collections
P='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe'
S=[json.loads(l) for l in open(P+'/states.jsonl')]
acts=collections.Counter(s['action'].get('type') for s in S); print('action types',dict(acts))
print('--- open_app results (state right after open_app)')
seen=set()
for s in S:
    if s['action'].get('type')=='open_app':
        key=(s['app'])
        fg=s['foreground_activity']; tp=s.get('target_pkg')
        ok = tp is not None and fg.startswith(tp)
        if key in seen: continue
        seen.add(key)
        print('  %-28s target_pkg=%-45s fg=%-70s %s'%(s['app'],tp,fg[:70],'OK' if ok else 'DIFFERENT'), {k:v for k,v in s['action'].items() if k!='type'})
# staleness indicators recorded by the probe
re_eq=[s.get('reread_ui_equal') for s in S if 'reread_ui_equal' in s]
px_eq=[s.get('reread_pixels_equal') for s in S if 'reread_pixels_equal' in s]
st_eq=[s.get('stable_ui_equal_first') for s in S if s.get('stable_ui_equal_first') is not None]
print('reread_ui_equal: %d/%d  reread_pixels_equal: %d/%d  stable_ui_equal_first: %d/%d'%(sum(re_eq),len(re_eq),sum(px_eq),len(px_eq),sum(st_eq),len(st_eq)))
sr=sorted(s['stable_read_seconds'] for s in S if s.get('stable_read_seconds') is not None)
if sr: print('stable_read_seconds n=%d min=%.2f median=%.2f p90=%.2f max=%.2f'%(len(sr),sr[0],sr[len(sr)//2],sr[int(.9*(len(sr)-1))],sr[-1]))
rr=sorted(s['read_seconds'] for s in S)
print('read_seconds (no stabilize) n=%d min=%.2f median=%.2f p90=%.2f max=%.2f'%(len(rr),rr[0],rr[len(rr)//2],rr[int(.9*(len(rr)-1))],rr[-1]))
# occlusion: app-window ui elements whose bbox centre lies inside an IME window
n_states=0; occl=[]; occl_click=[]
for s in S:
    ime=[w for w in s['windows'] if w['window_type']==2]
    if not ime: continue
    n_states+=1
    l,t,r,b=ime[0]['bounds']
    c=0; cc=0
    for e in s['ui_elements']:
        if e['package_name'] in ('com.google.android.inputmethod.latin','com.android.systemui'): continue
        bb=e['bbox_pixels']; cx=(bb['x_min']+bb['x_max'])/2; cy=(bb['y_min']+bb['y_max'])/2
        if l<=cx<=r and t<=cy<=b and bb['x_max']>bb['x_min'] and bb['y_max']>bb['y_min']:
            c+=1; cc+= bool(e['is_clickable'] or e['is_editable'])
    occl.append(c); occl_click.append(cc)
print('states with IME: %d; app elements whose centre is under the IME window per state: %s; of which clickable/editable: %s'%(n_states,occl,occl_click))
# multiple application windows (dialogs/popups): lower-window elements under upper window
multi=[s['state_id'] for s in S if sum(1 for w in s['windows'] if w['window_type']==1)>1]
print('states with >1 TYPE_APPLICATION window:',multi)
for s in S:
    if s['state_id'] in multi:
        print('  ',s['state_id'],[(w['window_type'],w['layer'],w['package'],w['bounds'],w['n_nodes']) for w in s['windows']])
# elements partly outside the screen
out=[(s['state_id'],e['class_name'],e['bbox_pixels']) for s in S for e in s['ui_elements'] if e['bbox_pixels']['x_min']<0 or e['bbox_pixels']['y_min']<0 or e['bbox_pixels']['x_max']>1080 or e['bbox_pixels']['y_max']>2400]
print('partly off-screen elements:',out)
# zero-area or degenerate
deg=sum(1 for s in S for e in s['ui_elements'] if e['bbox_pixels']['x_max']<=e['bbox_pixels']['x_min'] or e['bbox_pixels']['y_max']<=e['bbox_pixels']['y_min'])
print('degenerate bbox elements (visible but empty box):',deg)
# editable elements and focus
ed=[(s['state_id'],sum(1 for e in s['ui_elements'] if e['is_editable']),sum(1 for e in s['ui_elements'] if e['is_editable'] and e['is_focused'])) for s in S]
print('states with >=1 editable: %d; with editable+focused: %d; IME shown while an editable is focused: %d'%(sum(1 for x in ed if x[1]),sum(1 for x in ed if x[2]), sum(1 for s,x in zip(S,ed) if x[2] and any(w['window_type']==2 for w in s['windows']))))
