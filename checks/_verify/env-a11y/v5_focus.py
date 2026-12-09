import json, collections
P='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe'
flag=collections.Counter(); n_nodes=0; ime_ed=[]
keys=collections.Counter()
for l in open(P+'/forests.jsonl'):
    r=json.loads(l)
    ws=r['forest'].get('windows',[])
    has_ime=any(w.get('window_type')=='TYPE_INPUT_METHOD' for w in ws)
    for w in ws:
        for n in w.get('tree',{}).get('nodes',[]):
            n_nodes+=1
            for k,v in n.items():
                if v is True: flag[k]+=1
                keys[k]+=1
            if has_ime and n.get('is_editable'):
                ime_ed.append((r['state_id'],n.get('class_name'),n.get('text','')[:20],n.get('hint_text','')[:20],{k:n.get(k) for k in ('is_focused','is_focusable','is_accessibility_focused','is_selected','is_visible_to_user','is_enabled')}))
print('nodes',n_nodes); print('true-flag counts',dict(flag)); print('all node keys',sorted(keys))
for x in ime_ed: print(x)
