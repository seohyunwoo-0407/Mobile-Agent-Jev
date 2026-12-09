# Independent recomputation (no import of the report's scripts).
import json, collections, statistics, hashlib, sys
D='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe/'
states=[json.loads(l) for l in open(D+'states.jsonl')]
forests={}
for l in open(D+'forests.jsonl'):
    r=json.loads(l); forests[r['state_id']]=r['forest']
print('states',len(states),'forests',len(forests), 'ids match', all(s['state_id'] in forests for s in states), 'unique ids', len({s['state_id'] for s in states}))
print('forest None', sum(forests[s['state_id']] is None for s in states), 'flag', sum(s['forest_is_none'] for s in states))
print('sizes', collections.Counter((tuple(s['logical_screen_size']),tuple(s['physical_screen_size']),tuple(s['pixels_shape']),str(s['orientation'])) for s in states))
tasks=[json.loads(l) for l in open(D+'tasks.jsonl')]
print('tasks',len(tasks), 'ok_init',sum(t.get('ok_init',False) for t in tasks),'ok_td',sum(t.get('ok_teardown',False) for t in tasks), 'apps', len({t['app_names'][0] for t in tasks}), 'pkgs', len({t['target_pkg'] for t in tasks}), 'sum n_states', sum(t['n_states'] for t in tasks))
def q(v,p):
    v=sorted(v); pos=p*(len(v)-1); lo=int(pos); hi=min(lo+1,len(v)-1); return v[lo]+(v[hi]-v[lo])*(pos-lo)
def dist(v):
    return dict(n=len(v),min=min(v),p25=q(v,.25),med=q(v,.5),mean=round(statistics.fmean(v),3),p75=q(v,.75),p90=round(q(v,.9),2),max=max(v))
print('read_seconds', dist([s['read_seconds'] for s in states]))
print('stable', dist([s['stable_read_seconds'] for s in states if 'stable_read_seconds' in s]))
print('reread equal', sum(s['reread_ui_equal'] for s in states), 'stable eq', sum(s['stable_ui_equal_first'] for s in states if 'stable_ui_equal_first' in s), sum('stable_ui_equal_first' in s for s in states))
# windows
wt=collections.Counter(); 
allnodes=0; focused=0; nouid=collections.Counter(); dupuid=0
for s in states:
    f=forests[s['state_id']]
    for w in f.get('windows',[]):
        nodes=w.get('tree',{}).get('nodes',[])
        pk=next((n['package_name'] for n in nodes if n.get('package_name')),'')
        b=w.get('bounds_in_screen',{})
        wt[(w.get('window_type'),pk if w.get('window_type')!='TYPE_APPLICATION' else 'APP', (b.get('left',0),b.get('top',0),b.get('right',0),b.get('bottom',0)) if w.get('window_type')!='TYPE_APPLICATION' else '')]+=1
        allnodes+=len(nodes)
        focused+=sum(bool(n.get('is_focused')) for n in nodes)
        ids=[n.get('unique_id',0) for n in nodes]
        nouid[sum('unique_id' not in n for n in nodes)]+=1
        dupuid+= len(ids)-len(set(ids))
for k,v in sorted(wt.items(), key=lambda x:-x[1]): print('  win',k,v)
print('nodes',allnodes,'is_focused true',focused,'nodes-without-unique_id per window',dict(nouid),'dup uid',dupuid)
keys=collections.Counter()
for s in states:
    for w in forests[s['state_id']].get('windows',[]):
        for n in w.get('tree',{}).get('nodes',[]):
            for k,v in n.items():
                if v: keys[k]+=1
print('node keys', dict(keys))
wkeys=collections.Counter()
for s in states:
    for w in forests[s['state_id']].get('windows',[]):
        for k,v in w.items():
            if k!='tree': wkeys[k]+=1
print('window keys', dict(wkeys))
# ui element fields
fc=collections.Counter(); n=0
for s in states:
    for e in s['ui_elements']:
        n+=1
        for k,v in e.items():
            if v: fc[k]+=1
print('n ui', n); print({k:round(v/n,4) for k,v in fc.most_common()}); print('all keys', list(states[0]['ui_elements'][0].keys()))
