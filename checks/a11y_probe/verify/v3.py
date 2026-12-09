import json, collections, statistics, sys, pickle, copy
sys.dont_write_bytecode=True
D='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe/'
sys.path.insert(0,D)
import candidates_from_forest as cff
states=[json.loads(l) for l in open(D+'states.jsonl')]
forests={}
for l in open(D+'forests.jsonl'):
    r=json.loads(l); forests[r['state_id']]=r['forest']
uq={a:(b,c,d) for a,b,c,d in pickle.load(open(D+'verify/uniq.pkl','rb'))}
WH=(1080,2400)
def q(v,p):
    v=sorted(v); pos=p*(len(v)-1); lo=int(pos); hi=min(lo+1,len(v)-1); return v[lo]+(v[hi]-v[lo])*(pos-lo)
R4={};R4p={}
for s in states:
    sid=s['state_id']
    R4[sid]=cff.extract_candidates(forests[sid],WH)
    R4p[sid]=cff.refine(cff.extract_candidates(forests[sid],WH))
U=[s['state_id'] for s in states if uq[s['state_id']][0]]
v=[len(R4p[i]) for i in U]
print('R4p unique: min',min(v),'p25',q(v,.25),'med',q(v,.5),'mean',round(statistics.fmean(v),2),'p75',q(v,.75),'p90',q(v,.9),'max',max(v),'>26',sum(x>26 for x in v),'>52',sum(x>52 for x in v), 'n',sum(v))
flat=[c for i in U for c in R4[i]]
print('center_hits',collections.Counter(c['center_hits'] for c in flat),'no tap',sum(c['tap_point'] is None for c in flat),'chk nested',sum(c['checkable_only_nested'] for c in flat))
# which candidates have no tap point, by state
by=collections.defaultdict(list)
for i in U:
    for c in R4[i]:
        if c['tap_point'] is None: by[i].append(c)
for i,l in by.items():
    print(' no-tap',i,len(l),'of',len(R4[i]), collections.Counter((c['label'][:25],c['center_hits']) for c in l).most_common(6))
# tap point moved
mv=collections.defaultdict(list)
for i in U:
    for c in R4[i]:
        if c['tap_point'] is not None and c['tap_point']!=c['center']: mv[i].append((c['label'][:30],c['center_hits'],c['center'],c['tap_point']))
print('moved tap points: screens',len(mv),'cands',sum(len(x) for x in mv.values()), collections.Counter(k for x in mv.values() for _,k,_,_ in x))
for i,l in list(mv.items())[:40]: print('  moved',i,len(l),l[:3])
# weak labels R4p
fp=[c for i in U for c in R4p[i]]
print('R4p n',len(fp),'src',collections.Counter(c['label_source'] for c in fp))
print('R4p weak screens', sum(any(c['label_source'] in('resource_id','none') for c in R4p[i]) for i in U))
def dup(L):
    ds=dc=tot=0
    for s in L:
        c=collections.Counter(x['label'].strip().lower() for x in s if x['label_source']!='none')
        d=sum(v for v in c.values() if v>1); dc+=d; ds+=bool(d); tot+=len(s)
    return ds/len(L), dc/tot
print('dup R4p',dup([R4p[i] for i in U]))
# BEHAVIOURAL CHECK from crawl clicks: target node status in previous state vs. whether state changed
import hashlib
def sig(s):
    h=hashlib.sha1()
    for e in s['ui_elements']:
        if e['package_name']=='com.android.systemui': continue
        b=e['bbox_pixels']
        h.update(repr((e['class_name'],e['text'],e['content_description'],b['x_min'],b['y_min'],b['x_max'],b['y_max'],e['is_clickable'],e['is_checked'])).encode())
    return h.hexdigest()
res=collections.Counter(); ex=collections.defaultdict(list)
prev=None
for s in states:
    a=s['action']
    if a['type']=='click' and prev is not None and prev['task']==s['task']:
        t=a['target']
        full=cff.extract_candidates(forests[prev['state_id']],WH,drop_ime=False,drop_system_bars=False)
        m=[c for c in full if c['unique_id']==t['unique_id'] and c['window_id']==t['window_id']]
        changed = sig(prev)!=sig(s)
        if not m: res[('notfound',changed)]+=1; ex['notfound'].append(s['state_id'])
        else:
            c=m[0]
            st='ime' if c['window_kind']=='ime' else ('no_tap' if c['tap_point'] is None else ('center_'+str(c['center_hits'])))
            res[(st,changed)]+=1; ex[(st,changed)].append((s['state_id'],c['label'][:30]))
    prev=s
for k,v in sorted(res.items(),key=str): print('click target status / state changed',k,v)
for k in ex:
    if k!='notfound' and k[0] in('no_tap','center_above','center_descendant'): print(k,ex[k])
print('notfound',ex['notfound'])
