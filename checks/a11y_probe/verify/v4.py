import json, collections, statistics, sys, pickle
sys.dont_write_bytecode=True
D='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe/'
sys.path.insert(0,D)
import candidates_from_forest as cff
states=[json.loads(l) for l in open(D+'states.jsonl')]
forests={}
for l in open(D+'forests.jsonl'):
    r=json.loads(l); forests[r['state_id']]=r['forest']
uq={a:(b,c,d) for a,b,c,d in pickle.load(open(D+'verify/uniq.pkl','rb'))}
WH=(1080,2400); SYS='com.android.systemui'; IME='com.google.android.inputmethod.latin'
def q(v,p):
    v=sorted(v); pos=p*(len(v)-1); lo=int(pos); hi=min(lo+1,len(v)-1); return v[lo]+(v[hi]-v[lo])*(pos-lo)
U=[s for s in states if uq[s['state_id']][0]]
# (a) layers in keyboard states and geometric occlusion ignoring layer
print('--- layers in keyboard states')
geo=0; n_k=0
for s in states:
    f=forests[s['state_id']]
    ws=f.get('windows',[])
    if any(w.get('window_type')=='TYPE_INPUT_METHOD' for w in ws):
        n_k+=1
        lay=[(w.get('window_type')[5:9],w.get('layer',0),[w['bounds_in_screen'].get(k,0) for k in('left','top','right','bottom')]) for w in ws]
        ime=[w for w in ws if w.get('window_type')=='TYPE_INPUT_METHOD'][0]
        b=ime['bounds_in_screen']
        c=cff.extract_candidates(f,WH)
        under=[x for x in c if b.get('left',0)<=x['center'][0]<b['right'] and b['top']<=x['center'][1]<b['bottom']]
        inter=[x for x in c if x['bbox'][3]>b['top']]
        geo+=len(under)
        print(s['state_id'],lay,'cands',len(c),'centre under ime',len(under),'box intersecting ime',len(inter),[ (x['label'][:20],x['bbox']) for x in inter][:3])
print('keyboard states',n_k,'centres under ime (geometric)',geo)
# (f) states with >1 app window
print('--- multi app-window states')
for s in states:
    ws=forests[s['state_id']].get('windows',[])
    aw=[w for w in ws if w.get('window_type')=='TYPE_APPLICATION']
    if len(aw)!=1:
        print(s['state_id'],len(aw),[(w.get('layer',0),[w['bounds_in_screen'].get(k,0) for k in('left','top','right','bottom')],len(w.get('tree',{}).get('nodes',[]))) for w in aw], 'nwin',len(ws))
# popups: single app window not full screen
pop=[s['state_id'] for s in states if any(w.get('window_type')=='TYPE_APPLICATION' and [w['bounds_in_screen'].get(k,0) for k in('left','top','right','bottom')]!=[0,0,1080,2400] for w in forests[s['state_id']].get('windows',[]))]
print('states with a non-fullscreen app window',len(pop))
# (b) text_selection_start as focus hint
ed=collections.Counter()
print('--- editable nodes & selection')
ed=collections.Counter()
for s in states:
    f=forests[s['state_id']]; ime=any(w.get('window_type')=='TYPE_INPUT_METHOD' for w in f.get('windows',[]))
    for w in f.get('windows',[]):
        for n in w.get('tree',{}).get('nodes',[]):
            if n.get('is_editable'):
                ed[(ime, n.get('text_selection_start',0), bool(n.get('is_visible_to_user')))]+=1
            elif int(n.get('text_selection_start',0))!=-1: ed[('noneditable sel!=-1','any')]+=1
for k,v in sorted(ed.items(),key=str): print(' ',k,v)
kb_states=[s for s in states if any(w.get('window_type')=='TYPE_INPUT_METHOD' for w in forests[s['state_id']].get('windows',[]))]
hit=0
for s in kb_states:
    eds=[n for w in forests[s['state_id']]['windows'] for n in w.get('tree',{}).get('nodes',[]) if n.get('is_editable') and n.get('is_visible_to_user')]
    sel=[n for n in eds if int(n.get('text_selection_start',0))>=0]
    print('  kb',s['state_id'],'visible editable',len(eds),'with sel>=0',len(sel))
# (c) 88.6
# (e) outside target after step0
print('outside target after step 0', sum(1 for s in states if s['step']>0 and (s['foreground_activity'] or '').split('/')[0]!=s['target_pkg']))
# R3 no_sysbar with ime
def valid(e):
    b=e['bbox_pixels']
    return e['is_visible'] and not (b['x_min']>=b['x_max'] or b['x_min']>=1080 or b['x_max']<=0 or b['y_min']>=b['y_max'] or b['y_min']>=2400 or b['y_max']<=0)
v=[sum(valid(e) and e['package_name']!=SYS for e in s['ui_elements']) for s in U]; print('R3 no_sysbar with ime mean',round(statistics.fmean(v),2))
K=[s for s in U if uq[s['state_id']][1]]
for r in ('R1','R3'):
    w=[sum(valid(e) and e['package_name']!=SYS and (r=='R3' or e['is_clickable']) for e in s['ui_elements']) for s in K]
    wo=[sum(valid(e) and e['package_name'] not in (SYS,IME) and (r=='R3' or e['is_clickable']) for e in s['ui_elements']) for s in K]
    print(r,'kb with med',q(w,.5),'without med',q(wo,.5),'add med',q([a-b for a,b in zip(w,wo)],.5),'>52',sum(x>52 for x in w),'>62',sum(x>62 for x in w))
# (g) sibling-text repair potential for weak labels
print('--- weak labels with text nodes geometrically inside the box (not descendants)')
tot=rep=0; ex=collections.Counter(); scr=set()
for s in U:
    f=forests[s['state_id']]
    cands=cff.extract_candidates(f,WH)
    for w in f.get('windows',[]):
        nodes=w.get('tree',{}).get('nodes',[])
        for c in cands:
            if c['window_id']!=w.get('id',0) or c['label_source'] not in('resource_id','none'): continue
            tot+=1
            l,t,r,b=c['bbox']
            inside=[n for n in nodes if n.get('is_visible_to_user') and (n.get('text') or n.get('content_description')) and n.get('unique_id',0)!=c['unique_id'] and (lambda bb: bb.get('left',0)>=l and bb.get('top',0)>=t and bb.get('right',0)<=r and bb.get('bottom',0)<=b)(n.get('bounds_in_screen',{})) and not any(n.get(k) for k in('is_clickable',))]
            if inside:
                rep+=1; ex[(uq[s['state_id']][2].split('.')[-1],c['label'])]+=1; scr.add(s['state_id'])
print('weak',tot,'with non-clickable text nodes inside box',rep,'screens',len(scr)); print(ex.most_common(20))
# timing.json
tj=json.load(open(D+'timing.json'))
print('env create',tj.get('env_create_seconds'))
for k,r in tj['screens'].items():
    print(' ',k,{kk:round(statistics.median(vv),3) for kk,vv in r.items() if isinstance(vv,list) and vv and isinstance(vv[0],float)})
