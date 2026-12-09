# Independent R1-R4 implementation; compare with stats_full.json per_screen.
import json, collections, statistics, hashlib, sys, pickle
D='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe/'
states=[json.loads(l) for l in open(D+'states.jsonl')]
forests={}
for l in open(D+'forests.jsonl'):
    r=json.loads(l); forests[r['state_id']]=r['forest']
SF=json.load(open(D+'stats_full.json'))
ps={r['state_id']:r for r in SF['per_screen']}
SYS='com.android.systemui'; IME='com.google.android.inputmethod.latin'
W,H=1080,2400
def q(v,p):
    v=sorted(v); pos=p*(len(v)-1); lo=int(pos); hi=min(lo+1,len(v)-1); return v[lo]+(v[hi]-v[lo])*(pos-lo)
def dist(v):
    return 'n=%d min=%s p25=%s med=%s mean=%.2f p75=%s p90=%.1f max=%s | >26 %d (%.1f%%) >52 %d (%.1f%%) >62 %d (%.1f%%)'%(len(v),min(v),q(v,.25),q(v,.5),statistics.fmean(v),q(v,.75),q(v,.9),max(v),sum(x>26 for x in v),100*sum(x>26 for x in v)/len(v),sum(x>52 for x in v),100*sum(x>52 for x in v)/len(v),sum(x>62 for x in v),100*sum(x>62 for x in v)/len(v))
def valid(e):
    if not e['is_visible']: return False
    b=e['bbox_pixels']
    if b and (b['x_min']>=b['x_max'] or b['x_min']>=W or b['x_max']<=0 or b['y_min']>=b['y_max'] or b['y_min']>=H or b['y_max']<=0): return False
    return True
def ui_rule(s,rule,drop=(SYS,IME)):
    out=[]
    for e in s['ui_elements']:
        if e['package_name'] in drop: continue
        if not valid(e): continue
        if rule=='R1' and not e['is_clickable']: continue
        if rule=='R2' and not (e['is_clickable'] or e['is_long_clickable'] or e['is_editable'] or e['is_checkable'] or e['is_scrollable']): continue
        out.append(e)
    return out
def wkind(w):
    t=w.get('window_type')
    if t=='TYPE_INPUT_METHOD': return 'ime'
    nodes=w.get('tree',{}).get('nodes',[])
    pk=next((n['package_name'] for n in nodes if n.get('package_name')),'')
    b=w.get('bounds_in_screen',{})
    if t=='TYPE_SYSTEM' and pk==SYS and (b.get('bottom',0)-b.get('top',0))<=240: return 'sysbar'
    return 'app'
def r4(forest, keep=('app',)):
    out=[]
    for w in forest.get('windows',[]):
        k=wkind(w)
        if k not in keep: continue
        nodes=w.get('tree',{}).get('nodes',[])
        byid={n.get('unique_id',0):n for n in nodes}
        par={}
        for n in nodes:
            for c in n.get('child_ids',[]): par[c]=n.get('unique_id',0)
        def act(n): return bool(n.get('is_visible_to_user') and n.get('is_enabled') and (n.get('is_clickable') or n.get('is_long_clickable') or n.get('is_editable') or n.get('is_checkable')))
        def desc_text(n, stop_at_act):
            parts=[]
            for c in n.get('child_ids',[]):
                ch=byid.get(c)
                if ch is None: continue
                if stop_at_act and act(ch): continue
                if ch.get('is_visible_to_user'):
                    t=ch.get('text') or ch.get('content_description')
                    if t: parts.append(t)
                parts+=desc_text(ch, stop_at_act)
            return parts
        seen=set()
        for n in nodes:
            if not act(n): continue
            b=n.get('bounds_in_screen',{})
            box=(max(b.get('left',0),0),max(b.get('top',0),0),min(b.get('right',0),W),min(b.get('bottom',0),H))
            if box[0]>=box[2] or box[1]>=box[3]: continue
            text=n.get('text',''); cd=n.get('content_description',''); hint=n.get('hint_text','')
            res=n.get('view_id_resource_name','').split('/')[-1].split(':')[-1]
            d=' | '.join(desc_text(n,True)); dn=' | '.join(desc_text(n,False))
            if text: lab,src=text,'text'
            elif cd: lab,src=cd,'cd'
            elif hint: lab,src=hint,'hint'
            elif d: lab,src=d,'desc'
            elif dn: lab,src=dn,'desc_nested'
            elif n.get('tooltip_text'): lab,src=n['tooltip_text'],'tooltip'
            elif res: lab,src=res,'res'
            else: lab,src='','none'
            key=(box,lab,bool(n.get('is_clickable')),bool(n.get('is_long_clickable')),bool(n.get('is_editable')),bool(n.get('is_checkable')))
            if key in seen: continue
            seen.add(key)
            in_ui=bool(not n.get('child_ids') or cd or n.get('is_scrollable'))
            out.append(dict(box=box,label=' '.join(lab.split()),src=src,text=text,cd=cd,cls=n.get('class_name','').split('.')[-1],click=bool(n.get('is_clickable')),in_ui=in_ui,uid=n.get('unique_id',0),wid=w.get('id',0),kind=k,pkg=n.get('package_name',''),node=n))
    return out
def sig(s):
    h=hashlib.sha1()
    for e in s['ui_elements']:
        if e['package_name']==SYS: continue
        b=e['bbox_pixels']
        h.update(repr((e['class_name'],e['text'],e['content_description'],b['x_min'],b['y_min'],b['x_max'],b['y_max'],e['is_clickable'],e['is_checked'])).encode())
    return h.hexdigest()
seen=set(); 
for s in states:
    g=sig(s); s['unique']=g not in seen; seen.add(g)
    f=forests[s['state_id']]
    s['R1']=ui_rule(s,'R1'); s['R2']=ui_rule(s,'R2'); s['R3']=ui_rule(s,'R3')
    s['R4']=r4(f); s['R4all']=r4(f,('app','ime','sysbar')); s['R4ime']=r4(f,('app','ime'))
    s['ime']=any(wkind(w)=='ime' for w in f.get('windows',[]))
    s['fg']=(s.get('foreground_activity') or '').split('/')[0]
U=[s for s in states if s['unique']]
print('unique',len(U), 'in target', sum(s['fg']==s['target_pkg'] for s in U))
mism=collections.Counter()
for s in states:
    p=ps[s['state_id']]
    for r in ('R1','R2','R3','R4'):
        if len(s[r])!=p[r]: mism[r]+=1; print('MISMATCH',s['state_id'],r,len(s[r]),p[r])
    if len(s['R4all'])!=p['R4_all_windows']: mism['R4all']+=1
    if s['unique']!=p['unique']: mism['unique']+=1
print('mismatches vs report per_screen', dict(mism))
for r in ('R1','R2','R3','R4'):
    print(r,'unique',dist([len(s[r]) for s in U]))
print('R4 all states',dist([len(s['R4']) for s in states]))
print('R4 with ime, unique',dist([len(s['R4ime']) for s in U]))
print('R4 all windows, unique',dist([len(s['R4all']) for s in U]))
for r in ('R1','R3'):
    v=[len([e for e in s['ui_elements'] if valid(e) and (r=='R3' or e['is_clickable'])]) for s in U]
    print(r,'all windows',dist(v))
print('zero cand unique: R1',sum(len(s['R1'])==0 for s in U),'R4',sum(len(s['R4'])==0 for s in U), 'R1==0 & R4>0', sum(len(s['R1'])==0 and len(s['R4'])>0 for s in U))
print('R4 zero ids', [s['state_id'] for s in U if not s['R4']])
print('sysbar actionable', sum(len(s['R4all'])-len(s['R4ime']) for s in states))
# labels
flat=[c for s in U for c in s['R4']]
n=len(flat)
print('R4 cands',n,'no text no cd',sum(not c['text'] and not c['cd'] for c in flat), 'src',collections.Counter(c['src'] for c in flat))
print('unlabeled by class', collections.Counter(c['cls'] for c in flat if c['src']=='none'))
print('no text/cd by class', collections.Counter(c['cls'] for c in flat if not c['text'] and not c['cd']).most_common())
print('res-only labels', collections.Counter(c['label'] for c in flat if c['src']=='res').most_common(8))
print('weak screens', sum(any(c['src'] in('res','none') for c in s['R4']) for s in U))
def ulab(e):
    return e['text'] or e['content_description'] or e['hint_text'] or (e['resource_name'] or '').split('/')[-1].split(':')[-1]
for r in ('R1','R2','R3'):
    fl=[e for s in U for e in s[r]]
    print(r,'n',len(fl),'no text/cd %.3f'%(sum(not e['text'] and not e['content_description'] for e in fl)/len(fl)),'unlabeled %.3f'%(sum(not ulab(e) for e in fl)/len(fl)))
# duplicates
def dup(scr, labf, unl):
    ds=dc=tot=0
    for s in scr:
        c=collections.Counter(labf(x).strip().lower() for x in s if not unl(x))
        d=sum(v for v in c.values() if v>1); dc+=d; ds+=bool(d); tot+=len(s)
    return ds/len(scr), dc/tot
print('dup R4', dup([s['R4'] for s in U], lambda c:c['label'], lambda c:c['src']=='none'))
for r in ('R1','R2','R3'):
    print('dup',r, dup([s[r] for s in U], lambda e:' '.join(ulab(e).split()), lambda e: not ulab(e)))
print('dup R4 all states', dup([s['R4'] for s in states], lambda c:c['label'], lambda c:c['src']=='none'))
# keyboard
K=[s for s in U if s['ime']]
print('kb unique',len(K),'kb states',sum(s['ime'] for s in states))
add=[len(s['R4ime'])-len(s['R4']) for s in K]
print('kb adds', sorted(add), 'with', sorted(len(s['R4ime']) for s in K), 'without', sorted(len(s['R4']) for s in K))
print('max ime id', max(K,key=lambda s:len(s['R4ime']))['state_id'])
# absent from ui_elements
cl=[c for c in flat if c['click']]
print('clickable',len(cl),'absent',sum(not c['in_ui'] for c in cl), 'screens with', sum(any(c['click'] and not c['in_ui'] for c in s['R4']) for s in U))
# recorded ui == filter
ok=0
for s in states:
    rec=[(e['text'],e['content_description'],e['class_name'],e['bbox_pixels']['x_min'],e['bbox_pixels']['y_min'],e['bbox_pixels']['x_max'],e['bbox_pixels']['y_max'],bool(e['is_clickable'])) for e in s['ui_elements']]
    mine=[]
    for w in forests[s['state_id']].get('windows',[]):
        for nn in w.get('tree',{}).get('nodes',[]):
            if (not nn.get('child_ids') or nn.get('content_description') or nn.get('is_scrollable')) and nn.get('is_visible_to_user'):
                b=nn.get('bounds_in_screen',{})
                mine.append((nn.get('text') or None, nn.get('content_description') or None, nn.get('class_name') or None, b.get('left',0),b.get('top',0),b.get('right',0),b.get('bottom',0),bool(nn.get('is_clickable'))))
    ok+= rec==mine
print('ui==filter',ok)
# >26 screens
for s in U:
    if len(s['R4'])>26: print('  >26',s['state_id'],s['fg'],len(s['R4']))
# per app
g=collections.defaultdict(list)
for s in U: g[s['fg']].append(s)
for k,v in sorted(g.items()):
    fl=[c for s in v for c in s['R4']]
    print('  app',k,len(v),'med',q([len(s['R4']) for s in v],.5),'max',max(len(s['R4']) for s in v),'res %.2f none %.2f'%((sum(c['src']=='res' for c in fl)/max(len(fl),1)),(sum(c['src']=='none' for c in fl)/max(len(fl),1))))
pickle.dump([(s['state_id'],s['unique'],s['ime'],s['fg']) for s in states], open(D+'verify/uniq.pkl','wb'))
