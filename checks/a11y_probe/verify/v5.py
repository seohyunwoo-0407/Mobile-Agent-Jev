import json, collections, sys, pickle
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
U=[s for s in states if uq[s['state_id']][0]]
tot=nc=0; same=cont=n=0
for s in U:
    f=forests[s['state_id']]
    for w in f.get('windows',[]):
        if w.get('window_type')!='TYPE_APPLICATION': continue
        nodes=w.get('tree',{}).get('nodes',[]); byid={x.get('unique_id',0):x for x in nodes}
        for x in nodes:
            if not(x.get('is_visible_to_user') and x.get('is_enabled') and x.get('is_clickable')): continue
            b=x.get('bounds_in_screen',{})
            if max(b.get('left',0),0)>=min(b.get('right',0),1080) or max(b.get('top',0),0)>=min(b.get('bottom',0),2400): continue
            if not x.get('child_ids') or x.get('content_description') or x.get('is_scrollable'): continue
            st=list(x.get('child_ids',[])); seen=set()
            while st:
                i=st.pop()
                if i in seen or i not in byid: continue
                seen.add(i); d=byid[i]; st+=d.get('child_ids',[])
                if d.get('is_visible_to_user') and (d.get('text') or d.get('content_description')):
                    tot+=1; nc+= not d.get('is_clickable')
    c=cff.extract_candidates(f,WH); n+=len(c)
    bx=collections.Counter(tuple(x['bbox']) for x in c); same+=sum(v for v in bx.values() if v>1)
    B=[tuple(x['bbox']) for x in c]
    cont+=sum(1 for i,a in enumerate(B) if any(a!=b and a[0]<=b[0] and a[1]<=b[1] and a[2]>=b[2] and a[3]>=b[3] for j,b in enumerate(B) if i!=j))
print('labelled descendants of absent clickable',tot,'non-clickable',nc,round(nc/tot,4))
print('same box',same,round(same/n,4),'containing another',cont,round(cont/n,4))
for sid in ('crawl_TasksDueOnDate_02','crawl_SimpleDrawProCreateDrawing_02','crawl_MarkorEditNote_02','crawl_AudioRecorderRecordAudio_02','crawl_VlcCreatePlaylist_04','crawl_BrowserMultiply_09'):
    info={}; c=cff.extract_candidates(forests[sid],WH,info=info)
    print('==',sid,len(c),'R4p',len(cff.refine(cff.extract_candidates(forests[sid],WH))),[(w['kind'],w['n_nodes'],w['bounds']) for w in info['windows']])
    for i,x in enumerate(c[:40]): print('   ',cff.format_candidate(x,cff.tag_for(i)))
