import json, collections, sys, pickle, time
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
# no system window states
print('no TYPE_SYSTEM window:', [(s['state_id'],(s['foreground_activity'] or '').split('/')[0]) for s in states if not any(w.get('window_type')=='TYPE_SYSTEM' for w in forests[s['state_id']].get('windows',[]))])
# dedup removed
tot=0
for s in states:
    info={}; cff.extract_candidates(forests[s['state_id']],WH,drop_ime=False,drop_system_bars=False,info=info); tot+=info['n_exact_duplicates_removed']
print('exact dups removed all states', tot)
# double-drop bug: row dropped for no tap point because of a checkable-only child that is itself dropped
bug=[]
for s in states:
    c=cff.extract_candidates(forests[s['state_id']],WH)
    kept={(x['window_id'],x['unique_id']) for x in cff.refine(cff.extract_candidates(forests[s['state_id']],WH))}
    for x in c:
        if x['checkable_only_nested'] and (x['window_id'],x['actionable_ancestor']) not in kept:
            bug.append((s['state_id'],uq[s['state_id']][0],x['label'],x['bbox']))
print('checkable-only child dropped AND its row dropped:',bug)
# timing
t=time.time()
for s in states: cff.refine(cff.extract_candidates(forests[s['state_id']],WH))
dt=(time.time()-t)/len(states)
ts=[]
for s in states:
    t=time.time(); cff.refine(cff.extract_candidates(forests[s['state_id']],WH)); ts.append(time.time()-t)
print('extract+refine per state: mean %.1f ms, max %.1f ms'%(1000*dt,1000*max(ts)))
# live proto round trip
try:
    from google.protobuf import json_format
    from android_env.proto.a11y import android_accessibility_forest_pb2 as fpb
    bad=0; n=0; tconv=[]
    for s in states[::5]:
        f=forests[s['state_id']]
        p=json_format.ParseDict(f, fpb.AndroidAccessibilityForest())
        t=time.time(); a=cff.extract_candidates(p,WH); tconv.append(time.time()-t)
        b=cff.extract_candidates(f,WH)
        n+=1; bad+= [(x['bbox'],x['label'],x['unique_id']) for x in a]!=[(x['bbox'],x['label'],x['unique_id']) for x in b]
    print('proto round trip: states',n,'different',bad,'mean ms incl MessageToDict %.1f'%(1000*sum(tconv)/len(tconv)))
except Exception as e:
    print('proto test failed',repr(e))
sj=json.load(open(D+'stats.json')); print('stats.json keys',list(sj.keys())[:12], sj.get('n_states'), sj.get('n_unique_screens'))
