"""Verifier check: run UPSTREAM forest_to_ui_elements on the real forests recorded by the
sibling a11y_probe (read-only input) and test the report's claims about what is kept/dropped."""
import json, os, sys, collections
UP='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5'
sys.dont_write_bytecode=True
sys.path.insert(0,UP)
import android_world
assert os.path.realpath(android_world.__file__).startswith(os.path.realpath(UP)+os.sep)
from google.protobuf import json_format
from android_env.proto.a11y import android_accessibility_forest_pb2 as fpb
from android_world.env import representation_utils as ru
from android_world.agents import m3a_utils
P='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe'
states={}
for l in open(P+'/states.jsonl'):
    r=json.loads(l); states[r['state_id']]=r
W,H=1080,2400
tot=collections.Counter(); per_app=collections.defaultdict(collections.Counter)
wtypes=collections.Counter(); sizes=collections.Counter(); pix=collections.Counter(); orient=collections.Counter()
mismatch=0; n=0
screens_with_drop=0; valid_counts=[]; valid_app_counts=[]; clickable_ui_counts=[]; forest_click_counts=[]
oob=0; ime_states=0; ime_elems=[]; sysui_elems=[]
examples=[]
leaf_under_dropped=collections.Counter()
for l in open(P+'/forests.jsonl'):
    r=json.loads(l); sid=r['state_id']; st=states[sid]
    if r['forest'] is None: tot['forest_none']+=1; continue
    forest=json_format.ParseDict(r['forest'], fpb.AndroidAccessibilityForest())
    ui=ru.forest_to_ui_elements(forest, exclude_invisible_elements=True)
    n+=1
    # 1. recorded ui_elements == recomputed (sanity: recorded forest is what produced ui_elements)
    if len(ui)!=st['n_ui_elements']: mismatch+=1
    sizes[tuple(st['logical_screen_size'])]+=1; pix[tuple(st['pixels_shape'])]+=1; orient[st['orientation']]+=1
    has_ime=False; drop_here=0; fc=0
    for w in forest.windows:
        wt=fpb.AndroidAccessibilityWindowInfo.WindowType.Name(w.window_type) if hasattr(fpb,'AndroidAccessibilityWindowInfo') else str(w.window_type)
        wtypes[wt]+=1
        nodes=list(w.tree.nodes)
        pkg=next((x.package_name for x in nodes if x.package_name),'')
        by={x.unique_id:x for x in nodes}
        kept_n=0
        for x in nodes:
            kept=(not x.child_ids or bool(x.content_description) or x.is_scrollable) and x.is_visible_to_user
            if kept: kept_n+=1
        if 'INPUT_METHOD' in wt: has_ime=True; ime_elems.append(kept_n)
        if pkg=='com.android.systemui': sysui_elems.append(kept_n)
        if 'INPUT_METHOD' in wt or pkg=='com.android.systemui': continue
        for x in nodes:
            if not x.is_visible_to_user: continue
            if x.is_clickable:
                fc+=1
                tot['vis_clickable']+=1; per_app[st['app']]['vis_clickable']+=1
                kept=(not x.child_ids or bool(x.content_description) or x.is_scrollable)
                if not kept:
                    tot['dropped']+=1; per_app[st['app']]['dropped']+=1; drop_here+=1
                    # descendants
                    stack=list(x.child_ids); desc=[]
                    while stack:
                        c=by.get(stack.pop())
                        if c is None: continue
                        desc.append(c); stack.extend(c.child_ids)
                    txt=[d for d in desc if (d.text or d.content_description) and d.is_visible_to_user]
                    if txt: tot['dropped_with_desc_text']+=1
                    for d in desc:
                        if not d.child_ids and d.is_visible_to_user:
                            leaf_under_dropped['leaf']+=1
                            if d.is_clickable: leaf_under_dropped['leaf_clickable']+=1
                            if d.text or d.content_description: leaf_under_dropped['leaf_with_label']+=1
                    if len(examples)<8:
                        examples.append((sid,x.class_name,[d.text or d.content_description for d in txt][:3]))
                else:
                    tot['kept']+=1
                    if not x.child_ids: tot['kept_leaf']+=1
                    elif x.content_description: tot['kept_nonleaf_cd']+=1
                    else: tot['kept_nonleaf_scrollable']+=1
    forest_click_counts.append(fc)
    if drop_here: screens_with_drop+=1
    if has_ime: ime_states+=1
    v=[e for e in ui if m3a_utils.validate_ui_element(e,(W,H))]
    valid_counts.append(len(v))
    va=[e for e in v if e.package_name!='com.android.systemui']
    valid_app_counts.append(len(va))
    clickable_ui_counts.append(sum(1 for e in va if e.is_clickable))
    for e in ui:
        b=e.bbox_pixels
        if b.x_min<0 or b.y_min<0 or b.x_max>W or b.y_max>H: oob+=1
        tot['ui_total']+=1
def q(a):
    a=sorted(a); m=len(a)
    return dict(n=m,min=a[0],median=a[m//2],p90=a[int(.9*(m-1))],max=a[-1],gt26=sum(1 for z in a if z>26)) if a else {}
print('states analysed',n,'recomputed-vs-recorded ui count mismatches',mismatch)
print('logical sizes',dict(sizes),'pixels',dict(pix),'orientation',dict(orient))
print('window types (count of windows)',dict(wtypes))
print('states with IME window',ime_states,'kept elems per IME window',q(ime_elems))
print('kept elems per systemui window',q(sysui_elems))
print('visible clickable nodes in app (non-sysui, non-IME) windows:',dict(tot))
print('share dropped: %.3f'%(tot['dropped']/max(1,tot['vis_clickable'])),' screens with >=1 dropped: %d/%d'%(screens_with_drop,n))
print('leaves under dropped clickable containers:',dict(leaf_under_dropped))
print('per app dropped/vis_clickable:',{k:(v['dropped'],v['vis_clickable']) for k,v in sorted(per_app.items())})
print('examples of dropped:',examples)
print('ui_elements passing validate_ui_element (all windows):',q(valid_counts))
print('  ... excluding systemui package:',q(valid_app_counts))
print('  ... of those is_clickable:',q(clickable_ui_counts))
print('forest visible clickable per state (app windows):',q(forest_click_counts))
print('ui elements with bbox partly outside 1080x2400:',oob,'of',tot['ui_total'])
