import json, os, sys, collections
UP='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5'
sys.dont_write_bytecode=True; sys.path.insert(0,UP)
from google.protobuf import json_format
from android_env.proto.a11y import android_accessibility_forest_pb2 as fpb
from android_env.proto.a11y import android_accessibility_window_info_pb2 as wpb
from android_world.env import representation_utils as ru
from android_world.agents import m3a_utils
print('window enum:', {v.name:v.number for v in wpb.AndroidAccessibilityWindowInfo.DESCRIPTOR.enum_types_by_name['WindowType'].values})
print('node fields:', [f.name for f in fpb.AndroidAccessibilityForest.DESCRIPTOR.fields])
P='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe'
states={json.loads(l)['state_id']:json.loads(l) for l in open(P+'/states.jsonl')}
ime=[]; pk=collections.Counter(); edit_focus=0; n_edit_states=0
for l in open(P+'/forests.jsonl'):
    r=json.loads(l); forest=json_format.ParseDict(r['forest'], fpb.AndroidAccessibilityForest())
    st=states[r['state_id']]
    for w in forest.windows:
        nodes=list(w.tree.nodes)
        pkg=next((x.package_name for x in nodes if x.package_name),'')
        pk[(w.window_type,pkg if pkg in('com.android.systemui',) or w.window_type!=1 else 'app')]+=1
        if w.window_type==2:
            kept=[x for x in nodes if (not x.child_ids or x.content_description or x.is_scrollable) and x.is_visible_to_user]
            ime.append((r['state_id'],pkg,len(nodes),len(kept),sum(1 for x in kept if x.is_clickable),
                        [w.bounds_in_screen.left,w.bounds_in_screen.top,w.bounds_in_screen.right,w.bounds_in_screen.bottom]))
print('windows by (type,pkg):',dict(pk))
for x in ime: print(x)
