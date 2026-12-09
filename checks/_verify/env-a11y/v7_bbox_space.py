"""Verifier: is bbox_pixels in the same pixel space as state.pixels? Compare IME window bounds and an
EditText bbox against edges in the saved screenshot (recorded by the sibling probe)."""
import json, numpy as np
from PIL import Image
P='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe'
S={json.loads(l)['state_id']:json.loads(l) for l in open(P+'/states.jsonl')}
for sid in ['crawl_MarkorCreateNote_05','crawl_SimpleSmsReply_02','crawl_FilesMoveFile_02']:
    s=S[sid]; im=np.asarray(Image.open(P+'/'+s['screenshot']).convert('L')).astype(float)
    ime=[w for w in s['windows'] if w['window_type']==2][0]['bounds']
    rows=im.mean(axis=1); d=np.abs(np.diff(rows))
    top=ime[1]
    # strongest row-to-row change within +-60 px of the reported IME top
    lo,hi=top-60,top+60; k=lo+int(np.argmax(d[lo:hi]))
    print(sid,'image',im.shape,'IME bounds',ime,'strongest horizontal edge near IME top at row',k+1,'(delta %.1f)'%d[k], 'mean |delta| elsewhere %.2f'%d.mean())
# status-bar window bottom = 128 in every state?
import collections
c=collections.Counter(tuple(w['bounds']) for s in S.values() for w in s['windows'] if w['window_type']==3); print('system windows bounds',dict(c))
# max extents of all bboxes
xs=max(e['bbox_pixels']['x_max'] for s in S.values() for e in s['ui_elements']); ys=max(e['bbox_pixels']['y_max'] for s in S.values() for e in s['ui_elements'])
print('max x_max',xs,'max y_max',ys)
