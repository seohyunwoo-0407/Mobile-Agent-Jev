import json
P='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/checks/a11y_probe'
for l in open(P+'/forests.jsonl'):
    r=json.loads(l); ws=r['forest'].get('windows',[])
    apps=[w for w in ws if w.get('window_type')=='TYPE_APPLICATION']
    if len(apps)<2: continue
    apps.sort(key=lambda w:w.get('layer',0))
    low,up=apps[0],apps[-1]
    b=up['bounds_in_screen']; L,T,R,B=b.get('left',0),b.get('top',0),b.get('right',0),b.get('bottom',0)
    tot=cov=covc=0
    for n in low['tree']['nodes']:
        if not n.get('is_visible_to_user'): continue
        if n.get('child_ids') and not n.get('content_description') and not n.get('is_scrollable'): continue
        bb=n.get('bounds_in_screen',{}); cx=(bb.get('left',0)+bb.get('right',0))/2; cy=(bb.get('top',0)+bb.get('bottom',0))/2
        tot+=1
        if L<=cx<=R and T<=cy<=B: cov+=1; covc+=bool(n.get('is_clickable'))
    print(r['state_id'],'upper app window',[L,T,R,B],'layer',up.get('layer'),'| lower-window kept elements',tot,'centre under upper window',cov,'of which clickable',covc)
