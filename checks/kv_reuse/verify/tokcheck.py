import json, os, sys
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"; os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.dont_write_bytecode=True
from transformers import AutoTokenizer
tk=AutoTokenizer.from_pretrained("mPLUG/GUI-Owl-1.5-8B-Instruct")
tok=lambda s: tk.encode(s, add_special_tokens=False)
d=json.load(open('../result_bf16.json'))
n=0; seg_ne=0; ex=[]
for ep in d['T5']['episodes']:
    for st in ep['steps']:
        u=st['update_text']
        if len(u)>=300: continue   # truncated in the saved file
        for act in ('\nAction 3: click "OK" (Button)\n', '\nAction 3: swipe up\n'):
            n+=1
            a=tok(u)+tok(act); b=tok(u+act)
            if a!=b:
                seg_ne+=1
                if len(ex)<3:
                    i=next(j for j,(x,y) in enumerate(zip(a,b)) if x!=y)
                    ex.append((repr(u[-25:]), [tk.decode([t]) for t in a[i-1:i+2]], [tk.decode([t]) for t in b[i-1:i+2]]))
print('update+action boundary: cases', n, 'segmentwise != whole-string', seg_ne, ex)
# generic boundaries the trunk will meet
for a,b in [("Status: in_progress","\nAction 1: back\n"),("Status: in_progress\n","Action 1: back\n"),("Action 1: back\n","Update 2:\nObservation: x"),
            ("Action 1: click \"OK\" (Button)\n","Update 2:\n"),("Action 1: swipe up\n","### Candidates ###\nA. back\n"),("...save.\n","\n### Candidates ###\n"),
            ("Status: done.","\nAction"),("Argument: none  ","\nStatus"),("text\n","\n### Instruction ###\n")]:
    print(repr(a[-14:]), '+', repr(b[:14]), 'segmentwise==whole:', tok(a)+tok(b)==tok(a+b))
