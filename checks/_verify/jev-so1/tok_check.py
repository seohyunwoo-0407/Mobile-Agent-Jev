import os, sys, string, itertools
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"
J="/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev"
sys.path.insert(0, J+"/third_party/open-alternative-jev")
sys.dont_write_bytecode=True
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained("mPLUG/GUI-Owl-1.5-8B-Instruct")
print("tokenizer class", type(tok).__name__, "pad", tok.pad_token_id, "eos", tok.eos_token_id, "padding_side", tok.padding_side)
enc=lambda s: tok.encode(s, add_special_tokens=False)
up=[enc(c) for c in string.ascii_uppercase]
print("A-Z ids", up)
print("A-Z single", all(len(x)==1 for x in up), "distinct", len({x[0] for x in up})==26)
lo=[enc(c) for c in string.ascii_lowercase]; print("a-z single", all(len(x)==1 for x in lo), [x[0] for x in lo][:5])
dg=[enc(c) for c in string.digits]; print("0-9 single", all(len(x)==1 for x in dg), [x for x in dg])
print("two-digit not single:", sum(len(enc(str(i)))!=1 for i in range(10,100)), "of 90")
two=["".join(p) for p in itertools.product(string.ascii_uppercase, repeat=2)]
print("two-letter upper single:", sum(len(enc(t))==1 for t in two), "of", len(two))
sp=[enc(" "+c) for c in string.ascii_uppercase]; print("space variants single", all(len(x)==1 for x in sp), [x[0] for x in sp][:3])
allids=[x[0] for x in up+lo+dg]; print("62 labels distinct:", len(set(allids)))
for kw in ({}, {"enable_thinking":False}, {"enable_thinking":True}):
    ids=tok.apply_chat_template([{"role":"user","content":"hello"}], tokenize=True, add_generation_prompt=True, return_dict=False, **kw)
    print(kw, repr(tok.decode(ids)))
from so1 import PromptBuilder, Choice
import so1; print("so1 file", so1.__file__)
pb=PromptBuilder(tok)
p=pb.packed("STATE TEXT",[Choice("Which action?",["click","type","back"]),Choice("Which element?",["Save (Button)","Cancel (Button)"])])
print(repr(tok.decode(p.ids))); print("positions",p.positions,[repr(tok.decode([p.ids[i]])) for i in p.positions], "len", len(p.ids))
print("sep ids", pb._separator, "label_ids(26)", pb.label_ids(26))
s=pb.separate("STATE TEXT",[Choice("Which action?",["click","type","back"])])[0]
print("first turn == separate:", s.ids==p.ids[:p.positions[0]+1])
# trunk-prefix property: does tokenising prefix text separately equal prefix of whole tokenisation?
a="Action 3: click \"Save\" (Button)\n"; b="Observation: the form is open"
print("concat tokenisation equal:", enc(a)+enc(b)==enc(a+b))
a2="Action 3: click \"Save\" (Button)"; b2="\nObservation"
print("concat tokenisation equal (newline at start of 2nd):", enc(a2)+enc(b2)==enc(a2+b2))
a3="Next: tap Save."; b3="\n\nCandidates:"
print("concat tokenisation equal (.\\n\\n):", enc(a3)+enc(b3)==enc(a3+b3), enc(a3+b3)[-4:], enc(a3)[-2:], enc(b3)[:2])
try:
    Choice("q",[str(i) for i in range(27)])
except ValueError as e: print("27 options ->", e)
