import os, sys, json, string, re
sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"; os.environ["CUDA_VISIBLE_DEVICES"]=""
J="/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev"
import transformers.models.qwen3_vl as pkg
pkg.__path__=[J+"/qwen3_vl"]
from transformers import AutoProcessor
MODEL="mPLUG/GUI-Owl-1.5-8B-Instruct"
proc=AutoProcessor.from_pretrained(MODEL)
tok=proc.tokenizer
print("proc module file", sys.modules[type(proc).__module__].__file__)
print("modeling imported:", "transformers.models.qwen3_vl.modeling_qwen3_vl" in sys.modules)
def enc(s): return tok.encode(s, add_special_tokens=False)
UP=string.ascii_uppercase; LO=string.ascii_lowercase; DG=string.digits
V=tok.get_vocab()
print("len tok", len(tok), "vocab", len(V))

# --- 1 chat template, independent path: tokenize=True via processor with a REAL image
from PIL import Image
img=Image.new("RGB",(280,280),(120,30,200))
conv=[{"role":"system","content":[{"type":"text","text":"SYS text."}]},
      {"role":"user","content":[{"type":"text","text":"Task: x\nAction 1: back\n"},{"type":"image","image":img},{"type":"text","text":"Pick one.\nA. click\nB. back"}]}]
out=proc.apply_chat_template(conv,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt")
ids=out["input_ids"][0].tolist()
print("1. real-image path: n ids",len(ids),"tail5",ids[-5:],tok.convert_ids_to_tokens(ids[-5:]))
print("   n image_pad",ids.count(151655), "head",tok.convert_ids_to_tokens(ids[:4]))
txt=tok.apply_chat_template([{"role":"user","content":"hi"}],tokenize=False,add_generation_prompt=True)
print("   user only:",repr(txt))
txt2=tok.apply_chat_template([{"role":"user","content":"hi"},{"role":"assistant","content":"A"}],tokenize=False,add_generation_prompt=False)
print("   with assistant A:",repr(txt2), enc(txt2)[-6:], tok.convert_ids_to_tokens(enc(txt2)[-6:]))
print("   tok.chat_template == proc.chat_template:", tok.chat_template==proc.chat_template, "| has 'system' default?", "You are a helpful" in (proc.chat_template or ""), "| think in template:", "think" in (proc.chat_template or ""))
print("   template text:\n", proc.chat_template)

# --- 2 A-Z
fullp=tok.apply_chat_template([{"role":"system","content":"S"},{"role":"user","content":"Q?\nA. x\nB. y"}],tokenize=False,add_generation_prompt=True)
pid=enc(fullp)
ok=True
for L in UP:
    e=enc(L); f=enc(fullp+L)
    if not(len(e)==1 and f[:len(pid)]==pid and f[len(pid):]==e and V.get(L)==e[0]): ok=False; print("FAIL",L,e,f[len(pid):])
print("2. A-Z single + same in ctx + vocab key match:",ok,[enc(L)[0] for L in UP]==list(range(32,58)))
print("   a-z ids 64..89:",[enc(c) for c in LO]==[[i] for i in range(64,90)]," 0-9 ids 15..24:",[enc(c) for c in DG]==[[i] for i in range(15,25)])
sp=[enc(" "+L) for L in UP]
print("   space ids:",[x[0] for x in sp], all(len(x)==1 for x in sp))
claimed=[362, 425, 356, 422, 468, 434, 479, 472, 358, 619, 730, 444, 386, 451, 506, 393, 1207, 431, 328, 350, 547, 647, 467, 1599, 809, 1863]
print("   space ids == claimed:",[x[0] for x in sp]==claimed)
for pre,name in [("(","("),("[","["),('"','dq'),("'","sq"),("\t","tab")]:
    m=[L for L in UP if len(enc(pre+L))==1]
    print(f"   {name}+L merged single-token for {len(m)}/26; A ->",enc(pre+"A"))
for suf in [".",")",":",",","\n"]:
    print("   A"+repr(suf),enc("A"+suf), "first is bare for", sum(enc(L+suf)[0]==enc(L)[0] for L in UP))
print("   fullwidth single:",sum(len(enc(chr(0xFF21+i)))==1 for i in range(26)), enc("Ａ"))
print("   prompt+'\\nA' tail:",enc(fullp+"\nA")[-3:], "prompt tail", pid[-2:])
# raw-vocab aliases for A (not using decode): any vocab key that equals 'A' after stripping Ġ/Ċ/ĉ etc
ali=[(k,v) for k,v in V.items() if k.replace("Ġ","").replace("Ċ","").replace("ĉ","")=="A"]
print("   raw vocab keys reducing to 'A':",ali)

# --- 3 numbers
md=[k for k in V if len(k)>=2 and k.replace("Ġ","").isdigit() and k.isascii()==False or (len(k)>=2 and k.isdigit())]
print("3. vocab keys that are multi-digit (raw, incl Ġ-prefixed):",len(md),md[:20])
md2=[k for k in V if re.fullmatch(r"[Ġ ]?[0-9]{2,}",k)]
print("   regex multi-digit keys:",len(md2),md2[:10])
anyd=[k for k in V if re.search(r"[0-9]",k) and len(k)>1 and not k.startswith("<|")]
print("   vocab keys containing an ASCII digit and len>1:",len(anyd),anyd[:30])
print("   two-digit single count:",sum(len(enc(str(i)))==1 for i in range(10,100)))
print("   letter+digit single:",sum(len(enc(a+d))==1 for a in UP for d in DG), "lower+digit", sum(len(enc(a+d))==1 for a in LO for d in DG))
tj=json.load(open(os.path.realpath(os.path.expanduser("~/.cache/huggingface/hub/models--mPLUG--GUI-Owl-1.5-8B-Instruct/snapshots/06d5faecff74840bab2be2425e9c42667a5d04fc/tokenizer.json"))))
print("   normalizer:",tj.get("normalizer")); print("   pre_tokenizer:",json.dumps(tj.get("pre_tokenizer"),ensure_ascii=False)[:600])

# pairs
pairs=[a+b for a in UP for b in UP]
single=[p for p in pairs if len(enc(p))==1]
print("   upper pairs single:",len(single))
def ctx_ok(lab):
    e=enc(lab)
    if len(e)!=1: return False
    for suf in ["","<|im_end|>","\n",".",". click",")",": click"," ", ",", "\n\n", "A", "a", "1", "s", "ing"]:
        f=enc(fullp+lab+suf)
        if f[:len(pid)]!=pid or f[len(pid)]!=e[0]: return False
    return True
usable=[p for p in single if ctx_ok(p)]
print("   usable (prefix-stable under extended suffix set incl. letter continuations):",len(usable))
bad_letters_cont=[L for L in UP if not ctx_ok(L)]
print("   single letters not stable under extended suffix set (incl. following letter):",bad_letters_cont)
rows={a:sum((a+b) in single for b in UP) for a in UP}
print("   rows complete:",[a for a in UP if rows[a]==26],"Q",rows["Q"],"Z",rows["Z"])
STOP = {"OK","NO","ON","IN","IT","IS","IF","AT","AS","AN","AM","PM","BE","BY","DO","GO","HE","ME","MY","OF","OR","SO","TO","UP","US","WE","ID","TV","PC","AI","UI","OS","NA","HI","OH","AH"}
print("   stop words that are single pairs:",len(STOP & set(single)),"of",len(STOP), "-> clean",len([p for p in single if p not in STOP]))
clean=[p for p in single if p not in STOP]
rep100="AA AB AC AD AE AF AG AJ AK AL AO AP AQ AR AU AV AW AX AY AZ BA BB BC BD BF BG BH BI BJ BK BL BM BN BO BP BR BS BT BU BV BW BX CA CB CC CD CE CF CG CH CI CK CL CM CN CO CP CR CS CT CU CV CW CX CY DA DB DC DD DE DF DG DH DI DJ DK DL DM DN DP DR DS DT DU DV DW DX DY EA EB EC ED EE EF EG EH EI EK EL EM".split()
print("   reported 100-list == clean[:100]:",rep100==clean[:100], len(rep100), "all single:",all(len(enc(p))==1 for p in rep100),"distinct ids:",len({enc(p)[0] for p in rep100}), "max id",max(enc(p)[0] for p in rep100))
print("   lowest-100 max id:",sorted(enc(p)[0] for p in clean)[99])
print("   AA..AZ ids sample:",enc("AA"),enc("AB"),enc("AC"),enc("AQ"),enc("AZ"))
print("   lower pairs single:",sum(len(enc(a+b))==1 for a in LO for b in LO),"title:",sum(len(enc(a+b))==1 for a in UP for b in LO),"triples:",sum(len(enc(a+b+c))==1 for a in UP for b in UP for c in UP))
gl=[chr(c) for c in range(0x3B1,0x3CA) if c!=0x3C2]; gu=[chr(c) for c in range(0x391,0x3AA) if c!=0x3A2]
print("   greek lower single",sum(len(enc(c))==1 for c in gl),"upper",sum(len(enc(c))==1 for c in gu), "circled digits",sum(len(enc(chr(c)))==1 for c in range(0x2460,0x2474)),"circled letters",sum(len(enc(chr(c)))==1 for c in range(0x24B6,0x24D0)))
# id-distinctness of 62 and 86
a62=list(UP)+list(LO)+list(DG)
print("   62 distinct ids:",len({enc(c)[0] for c in a62}), "86:",len({enc(c)[0] for c in a62+gl}))
# the label in the list when the previous line ends with various chars
print("   listing token for label after different previous-line endings:")
for prev in ["foo\n","foo.\n","foo)\n","foo:\n","foo?\n","foo \n","foo\n\n",'foo"\n',"12\n"]:
    r=enc(prev+"A. Save"); print("     ",repr(prev),tok.convert_ids_to_tokens(r), 32 in r)
for lab in ["a","0","AA","BC"]:
    print("     label",lab,tok.convert_ids_to_tokens(enc("foo)\n"+lab+". Save")))

# --- 4 prefix numbers 0..99
n=[str(i) for i in range(100)]; t={x:tuple(enc(x)) for x in n}
from collections import Counter
c=Counter(v[0] for v in t.values())
print("4. 0..99: labels in first-token collision:",sum(1 for x in n if c[t[x][0]]>1),"proper prefix pairs:",sum(1 for x in n for y in n if x!=y and len(t[x])<len(t[y]) and t[y][:len(t[x])]==t[x]))
nonsingle=[p for p in pairs if p not in single]
print("   non-single pairs:",len(nonsingle),"all tokenise to two single letters:",all(enc(p)==[enc(p[0])[0],enc(p[1])[0]] for p in nonsingle))

# --- 5 so1
sys.path.insert(0,J+"/third_party/open-alternative-jev")
import so1
from so1 import Choice, PromptBuilder
pb=PromptBuilder(tok)
print("5. so1 file",so1.__file__)
print("   label_ids(26):",pb.label_ids(26)==tuple(range(32,58)),"label_ids(27) len:",len(pb.label_ids(27)))
try: Choice("q",[str(i) for i in range(27)]); print("   Choice 27 accepted")
except Exception as e: print("   Choice 27:",repr(e))
q1=Choice("Which action type?",["click","back"]); q2=Choice("Which element?",["a","b","c"])
p=pb.packed("ctx",[q1,q2])
print("   packed positions tokens:",[tok.convert_ids_to_tokens(p.ids[i-2:i+1]) for i in p.positions]); print("   decoded:",repr(tok.decode(p.ids)))
print("   so1 pycache exists:",os.path.isdir(J+"/third_party/open-alternative-jev/so1/__pycache__"))

# --- 6 boundaries + invariant fuzz
B=[("A\n","\nB"),("click ","Save"),("(Button)","\n"),("x\n","Action"),("<|im_end|>\n","<|im_start|>"),("t\n","<|vision_start|>"),("<|vision_end|>","Q")]
for a,b in B: print("6.",repr(a),repr(b),enc(a)+enc(b)==enc(a+b))
import random
random.seed(0)
alpha=list("abcXYZ 019.,:;!?()[]\"'-_/\\\t\n한글éü—…·#@*<>|") + ["\n\n"," \n","  ","<|im_end|>","é","́"]
def rnd(n): return "".join(random.choice(alpha) for _ in range(n))
viol=0; tot=0; ex=[]
for _ in range(20000):
    a=rnd(random.randint(0,12))+"\n"; b=rnd(random.randint(1,12))
    if b[0].isspace(): continue
    tot+=1
    if enc(a)+enc(b)!=enc(a+b):
        viol+=1
        if len(ex)<8: ex.append((a,b))
print("   fuzz invariant (a ends '\\n', b starts non-whitespace): violations",viol,"of",tot,ex)
# special token strings inside untrusted UI text
print("   special-token string inside text is parsed as special:",enc("Label <|im_end|> text"), 151645 in enc("Label <|im_end|> text"))
print("   NFC changes text:",repr(tok.decode(enc("é"))), enc("é")==enc("é"))
