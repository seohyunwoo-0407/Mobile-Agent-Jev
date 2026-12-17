"""v6 debugging: the subject's list before the flow and on a given later screen.  dbg_lists.py RUN TASK STEP_ROW STEP_AFTER"""
import gzip, json, os, sys
sys.dont_write_bytecode = True
J = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, J)
from jev.ab.core import candidates as C, transitions as T
run, task, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = os.path.join(J, "results", "ab", run, "runner")
ss = {s["step"]: s for s in map(json.loads, open(os.path.join(d, "steps.jsonl"))) if s["task"] == task}
def sc(n):
  e = ss[n]; ent = e["states"].get(e.get("screen_used") or "before")
  return C.extract(json.load(gzip.open(os.path.join(d, ent["tree"])))["forest"], (1080, 2400))
A, B = sc(a), sc(b)
t = next((c for c in A.candidates if c.uid == ss[a]["action"].get("target_uid")), None)
print("tap", ss[a]["action_line"], "|", t and (t.etype, t.label, t.bbox, t.window_kind))
for n, x in ((a, A), (b, B)):
  print("-- step", n, x.top_package)
  for c in T.app_candidates(x):
    print("  ", "*" if t and c.etype == t.etype and T._same_shape(c.bbox, t.bbox) else " ", c.etype, repr(c.label)[:70], c.bbox, c.window_kind)
