"""v6: is the agent with --transition-policy v5 (the default) the same as the v5 baseline?

  compare_v5_baseline.py BASE_OUT NEW_OUT     (two checks/ab/orchestrator/out/fake_world folders)

BASE_OUT comes from a copy of the v5 sources (checks/ab/v6/baseline_v5: commit + patch + untracked files; hashes in
jev_ab.sha256). Every field of every step is compared, except times, paths, ids and the new empty keys.
"""
import glob
import json
import os
import sys

DROP = {"t_start", "t_end", "duration_s", "timing", "session_id", "call_ids", "run", "t_request", "t_return", "fetch_s",
        "call_id", "s", "_abs_screen", "prefill_s", "decode_s", "t", "ts", "v6", "pixels_sha256", "p_build_s"}


def clean(x):
  if isinstance(x, dict):
    return {k: clean(v) for k, v in x.items() if k not in DROP}
  if isinstance(x, list):
    return [clean(v) for v in x]
  return x


base, new = sys.argv[1:3]
n = bad = 0
for p in sorted(glob.glob(os.path.join(base, "run*", "runner", "steps.jsonl"))):
  rel = os.path.relpath(p, base)
  a = [json.loads(l) for l in open(p)]
  b = [json.loads(l) for l in open(os.path.join(new, rel))]
  same = len(a) == len(b)
  for x, y in zip(a, b):
    n += 1
    if y.get("v6") is not None:
      same = False
    cx, cy = clean(x), clean(y)
    if cx != cy:
      same = False
      for k in sorted(set(cx) | set(cy)):
        if cx.get(k) != cy.get(k):
          print("  diff", rel, x["task"], x["step"], k, str(cx.get(k))[:200], "|", str(cy.get(k))[:200])
  bad += not same
  print(rel, len(a), "steps", "same" if same else "DIFFERENT")
print(f"{n} steps compared, {bad} runs different")
