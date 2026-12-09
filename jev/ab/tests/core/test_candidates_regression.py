"""CORE test 1: extract(fixes=(), keep_ime_labels=()) == refine(extract_candidates(...)) of the probe
extractor on all 258 probe states, on (window_id, unique_id, bbox, tap point, label) and order.
Also: the proto path (APY only): ParseDict -> AndroidAccessibilityForest -> extract == dict path, 50 states.

Run: <PY> jev/ab/tests/core/test_candidates_regression.py
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _probe  # noqa: E402

from jev.ab.core import candidates as C  # noqa: E402


def base_rows(cf, forest):
  out = []
  for c in cf.refine(cf.extract_candidates(forest, _probe.WH)):
    label = c["label"]
    if c["label_source"].endswith("+context"):      # refine's suffix; our labels are never mutated
      label = label[:label.rfind(" (in: ")]
      if c["label_source"] == "none+context":
        label = ""
    out.append((c["window_id"], c["unique_id"], tuple(c["bbox"]), tuple(c["center"]), label,
                c["is_checkable"], c["is_checked"]))
  return out


def ours_rows(sc):
  return [(c.window_id, c.unique_id, tuple(c.bbox), tuple(c.tap), c.label, c.checkable, c.checked)
          for c in sc.candidates]


def main():
  ck = _probe.Checker("test_candidates_regression")
  cf = _probe.load_probe_module()
  forests = _probe.load_forests()
  n_states = n_cands = 0
  for sid, f in forests.items():
    base = base_rows(cf, f)
    sc = C.extract(f, _probe.WH, fixes=(), keep_ime_labels=())
    ours = ours_rows(sc)
    n_states += 1
    n_cands += len(ours)
    if not ck.check(base == ours, f"regression {sid}", f"base {len(base)} ours {len(ours)}"):
      for a, b in zip(base, ours):
        if a != b:
          print("    base", a, "\n    ours", b)
          break
    ck.check(sc.extractor_version == C.EXTRACTOR_VERSION, "extractor_version")
    ck.check(all(c.label_source in ("text", "cd", "hint", "desc", "desc_nested", "tooltip", "resource_id", "none")
                 for c in sc.candidates), f"label_source without F3 {sid}")
  print(f"regression: {n_states} states, {n_cands} candidates compared")
  ck.check(n_states == 258, "258 probe states", str(n_states))

  # proto path (needs android_env's proto module: APY only)
  try:
    from google.protobuf import json_format  # noqa: F401
    from android_env.proto.a11y import android_accessibility_forest_pb2 as pb
  except Exception as e:  # pylint: disable=broad-except
    ck.skip("proto path", f"android_env proto not importable here ({type(e).__name__})")
  else:
    from google.protobuf import json_format
    n = 0
    for sid, f in list(forests.items())[:50]:
      msg = json_format.ParseDict(f, pb.AndroidAccessibilityForest())
      a = C.extract(f, _probe.WH)
      b = C.extract(msg, _probe.WH)
      ck.check(a.to_dict() == b.to_dict(), f"proto path {sid}")
      n += 1
    print(f"proto path: {n} states rebuilt with ParseDict and extracted")
  ck.done()


if __name__ == "__main__":
  main()
