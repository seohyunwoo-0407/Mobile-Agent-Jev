"""Shared helpers of the CORE tests: paths, probe loaders, the probe extractor module (read only)."""
import hashlib
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True
J = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
if J not in sys.path:
  sys.path.insert(0, J)

PROBE = os.path.join(J, "checks", "a11y_probe")
OUT = os.path.join(J, "checks", "ab", "core")
FIXTURES = os.path.join(OUT, "fixtures")
SMOKE_TREE = os.path.join(J, "results", "baseline", "smoke", "runner", "trees", "ExpenseDeleteDuplicates",
                          "step_002_before.json.gz")
SMOKE_FIXTURE = os.path.join(FIXTURES, "smoke_ExpenseDeleteDuplicates_step_002_before.json.gz")
WH = (1080, 2400)


def load_probe_module():
  """checks/a11y_probe/candidates_from_forest.py, imported by path (never edited)."""
  spec = importlib.util.spec_from_file_location("candidates_from_forest_probe",
                                                os.path.join(PROBE, "candidates_from_forest.py"))
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def load_states():
  return [json.loads(l) for l in open(os.path.join(PROBE, "states.jsonl"), encoding="utf-8")]


def load_forests():
  out = {}
  for l in open(os.path.join(PROBE, "forests.jsonl"), encoding="utf-8"):
    d = json.loads(l)
    out[d["state_id"]] = d["forest"]
  return out


SYSUI = "com.android.systemui"


def screen_signature(rec):
  """Same as checks/a11y_probe/stats_full.py:signature (unique-screen de-duplication)."""
  h = hashlib.sha1()
  for e in rec["ui_elements"]:
    if e.get("package_name") == SYSUI:
      continue
    b = e.get("bbox_pixels") or {}
    h.update(repr((e.get("class_name"), e.get("text"), e.get("content_description"), b.get("x_min"),
                   b.get("y_min"), b.get("x_max"), b.get("y_max"), e.get("is_clickable"),
                   e.get("is_checked"))).encode())
  return h.hexdigest()


def unique_flags(states):
  seen, out = set(), {}
  for s in states:
    sig = screen_signature(s)
    out[s["state_id"]] = sig not in seen
    seen.add(sig)
  return out


class Checker:
  """Collects named checks; prints a summary; exit code 1 on any failure."""

  def __init__(self, name):
    self.name = name
    self.n_ok = 0
    self.fails = []
    self.skips = []

  def check(self, cond, what, detail=""):
    if cond:
      self.n_ok += 1
    else:
      self.fails.append(f"{what}: {detail}")
      print(f"  FAIL {what}: {detail}")
    return cond

  def skip(self, what, why):
    self.skips.append(f"{what}: {why}")
    print(f"  SKIP {what}: {why}")

  def done(self):
    print(f"{self.name} [{sys.executable}]: {self.n_ok} ok, {len(self.fails)} failed, {len(self.skips)} skipped")
    sys.exit(1 if self.fails else 0)
