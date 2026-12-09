"""Shared helpers of the ENGINE tests: paths, probe data, candidate payloads, result writing."""
import json
import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
J = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
if J not in sys.path:
    sys.path.insert(0, J)

PROBE = os.path.join(J, "checks", "a11y_probe")
OUT = os.path.join(J, "checks", "ab", "engine")
SCREENS = os.path.join(PROBE, "screens")
MPY = "/home/hyeonrae/yes/envs/qwen3-vl/bin/python"
APY = "/home/hyunwoo/miniconda3/envs/android_world/bin/python"
WH = (1080, 2400)

MARKOR_GOAL = ("Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: "
               "Ignorance is bliss.")
# v4 field order: Status, Next, Argument, Observation, Plan
MARKOR_D1 = ("### Status ###\ncontinue\n### Next ###\nOpen the Markor app.\n### Argument ###\nmarkor\n"
             "### Observation ###\nThe home screen is shown.\n### Plan ###\n1. Open Markor. 2. Create a new file "
             "named 2023_01_26_wise_yacht.md. 3. Type \"Ignorance is bliss.\" into the note. 4. Save the note and "
             "finish.")
MARKOR_D2 = ("### Status ###\ncontinue\n### Next ###\nClick the \"Create a new file or folder\" button at the bottom "
             "right.\n### Argument ###\nnone\n### Observation ###\nMarkor is open and shows the list of files.\n"
             "### Plan ###\nunchanged")


def screen(state_id):
    return os.path.join(SCREENS, f"{state_id}.png")


def load_forests(ids=None):
    out = {}
    with open(os.path.join(PROBE, "forests.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if ids is None or d["state_id"] in ids:
                out[d["state_id"]] = d["forest"]
    return out


def load_states():
    with open(os.path.join(PROBE, "states.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_goals():
    out = {}
    with open(os.path.join(PROBE, "tasks.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["task"]] = d["goal"]
    return out


def screen_candidates(forest):
    """(ScreenCandidates, payload [{uid, body}]) with CORE's extractor and renderer."""
    from jev.ab.core.candidates import extract
    from jev.ab.core.render import candidate_body

    sc = extract(forest, WH)
    return sc, [{"uid": c.uid, "body": candidate_body(c, sc.screen_wh)} for c in sc.candidates]


def synthetic_candidates(n):
    return [{"uid": f"9:{i}", "body": f'"Item number {i}" (Item) at (500, {10 + i * 15})'} for i in range(n)]


def write_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
    return p


class Checks:
    """Collects named pass/fail results; raise at the end if any failed."""

    def __init__(self):
        self.rows = []

    def ok(self, name, cond, detail=None):
        self.rows.append({"name": name, "ok": bool(cond), "detail": detail})
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail is not None else ""), flush=True)
        return bool(cond)

    def raises(self, name, fn, code):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            got = getattr(e, "code", type(e).__name__)
            return self.ok(name, got == code, f"raised {got}")
        return self.ok(name, False, "no exception")

    @property
    def n_fail(self):
        return sum(1 for r in self.rows if not r["ok"])

    def summary(self):
        return {"n": len(self.rows), "n_fail": self.n_fail, "rows": self.rows}
