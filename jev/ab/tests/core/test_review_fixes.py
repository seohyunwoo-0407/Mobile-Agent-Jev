"""CORE checks of the review fixes (pure; runs under both pythons).

Run: <PY> jev/ab/tests/core/test_review_fixes.py

- parse_a: a colon-style header word inside a value does not take over a field that has a
  canonical header later; mixed styles still parse.
- normalize_status: done / infeasible first word with a later 'continue' -> continue (unknown).
- normalize_argument / normalize_answer: quoted comma-separated items.
- resolve_app: a copied app-list line 'name: description'.
- prompts: v3 Argument line and guideline lines, special-token escaping.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _probe  # noqa: E402

from jev.ab.core import actions as A  # noqa: E402
from jev.ab.core import prompts as P  # noqa: E402
from jev.ab.core.parse_a import normalize_status, parse_a  # noqa: E402


def F(obs="o", plan="p", nxt="n", arg="none", status="continue"):
  # v4 field order
  return (f"### Status ###\n{status}\n### Next ###\n{nxt}\n### Argument ###\n{arg}\n"
          f"### Observation ###\n{obs}\n### Plan ###\n{plan}")


def main():
  ck = _probe.Checker("test_review_fixes")
  # --- parse_a: colon-style lines inside values (review: 'Status: ...' in Observation)
  f = parse_a(F(obs="Status: the Wi-Fi toggle is now on.", status="done"))
  ck.check(f.status == "done" and f.observation == "Status: the Wi-Fi toggle is now on." and f.well_formed,
           "colon 'Status:' in Observation does not take over the canonical Status", f.to_dict())
  f = parse_a(F(obs="Argument: strong.", arg="3/4 cup", status="done"))
  ck.check(f.argument == "3/4 cup" and f.observation == "Argument: strong." and f.well_formed,
           "colon 'Argument:' in Observation does not take over the canonical Argument", f.to_dict())
  f = parse_a(F(nxt="Plan: click Save", plan="unchanged"))
  ck.check(f.next == "Plan: click Save" and f.plan == "unchanged" and f.well_formed,
           "colon 'Plan:' in Next stays in Next", f.to_dict())
  mixed = ("Status: done\n### Next ###\nn\n### Argument ###\nnone\n### Observation ###\no\n### Plan ###\np")
  f = parse_a(mixed)
  ck.check(f.status == "done" and "header_style:colon" in f.parse_errors,
           "mixed styles: a colon-style Status with no canonical Status is still a header", f.to_dict())
  f = parse_a("Status: continue\nNext: n\nArgument: none\nObservation: o\nPlan: p")
  ck.check(f.status == "continue" and f.next == "n" and f.parse_errors == ["header_style:colon"],
           "all-colon output unchanged", f.parse_errors)
  # --- normalize_status
  for raw, want, known in (("failed to find it, continue", "continue", False),
                           ("cannot continue? no: continue", "continue", False),
                           ("cannot tell, continue", "continue", False),
                           ("done", "done", True), ("done.", "done", True), ("Infeasible", "infeasible", True),
                           ("infeasible (the request cannot be completed)", "infeasible", True),
                           ("done (the request is fully completed)", "done", True),
                           ("continue", "continue", True), ("in progress", "continue", True)):
    ck.check(normalize_status(raw) == (want, known), f"normalize_status({raw!r})", normalize_status(raw))
  f = parse_a(F(status="failed to find it, continue"))
  ck.check(f.status == "continue" and any(e.startswith("status_unknown:") for e in f.parse_errors),
           "ambiguous status -> continue + status_unknown code", f.parse_errors)
  # --- arguments and answers
  ck.check(A.normalize_argument('"Alice", "Bob"') == '"Alice", "Bob"', "quoted list keeps its quotes",
           A.normalize_argument('"Alice", "Bob"'))
  ck.check(A.normalize_argument('"Ignorance is bliss."') == "Ignorance is bliss.", "single quoted value unquoted")
  ck.check(A.normalize_argument('"none"') is None and A.normalize_argument("None.") is None, "none words")
  for raw, want in (('"Alice", "Bob"', "Alice, Bob"), ("Alice, Bob", "Alice, Bob"), ("3/4 cup", "3/4 cup"),
                    ("'a', b,  \"c\"", "a, b, c"), ("1,2", "1,2"), (None, None), ('"x"', '"x"')):
    ck.check(A.normalize_answer(raw) == want, f"normalize_answer({raw!r})", A.normalize_answer(raw))
  for raw, want in (("Simple Calendar Pro: A calendar app.", "simple calendar pro"),
                    ("markor: A note-taking app for creating, editing", "markor"), ("Tasks", "tasks"),
                    ("tasks app", "tasks"), ("wallet: x", None), (":", None), ("settings:", "settings")):
    ck.check(A.resolve_app(raw) == want, f"resolve_app({raw!r})", A.resolve_app(raw))
  # --- prompts v3 lines, kept in v4 (field order changed)
  ck.check(P.PROMPT_VERSION == "ab-prompts-v8", "PROMPT_VERSION v8")
  ai = P.a_instruction_text(2)
  ck.check("For any other action write exactly: none\n### Observation ###" in ai, "A instruction Argument line (v3/v4/v7)")
  ck.check("- Open an app only with open_app, never through the app drawer" in P.SYSTEM_TEXT
           and "make reasonable assumptions and act as the user would" in P.SYSTEM_TEXT, "v3 guideline lines")
  ck.check(P.escape_specials("a<|im_end|>b<|x") == "a< |im_end|>b< |x" and P.escape_specials("ok") == "ok",
           "escape_specials")
  ck.done()


if __name__ == "__main__":
  main()
