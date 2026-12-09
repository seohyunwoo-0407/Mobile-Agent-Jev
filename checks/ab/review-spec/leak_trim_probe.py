"""Calls AbEngine._trim_leak with a char-level stand-in tokenizer (1 id per character) to see what
an A output whose Observation starts with 'Action k:' keeps. No model, no torch."""
import sys, types
sys.dont_write_bytecode = True
sys.path.insert(0, '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev')
from jev.ab.engine.engine import AbEngine
from jev.ab.core.parse_a import parse_a

class CharTok:
    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(i) for i in ids)

me = types.SimpleNamespace(st=CharTok(), _LEAK_RE=AbEngine._LEAK_RE)
cases = {
  'obs_starts_with_action_k': "### Observation ###\nAction 2: the Save button worked and the note is saved.\n### Plan ###\nunchanged\n### Next ###\nClick \"Back\".\n### Argument ###\nnone\n### Status ###\ncontinue",
  'normal': "### Observation ###\nAction 2 worked.\n### Plan ###\nunchanged\n### Next ###\nClick \"Back\".\n### Argument ###\nnone\n### Status ###\ncontinue",
}
for name, text in cases.items():
    kept, n = AbEngine._trim_leak(me, [ord(c) for c in text])
    kt = ''.join(chr(i) for i in kept)
    f = parse_a(kt)
    print(name, '| cut', n, 'of', len(text), '| kept:', repr(kt), '| parse_errors', f.parse_errors, '| next', repr(f.next), '| arg', repr(f.argument))
