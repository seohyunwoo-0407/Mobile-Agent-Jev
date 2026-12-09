import sys; sys.dont_write_bytecode=True
sys.path.insert(0,'/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev')
from jev.ab.core.parse_a import parse_a
from jev.ab.core.actions import normalize_argument, resolve_app
cases = {
 "status_word_in_obs": "### Observation ###\nStatus: the Wi-Fi toggle is now on.\n### Plan ###\nunchanged\n### Next ###\nNone needed.\n### Argument ###\nnone\n### Status ###\ndone",
 "next_word_in_plan": "### Observation ###\nok\n### Plan ###\n1. Open app.\nNext: tap Save.\n### Next ###\nClick \"Save\".\n### Argument ###\nnone\n### Status ###\ncontinue",
 "argument_word_in_obs": "### Observation ###\nThe note reads:\nArgument: strong.\n### Plan ###\nunchanged\n### Next ###\nanswer\n### Argument ###\n3/4 cup\n### Status ###\ndone",
 "multiline_answer": "### Observation ###\nok\n### Plan ###\nunchanged\n### Next ###\nanswer\n### Argument ###\nAlice\nBob\n### Status ###\ndone",
 "status_not_done": "### Observation ###\nok\n### Plan ###\nunchanged\n### Next ###\nx\n### Argument ###\nnone\n### Status ###\nnot done yet",
 "status_done_bold": "### Observation ###\nok\n### Plan ###\nunchanged\n### Next ###\nx\n### Argument ###\nnone\n**Status:** done",
 "status_cannot_complete": "### Observation ###\nok\n### Plan ###\nunchanged\n### Next ###\nx\n### Argument ###\nnone\n### Status ###\ncannot continue? no: continue",
 "status_incomplete": "### Observation ###\nok\n### Plan ###\nunchanged\n### Next ###\nx\n### Argument ###\nnone\n### Status ###\nincomplete",
 "status_failed_attempt_continue": "### Observation ###\nok\n### Plan ###\nunchanged\n### Next ###\nx\n### Argument ###\nnone\n### Status ###\nfailed to find it, continue",
 "next_line_starts_with_plan_word": "### Observation ###\nok\n### Plan ###\nunchanged\n### Next ###\nPlan: click Save\n### Argument ###\nnone\n### Status ###\ncontinue",
 "hash_heading_in_value": "### Observation ###\n# Next steps are listed below\n### Plan ###\nunchanged\n### Next ###\nclick\n### Argument ###\nnone\n### Status ###\ncontinue",
}
for k, t in cases.items():
    f = parse_a(t)
    print(f"{k:34s} status={f.status:10s} arg={f.argument!r:22} next={f.next!r:28} obs={(f.observation or '')[:30]!r} errs={f.parse_errors}")
print()
for a in ['"Alice", "Bob"', "'3/4 cup'", '"none"', 'None.', 'N/A', '-', '"a; b"', 'Simple Calendar Pro: A calendar app.', '“Markor”']:
    print(repr(a), '->', repr(normalize_argument(a)), '| app:', resolve_app(normalize_argument(a)))
for a in ['Simple Calendar Pro: A calendar app.', 'the Markor app', 'Markor.', 'Broccoli - Recipe App', 'Tasks app', 'OpenTracks', 'Open Tracks app', 'Audio Recorder app', 'Files app', 'simple calendar pro app', 'Pro Expense app', 'Expense Manager', 'Clock.', 'Simple SMS Messenger', 'Simple Draw Pro', 'Chrome browser', 'OsmAnd', 'Retro Music', 'VLC', 'Camera', 'Contacts', 'Joplin', 'Settings app', 'Simple Gallery Pro']:
    print(f'{a!r:45} -> {resolve_app(a)!r}')
