import sys, json
sys.dont_write_bytecode = True
sys.path.insert(0, '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev')
from jev.ab.core import candidates as C, actions as A, render as R, forest as F
from jev.ab.orchestrator import execute as X
res = {}
for name, fo in {'None': None, 'empty': {}, 'no_windows': {'windows': []},
                 'window_no_tree': {'windows': [{'id': 1, 'type': 'TYPE_APPLICATION', 'layer': 1, 'bounds_in_screen': {'right': 1080, 'bottom': 2400}}]},
                 'window_empty_nodes': {'windows': [{'id': 1, 'type': 'TYPE_APPLICATION', 'layer': 1, 'tree': {'nodes': []}, 'bounds_in_screen': {'right': 1080, 'bottom': 2400}}]}}.items():
    try:
        sc = C.extract(fo, (1080, 2400))
        res[name] = {'n': len(sc.candidates), 'app_content': sc.app_content, 'kb': sc.keyboard_visible, 'scroll': sc.scroll}
        # every action type on this screen
        acts = {}
        for q in A.Q1_NAMES:
            try:
                rec = X.build_action(q, sc=sc, argument='x;"y"' if q in A.ARG_TYPES else None)
                acts[q] = (rec.invalid_reason, rec.json_action, X.action_line(rec, sc))
            except Exception as e:
                acts[q] = 'EXC ' + repr(e)
        res[name]['actions'] = acts
    except Exception as e:
        res[name] = 'EXC ' + repr(e)
# answer with quotes / semicolons / newline through describe_action
sc = C.extract({}, (1080, 2400))
for arg in ['3/4 cup; rm -rf /', 'He said "hi"', "it's", 'a\nb', 'x' * 300, '日本語 😀']:
    rec = X.build_action('answer', sc=sc, argument=arg)
    res.setdefault('answer_lines', []).append((rec.json_action, X.action_line(rec, sc)))
# open_app arg variants that A actually produces
for arg in ['Joplin', 'Tasks app icon', 'app drawer', 'Simple Calendar Pro: A calendar app.']:
    rec = X.build_action('open_app', sc=sc, argument=arg)
    res.setdefault('open_app', []).append((arg, rec.invalid_reason, rec.app_name, X.action_line(rec, sc)))
print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
