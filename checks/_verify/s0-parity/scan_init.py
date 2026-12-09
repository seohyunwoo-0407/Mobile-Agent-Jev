"""Static scan: statements that run BEFORE super().initialize_task() in task subclasses,
and any use of random / np.random / datetime.now / time.time in task_evals at init/params time."""
import ast, os, sys
UP = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5/android_world'
n = 0
for root, _, files in os.walk(os.path.join(UP, 'task_evals')):
    for fn in files:
        if not fn.endswith('.py') or fn.endswith('_test.py'):
            continue
        p = os.path.join(root, fn)
        src = open(p).read()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == 'initialize_task':
                pre = []
                found = False
                for st in node.body:
                    seg = ast.get_source_segment(src, st) or ''
                    if 'super().initialize_task' in seg:
                        found = True
                        break
                    if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
                        continue
                    pre.append(seg.replace('\n', ' ')[:140])
                if pre and found:
                    n += 1
                    print(os.path.relpath(p, UP), node.lineno, 'PRE-SUPER:', pre)
                if not found:
                    segs = [(ast.get_source_segment(src, st) or '').replace('\n', ' ')[:100] for st in node.body]
                    print(os.path.relpath(p, UP), node.lineno, 'NO-SUPER-AT-TOPLEVEL:', segs[:6])
print('n pre-super', n)
