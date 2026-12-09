import sys, os, glob, gzip, pickle
sys.dont_write_bytecode = True
J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
from jev.baseline import bootstrap
bootstrap.set_private_tmpdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmp_retro'))
bootstrap.pin_upstream()
from jev.baseline import tasks as tasks_lib
from android_world import suite_utils
OLDCK = glob.glob('/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828/result/checkpoint/text_exp1_baseline/run_*')
print('old checkpoint dirs:', OLDCK)
old = {}
for d in OLDCK:
    for fn in glob.glob(os.path.join(d, '*.pkl.gz')):
        for ep in pickle.load(gzip.open(fn, 'rb')):
            old[ep['task_template']] = ep
print('old episodes', len(old), 'completed', sum(1 for e in old.values() if e.get('exception_info') is None))
reg = tasks_lib.family_registry('android_world')
names = tasks_lib.ordered_task_names(reg)
n = int(sys.argv[1]); 
seen = []
seed_eq = goal_eq = steps_ok = 0; goal_diff = []
for shard in range(n):
    sel = tasks_lib.select_task_names(names, None, shard, n) if n > 1 else names
    suite = tasks_lib.create_suite(reg, sel, 1, 30, False)
    assert list(suite.keys()) == sel
    for name, insts in suite.items():
        seen.append(name)
        t = insts[0]; o = old.get(name)
        if o is None or o.get('exception_info') is not None:
            continue
        seed_eq += int(o['seed'] == t.params['seed'])
        if o['goal'] == t.goal: goal_eq += 1
        else: goal_diff.append(name)
        steps_ok += int(o['episode_length'] <= suite_utils._allocate_step_budget(t.complexity))
print('num_shards', n, 'tasks covered', len(seen), 'distinct', len(set(seen)), 'complete', sorted(seen) == names)
print('seed equal to old checkpoint:', seed_eq, '| goal (pre-init) equal to old stored goal:', goal_eq, '| old episode_length within budget:', steps_ok)
print('goal differs for:', goal_diff)
