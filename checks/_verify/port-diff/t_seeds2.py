import os, sys, gzip, pickle
UP='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5'
sys.path.insert(0, UP)
from android_world import suite_utils, registry, checkpointer, constants
CK='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828/result/checkpoint/text_exp1_baseline/run_20261010T192941340311'
suite = suite_utils.create_suite(registry.TaskRegistry().get_registry(family='android_world'), n_task_combinations=1, seed=30)
for n in ['SystemCopyToClipboard','MarkorCreateFolder','SimpleCalendarAnyEventsOnDate','TasksIncompleteTasksOnDate']:
    with gzip.open(os.path.join(CK, n+'_0.pkl.gz'),'rb') as f: d=pickle.load(f)
    e=d[0] if isinstance(d,list) else d
    print(n, type(d), len(d) if isinstance(d,list) else '', {k:(str(v)[:150]) for k,v in e.items() if k in ('goal','seed','is_successful','exception_info','episode_length','run_time')})
    print('   rebuilt goal:', suite[n][0].goal[:150], '| seed', suite[n][0].params['seed'])
