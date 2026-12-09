import os, sys, glob, gzip, pickle, io
UP='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev/upstream/MobileAgent/Mobile-Agent-v3.5/android_world_v3.5'
sys.path.insert(0, UP)
from android_world import suite_utils, registry, checkpointer, constants
import android_world; assert android_world.__file__.startswith(UP)
CK='/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-v3.5/android_world_v3.5_0828/result/checkpoint/text_exp1_baseline/run_20261010T192941340311'
files=sorted(os.listdir(CK)); print('n files', len(files), files[:2])
cp = checkpointer.IncrementalCheckpointer(CK)
eps = cp.load(fields=['task_template','seed','is_successful','exception_info','instance_id','goal','episode_length','run_time'])
print('n episodes', len(eps))
suite = suite_utils.create_suite(registry.TaskRegistry().get_registry(family='android_world'), n_task_combinations=1, seed=30)
same=0; diff=[]; goal_diff=[]
import math
ok=[e for e in eps if e.get('exception_info') is None]
print('ok', len(ok), 'sum', sum(e['is_successful'] for e in ok), 'errored', [e['task_template'] for e in eps if e.get('exception_info') is not None])
for e in eps:
    t=suite[e['task_template']][0]
    s=t.params[constants.EpisodeConstants.SEED]
    if e.get('seed')==s: same+=1
    else: diff.append((e['task_template'], e.get('seed'), s))
    if e['goal']!=t.goal: goal_diff.append(e['task_template'])
print('seed same', same, 'diff', diff)
print('goal differs (pre-initialize vs logged):', len(goal_diff), goal_diff)
print('order equal', [e['task_template'] for e in eps]==list(suite.keys()))
print('total steps', sum(e['episode_length'] for e in ok if e['episode_length']==e['episode_length']), 'total run_time h', sum(e['run_time'] for e in eps)/3600)
print('partials', [(e['task_template'], e['is_successful']) for e in ok if e['is_successful'] not in (0.0,1.0)])
budget=[(e['task_template'], e['episode_length'], suite_utils._allocate_step_budget(suite[e['task_template']][0].complexity)) for e in ok]
print('hit step budget', sum(1 for _,l,b in budget if l>=b), 'of', len(budget))
