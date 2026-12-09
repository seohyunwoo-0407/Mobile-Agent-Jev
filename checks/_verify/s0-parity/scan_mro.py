"""For each of the 116 registry tasks: does the initialize_task chain reach TaskEval.initialize_task
(the only place `random` is reseeded with params['seed'])?  And which classes use `random`/`datetime.now`
textually inside initialize_task / is_successful?"""
import sys, os, inspect, re
sys.dont_write_bytecode = True
J = '/home/hyunwoo/project/ISSCC28_YJ/Mobile-Agent-Jev'
sys.path.insert(0, J)
from jev.baseline import bootstrap
bootstrap.set_private_tmpdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmp_retro'))
bootstrap.pin_upstream()
from jev.baseline import tasks as tasks_lib
from android_world.task_evals import task_eval
reg = tasks_lib.family_registry('android_world')
broken = []
for name in sorted(reg):
  cls = reg[name]
  chain = [c for c in cls.__mro__ if 'initialize_task' in c.__dict__]
  ok = True
  for c in chain:
    if c is task_eval.TaskEval:
      break
    src = inspect.getsource(c.__dict__['initialize_task'])
    if 'super().initialize_task' not in src and '.initialize_task(self' not in src:
      ok = False
      broken.append((name, c.__name__))
      break
  else:
    ok = False
    broken.append((name, 'chain never reaches TaskEval'))
print('tasks:', len(reg), '| chain broken (no reseed):', broken)
